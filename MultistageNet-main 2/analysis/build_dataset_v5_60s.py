from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "analysis" / "build_dataset_v5.py"
OUT = ROOT / "dataset_v5_60s"


def load_builder():
    spec = importlib.util.spec_from_file_location("build_dataset_v5_base", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def attach_machine_anchor_60s(labels: pd.DataFrame, machine: pd.DataFrame, anchor_col: str) -> pd.DataFrame:
    left = labels.copy().sort_values(anchor_col)
    right = machine[["TimeStamp", "row_idx", "Batch_ID", "Time_since_batch_start_min"]].copy()
    out = pd.merge_asof(
        left,
        right.sort_values("TimeStamp"),
        left_on=anchor_col,
        right_on="TimeStamp",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=30),
    )
    out = out.rename(columns={"TimeStamp": "Matched_Machine_Time"})
    out["machine_match_ok"] = out["row_idx"].notna()
    out["machine_match_delta_sec"] = (
        out[anchor_col] - out["Matched_Machine_Time"]
    ).abs().dt.total_seconds()
    return out


def main() -> None:
    builder = load_builder()
    builder.FREQ = "60s"
    builder.FREQ_SEC = 60
    builder.OUT = OUT
    builder.attach_machine_anchor = attach_machine_anchor_60s

    OUT.mkdir(parents=True, exist_ok=True)
    drum, logbook = builder.read_event_tables()
    machine = builder.build_machine_table(drum)
    paired, shifted, pairs = builder.build_labels(machine, drum, logbook)

    manifests = [builder.build_window_manifest(paired, "matched_cu_press_output_proxy")]
    for anchor_type, group in shifted.groupby("Anchor_Type"):
        manifests.append(builder.build_window_manifest(group, anchor_type))
    window_manifest = pd.concat(manifests, ignore_index=True)

    machine.to_csv(OUT / "machine_60s_no_rtd.csv", index=False)
    machine.drop(columns=["row_idx"], errors="ignore").to_csv(
        OUT / "machine_feature_pool_60s.csv", index=False
    )
    paired.to_csv(OUT / "hardness_anchor_matched_cu.csv", index=False)
    shifted.to_csv(OUT / "hardness_anchor_entered_shifted.csv", index=False)
    pairs.to_csv(OUT / "tablet_cu_one_to_one_pairs.csv", index=False)
    drum.to_csv(OUT / "event_drum_change_v5.csv", index=False)
    logbook.to_csv(OUT / "logbook_events_v5.csv", index=False)
    window_manifest.to_csv(OUT / "hardness_window_manifest_v5_60s.csv", index=False)
    builder.build_feature_catalog(machine).to_csv(OUT / "feature_catalog_v5_60s.csv", index=False)
    builder.build_column_audit(machine).to_csv(OUT / "machine_column_audit_v5_60s.csv", index=False)
    builder.build_raw_file_manifest().to_csv(OUT / "raw_file_manifest_v5_60s.csv", index=False)

    source_spec = ROOT / "dataset_v5" / "feature_spec_v5.json"
    feature_spec = json.loads(source_spec.read_text(encoding="utf-8"))
    feature_spec["version"] = "v5_60s"
    feature_spec["notes"] = dict(feature_spec.get("notes", {}))
    feature_spec["notes"]["machine_frequency"] = "60s"
    feature_spec["notes"]["machine_pre_applied_rtd"] = False
    feature_spec["notes"]["quality_in_machine_table"] = False
    (OUT / "feature_spec_v5_60s.json").write_text(
        json.dumps(feature_spec, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = builder.audit(machine, paired, shifted, pairs, drum, logbook, window_manifest)
    report["dataset_version"] = "v5_60s"
    report["machine_frequency"] = "60s"
    report["machine_source"] = "rebuilt from original machine CSV files at 60-second frequency"
    report["machine_missing_ratio_mean"] = float(machine.isna().mean().mean())
    (OUT / "build_report_v5_60s.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
