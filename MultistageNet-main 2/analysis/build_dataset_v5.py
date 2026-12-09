from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
RAW = WORKSPACE / "MSOM data external sharing"
RAW_MACHINE = RAW / "Machine data"
RAW_CONTEXT = RAW / "Contextual quality data"
V4 = ROOT / "dataset_v4"
OUT = ROOT / "dataset_v5"

FREQ = "30s"
MATCH_TOLERANCE = pd.Timedelta(minutes=5)
ENTERED_SHIFTS_MIN = [0, 5, 10, 15, 30]
STEADY_WINDOWS_MIN = [10, 15, 30]
SEQ_LEN = 25
FREQ_SEC = 30


def clean_name(value: object) -> str:
    return " ".join(str(value).strip().split())


def parse_core_machine_time(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip()
    parsed = pd.to_datetime(text, format="mixed", dayfirst=True, errors="coerce")
    # The exported raw files encode the first run day as 01/12/2018 while all
    # subsequent days use DD/MM/YYYY (13/01/2018 ... 17/01/2018). The paper
    # states that the run spans January 12-17, 2018, so repair this known export
    # inconsistency explicitly.
    first_day = text.str.startswith("01/12/2018 ")
    parsed.loc[first_day] = pd.to_datetime(text.loc[first_day], format="mixed", dayfirst=False, errors="coerce")
    return parsed


def read_machine_csv(filename: str, suffix: str) -> pd.DataFrame:
    path = RAW_MACHINE / filename
    frame = pd.read_csv(path, low_memory=False)
    frame.columns = [clean_name(col) for col in frame.columns]
    frame = frame.loc[:, ~frame.columns.str.startswith("Unnamed")]
    if "TimeStamp" not in frame.columns:
        # LiW Feeders 2.csv is a column continuation of LiW Feeders 1.csv and
        # intentionally carries no independent timestamp column.
        feeder_time = pd.read_csv(RAW_MACHINE / "LiW Feeders 1.csv", usecols=["TimeStamp"])
        if len(feeder_time) != len(frame):
            raise ValueError(f"{filename} cannot inherit feeder timestamps: row counts differ")
        frame.insert(0, "TimeStamp", feeder_time["TimeStamp"])
    frame["TimeStamp"] = parse_core_machine_time(frame["TimeStamp"])
    frame = frame.dropna(subset=["TimeStamp"])
    for col in frame.columns.difference(["TimeStamp"]):
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.groupby("TimeStamp", as_index=False).mean(numeric_only=True)
    frame = frame.set_index("TimeStamp").resample(FREQ).mean().reset_index()
    return frame.rename(columns={col: f"{clean_name(col)}_{suffix}" for col in frame.columns if col != "TimeStamp"})


def read_environment(filename: str, prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(RAW_MACHINE / filename, header=1)
    feeder = frame.iloc[:, [0, 2]].copy()
    press = frame.iloc[:, [3, 5]].copy()
    feeder.columns = ["TimeStamp", f"{prefix}_Feeder_env"]
    press.columns = ["TimeStamp", f"{prefix}_Press_env"]
    for part in (feeder, press):
        part["TimeStamp"] = pd.to_datetime(part["TimeStamp"], format="%d/%m/%Y %H:%M", errors="coerce")
        part.iloc[:, 1] = pd.to_numeric(part.iloc[:, 1], errors="coerce")
        part.dropna(subset=["TimeStamp"], inplace=True)
        part.sort_values("TimeStamp", inplace=True)
    return feeder, press


def merge_backward(left: pd.DataFrame, right: pd.DataFrame) -> pd.DataFrame:
    return pd.merge_asof(
        left.sort_values("TimeStamp"),
        right.sort_values("TimeStamp"),
        on="TimeStamp",
        direction="backward",
    )


def read_event_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    drum = pd.read_csv(V4 / "event_drum_change.csv")
    drum["refill_time"] = pd.to_datetime(drum["refill_time"], errors="coerce")
    drum["is_api"] = drum["is_api"].astype(str).str.lower().isin(["true", "1"])
    drum["event_source"] = "dataset_v4 normalized from raw drum-change sheet"
    drum = drum.dropna(subset=["refill_time"]).sort_values("refill_time").reset_index(drop=True)

    logbook = pd.read_csv(V4 / "logbook_events.csv")
    sheet_dates = {
        "Long Run Day 1(12Jan18)": "2018-01-12",
        "Long Run Day 2(13Jan18)": "2018-01-13",
        "Long Run Day 3(14Jan18)": "2018-01-14",
        "Long Run Day 4(15Jan18)": "2018-01-15",
        "Long Run Day 5(16Jan18)": "2018-01-16",
        "Long Run final day(17Jan18)": "2018-01-17",
    }
    parsed = []
    substantive = []
    for row in logbook.itertuples(index=False):
        text = str(row.event_text)
        match = re.match(r"\s*(\d{2}:\d{2}:\d{2})", text)
        date = sheet_dates.get(str(row.logbook_sheet))
        parsed.append(pd.to_datetime(f"{date} {match.group(1)}", errors="coerce") if date and match else pd.NaT)
        substantive.append("|" in text and len(text.split("|", 1)[1].strip()) > 0)
    logbook["TimeStamp"] = parsed
    logbook["is_substantive_event"] = substantive
    logbook["event_source"] = "dataset_v4 text extraction; date repaired from logbook sheet name"
    logbook = logbook.dropna(subset=["TimeStamp"]).sort_values("TimeStamp").reset_index(drop=True)
    return drum, logbook


def segment_id(times: pd.Series, events: pd.Series) -> np.ndarray:
    ordered = np.sort(pd.to_datetime(events.dropna()).values.astype("datetime64[ns]"))
    return np.searchsorted(ordered, pd.to_datetime(times).values.astype("datetime64[ns]"), side="right")


def build_machine_table(drum: pd.DataFrame) -> pd.DataFrame:
    tables = [
        read_machine_csv("LiW Feeders 1.csv", "f"),
        read_machine_csv("LiW Feeders 2.csv", "f"),
        read_machine_csv("Blenders.csv", "b"),
        read_machine_csv("Tablet Press.csv", "p"),
    ]
    start = max(table["TimeStamp"].min() for table in tables)
    end = min(table["TimeStamp"].max() for table in tables)
    duration_hours = (end - start).total_seconds() / 3600
    if not 115 <= duration_hours <= 125:
        raise ValueError(f"Unexpected machine time span: {start} to {end} ({duration_hours:.1f} h)")
    machine = pd.DataFrame({"TimeStamp": pd.date_range(start, end, freq=FREQ)})
    for table in tables:
        machine = machine.merge(table, on="TimeStamp", how="left")

    for filename, prefix in [("Humidity.csv", "Humidity"), ("Temperature.csv", "Temperature")]:
        feeder, press = read_environment(filename, prefix)
        machine = merge_backward(machine, feeder)
        machine = merge_backward(machine, press)

    # Batch boundaries are reused explicitly to preserve the existing GroupKFold definition.
    batch = pd.read_csv(V4 / "batch_context.csv")
    batch["TimeStamp"] = pd.to_datetime(batch["TimeStamp"])
    machine = machine.merge(batch, on="TimeStamp", how="left")
    machine.insert(0, "row_idx", np.arange(len(machine), dtype=int))
    machine["API_refill_segment_id"] = segment_id(machine["TimeStamp"], drum.loc[drum["is_api"], "refill_time"])
    machine["any_material_refill_segment_id"] = segment_id(machine["TimeStamp"], drum["refill_time"])
    machine["production_day_id"] = machine["TimeStamp"].dt.strftime("%Y-%m-%d")

    massflow_cols = [f"Massflow PD {i}_f" for i in [1, 2, 3, 4, 5, 7]]
    existing = [col for col in massflow_cols if col in machine]
    machine["Total_Massflow_f"] = machine[existing].sum(axis=1, min_count=1)
    if "Massflow PD 3_f" in machine:
        machine["Feature_API_Ratio_f"] = machine["Massflow PD 3_f"] / machine["Total_Massflow_f"].replace(0, np.nan)
    return machine


def nearest_event_distance_minutes(times: pd.Series, events: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    event_ns = np.sort(pd.to_datetime(events.dropna()).values.astype("datetime64[ns]").astype("int64"))
    time_ns = pd.to_datetime(times).values.astype("datetime64[ns]").astype("int64")
    prev = np.full(len(time_ns), np.nan)
    nxt = np.full(len(time_ns), np.nan)
    if not len(event_ns):
        return prev, nxt, np.full(len(time_ns), np.nan)
    pos = np.searchsorted(event_ns, time_ns, side="right")
    has_prev = pos > 0
    has_next = pos < len(event_ns)
    prev[has_prev] = (time_ns[has_prev] - event_ns[pos[has_prev] - 1]) / 60e9
    nxt[has_next] = (event_ns[pos[has_next]] - time_ns[has_next]) / 60e9
    nearest = np.fmin(prev, nxt)
    return prev, nxt, nearest


def add_event_metadata(
    labels: pd.DataFrame, drum: pd.DataFrame, logbook: pd.DataFrame
) -> pd.DataFrame:
    out = labels.copy()
    event_sets = {
        "api_refill": drum.loc[drum["is_api"], "refill_time"],
        "any_refill": drum["refill_time"],
        "logbook": logbook.loc[logbook["is_substantive_event"], "TimeStamp"],
    }
    for name, events in event_sets.items():
        prev, nxt, nearest = nearest_event_distance_minutes(out["Anchor_Time"], events)
        out[f"dist_prev_{name}_min"] = prev
        out[f"dist_next_{name}_min"] = nxt
        out[f"dist_nearest_{name}_min"] = nearest
        for window in STEADY_WINDOWS_MIN:
            out[f"steady_{name}_{window}m"] = nearest > window
    out["API_refill_segment_id"] = segment_id(
        out["Anchor_Time"], drum.loc[drum["is_api"], "refill_time"]
    )
    out["any_material_refill_segment_id"] = segment_id(out["Anchor_Time"], drum["refill_time"])
    out["production_day_id"] = pd.to_datetime(out["Anchor_Time"]).dt.strftime("%Y-%m-%d")
    return out


def read_quality_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    tablet_path = RAW_CONTEXT / "RM Tablet Properties and Drum Change.xlsx"
    tablet = pd.read_excel(tablet_path, sheet_name="Tablet properties", header=1)
    tablet = tablet.rename(
        columns={
            "Entered into the system": "Entered_Time",
            "Avg weight [mg]": "Tablet_Weight",
            "SD weight": "Tablet_Weight_SD",
            "Avg thickness [mm]": "Tablet_Thickness",
            "SD thickness": "Tablet_Thickness_SD",
            "Avg hardness [kP]": "Target_Hardness",
            "SD hardness": "Tablet_Hardness_SD",
        }
    )
    tablet["Entered_Time"] = pd.to_datetime(tablet["Entered_Time"], errors="coerce")
    tablet = tablet.dropna(subset=["Entered_Time", "Target_Hardness"]).reset_index(drop=True)
    tablet.insert(0, "tablet_label_id", np.arange(len(tablet), dtype=int))

    cu = pd.read_excel(RAW_CONTEXT / "RM Content Uniformity.xlsx", header=1)
    cu = cu.rename(columns={cu.columns[0]: "CU_Time", cu.columns[1]: "CU_Sample"})
    cu["CU_Time"] = pd.to_datetime(cu["CU_Time"], errors="coerce")
    cu = cu.dropna(subset=["CU_Time"]).reset_index(drop=True)
    cu.insert(0, "cu_label_id", np.arange(len(cu), dtype=int))
    tablet_cols = [col for col in cu.columns if str(col).startswith("Tablet ")]
    cu["API_Avg_Content"] = cu[tablet_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1)
    return tablet, cu[["cu_label_id", "CU_Time", "CU_Sample", "API_Avg_Content"]]


def one_to_one_nearest(tablet: pd.DataFrame, cu: pd.DataFrame) -> pd.DataFrame:
    candidates = []
    for trow in tablet.itertuples(index=False):
        delta = (cu["CU_Time"] - trow.Entered_Time).abs()
        for idx in delta[delta <= MATCH_TOLERANCE].index:
            candidates.append(
                {
                    "tablet_label_id": trow.tablet_label_id,
                    "cu_label_id": int(cu.loc[idx, "cu_label_id"]),
                    "abs_delta_sec": float(delta.loc[idx].total_seconds()),
                }
            )
    candidates = pd.DataFrame(candidates).sort_values("abs_delta_sec")
    used_tablet: set[int] = set()
    used_cu: set[int] = set()
    selected = []
    for row in candidates.itertuples(index=False):
        if row.tablet_label_id not in used_tablet and row.cu_label_id not in used_cu:
            selected.append(row._asdict())
            used_tablet.add(row.tablet_label_id)
            used_cu.add(row.cu_label_id)
    return pd.DataFrame(selected)


def attach_machine_anchor(labels: pd.DataFrame, machine: pd.DataFrame, anchor_col: str) -> pd.DataFrame:
    left = labels.copy().sort_values(anchor_col)
    right = machine[["TimeStamp", "row_idx", "Batch_ID", "Time_since_batch_start_min"]].copy()
    out = pd.merge_asof(
        left,
        right.sort_values("TimeStamp"),
        left_on=anchor_col,
        right_on="TimeStamp",
        direction="nearest",
        tolerance=pd.Timedelta(seconds=15),
    )
    out = out.rename(columns={"TimeStamp": "Matched_Machine_Time"})
    out["machine_match_ok"] = out["row_idx"].notna()
    out["machine_match_delta_sec"] = (out[anchor_col] - out["Matched_Machine_Time"]).abs().dt.total_seconds()
    return out


def build_labels(
    machine: pd.DataFrame, drum: pd.DataFrame, logbook: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tablet, cu = read_quality_tables()
    pairs = one_to_one_nearest(tablet, cu)
    paired = pairs.merge(tablet, on="tablet_label_id").merge(cu, on="cu_label_id")
    paired["Entered_minus_CU_min"] = (paired["Entered_Time"] - paired["CU_Time"]).dt.total_seconds() / 60
    paired["Anchor_Time"] = paired["CU_Time"]
    paired["Anchor_Type"] = "matched_cu_press_output_proxy"
    paired = attach_machine_anchor(paired, machine, "Anchor_Time")
    paired = add_event_metadata(paired, drum, logbook)

    shifted = []
    for shift in ENTERED_SHIFTS_MIN:
        part = tablet.copy()
        part["Anchor_Time"] = part["Entered_Time"] - pd.Timedelta(minutes=shift)
        part["Anchor_Type"] = f"entered_minus_{shift}m"
        part["Entered_Shift_Min"] = shift
        shifted.append(add_event_metadata(attach_machine_anchor(part, machine, "Anchor_Time"), drum, logbook))
    shifted = pd.concat(shifted, ignore_index=True)
    return paired, shifted, pairs


def build_window_manifest(labels: pd.DataFrame, cohort: str) -> pd.DataFrame:
    out = labels.copy()
    out.insert(0, "cohort", cohort)
    out["anchor_id"] = np.arange(len(out), dtype=int)
    out["matched_row_idx"] = pd.to_numeric(out["row_idx"], errors="coerce")
    out["raw_window_end_idx"] = out["matched_row_idx"]
    out["raw_window_start_idx"] = out["raw_window_end_idx"] - SEQ_LEN + 1
    for stage, lag_sec in [("stage1", 180), ("stage2", 60), ("stage3", 60), ("context", 60)]:
        out[f"{stage}_query_end_idx"] = out["matched_row_idx"] - lag_sec // FREQ_SEC
        out[f"{stage}_query_start_idx"] = out[f"{stage}_query_end_idx"] - SEQ_LEN + 1
        out[f"{stage}_window_ok"] = out[f"{stage}_query_start_idx"] >= 0
    out["all_stage_windows_ok"] = out[
        ["stage1_window_ok", "stage2_window_ok", "stage3_window_ok", "context_window_ok"]
    ].all(axis=1)
    keep = [
        "cohort", "anchor_id", "tablet_label_id", "Anchor_Type", "Anchor_Time",
        "Matched_Machine_Time", "machine_match_ok", "machine_match_delta_sec",
        "Batch_ID", "API_refill_segment_id", "any_material_refill_segment_id",
        "production_day_id", "matched_row_idx", "raw_window_start_idx", "raw_window_end_idx",
        "stage1_query_start_idx", "stage1_query_end_idx", "stage1_window_ok",
        "stage2_query_start_idx", "stage2_query_end_idx", "stage2_window_ok",
        "stage3_query_start_idx", "stage3_query_end_idx", "stage3_window_ok",
        "context_query_start_idx", "context_query_end_idx", "context_window_ok",
        "all_stage_windows_ok",
    ]
    keep.extend(col for col in out.columns if col.startswith(("dist_", "steady_")))
    return out[[col for col in keep if col in out.columns]]


def build_feature_catalog(machine: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in machine.columns:
        if col.endswith("_f"):
            stage, role = "Stage1", "machine_state"
        elif col.endswith("_b"):
            stage, role = "Stage2", "machine_state"
        elif col.endswith("_p"):
            stage, role = "Stage3", "machine_state_or_response"
        elif col.endswith("_env"):
            stage, role = "Context", "environment"
        elif col in {"Batch_ID", "API_refill_segment_id", "any_material_refill_segment_id", "production_day_id"}:
            stage, role = "Grouping", "split_and_diagnostic_only"
        elif col == "Time_since_batch_start_min":
            stage, role = "Context", "diagnostic_context"
        else:
            stage, role = "Identifier", "identifier"
        rows.append({"feature": col, "stage": stage, "feature_role": role})
    return pd.DataFrame(rows)


def build_column_audit(machine: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in machine.columns:
        series = machine[col]
        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "non_null_count": int(series.notna().sum()),
                "missing_ratio": float(series.isna().mean()),
                "nunique_non_null": int(series.nunique(dropna=True)),
                "all_null": bool(series.notna().sum() == 0),
                "constant_col": bool(series.nunique(dropna=True) <= 1),
                "quality_outcome_col": bool(col in {"Target_Hardness", "Tablet_Weight"}),
            }
        )
    return pd.DataFrame(rows)


def build_raw_file_manifest() -> pd.DataFrame:
    rows = []
    for path in sorted(list(RAW_MACHINE.glob("*.csv")) + list(RAW_CONTEXT.glob("*.xlsx"))):
        rows.append(
            {
                "file": str(path.relative_to(WORKSPACE)),
                "suffix": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
                "source_role": "machine" if path.parent == RAW_MACHINE else "contextual_quality",
            }
        )
    return pd.DataFrame(rows)


def audit(
    machine: pd.DataFrame,
    paired: pd.DataFrame,
    shifted: pd.DataFrame,
    pairs: pd.DataFrame,
    drum: pd.DataFrame,
    logbook: pd.DataFrame,
    window_manifest: pd.DataFrame,
) -> dict:
    paired_valid = paired[paired["machine_match_ok"]].copy()
    entered5_valid = shifted[
        (shifted["Anchor_Type"] == "entered_minus_5m") & shifted["machine_match_ok"]
    ].copy()
    return {
        "dataset_version": "v5",
        "machine_source": "rebuilt from original machine CSV files",
        "batch_definition_source": "dataset_v4/batch_context.csv reused explicitly for comparable GroupKFold",
        "machine_frequency": FREQ,
        "pre_applied_rtd_lag": False,
        "quality_in_machine_table": False,
        "machine_shape": list(machine.shape),
        "machine_time_start": str(machine["TimeStamp"].min()),
        "machine_time_end": str(machine["TimeStamp"].max()),
        "machine_duplicate_timestamps": int(machine["TimeStamp"].duplicated().sum()),
        "paired_cu_count": int(len(paired)),
        "paired_unique_tablet_labels": int(pairs["tablet_label_id"].nunique()),
        "paired_unique_cu_labels": int(pairs["cu_label_id"].nunique()),
        "paired_abs_delta_min_summary": {
            key: float(value)
            for key, value in (paired["Entered_minus_CU_min"].abs()).describe().to_dict().items()
        },
        "paired_machine_match_ok": int(paired["machine_match_ok"].sum()),
        "entered_shift_counts": shifted.groupby("Anchor_Type")["machine_match_ok"].agg(["size", "sum"]).to_dict("index"),
        "entered_shifts_min": ENTERED_SHIFTS_MIN,
        "api_refill_events": int(drum["is_api"].sum()),
        "all_refill_events": int(len(drum)),
        "substantive_logbook_events": int(logbook["is_substantive_event"].sum()),
        "matched_cu_steady_counts": {
            col: int(paired_valid[col].sum()) for col in paired.columns if col.startswith("steady_")
        },
        "entered_minus_5m_steady_counts": {
            col: int(entered5_valid[col].sum())
            for col in shifted.columns
            if col.startswith("steady_")
        },
        "window_manifest_counts": {
            cohort: {
                "size": int(len(group)),
                "all_stage_windows_ok": int(group["all_stage_windows_ok"].sum()),
            }
            for cohort, group in window_manifest.groupby("cohort")
        },
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    drum, logbook = read_event_tables()
    machine = build_machine_table(drum)
    paired, shifted, pairs = build_labels(machine, drum, logbook)
    manifests = [build_window_manifest(paired, "matched_cu_press_output_proxy")]
    for anchor_type, group in shifted.groupby("Anchor_Type"):
        manifests.append(build_window_manifest(group, anchor_type))
    window_manifest = pd.concat(manifests, ignore_index=True)

    machine.to_csv(OUT / "machine_30s_no_rtd.csv", index=False)
    paired.to_csv(OUT / "hardness_anchor_matched_cu.csv", index=False)
    shifted.to_csv(OUT / "hardness_anchor_entered_shifted.csv", index=False)
    pairs.to_csv(OUT / "tablet_cu_one_to_one_pairs.csv", index=False)
    drum.to_csv(OUT / "event_drum_change_v5.csv", index=False)
    logbook.to_csv(OUT / "logbook_events_v5.csv", index=False)
    window_manifest.to_csv(OUT / "hardness_window_manifest_v5.csv", index=False)
    build_feature_catalog(machine).to_csv(OUT / "feature_catalog_v5.csv", index=False)
    build_column_audit(machine).to_csv(OUT / "machine_column_audit_v5.csv", index=False)
    build_raw_file_manifest().to_csv(OUT / "raw_file_manifest_v5.csv", index=False)

    report = audit(machine, paired, shifted, pairs, drum, logbook, window_manifest)
    (OUT / "build_report_v5.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
