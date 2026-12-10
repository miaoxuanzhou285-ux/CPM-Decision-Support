"""Qualification audit for Main Compression Force as a second action proxy.

The experiment uses only Stage1/Stage2 histories as state and compares adding
Fill Depth, Main Compression Force, or both at past-only Stage3 anchors.  It is
an incremental-prediction and identifiability audit, not an intervention test.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset_v5_60s"
OUT = ROOT / "save" / "analysis"
BASE_PATH = ROOT / "analysis" / "evaluate_dataset_v5_60s_weak_supervision.py"
GATE_PATH = ROOT / "analysis" / "evaluate_dataset_v5_60s_action_proxy_gates.py"
sys.path.insert(0, str(ROOT))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_module("weak_base_cf", BASE_PATH)
gate = load_module("proxy_gate_cf", GATE_PATH)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seq_len", type=int, default=13)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--weak_weight", type=float, default=0.2)
    p.add_argument("--press_active", action="store_true")
    p.add_argument("--result_tag", default="formal")
    return p.parse_args()


def feature_set(x, stage_slices, stage_widths, seq_len, mode):
    s1, s2, s3 = stage_slices
    stage3_width = stage_widths[2]
    state = np.concatenate([x[:, s1[0]:s1[1]], x[:, s2[0]:s2[1]]], axis=1)
    if mode == "state":
        return state
    stage3 = x[:, s3[0]:s3[1]].reshape(len(x), seq_len, stage3_width)
    # must_keep Stage3 order: Fill Depth, Ejection, Main Compression, Pre-compression.
    fill_idx, compression_idx = 0, 2
    if mode == "fill_t0":
        extras = [stage3[:, -1, fill_idx]]
    elif mode == "compression_t0":
        extras = [stage3[:, -1, compression_idx]]
    elif mode == "both_t0":
        extras = [stage3[:, -1, fill_idx], stage3[:, -1, compression_idx]]
    elif mode.startswith("compression_lag"):
        lag = int(mode.replace("compression_lag", ""))
        extras = [stage3[:, -1 - lag, compression_idx]]
    else:
        raise ValueError(mode)
    return np.concatenate([state] + [v[:, None] for v in extras], axis=1)


def main():
    args = parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    stages = base.stage_features()
    machine = pd.read_csv(DATA / "machine_60s_no_rtd.csv", low_memory=False).sort_values("row_idx").reset_index(drop=True)
    matched_raw = base.read_matched()
    weak_raw = base.read_weak({"entered_minus_0m", "entered_minus_5m", "entered_minus_10m", "entered_minus_15m", "entered_minus_30m"})
    matched, x_matched_full, stage_slices, stage_widths = base.build_windows(matched_raw, machine, stages, args.seq_len)
    weak, x_weak_full, _, _ = base.build_windows(weak_raw, machine, stages, args.seq_len)
    matched_mask = gate.same_batch_filter(matched, machine, args.seq_len)
    weak_mask = gate.same_batch_filter(weak, machine, args.seq_len)
    matched, x_matched_full = matched.loc[matched_mask].reset_index(drop=True), x_matched_full[matched_mask]
    weak, x_weak_full = weak.loc[weak_mask].reset_index(drop=True), x_weak_full[weak_mask]
    if args.press_active:
        matched_fill = feature_set(x_matched_full, stage_slices, stage_widths, args.seq_len, "fill_t0")[:, -1]
        matched_compression = feature_set(x_matched_full, stage_slices, stage_widths, args.seq_len, "compression_t0")[:, -1]
        weak_fill = feature_set(x_weak_full, stage_slices, stage_widths, args.seq_len, "fill_t0")[:, -1]
        weak_compression = feature_set(x_weak_full, stage_slices, stage_widths, args.seq_len, "compression_t0")[:, -1]
        matched_active = (matched_fill > 4.0) & (matched_compression > 10.0)
        weak_active = (weak_fill > 4.0) & (weak_compression > 10.0)
        matched, x_matched_full = matched.loc[matched_active].reset_index(drop=True), x_matched_full[matched_active]
        weak, x_weak_full = weak.loc[weak_active].reset_index(drop=True), x_weak_full[weak_active]
    y_matched = matched["Target_Hardness"].to_numpy(float) - 14.5
    y_weak = weak["Target_Hardness"].to_numpy(float) - 14.5
    groups = matched["Batch_ID"].to_numpy(int)

    modes = ["state", "fill_t0", "compression_t0", "both_t0", "compression_lag1", "compression_lag2", "compression_lag3"]
    matched_features = {m: feature_set(x_matched_full, stage_slices, stage_widths, args.seq_len, m) for m in modes}
    weak_features = {m: feature_set(x_weak_full, stage_slices, stage_widths, args.seq_len, m) for m in modes}
    rows, pred_rows = [], []

    for seed in seeds:
        outer = GroupKFold(n_splits=base.N_SPLITS)
        for fold, (train_val_idx, test_idx) in enumerate(outer.split(matched_features["state"], y_matched, groups), 1):
            train_val_groups = groups[train_val_idx]
            inner = GroupKFold(n_splits=min(base.N_SPLITS - 1, len(np.unique(train_val_groups))))
            train_rel, val_rel = next(inner.split(matched_features["state"][train_val_idx], y_matched[train_val_idx], train_val_groups))
            train_idx, val_idx = train_val_idx[train_rel], train_val_idx[val_rel]
            fit_batches = set(matched.loc[train_idx, "Batch_ID"].astype(int))
            heldout_ids = set(matched.loc[np.concatenate([val_idx, test_idx]), "tablet_label_id"].astype(int))
            weak_idx = np.flatnonzero((
                weak["Batch_ID"].astype(int).isin(fit_batches)
                & ~weak["tablet_label_id"].astype(int).isin(heldout_ids)
            ).to_numpy())
            fit_y = np.concatenate([y_matched[train_idx], y_weak[weak_idx]])
            fit_w = np.concatenate([np.ones(len(train_idx)), np.full(len(weak_idx), args.weak_weight)])
            for mode in modes:
                fit_raw = np.concatenate([matched_features[mode][train_idx], weak_features[mode][weak_idx]])
                val_raw = matched_features[mode][val_idx]
                test_raw = matched_features[mode][test_idx]
                fit_x, val_x, test_x = base.preprocess_fold(fit_raw, val_raw, test_raw)
                for model_name in ("hgb", "rf"):
                    model = gate.tree_model(model_name, seed).fit(fit_x, fit_y, sample_weight=fit_w)
                    pred = model.predict(test_x)
                    rows.append({
                        "seed": seed, "fold": fold, "model": model_name, "setting": mode,
                        "mae": mean_absolute_error(y_matched[test_idx], pred),
                        "r2": r2_score(y_matched[test_idx], pred),
                        "n_fit_matched": len(train_idx), "n_fit_weak": len(weak_idx), "n_test": len(test_idx),
                    })
                    for j, sample_i in enumerate(test_idx):
                        pred_rows.append({
                            "seed": seed, "fold": fold, "model": model_name, "setting": mode,
                            "sample_id": int(sample_i), "Batch_ID": int(groups[sample_i]),
                            "y_deviation": float(y_matched[sample_i]), "prediction": float(pred[j]),
                            "abs_error": float(abs(y_matched[sample_i] - pred[j])),
                        })
            print(f"seed={seed} fold={fold}")

    runs = pd.DataFrame(rows)
    predictions = pd.DataFrame(pred_rows)
    summary = runs.groupby(["model", "setting"]).agg(
        runs=("mae", "size"), mae_mean=("mae", "mean"), mae_std=("mae", "std"), r2_mean=("r2", "mean")
    ).reset_index()
    comparisons = []
    for model_name in ("hgb", "rf"):
        pivot = runs[runs["model"] == model_name].pivot(index=["seed", "fold"], columns="setting", values="mae")
        for baseline, candidate, label in (
            ("state", "fill_t0", "fill_vs_state"),
            ("state", "compression_t0", "compression_vs_state"),
            ("fill_t0", "both_t0", "compression_increment_beyond_fill"),
            ("compression_lag1", "compression_t0", "compression_t0_vs_lag1"),
            ("compression_lag2", "compression_t0", "compression_t0_vs_lag2"),
            ("compression_lag3", "compression_t0", "compression_t0_vs_lag3"),
        ):
            delta = pivot[candidate] - pivot[baseline]
            comparisons.append({
                "model": model_name, "comparison": label, "baseline": baseline, "candidate": candidate,
                "mean_mae_delta_candidate_minus_baseline": float(delta.mean()),
                "median_mae_delta": float(delta.median()), "wins_candidate": int((delta < 0).sum()),
                "ties": int(np.isclose(delta, 0).sum()), "runs": len(delta),
                "delta_q025": float(np.quantile(delta, 0.025)), "delta_q975": float(np.quantile(delta, 0.975)),
            })
    comparison_df = pd.DataFrame(comparisons)

    # Raw observed-action geometry at the strict matched anchors.
    fill = matched_features["fill_t0"][:, -1]
    compression = matched_features["compression_t0"][:, -1]
    geometry = pd.DataFrame([{
        "rows": len(matched), "batches": matched["Batch_ID"].nunique(),
        "pearson_fill_compression": float(np.corrcoef(fill, compression)[0, 1]),
        "spearman_fill_compression": float(pd.Series(fill).corr(pd.Series(compression), method="spearman")),
        "fill_unique": int(pd.Series(fill).nunique()), "compression_unique": int(pd.Series(compression).nunique()),
        "fill_std": float(np.std(fill)), "compression_std": float(np.std(compression)),
    }])
    per_batch = []
    for batch_id, idx in matched.groupby("Batch_ID").groups.items():
        idx = np.asarray(list(idx), dtype=int)
        per_batch.append({
            "Batch_ID": int(batch_id), "n": len(idx), "fill_std": float(np.std(fill[idx])),
            "compression_std": float(np.std(compression[idx])),
            "correlation": float(np.corrcoef(fill[idx], compression[idx])[0, 1]) if len(idx) >= 3 and np.std(fill[idx]) > 0 and np.std(compression[idx]) > 0 else np.nan,
        })
    per_batch = pd.DataFrame(per_batch)

    stem = OUT / f"dataset_v5_60s_compression_force_qualification_{args.result_tag}"
    runs.to_csv(f"{stem}_runs.csv", index=False)
    predictions.to_csv(f"{stem}_predictions.csv", index=False)
    summary.to_csv(f"{stem}_summary.csv", index=False)
    comparison_df.to_csv(f"{stem}_comparisons.csv", index=False)
    geometry.to_csv(f"{stem}_geometry.csv", index=False)
    per_batch.to_csv(f"{stem}_per_batch_geometry.csv", index=False)
    protocol = {
        "dataset": "dataset_v5_60s strict same-batch labels",
        "evaluation": "GroupKFold(Batch_ID), 5 folds x requested seeds; fold-local weak supervision",
        "state": "Stage1/Stage2 histories only",
        "tested_proxies": "Fill Depth and Main Compression Force at past-only t=-60/-120/-180/-240 aligned positions",
        "press_active": args.press_active,
        "boundary": "incremental prediction and identifiability audit only; no command/setpoint, causal, optimization, or control claim",
        "parameters": vars(args),
    }
    Path(f"{stem}_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSUMMARY\n", summary.round(4).to_string(index=False))
    print("\nCOMPARISONS\n", comparison_df.round(4).to_string(index=False))
    print("\nGEOMETRY\n", geometry.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
