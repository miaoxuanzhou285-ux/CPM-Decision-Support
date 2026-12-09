"""DatasetV5 60s decision-time action-proxy gate experiment.

Compares state-only models with state + Fill Depth proxy under same-batch
GroupKFold.  The proxy is deliberately not treated as a confirmed setpoint.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset_v5_60s"
OUT = ROOT / "save" / "analysis"
BASE_PATH = ROOT / "analysis" / "evaluate_dataset_v5_60s_weak_supervision.py"
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("weak_base", BASE_PATH)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Cannot load {BASE_PATH}")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seq_len", type=int, default=13)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--weak_weight", type=float, default=0.2)
    p.add_argument("--result_tag", default="v5_60s_action_proxy")
    p.add_argument("--models", default="hgb,rf")
    p.add_argument(
        "--state_mode",
        choices=["press_history", "strict_pre_action"],
        default="press_history",
        help="press_history retains Stage3 pre-compression force; strict_pre_action removes all Stage3 state channels.",
    )
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def same_batch_filter(labels, machine, seq_len):
    batch_values = pd.to_numeric(machine["Batch_ID"], errors="coerce").to_numpy()
    keep = []
    for _, row in labels.iterrows():
        anchor_batch = row["Batch_ID"]
        if not np.isfinite(anchor_batch):
            keep.append(False)
            continue
        anchor_batch = int(anchor_batch)
        ok = True
        for stage in ["Stage1", "Stage2", "Stage3"]:
            end = int(row["row_idx"]) - base.LAGS[stage] // base.FREQ_SEC
            start = end - seq_len + 1
            window = batch_values[start : end + 1]
            if start < 0 or end >= len(batch_values) or len(window) != seq_len:
                ok = False
                break
            if np.any(~np.isfinite(window)) or np.any(window.astype(int) != anchor_batch):
                ok = False
                break
        keep.append(ok)
    return np.asarray(keep, dtype=bool)


def tree_model(name, seed):
    if name == "hgb":
        return HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=10,
            l2_regularization=1.0, random_state=seed,
        )
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=300, min_samples_leaf=5, max_features=0.7,
            random_state=seed, n_jobs=-1,
        )
    raise ValueError(name)


def feature_variants(x, stage_slices, stage_widths, seq_len, action_mode, state_mode):
    s1, s2, s3 = stage_slices
    stage3_width = stage_widths[2]
    fill_idx = 0  # stage_features() lists Fill Depth first in Stage3.
    base_parts = [x[:, s1[0] : s1[1]], x[:, s2[0] : s2[1]]]
    stage3 = x[:, s3[0] : s3[1]].reshape(len(x), seq_len, stage3_width)
    if state_mode == "press_history":
        # This channel may be a press response, hence the separate strict control.
        base_parts.append(stage3[:, :, [stage3_width - 1]].reshape(len(x), -1))
    state = np.concatenate(base_parts, axis=1)
    if action_mode == "state":
        return state
    offset_map = {
        "fill_depth": 0,
        "fill_depth_lagged": -1,
        "fill_depth_lag2": -2,
        "fill_depth_lag3": -3,
    }
    offset = offset_map[action_mode]
    action = stage3[:, seq_len - 1 + offset, fill_idx]
    return np.concatenate([state, action[:, None]], axis=1)


def past_shift_within_batch(features, batch_ids, row_ids, steps):
    """Use only earlier unique anchors; no wraparound or future proxy values."""
    shifted = features.copy()
    keep = np.zeros(len(shifted), dtype=bool)
    batch_ids = np.asarray(batch_ids)
    row_ids = np.asarray(row_ids)
    for batch_id in np.unique(batch_ids):
        idx = np.flatnonzero(batch_ids == batch_id)
        unique_rows = np.unique(row_ids[idx])
        if len(unique_rows) <= steps:
            continue
        unique_rows.sort()
        action_by_row = {row: shifted[idx[row_ids[idx] == row][0], -1] for row in unique_rows}
        for pos in range(steps, len(unique_rows)):
            target_row, source_row = unique_rows[pos], unique_rows[pos - steps]
            target_idx = idx[row_ids[idx] == target_row]
            shifted[target_idx, -1] = action_by_row[source_row]
            keep[target_idx] = True
    return shifted[keep], keep


def existing_keys(path):
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(zip(df["model"], df["seed"], df["fold"], df["setting"]))


def main():
    args = parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    models = [x.strip() for x in args.models.split(",") if x.strip()]
    modes = [
        "state",
        "fill_depth",
        "fill_depth_lagged",
        "fill_depth_lag2",
        "fill_depth_lag3",
        "fill_depth_shuffled_train",
        "fill_depth_batch_past_shift1_train",
        "fill_depth_batch_past_shift3_train",
        "fill_depth_batch_past_shift5_train",
    ]
    stages = base.stage_features()
    machine = pd.read_csv(DATA / "machine_60s_no_rtd.csv", low_memory=False).sort_values("row_idx").reset_index(drop=True)
    matched_raw = base.read_matched()
    weak_raw = base.read_weak({"entered_minus_0m", "entered_minus_5m", "entered_minus_10m", "entered_minus_15m", "entered_minus_30m"})
    matched, x_matched, stage_slices, stage_widths = base.build_windows(matched_raw, machine, stages, args.seq_len)
    weak, x_weak, _, _ = base.build_windows(weak_raw, machine, stages, args.seq_len)
    matched_mask = same_batch_filter(matched, machine, args.seq_len)
    weak_mask = same_batch_filter(weak, machine, args.seq_len)
    matched, x_matched = matched.loc[matched_mask].reset_index(drop=True), x_matched[matched_mask]
    weak, x_weak = weak.loc[weak_mask].reset_index(drop=True), x_weak[weak_mask]
    y_matched = matched["Target_Hardness"].to_numpy(float) - 14.5
    y_weak = weak["Target_Hardness"].to_numpy(float) - 14.5
    groups = matched["Batch_ID"].to_numpy(int)

    stem = f"dataset_v5_60s_action_proxy_gates_{args.result_tag}"
    run_path = OUT / f"{stem}_runs.csv"
    pred_path = OUT / f"{stem}_predictions.csv"
    run_rows = pd.read_csv(run_path).to_dict("records") if args.resume and run_path.exists() else []
    pred_rows = pd.read_csv(pred_path).to_dict("records") if args.resume and pred_path.exists() else []
    done = existing_keys(run_path) if args.resume else set()

    for seed in seeds:
        outer = GroupKFold(n_splits=base.N_SPLITS)
        for fold, (train_val_idx, test_idx) in enumerate(outer.split(x_matched, y_matched, groups), 1):
            train_val_groups = groups[train_val_idx]
            inner = GroupKFold(n_splits=min(base.N_SPLITS - 1, len(np.unique(train_val_groups))))
            train_rel, val_rel = next(inner.split(x_matched[train_val_idx], y_matched[train_val_idx], train_val_groups))
            train_idx, val_idx = train_val_idx[train_rel], train_val_idx[val_rel]
            test_batches = set(matched.loc[test_idx, "Batch_ID"].astype(int))
            val_batches = set(matched.loc[val_idx, "Batch_ID"].astype(int))
            heldout = set(matched.loc[np.concatenate([val_idx, test_idx]), "tablet_label_id"].astype(int))
            fit_batches = set(matched.loc[train_idx, "Batch_ID"].astype(int))
            weak_fit = (
                weak["Batch_ID"].astype(int).isin(fit_batches)
                & ~weak["Batch_ID"].astype(int).isin(test_batches | val_batches)
                & ~weak["tablet_label_id"].astype(int).isin(heldout)
            )
            weak_idx = np.flatnonzero(weak_fit.to_numpy())
            fit_raw = np.concatenate([x_matched[train_idx], x_weak[weak_idx]])
            fit_meta = pd.concat([matched.loc[train_idx], weak.loc[weak_idx]], ignore_index=True)
            fit_y = np.concatenate([y_matched[train_idx], y_weak[weak_idx]])
            fit_w = np.concatenate([np.ones(len(train_idx)), np.full(len(weak_idx), args.weak_weight)])

            for model_name in models:
                for mode in modes:
                    key = (model_name, seed, fold, mode)
                    if key in done:
                        continue
                    shift_steps = {"fill_depth_batch_past_shift1_train": 1, "fill_depth_batch_past_shift3_train": 3, "fill_depth_batch_past_shift5_train": 5}.get(mode)
                    fit_mode = "state" if mode == "state" else ("fill_depth" if mode == "fill_depth_shuffled_train" or shift_steps else mode)
                    fit_x = feature_variants(fit_raw, stage_slices, stage_widths, args.seq_len, fit_mode, args.state_mode)
                    mode_y, mode_w = fit_y, fit_w
                    eval_mode = "fill_depth" if mode == "fill_depth_shuffled_train" or shift_steps else mode
                    val_x = feature_variants(x_matched[val_idx], stage_slices, stage_widths, args.seq_len, eval_mode, args.state_mode)
                    test_x = feature_variants(x_matched[test_idx], stage_slices, stage_widths, args.seq_len, eval_mode, args.state_mode)
                    if mode == "fill_depth_shuffled_train":
                        rng = np.random.default_rng(100000 + seed * 100 + fold)
                        fit_x[:, -1] = fit_x[rng.permutation(len(fit_x)), -1]
                    if shift_steps:
                        fit_x, keep = past_shift_within_batch(
                            fit_x,
                            fit_meta["Batch_ID"].to_numpy(int),
                            fit_meta["row_idx"].to_numpy(int),
                            shift_steps,
                        )
                        mode_y, mode_w = fit_y[keep], fit_w[keep]
                    train_x, val_x, test_x = base.preprocess_fold(fit_x, val_x, test_x)
                    model = tree_model(model_name, seed)
                    model.fit(train_x, mode_y, sample_weight=mode_w)
                    pred = model.predict(test_x)
                    mae = mean_absolute_error(y_matched[test_idx], pred)
                    r2 = r2_score(y_matched[test_idx], pred)
                    run_rows.append({
                        "model": model_name, "seed": seed, "fold": fold, "setting": mode,
                        "mae": mae, "r2": r2, "n_test": len(test_idx),
                        "n_train_matched": len(train_idx), "n_train_weak": len(weak_idx),
                    })
                    for i, sample_id in enumerate(test_idx):
                        pred_rows.append({"model": model_name, "seed": seed, "fold": fold, "setting": mode,
                                          "sample_id": int(sample_id), "Batch_ID": int(groups[sample_id]),
                                          "y_true": float(y_matched[sample_id]), "prediction": float(pred[i])})
                    pd.DataFrame(run_rows).to_csv(run_path, index=False)
                    pd.DataFrame(pred_rows).to_csv(pred_path, index=False)
                    print(model_name, seed, fold, mode, f"MAE={mae:.4f}", f"R2={r2:.4f}")

    runs = pd.DataFrame(run_rows)
    summary = runs.groupby(["model", "setting"]).agg(runs=("mae", "count"), mae_mean=("mae", "mean"), mae_std=("mae", "std"), r2_mean=("r2", "mean"), r2_std=("r2", "std")).reset_index()
    summary.to_csv(OUT / f"{stem}_summary.csv", index=False)
    paired = runs.pivot_table(index=["model", "seed", "fold"], columns="setting", values="mae").reset_index()
    paired["fill_depth_minus_state"] = paired["fill_depth"] - paired["state"]
    paired["lagged_minus_state"] = paired["fill_depth_lagged"] - paired["state"]
    paired["lag2_minus_state"] = paired["fill_depth_lag2"] - paired["state"]
    paired["lag3_minus_state"] = paired["fill_depth_lag3"] - paired["state"]
    paired["shuffled_minus_state"] = paired["fill_depth_shuffled_train"] - paired["state"]
    for steps in [1, 3, 5]:
        paired[f"past_shift{steps}_minus_state"] = paired[f"fill_depth_batch_past_shift{steps}_train"] - paired["state"]
    paired.to_csv(OUT / f"{stem}_paired.csv", index=False)
    state_exclusions = ["Tablet Weight", "Main compression force_p", "Ejection force tablet_p", "Compression cycle fill depth_p"]
    if args.state_mode == "strict_pre_action":
        state_exclusions.append("all Stage3 state channels, including Pre-compression force_p")
    protocol = {"dataset": str(DATA), "same_batch": True, "models": models, "settings": modes,
                "state_mode": args.state_mode, "decision_proxy": "Compression cycle fill depth_p", "state_exclusions": state_exclusions,
                "lags_sec": base.LAGS, "weak_weight": args.weak_weight, "outer": "5-fold GroupKFold by Batch_ID",
                "negative_control": "global shuffle and batch-wise past-only shifts (1/3/5 unique anchors) of Fill Depth during training",
                "interpretation": "Historical action proxy gate only; not confirmed setpoint or causal optimization."}
    (OUT / f"{stem}_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print("\nSUMMARY\n", summary.round(4).to_string(index=False))
    print("\nPAIRED\n", paired.groupby("model")["fill_depth_minus_state"].agg(["mean", "std", lambda s: int((s < 0).sum()), "count"]).to_string())


if __name__ == "__main__":
    main()
