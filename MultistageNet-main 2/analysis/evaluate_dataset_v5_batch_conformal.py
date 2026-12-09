"""Batch-separated split conformal evaluation for final DatasetV5 tree models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "save" / "analysis"
sys.path.insert(0, str(ROOT))

from analysis.evaluate_dataset_v5_fair_must_keep import (  # noqa: E402
    build_shared_d3,
    build_shared_windows,
    d3_stage_features,
    read_labels,
    stage_features,
    tree_model,
)


MODES = ["must_keep", "d3_diagnostic"]
MODELS = ["rf", "hgb"]
ALPHAS = [0.20, 0.10]
SEEDS = [0, 1, 2]


def finite_quantile(values: np.ndarray, alpha: float) -> float:
    values = np.sort(np.asarray(values, dtype=float))
    rank = int(np.ceil((len(values) + 1) * (1 - alpha)))
    return float(values[min(max(rank, 1), len(values)) - 1])


def preprocess(fit_x, cal_x, test_x):
    imputer = SimpleImputer(keep_empty_features=True)
    scaler = StandardScaler()
    fit = scaler.fit_transform(imputer.fit_transform(fit_x))
    return fit, scaler.transform(imputer.transform(cal_x)), scaler.transform(imputer.transform(test_x))


def build_data(mode: str, machine: pd.DataFrame):
    labels = read_labels("matched_cu_press_output_proxy")
    if mode == "must_keep":
        labels, x, _ = build_shared_windows(labels, machine, stage_features())
    else:
        labels, x, _ = build_shared_d3(labels, machine, d3_stage_features())
    y = labels["Target_Hardness"].to_numpy(dtype=float) - 14.5
    groups = labels["Batch_ID"].to_numpy()
    return labels, x, y, groups


def main() -> None:
    machine = (
        pd.read_csv(ROOT / "dataset_v5" / "machine_30s_no_rtd.csv", low_memory=False)
        .sort_values("row_idx")
        .reset_index(drop=True)
    )
    sample_rows = []
    run_rows = []
    for mode in MODES:
        labels, x, y, groups = build_data(mode, machine)
        outer = list(GroupKFold(5).split(x, y, groups))
        for seed in SEEDS:
            for fold, (outer_train, test) in enumerate(outer, 1):
                splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed * 100 + fold)
                fit_rel, cal_rel = next(splitter.split(x[outer_train], y[outer_train], groups[outer_train]))
                fit = outer_train[fit_rel]
                cal = outer_train[cal_rel]
                fit_x, cal_x, test_x = preprocess(x[fit], x[cal], x[test])
                for model_name in MODELS:
                    model = tree_model(model_name, seed)
                    model.fit(fit_x, y[fit])
                    cal_pred = model.predict(cal_x)
                    test_pred = model.predict(test_x)
                    cal_residual = np.abs(y[cal] - cal_pred)
                    cal_frame = pd.DataFrame({"Batch_ID": groups[cal], "residual": cal_residual})
                    batch_max = cal_frame.groupby("Batch_ID")["residual"].max().to_numpy()
                    for alpha in ALPHAS:
                        for calibration in ["sample_pooled", "batch_max"]:
                            source = cal_residual if calibration == "sample_pooled" else batch_max
                            q = finite_quantile(source, alpha)
                            covered = np.abs(y[test] - test_pred) <= q
                            run_rows.append(
                                {
                                    "input_mode": mode,
                                    "model": model_name,
                                    "seed": seed,
                                    "fold": fold,
                                    "alpha": alpha,
                                    "target_coverage": 1 - alpha,
                                    "calibration": calibration,
                                    "fit_samples": len(fit),
                                    "fit_batches": len(np.unique(groups[fit])),
                                    "cal_samples": len(cal),
                                    "cal_batches": len(np.unique(groups[cal])),
                                    "test_samples": len(test),
                                    "test_batches": len(np.unique(groups[test])),
                                    "q": q,
                                    "coverage": covered.mean(),
                                    "interval_width": 2 * q,
                                    "point_mae": mean_absolute_error(y[test], test_pred),
                                }
                            )
                            for idx, prediction, is_covered in zip(test, test_pred, covered):
                                sample_rows.append(
                                    {
                                        "input_mode": mode,
                                        "model": model_name,
                                        "seed": seed,
                                        "fold": fold,
                                        "alpha": alpha,
                                        "target_coverage": 1 - alpha,
                                        "calibration": calibration,
                                        "sample_id": int(idx),
                                        "Batch_ID": labels.loc[idx, "Batch_ID"],
                                        "target": y[idx],
                                        "prediction": prediction,
                                        "absolute_error": abs(y[idx] - prediction),
                                        "q": q,
                                        "lower": prediction - q,
                                        "upper": prediction + q,
                                        "covered": bool(is_covered),
                                    }
                                )

    runs = pd.DataFrame(run_rows)
    samples = pd.DataFrame(sample_rows)
    summary = (
        runs.groupby(["input_mode", "model", "alpha", "target_coverage", "calibration"])
        .agg(
            runs=("coverage", "size"),
            mean_cal_batches=("cal_batches", "mean"),
            coverage_mean=("coverage", "mean"),
            coverage_min_fold=("coverage", "min"),
            interval_width_mean=("interval_width", "mean"),
            point_mae_mean=("point_mae", "mean"),
        )
        .reset_index()
    )
    batch = (
        samples.groupby(
            ["input_mode", "model", "alpha", "target_coverage", "calibration", "Batch_ID"]
        )
        .agg(samples=("covered", "size"), coverage=("covered", "mean"), mae=("absolute_error", "mean"))
        .reset_index()
    )
    batch_summary = (
        batch.groupby(["input_mode", "model", "alpha", "target_coverage", "calibration"])
        .agg(
            batches=("Batch_ID", "nunique"),
            mean_batch_coverage=("coverage", "mean"),
            batches_fully_covered=("coverage", lambda x: int((x == 1).sum())),
            batches_zero_covered=("coverage", lambda x: int((x == 0).sum())),
        )
        .reset_index()
    )

    runs.to_csv(OUT / "dataset_v5_batch_conformal_runs.csv", index=False)
    samples.to_csv(OUT / "dataset_v5_batch_conformal_samples.csv", index=False)
    summary.to_csv(OUT / "dataset_v5_batch_conformal_summary.csv", index=False)
    batch.to_csv(OUT / "dataset_v5_batch_conformal_per_batch.csv", index=False)
    batch_summary.to_csv(OUT / "dataset_v5_batch_conformal_batch_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
