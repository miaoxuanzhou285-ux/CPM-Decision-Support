"""Inverse-optimization qualification for Fill-change decision events.

Theta is learned from calibration-batch event/hold action proxies and evaluated
on outer-test batches.  Primary loss is batch-balanced.  No outcome label is
present in the event handoff or used to fit theta.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "save" / "analysis"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source_tag", default="formal")
    p.add_argument("--result_tag", default="formal")
    p.add_argument("--theta_step", type=float, default=.01)
    p.add_argument("--random_draws", type=int, default=500)
    return p.parse_args()


def theta_grid(step):
    n = int(round(1 / step))
    if not np.isclose(n * step, 1):
        raise ValueError("theta_step must divide one")
    return np.asarray([(q / n, m / n, (n - q - m) / n)
                       for q in range(n + 1) for m in range(n + 1 - q)], float)


def prepare(source, spec):
    out = source[source["spec"].eq(spec) & source["base_support_pass"].astype(bool)].copy()
    out["Q_raw"] = out["ensemble_prediction"].abs()
    out["M_raw"] = out["candidate_delta"].abs() / out["local_delta_iqr"].clip(lower=1e-6)
    out["R_raw"] = out["model_spread"]
    dup = out.duplicated(["seed", "fold", "split", "decision_id", "candidate_delta"])
    if dup.any():
        raise RuntimeError("Duplicate event candidates")
    counts = out.groupby(["seed", "fold", "split", "decision_id"]).agg(
        n=("candidate_delta", "size"),
        n_obs=("candidate_source", lambda x: int((x == "observed").sum())),
        decision_type=("decision_type", "first"),
    ).reset_index()
    usable = counts[(counts["n"] >= 2) & (counts["n_obs"] == 1)]
    return out.merge(usable[["seed", "fold", "split", "decision_id"]],
                     on=["seed", "fold", "split", "decision_id"], how="inner")


def scales_from_cal(cal):
    scales = []
    for col in ["Q_raw", "M_raw", "R_raw"]:
        q25, q75 = np.quantile(cal[col].to_numpy(float), [.25, .75])
        scales.append(max(float(q75 - q25), 1e-6))
    return np.asarray(scales)


def records(df, scales):
    result = []
    for key, g in df.groupby(["seed", "fold", "decision_id", "Batch_ID", "decision_type"], sort=False):
        g = g.reset_index(drop=True)
        observed = np.flatnonzero(g["candidate_source"].eq("observed").to_numpy())
        if len(observed) != 1 or len(g) < 2:
            continue
        phi = g[["Q_raw", "M_raw", "R_raw"]].to_numpy(float) / scales[None, :]
        result.append((key, g, phi, int(observed[0])))
    return result


def regret_matrix(records_, thetas):
    rows, batches = [], []
    for (_, _, _, batch_id, _), _, phi, obs in records_:
        objective = phi @ thetas.T
        rows.append(objective[obs] - objective.min(axis=0))
        batches.append(batch_id)
    return np.vstack(rows), np.asarray(batches)


def batch_balanced_loss(records_, thetas):
    regret, batches = regret_matrix(records_, thetas)
    return np.mean([regret[batches == b].mean(axis=0) for b in np.unique(batches)], axis=0)


def learn_theta(cal_records, grid):
    loss = batch_balanced_loss(cal_records, grid)
    best = np.flatnonzero(np.isclose(loss, loss.min(), atol=1e-12, rtol=0))
    idx = best[np.argmin(np.linalg.norm(grid[best] - 1 / 3, axis=1))]
    return grid[idx], float(loss[idx])


def evaluate(records_, theta, subset="all"):
    rows = []
    for (seed, fold, decision_id, batch_id, decision_type), _, phi, obs in records_:
        if subset != "all" and decision_type != subset:
            continue
        objective = phi @ theta
        observed_obj = float(objective[obs])
        rank = 1 + int(np.sum(objective < observed_obj - 1e-12))
        n = len(objective)
        rows.append({
            "seed": seed, "fold": fold, "decision_id": decision_id,
            "Batch_ID": batch_id, "decision_type": decision_type,
            "regret": observed_obj - float(objective.min()), "rank": rank,
            "normalized_rank": (rank - 1) / max(n - 1, 1), "n_candidates": n,
        })
    if not rows:
        return None, []
    d = pd.DataFrame(rows)
    # Batch-balanced primary summaries; record-weighted rates are also retained.
    batch = d.groupby("Batch_ID").agg(
        regret=("regret", "mean"), normalized_rank=("normalized_rank", "mean"),
        top1=("rank", lambda x: float(np.mean(x <= 1))),
        top2=("rank", lambda x: float(np.mean(x <= 2))),
        top3=("rank", lambda x: float(np.mean(x <= 3))),
    )
    metrics = {
        "mean_regret": float(batch["regret"].mean()),
        "median_regret": float(d["regret"].median()),
        "mean_normalized_rank": float(batch["normalized_rank"].mean()),
        "top1_rate": float(batch["top1"].mean()),
        "top2_rate": float(batch["top2"].mean()),
        "top3_rate": float(batch["top3"].mean()),
        "n_records": int(len(d)), "n_batches": int(d["Batch_ID"].nunique()),
    }
    return metrics, rows


def main():
    args = parse_args()
    source_path = OUT / f"dataset_v5_60s_fill_change_event_{args.source_tag}_candidates.csv"
    source = pd.read_csv(source_path, low_memory=False)
    grids = theta_grid(args.theta_step)
    specs = sorted(source["spec"].unique())
    fixed = {
        "quality_only": np.array([1., 0., 0.]),
        "movement_only": np.array([0., 1., 0.]),
        "risk_only": np.array([0., 0., 1.]),
        "equal": np.repeat(1 / 3, 3),
    }
    theta_rows, metric_rows, detail_rows, scale_rows = [], [], [], []
    for spec in specs:
        data = prepare(source, spec)
        for seed in sorted(data["seed"].unique()):
            for fold in sorted(data.loc[data["seed"].eq(seed), "fold"].unique()):
                cal = data[data["seed"].eq(seed) & data["fold"].eq(fold) & data["split"].eq("cal")]
                test = data[data["seed"].eq(seed) & data["fold"].eq(fold) & data["split"].eq("test")]
                if cal.empty or test.empty:
                    continue
                scales = scales_from_cal(cal)
                cal_records, test_records = records(cal, scales), records(test, scales)
                if not cal_records or not test_records:
                    continue
                learned, cal_loss = learn_theta(cal_records, grids)
                theta_rows.append({
                    "spec": spec, "seed": seed, "fold": fold,
                    "theta_Q": learned[0], "theta_M": learned[1], "theta_R": learned[2],
                    "cal_batch_balanced_regret": cal_loss,
                })
                scale_rows.append({
                    "spec": spec, "seed": seed, "fold": fold,
                    "Q_iqr": scales[0], "M_iqr": scales[1], "R_iqr": scales[2],
                    "n_cal": len(cal_records), "n_test": len(test_records),
                })
                methods = {**fixed, "learned_io": learned}
                rng = np.random.default_rng(seed * 10000 + fold * 101 + 20260722)
                draws = rng.dirichlet(np.ones(3), size=args.random_draws)
                for subset in ("all", "change", "hold"):
                    for name, theta in methods.items():
                        metrics, details = evaluate(test_records, theta, subset)
                        if metrics is None:
                            continue
                        metric_rows.append({
                            "spec": spec, "seed": seed, "fold": fold, "subset": subset,
                            "method": name, "theta_Q": theta[0], "theta_M": theta[1], "theta_R": theta[2], **metrics,
                        })
                        if name == "learned_io":
                            detail_rows.extend([{**row, "spec": spec, "subset": subset} for row in details])
                    draw_results = []
                    for theta in draws:
                        metrics, _ = evaluate(test_records, theta, subset)
                        if metrics is not None:
                            draw_results.append(metrics)
                    if draw_results:
                        keys = ["mean_regret", "median_regret", "mean_normalized_rank", "top1_rate", "top2_rate", "top3_rate"]
                        med = {k: float(np.median([x[k] for x in draw_results])) for k in keys}
                        metric_rows.append({
                            "spec": spec, "seed": seed, "fold": fold, "subset": subset,
                            "method": "random_simplex_median", "theta_Q": np.nan, "theta_M": np.nan, "theta_R": np.nan,
                            "n_records": draw_results[0]["n_records"], "n_batches": draw_results[0]["n_batches"], **med,
                        })

    theta = pd.DataFrame(theta_rows)
    metrics = pd.DataFrame(metric_rows)
    details = pd.DataFrame(detail_rows)
    scales = pd.DataFrame(scale_rows)
    primary = metrics[metrics["spec"].eq("clean_0p05")]
    primary_theta = theta[theta["spec"].eq("clean_0p05")]

    def fold_wins(subset, metric, higher=False):
        x = primary[primary["subset"].eq(subset)].groupby(["fold", "method"])[metric].mean().unstack()
        learned = x["learned_io"]
        comparisons = [x["movement_only"], x["equal"], x["random_simplex_median"]]
        return int(np.sum(np.logical_and.reduce([(learned > y + 1e-12) if higher else (learned < y - 1e-12) for y in comparisons])))

    change_regret_wins = fold_wins("change", "mean_regret")
    change_top2_wins = fold_wins("change", "top2_rate", higher=True)
    all_regret_wins = fold_wins("all", "mean_regret")
    dominant = np.argmax(primary_theta[["theta_Q", "theta_M", "theta_R"]].to_numpy(), axis=1)
    dominant_counts = {name: int(np.sum(dominant == i)) for i, name in enumerate(["Q", "M", "R"])}
    q_nontrivial = int(np.sum(primary_theta["theta_Q"] >= .10))

    primary_usable = prepare(source, "clean_0p05")
    primary_decisions = primary_usable[primary_usable["candidate_source"].eq("observed")].drop_duplicates(
        ["seed", "fold", "split", "decision_id"]
    )
    test_decisions = primary_decisions[primary_decisions["split"].eq("test")]
    unique_test_batches = int(test_decisions["Batch_ID"].nunique())
    test_change = test_decisions[test_decisions["decision_type"].eq("change")]
    increases = int(np.sum(test_change["observed_delta"] > 0))
    decreases = int(np.sum(test_change["observed_delta"] < 0))
    go = bool(
        change_regret_wins >= 4 and change_top2_wins >= 4 and all_regret_wins >= 4
        and dominant_counts["Q"] >= 8 and q_nontrivial >= 10
        and unique_test_batches >= 30 and increases >= 30 and decreases >= 30
    )
    verdict = "GO_EVENT_STAGE3B_EXPLORATION" if go else "NO_GO_EVENT_STAGE3B"

    stem = OUT / f"dataset_v5_60s_fill_change_event_io_{args.result_tag}"
    theta.to_csv(f"{stem}_theta.csv", index=False)
    metrics.to_csv(f"{stem}_fold_metrics.csv", index=False)
    details.to_csv(f"{stem}_details.csv", index=False)
    scales.to_csv(f"{stem}_normalization.csv", index=False)
    summary = metrics.groupby(["spec", "subset", "method"]).agg(
        runs=("fold", "size"), mean_regret=("mean_regret", "mean"),
        normalized_rank=("mean_normalized_rank", "mean"), top1=("top1_rate", "mean"),
        top2=("top2_rate", "mean"), top3=("top3_rate", "mean"),
        n_records=("n_records", "mean"), n_batches=("n_batches", "mean"),
    ).reset_index()
    summary.to_csv(f"{stem}_summary.csv", index=False)
    result = {
        "verdict": verdict, "primary_spec": "clean_0p05",
        "change_regret_fold_wins_vs_movement_equal_random": change_regret_wins,
        "change_top2_fold_wins_vs_movement_equal_random": change_top2_wins,
        "all_regret_fold_wins_vs_movement_equal_random": all_regret_wins,
        "dominant_counts": dominant_counts, "theta_Q_ge_0p10": q_nontrivial,
        "unique_test_batches": unique_test_batches,
        "test_change_seed_records_increase": increases, "test_change_seed_records_decrease": decreases,
    }
    protocol = {
        "stage": "event-based inverse-optimization-inspired qualification",
        "primary": "clean_0p05 balanced change/hold decisions",
        "features": {"Q": "absolute three-model predicted Hardness deviation",
                     "M": "absolute candidate Fill delta / fit-local delta IQR",
                     "R": "three-model prediction range"},
        "theta_fit": "batch-balanced calibration regret; nonnegative simplex grid",
        "test": "outer-test event/hold decisions; same supported candidate records for all methods",
        "frozen_go_rule": "change regret and top2 each beat movement/equal/random in >=4/5 folds; all-regret same in >=4/5; Q dominant >=8/15; theta_Q>=.1 in >=10/15; >=30 test batches and >=30 increase/decrease seed-records; all required",
        "claim_boundary": "event-proxy rationalization only; no causal effect, command semantics, policy value, executable action, formal CIO, MPC, or control",
        "parameters": vars(args), "result": result,
    }
    Path(f"{stem}_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    primary_summary = summary[summary["spec"].eq("clean_0p05")]
    sensitivity = summary[
        summary["spec"].ne("clean_0p05")
        & summary["subset"].eq("change")
        & summary["method"].isin(["learned_io", "movement_only", "equal"])
    ]
    report = f"""# DatasetV5_60s Fill变化事件逆优化资格实验

## 判决

**{verdict}**。本实验把动作从相邻绝对水平改为平衡的change/hold事件，仍只作historical action-proxy合理化。

## 预设闸门

- change-only regret同时优于movement/equal/random：{change_regret_wins}/5 outer folds。
- change-only top-2同时优于三者：{change_top2_wins}/5 outer folds。
- balanced all-record regret同时优于三者：{all_regret_wins}/5 outer folds。
- theta主导项Q/M/R={dominant_counts['Q']}/{dominant_counts['M']}/{dominant_counts['R']}；theta_Q>=0.10为{q_nontrivial}/15。
- outer-test覆盖Batch={unique_test_batches}；change seed-records increase/decrease={increases}/{decreases}。

## 主规格汇总

```text
{primary_summary.round(4).to_string(index=False)}
```

## theta

```text
{primary_theta.round(4).to_string(index=False)}
```

## 阈值/清洁规则敏感性（change-only）

```text
{sensitivity.round(4).to_string(index=False)}
```

## 边界

事件变化可能是未记录在线质量信号驱动的内生反馈；平衡抽样也不是自然决策频率。因此即使闸门通过，也只能进入event-based Stage3B探索，不能识别真实控制器目标、因果效果或正式CIO。
"""
    Path(f"{stem}_REPORT_CN.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
