"""Stage-3A inverse-optimization rationalization qualification.

Consumes a Stage-3 handoff table produced inside each Stage-2 outer fold.  Theta
is fitted only from that fold's calibration action proxies (never calibration y)
and evaluated only on its outer-test action proxies.  Results are research-only:
no controller-objective identification, causal effect, executable setpoint, CIO,
MPC, or control claim is supported.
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
    p.add_argument("--stage2_tag", default="stage3_source")
    p.add_argument("--result_tag", default="formal")
    p.add_argument("--theta_step", type=float, default=0.01)
    p.add_argument("--random_draws", type=int, default=500)
    return p.parse_args()


def theta_grid(step):
    n = int(round(1 / step))
    if not np.isclose(n * step, 1):
        raise ValueError("theta_step must divide 1 exactly")
    return np.asarray([(q / n, m / n, (n - q - m) / n)
                       for q in range(n + 1) for m in range(n + 1 - q)], float)


def prepare(df, grid_name, gate_name):
    out = df[df["grid"].eq(grid_name)].copy()
    out["gate"] = gate_name
    gate_col = "base_support_pass" if gate_name == "base_support" else "strict_gate_pass"
    out = out[out[gate_col].astype(bool)].copy()
    out["action"] = out["candidate_fill_depth_proxy"]
    out["Q_raw"] = out["ensemble_prediction"].abs()
    out["M_raw"] = (
        (out["action"] - out["previous_fill_depth_tminus120"]).abs()
        / out["local_action_iqr"].clip(lower=1e-6)
    )
    out["R_raw"] = out["model_spread"]
    # The handoff producer already deduplicates within each grid, but assert it.
    dup = out.duplicated(["seed", "fold", "split", "sample_id", "action"])
    if dup.any():
        raise RuntimeError("Duplicate actions in Stage-3 handoff table")
    counts = out.groupby(["seed", "fold", "split", "sample_id"]).agg(
        n=("action", "size"), n_obs=("candidate_source", lambda s: int((s == "observed").sum()))
    ).reset_index()
    usable = counts[(counts["n"] >= 2) & (counts["n_obs"] == 1)][["seed", "fold", "split", "sample_id"]]
    return out.merge(usable.assign(usable=True), on=["seed", "fold", "split", "sample_id"], how="inner")


def scales_from_cal(cal):
    scales = []
    for col in ["Q_raw", "M_raw", "R_raw"]:
        q25, q75 = np.quantile(cal[col].to_numpy(float), [0.25, 0.75])
        scales.append(max(float(q75 - q25), 1e-6))
    return np.asarray(scales)


def records(df, scales):
    result = []
    for key, g in df.groupby(["seed", "fold", "sample_id", "Batch_ID"], sort=False):
        g = g.reset_index(drop=True)
        obs = np.flatnonzero(g["candidate_source"].eq("observed").to_numpy())
        if len(obs) != 1 or len(g) < 2:
            continue
        phi = g[["Q_raw", "M_raw", "R_raw"]].to_numpy(float) / scales[None, :]
        result.append((key, g, phi, int(obs[0])))
    return result


def regrets_matrix(recs, thetas):
    rows = []
    for _, _, phi, obs in recs:
        objective = phi @ thetas.T
        rows.append(objective[obs] - objective.min(axis=0))
    return np.vstack(rows)


def learn_theta(cal_records, grid):
    loss = regrets_matrix(cal_records, grid).mean(axis=0)
    best = np.flatnonzero(np.isclose(loss, loss.min(), atol=1e-12, rtol=0))
    # Fixed transparent tie-break avoids arbitrary vertex selection.
    idx = best[np.argmin(np.linalg.norm(grid[best] - 1 / 3, axis=1))]
    return grid[idx], float(loss[idx])


def evaluate(recs, theta):
    regret, rank, nvals, details = [], [], [], []
    for (seed, fold, sample_id, batch_id), g, phi, obs in recs:
        objective = phi @ theta
        obs_obj = float(objective[obs])
        r = obs_obj - float(objective.min())
        rk = 1 + int(np.sum(objective < obs_obj - 1e-12))
        n = len(objective)
        regret.append(r); rank.append(rk); nvals.append(n)
        details.append({"seed": seed, "fold": fold, "sample_id": sample_id, "Batch_ID": batch_id,
                        "regret": r, "rank": rk, "normalized_rank": (rk - 1) / max(n - 1, 1),
                        "n_candidates": n})
    return {
        "mean_regret": float(np.mean(regret)), "median_regret": float(np.median(regret)),
        "mean_normalized_rank": float(np.mean([(r - 1) / max(n - 1, 1) for r, n in zip(rank, nvals)])),
        "top1_rate": float(np.mean(np.asarray(rank) <= 1)),
        "top2_rate": float(np.mean(np.asarray(rank) <= 2)),
        "top3_rate": float(np.mean(np.asarray(rank) <= 3)),
        "n_test_records": len(recs),
    }, details


def run_spec(source, grid_name, gate_name, theta_grid_values, random_draws):
    data = prepare(source, grid_name, gate_name)
    fixed = {
        "quality_only": np.array([1., 0., 0.]), "movement_only": np.array([0., 1., 0.]),
        "risk_only": np.array([0., 0., 1.]), "equal": np.repeat(1 / 3, 3),
    }
    theta_rows, metrics, details, random_rows, scale_rows = [], [], [], [], []
    for seed in sorted(data["seed"].unique()):
        for fold in sorted(data.loc[data["seed"].eq(seed), "fold"].unique()):
            cal = data[(data["seed"].eq(seed)) & (data["fold"].eq(fold)) & data["split"].eq("cal")]
            test = data[(data["seed"].eq(seed)) & (data["fold"].eq(fold)) & data["split"].eq("test")]
            scale = scales_from_cal(cal)
            cal_records, test_records = records(cal, scale), records(test, scale)
            learned, cal_loss = learn_theta(cal_records, theta_grid_values)
            theta_rows.append({"grid": grid_name, "gate": gate_name, "seed": seed, "fold": fold,
                               "theta_Q": learned[0], "theta_M": learned[1], "theta_R": learned[2],
                               "cal_mean_regret": cal_loss, "theta_M_ge_090": learned[1] >= .90,
                               "theta_Q_ge_010": learned[0] >= .10})
            scale_rows.append({"grid": grid_name, "gate": gate_name, "seed": seed, "fold": fold,
                               "Q_iqr": scale[0], "M_iqr": scale[1], "R_iqr": scale[2],
                               "n_cal_records": len(cal_records), "n_test_records": len(test_records)})
            for name, theta in {**fixed, "learned_io": learned}.items():
                m, d = evaluate(test_records, theta)
                metrics.append({"grid": grid_name, "gate": gate_name, "seed": seed, "fold": fold,
                                "method": name, "theta_Q": theta[0], "theta_M": theta[1], "theta_R": theta[2], **m})
                if name == "learned_io":
                    details.extend([{**row, "grid": grid_name, "gate": gate_name} for row in d])
            rng = np.random.default_rng(int(seed) * 10000 + int(fold) * 101 + 20260721)
            draws = rng.dirichlet(np.ones(3), size=random_draws)
            draw_metrics = []
            for draw, theta in enumerate(draws):
                m, _ = evaluate(test_records, theta)
                draw_metrics.append(m)
                random_rows.append({"grid": grid_name, "gate": gate_name, "seed": seed, "fold": fold,
                                    "draw": draw, "theta_Q": theta[0], "theta_M": theta[1], "theta_R": theta[2], **m})
            med = {k: float(np.median([m[k] for m in draw_metrics])) for k in
                   ["mean_regret", "median_regret", "mean_normalized_rank", "top1_rate", "top2_rate", "top3_rate"]}
            metrics.append({"grid": grid_name, "gate": gate_name, "seed": seed, "fold": fold,
                            "method": "random_simplex_median", "theta_Q": np.nan, "theta_M": np.nan,
                            "theta_R": np.nan, "n_test_records": len(test_records), **med})
    return (pd.DataFrame(theta_rows), pd.DataFrame(metrics), pd.DataFrame(details),
            pd.DataFrame(random_rows), pd.DataFrame(scale_rows), data)


def main():
    args = parse_args()
    handoff = OUT / f"dataset_v5_60s_final_candidate_{args.stage2_tag}_stage3_handoff_candidates.csv"
    if not handoff.exists():
        raise FileNotFoundError(f"Run Stage-2 with --result_tag {args.stage2_tag} first: {handoff}")
    source = pd.read_csv(handoff)
    persistence = source[(source["grid"].eq("q5")) & source["candidate_source"].eq("observed")].drop_duplicates("sample_id")
    persistence_diff = (persistence["observed_fill_depth_proxy"] - persistence["previous_fill_depth_tminus120"]).abs()
    persistence_stats = {
        "n": int(len(persistence)),
        "exact_equal_rate": float(np.mean(persistence_diff <= 1e-12)),
        "within_0p01_rate": float(np.mean(persistence_diff <= 0.01)),
        "median_abs_difference": float(np.median(persistence_diff)),
        "pearson_current_previous": float(persistence["observed_fill_depth_proxy"].corr(persistence["previous_fill_depth_tminus120"])),
    }
    grids = theta_grid(args.theta_step)
    specs = [("q5", "base_support"), ("q9", "base_support"), ("q19", "base_support"),
             ("q5", "strict_gate")]
    outputs = [run_spec(source, g, gate, grids, args.random_draws) for g, gate in specs]
    theta = pd.concat([o[0] for o in outputs], ignore_index=True)
    metrics = pd.concat([o[1] for o in outputs], ignore_index=True)
    details = pd.concat([o[2] for o in outputs], ignore_index=True)
    random = pd.concat([o[3] for o in outputs], ignore_index=True)
    scales = pd.concat([o[4] for o in outputs], ignore_index=True)
    usable = pd.concat([o[5] for o in outputs], ignore_index=True)

    primary_m = metrics[(metrics["grid"].eq("q5")) & metrics["gate"].eq("base_support")]
    primary_t = theta[(theta["grid"].eq("q5")) & theta["gate"].eq("base_support")]
    wide = primary_m.pivot_table(index=["seed", "fold"], columns="method",
                                 values=["mean_regret", "top2_rate"], aggfunc="first")
    run_win_equal = wide[("mean_regret", "learned_io")] < wide[("mean_regret", "equal")] - 1e-12
    run_win_random = wide[("mean_regret", "learned_io")] < wide[("mean_regret", "random_simplex_median")] - 1e-12
    run_top2_equal = wide[("top2_rate", "learned_io")] > wide[("top2_rate", "equal")] + 1e-12
    run_top2_random = wide[("top2_rate", "learned_io")] > wide[("top2_rate", "random_simplex_median")] + 1e-12

    # Primary decision aggregates the three seeds within each outer fold.
    fold_mean = primary_m.groupby(["fold", "method"])[["mean_regret", "top2_rate"]].mean().reset_index()
    fold_wide = fold_mean.pivot(index="fold", columns="method", values=["mean_regret", "top2_rate"])
    fold_win_both = ((fold_wide[("mean_regret", "learned_io")] < fold_wide[("mean_regret", "equal")] - 1e-12)
                     & (fold_wide[("mean_regret", "learned_io")] < fold_wide[("mean_regret", "random_simplex_median")] - 1e-12))
    fold_top2_both = ((fold_wide[("top2_rate", "learned_io")] > fold_wide[("top2_rate", "equal")] + 1e-12)
                      & (fold_wide[("top2_rate", "learned_io")] > fold_wide[("top2_rate", "random_simplex_median")] + 1e-12))

    test_usable = usable[(usable["grid"].eq("q5")) & usable["gate"].eq("base_support") & usable["split"].eq("test")]
    usable_records = test_usable[["seed", "fold", "sample_id"]].drop_duplicates()
    coverage = len(usable_records) / 555
    dominant = np.argmax(primary_t[["theta_Q", "theta_M", "theta_R"]].to_numpy(), axis=1)
    dominant_counts = {name: int(np.sum(dominant == i)) for i, name in enumerate(["Q", "M", "R"])}
    movement_degenerate = int(primary_t["theta_M_ge_090"].sum())
    q_nontrivial = int(primary_t["theta_Q_ge_010"].sum())

    # Frozen before inspecting results: 4/5 outer-fold wins are primary; 15 runs secondary.
    go = bool(
        int(fold_win_both.sum()) >= 4 and int(fold_top2_both.sum()) >= 4
        and int((run_win_equal & run_win_random).sum()) >= 10
        and int((run_top2_equal & run_top2_random).sum()) >= 8
        and coverage >= .30 and movement_degenerate < 8
        and q_nontrivial >= 10 and dominant_counts["Q"] >= 8
    )
    verdict = "GO_STAGE3B" if go else "NO_GO_STOP_AFTER_STAGE3A"

    stem = OUT / f"dataset_v5_60s_stage3_inverse_rationalization_{args.result_tag}"
    theta.to_csv(f"{stem}_theta.csv", index=False)
    metrics.to_csv(f"{stem}_fold_metrics.csv", index=False)
    details.to_csv(f"{stem}_test_record_details.csv", index=False)
    random.to_csv(f"{stem}_random_simplex.csv", index=False)
    scales.to_csv(f"{stem}_normalization.csv", index=False)
    usable.to_csv(f"{stem}_usable_candidates.csv", index=False)
    summary = metrics.groupby(["grid", "gate", "method"]).agg(
        runs=("fold", "size"), mean_regret=("mean_regret", "mean"), median_regret=("median_regret", "mean"),
        normalized_rank=("mean_normalized_rank", "mean"), top1=("top1_rate", "mean"),
        top2=("top2_rate", "mean"), top3=("top3_rate", "mean"), n_test=("n_test_records", "mean")
    ).reset_index()
    summary.to_csv(f"{stem}_summary.csv", index=False)

    result = {
        "verdict": verdict, "usable_records": int(len(usable_records)), "coverage": coverage,
        "outer_fold_regret_wins_both": int(fold_win_both.sum()),
        "outer_fold_top2_wins_both": int(fold_top2_both.sum()),
        "run_regret_wins_equal": int(run_win_equal.sum()), "run_regret_wins_random": int(run_win_random.sum()),
        "run_top2_wins_equal": int(run_top2_equal.sum()), "run_top2_wins_random": int(run_top2_random.sum()),
        "movement_degenerate_runs": movement_degenerate, "theta_Q_nontrivial_runs": q_nontrivial,
        "dominant_counts": dominant_counts,
        "action_persistence": persistence_stats,
    }
    protocol = {
        "stage": "3A inverse-optimization-inspired rationalization qualification",
        "source": str(handoff), "surrogate_split": "fit trains surrogates; validation early-stops neural model; calibration action proxies fit theta without calibration y; outer test only evaluates",
        "state_action": "Stage1/Stage2 state; Fill Depth t=-60 historical proxy; t=-120 strictly earlier same-batch movement reference",
        "candidate_primary": "q5 fit-local quantiles + observed + supported previous/no-change; base-support eligible set",
        "sensitivity": "q9, q19, and q5 strict uncertainty/disagreement gates",
        "features": {"Q": "abs three-model ensemble predicted deviation", "M": "abs(candidate-t=-120)/fit-local IQR", "R": "three-model prediction range"},
        "normalization": "feature IQR from calibration candidates only; no test scaling",
        "theta": "nonnegative, sums to one, exhaustive simplex grid; all-zero impossible",
        "baselines": ["quality-only", "movement-only", "risk-only", "equal", "fixed-seed random simplex median", "learned IO"],
        "same_record_comparison": True,
        "pre_result_go_rule": "primary: after averaging 3 seeds within each outer fold, learned regret and top2 each beat equal and random median in >=4/5 folds; secondary: regret both >=10/15 and top2 both >=8/15; coverage>=30%; theta_M>=.9 in <8/15; theta_Q>=.1 in >=10/15 and Q dominant in >=8/15. All required.",
        "claim_boundary": "action-proxy rationalization only; no controller-objective identification, causal improvement, executable setting, formal CIO, MPC, or control",
        "parameters": vars(args), "result": result,
    }
    Path(f"{stem}_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")

    primary_summary = summary[(summary["grid"].eq("q5")) & summary["gate"].eq("base_support")]
    sensitivity_summary = summary[
        ((summary["grid"].isin(["q9", "q19"])) & summary["gate"].eq("base_support")
         | ((summary["grid"].eq("q5")) & summary["gate"].eq("strict_gate")))
        & summary["method"].isin(["learned_io", "movement_only", "equal"])
    ]
    report = f"""# DatasetV5_60s 第三阶段 3A 逆优化合理化资格实验

## 判决

**{verdict}**。只有全部预注册闸门通过才运行 Stage3B；否则停止，不强行包装为 CIO。

## 主规格闸门

- q5 + base-support 可用 outer-test seed-sample 记录：{len(usable_records)}/555（{coverage:.2%}）。
- 先在同一 outer fold 内聚合3个seed：learned regret同时优于equal/random为 {int(fold_win_both.sum())}/5 folds；top-2同时改善为 {int(fold_top2_both.sum())}/5 folds。
- 15 runs次级审计：regret优于equal/random分别 {int(run_win_equal.sum())}/15、{int(run_win_random.sum())}/15；top-2分别 {int(run_top2_equal.sum())}/15、{int(run_top2_random.sum())}/15。
- theta_M>=0.90：{movement_degenerate}/15；theta_Q>=0.10：{q_nontrivial}/15；主导项 Q/M/R={dominant_counts['Q']}/{dominant_counts['M']}/{dominant_counts['R']}。
- 原始185条严格样本中，t=-60与t=-120 Fill Depth完全相等={persistence_stats['exact_equal_rate']:.2%}，差值<=0.01={persistence_stats['within_0p01_rate']:.2%}，中位绝对差=0，Pearson={persistence_stats['pearson_current_previous']:.7f}。这是movement解释可能平凡化的关键事实。

## 主规格汇总

```text
{primary_summary.round(4).to_string(index=False)}
```

## Learned theta（主规格）

```text
{primary_t.round(4).to_string(index=False)}
```

## 候选密度与strict gate敏感性

```text
{sensitivity_summary.round(4).to_string(index=False)}
```

## 设计说明

每个seed-fold在同一组冻结代理模型下生成calibration与outer-test候选。calibration只用历史动作代理拟合theta，不使用calibration Hardness；outer test只评价。候选包含observed、局部q5分位数，以及在局部q05-q95内的t=-120 previous/no-change，避免observed因movement定义而平凡获胜。主规格只使用base support；q9/q19和strict uncertainty/disagreement gate作为敏感性。

## 边界

Fill Depth仍是历史action proxy。合理化成功也不识别真实控制器目标；合理化失败则说明当前数据不足以进入Stage3B。所有结果均不能解释为真实Hardness改善、可执行setpoint、正式CIO、MPC或闭环控制。
"""
    Path(f"{stem}_REPORT_CN.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
