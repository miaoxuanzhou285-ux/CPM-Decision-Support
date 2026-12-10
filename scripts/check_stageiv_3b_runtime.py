"""Independently recompute archived 3B weights and fold metrics without refitting proxies."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["spec", "seed", "fold", "subset", "method"]
METRICS = ["mean_regret", "median_regret", "mean_normalized_rank",
           "top1_rate", "top2_rate", "top3_rate", "n_records", "n_batches"]
WEIGHTS = ["theta_Q", "theta_M", "theta_R"]
SCORE = "dataset_v5_60s_fill_change_event_io_formal"
SOURCE = "dataset_v5_60s_fill_change_event_formal_candidates.csv"


def score_draws(records, draws):
    by_batch, regrets = {}, []
    for (_, _, _, batch, _), _, phi, obs in records:
        objective = phi @ draws.T
        regret = objective[obs] - objective.min(axis=0)
        rank = 1 + (objective < objective[obs] - 1e-12).sum(axis=0)
        score = np.stack([regret, (rank - 1) / max(len(phi) - 1, 1),
                          rank <= 1, rank <= 2, rank <= 3])
        by_batch.setdefault(batch, []).append(score)
        regrets.append(regret)
    stats = np.stack([np.stack(by_batch[b]).mean(axis=0) for b in sorted(by_batch)])
    values = np.median(stats.mean(axis=0), axis=1).tolist()
    values.insert(1, float(np.median(np.median(regrets, axis=0))))
    return dict(zip(METRICS, [*values, len(regrets), len(by_batch)]))


def compare(io):
    original = pd.read_csv(io.OUT / f"{SCORE}_fold_metrics.csv").set_index(KEY).sort_index()
    weights = pd.read_csv(io.OUT / f"{SCORE}_theta.csv").set_index(KEY[:3]).sort_index()
    source = pd.read_csv(io.OUT / SOURCE, low_memory=False)
    grid = io.theta_grid(.01)
    rows = []
    for spec in sorted(source.spec.unique()):
        data = io.prepare(source, spec)
        for (seed, fold), part in data.groupby(["seed", "fold"]):
            cal = part.loc[part.split.eq("cal")]
            test = part.loc[part.split.eq("test")]
            if cal.empty or test.empty:
                continue
            scales = io.scales_from_cal(cal)
            cal_records, test_records = io.records(cal, scales), io.records(test, scales)
            if not cal_records or not test_records:
                continue
            theta, loss = io.learn_theta(cal_records, grid)
            reference = weights.loc[(spec, seed, fold)]
            np.testing.assert_allclose(theta, reference[WEIGHTS].to_numpy(float),
                                       rtol=0, atol=1e-12)
            np.testing.assert_allclose(loss, reference.cal_batch_balanced_regret,
                                       rtol=0, atol=1e-12)
            fixed = {"quality_only": [1., 0., 0.], "movement_only": [0., 1., 0.],
                     "risk_only": [0., 0., 1.], "equal": [1/3]*3, "learned_io": theta}
            rng = np.random.default_rng(seed * 10000 + fold * 101 + 20260722)
            draws = rng.dirichlet(np.ones(3), size=500)
            for subset in ("all", "change", "hold"):
                records = [r for r in test_records if subset == "all" or r[0][-1] == subset]
                if not records:
                    continue
                keys = dict(spec=spec, seed=seed, fold=fold, subset=subset)
                for label, choice in fixed.items():
                    metrics, _ = io.evaluate(records, np.asarray(choice))
                    rows.append(dict(**keys, method=label, **metrics))
                medians = score_draws(records, draws)
                # The independent vectorized calculation retains native per-draw metrics.
                for draw in draws[:3]:
                    native, _ = io.evaluate(records, draw)
                    block = score_draws(records, draw[None])
                    np.testing.assert_allclose(list(native.values()), list(block.values()),
                                               atol=1e-12, rtol=1e-12)
                rows.append(dict(**keys, method="random_simplex_median", **medians))
    result = pd.DataFrame(rows).set_index(KEY).sort_index()
    pd.testing.assert_frame_equal(result[METRICS], original[METRICS],
                                  atol=1e-10, rtol=1e-10)
    print(len(weights), "weight fits and", len(result), "fold/seed/method metric rows matched")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("main_project", type=Path)
    args = cli.parse_args()
    sys.path.insert(0, str(args.main_project.resolve() / "analysis"))
    import evaluate_dataset_v5_60s_fill_change_event_io as io

    compare(io)
