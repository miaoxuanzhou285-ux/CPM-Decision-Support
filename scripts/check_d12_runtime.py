"""Smoke-test the frozen D12 input and candidate interfaces with one saved seed."""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


def check(workspace, fold):
    main = workspace / "MultistageNet-main 2"
    sys.path.insert(0, str(main / "analysis"))
    import run_stage23_d12 as d12

    roles, machine = d12.inputs()
    assert len(roles) == 1965 and roles.Batch_ID.nunique() == 67
    part = d12.ordered(roles, fold)
    assert set(part.role) == {"fit", "validation", "calibration", "test"}
    assert part.loc[part.role.eq("calibration"), "Batch_ID"].nunique() == 14
    assert (part["T"] - part["tau"]).eq(pd.Timedelta(minutes=1)).all()
    folder = d12.DEFAULT / f"fold_{fold}"
    z, x, previous, observed, prep = d12.design(
        part, machine, joblib.load(folder / "preprocessing.joblib")
    )
    assert z.shape == (393, 117) and x.shape == (393, 118)
    assert np.isfinite(x).all()
    seed = folder / "seed_0"
    state = torch.load(seed / "action_stage.pt", weights_only=True)
    student = d12.r2.ActionStageStudent(13, 5, 4)
    student.load_state_dict(state["state"])
    trees = joblib.load(seed / "trees.joblib")

    def forecast(values):
        return d12.arm_predictions(
            trees, student, state["target_mean"], state["target_std"], values
        )

    selection = pd.read_csv(d12.DEFAULT / "model_selection.csv")
    chosen = selection.loc[selection.fold.eq(fold) & selection.family_selected, "arm"].item()
    # Keep all fit rows and two validation queries. No holdout outcomes are loaded.
    query = part.loc[part.role.eq("validation")].head(2).index
    mask = part.role.eq("fit") | part.index.isin(query)
    candidates, diagnostics, _ = d12.candidate_rows(
        part.loc[mask], z[mask], previous[mask], observed[mask], prep,
        lambda values: {name: p for name, p in forecast(values).items() if name in d12.FAMILIES},
        chosen,
    )
    assert len(diagnostics) == 2
    baseline = pd.read_csv(d12.DEFAULT / "seed_predictions_blind.csv")
    baseline = baseline.loc[baseline.fold.eq(fold) & baseline.seed.eq(0)].set_index("tablet_label_id")
    observed_rows = candidates.loc[candidates.candidate_id.eq(0)].set_index("tablet_label_id")
    expected = baseline.loc[observed_rows.index, d12.FAMILIES].to_numpy()
    actual = observed_rows[[name + "_kp" for name in d12.FAMILIES]].to_numpy()
    max_error = np.abs(expected - actual).max()
    assert max_error <= 1e-5, max_error
    fit_ids = set(part.loc[part.role.eq("fit"), "tablet_label_id"])
    assert all(set(map(int, ids.split(","))) <= fit_ids for ids in candidates.neighbor_ids)
    assert not candidates.duplicated(d12.KEY + ["candidate_id"]).any()
    assert np.isfinite(candidates.prediction_kp).all()
    print(f"Fold {fold}, states={z.shape}, validation queries=2, "
          f"candidate rows={len(candidates)}, max observed replay delta={max_error:.9g} kp")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        check(args.workspace.resolve(), args.fold)
