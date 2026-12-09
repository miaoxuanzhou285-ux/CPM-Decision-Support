"""Freeze and exercise EXP-03P without opening held-out hardness for evaluation."""

import argparse
import csv
import hashlib
import itertools
import json
import platform
import time
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from evaluate_dataset_v5_60s_action_conditional_student import ActionStageStudent, gate, predict


ROOT = Path(__file__).resolve().parents[1]
STAGE1 = ROOT.parent / "MultistageNet-Stage1-TeacherBootstrap-share-20260827"
SOURCE = STAGE1 / "save/analysis/stage1_entered_floor_v02"
MACHINE = ROOT / "dataset_v5_60s/machine_60s_no_rtd.csv"
OUT = ROOT / "save/analysis/exp03p_entered_floor_v1_r2"
FEEDER = ["Feature_API_Ratio_f", "Massflow PD 3_f", "Net Weight PD3_f",
          "Screw RPM PD3_f", "Total_Massflow_f"]
BLENDER = ["Blend Potency Blender 1_b", "Blend Potency Blender 2_b",
           "Massflow Blender 1_b", "Massflow Blender 2_b"]
FILL = "Compression cycle fill depth_p"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, obj):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def freeze():
    cohort_cols = ["tablet_label_id", "Batch_ID", "row_idx", "Entered_Time", "status"]
    cohort = pd.read_csv(SOURCE / "cohort_audit.csv", usecols=cohort_cols)
    cohort = cohort.loc[cohort.status.eq("included")].drop(columns="status")
    cohort["T"] = pd.to_datetime(cohort.Entered_Time).dt.floor("min")
    cohort["tau"] = cohort["T"] - pd.Timedelta(minutes=1)
    roles = pd.read_csv(SOURCE / "fold_assignment.csv").drop(columns="crossfit_fold")
    for fold, part in roles.groupby("fold"):
        fit_batches = part.loc[part.role.eq("fit"), "Batch_ID"].unique()
        chosen = sorted(fit_batches, key=lambda b: hashlib.sha256(
            f"EXP-03P-v1|{fold}|{b}".encode("ascii")).hexdigest())[:14]
        roles.loc[roles.fold.eq(fold) & roles.Batch_ID.isin(chosen), "role"] = "calibration"
    roles = roles.merge(cohort, on=["tablet_label_id", "Batch_ID", "row_idx"],
                        validate="many_to_one")
    assert len(cohort) == 393 and cohort.Batch_ID.nunique() == 67 and len(roles) == 1965
    assert roles.groupby(["fold", "Batch_ID"]).role.nunique().eq(1).all()
    assert roles.groupby(["fold", "tablet_label_id"]).size().eq(1).all()
    assert roles.loc[roles.role.eq("test"), "tablet_label_id"].nunique() == 393
    counts = roles.groupby(["fold", "role"]).Batch_ID.agg(samples="size", batches="nunique")
    assert counts.xs("calibration", level="role").batches.eq(14).all()
    OUT.mkdir(parents=True, exist_ok=False)
    (OUT / "runner_frozen.py").write_bytes(Path(__file__).read_bytes())
    roles.to_csv(OUT / "fold_roles.csv", index=False)
    counts.to_csv(OUT / "fold_counts.csv")
    paths = [SOURCE / "cohort_audit.csv", SOURCE / "fold_assignment.csv", MACHINE,
             Path(__file__), Path(__file__).with_name("evaluate_dataset_v5_60s_action_conditional_student.py"),
             Path(__file__).with_name("evaluate_dataset_v5_60s_action_proxy_gates.py"),
             OUT / "fold_roles.csv", OUT / "fold_counts.csv", OUT / "runner_frozen.py"]
    save_json(OUT / "protocol.json", {
        "id": "EXP-03P-v1", "implementation_revision": 2, "decision": "D12 2026-12-03",
        "evidence": "same-source exploratory",
        "cohort": [393, 67], "outer_folds": 5, "calibration_batches_per_fold": 14,
        "roles": "retain original test and validation, reassign first 14 original Fit batches by SHA256",
        "role_hash_key": "EXP-03P-v1|{fold}|{Batch_ID}",
        "anchor": "T=floor_minute(Entered_Time), tau=T-60s; left closed, right open",
        "feeder": {"features": FEEDER, "bucket_offsets_min": [-15, -3]},
        "blender": {"features": BLENDER, "bucket_offsets_min": [-14, -2]},
        "action": {"feature": FILL, "previous_bucket": -2, "observed_bucket": -1,
                   "previous_role": "hold and movement", "observed_role": "historical action only"},
        "availability": "research assumes closed bucket available; latency, command and sampling time unverified",
        "supervision": "real only", "seeds": [0, 1, 2],
        "families": ["rf", "hgb", "action_stage"], "tree_factory": "legacy action_proxy_gates.tree_model; RF n_jobs=1 for deterministic aggregation",
        "state_only_diagnostics": ["rf", "hgb"],
        "selection": "unweighted mean prediction across available seeds per family; on Validation choose first RF/HGB/Student within 0.01 kp of best equal-Batch MAE",
        "student": {"epochs": 80, "patience": 12, "hidden": 32, "action_hidden": 16,
                    "batch_size": 32, "optimizer": "AdamW", "lr": .001, "weight_decay": .0001,
                    "early_stop": "earliest minimum Validation equal-Batch MAE in kp"},
        "candidate": {"K": 30, "grid": [.1, .3, .5, .7, .9], "local_band": [.05, .95],
                      "hold": "include a_prev if inside band", "dedup_decimals": 10,
                      "eligible": "local band and state distance <= Fit leave-batch q95",
                      "joint_distance_tail": "diagnostic only, not a filter",
                      "tie": "minimum movement then action value"},
        "distances": "mean-impute, z-scale state on Fit; divide L2 by sqrt(117); action divided by max(Fit IQR, .01mm); minimum joint norm over one Fit row; dgroup nearest Fit batch centroid",
        "objective": {"reference_kp": 14.5, "reference_provenance": "legacy centering and candidate default, experimental reference",
                      "movement_coefficient_kp": .25, "local_iqr_floor_mm": .01,
                      "strategies": ["Historical", "Hold", "Random Local", "Pure Nominal", "Penalized Nominal"],
                      "random_key": "SHA256 of fold|tablet_label_id, first 8 bytes mod eligible count"},
        "diagnostics": {"near_constant_range_kp": 0.01, "numerical_constant_range_kp": 1e-6,
                        "rank": "pairwise Spearman midranks of candidate tracking loss, undefined for constant ranks",
                        "inference_dtype": "float32", "inference_tolerance_kp": 1e-5},
        "calibration": {"alpha_primary": .10, "alpha_secondary": .20, "rank": "ceil((n+1)*(1-alpha)); +inf if rank>n",
                        "scales": {"U0": "1", "U1": "dT / Fit leave-batch q90 dT", "U2": "U1 + dgroup / Fit leave-batch q90 dgroup",
                                   "U3": "U2 + family range / Validation observed-action q90 family range, freeze before Calibration"},
                        "scales_order": ["U0", "U1", "U2", "U3"], "component_floor": .01, "effective_scale_floor": .05,
                        "restore": "same effective scale for score denominator and half-width multiplier",
                        "four_cells": ["U0 pooled", "U0 batch_max", "U1 pooled", "U1 batch_max"],
                        "robust": "max endpoint tracking error + same movement penalty"},
        "smoke": {"fold": 1, "seed": 0, "label_roles": ["fit", "validation"], "calibration": "synthetic only"},
        "sha256": {str(path.relative_to(ROOT.parent)): digest(path) for path in paths}
    })


def features(part, machine):
    position = part.row_idx.to_numpy(int)
    buckets = position[:, None] - np.arange(15, -1, -1)
    history = machine.loc[buckets.ravel()]
    stamps = history.TimeStamp.to_numpy().reshape(buckets.shape)
    expected = part["T"].to_numpy()[:, None] - np.arange(15, -1, -1) * np.timedelta64(1, "m")
    assert np.array_equal(stamps, expected)
    assert np.all(history.Batch_ID.to_numpy().reshape(buckets.shape) == part.Batch_ID.to_numpy()[:, None])
    f = machine.loc[(position[:, None] - np.arange(15, 2, -1)).ravel(), FEEDER].to_numpy().reshape(-1, 13, 5)
    b = machine.loc[(position[:, None] - np.arange(14, 1, -1)).ravel(), BLENDER].to_numpy().reshape(-1, 13, 4)
    prev = machine.loc[position - 2, FILL].to_numpy()
    obs = machine.loc[position - 1, FILL].to_numpy()
    assert np.isfinite(np.r_[prev, obs]).all()
    assert (part["T"] - pd.Timedelta(minutes=2) + pd.Timedelta(minutes=1)).eq(part.tau).all()
    return np.concatenate([f.reshape(-1, 65), b.reshape(-1, 52)], axis=1), prev, obs


def read_allowed_labels(ids):
    labels = {}
    with (SOURCE / "cohort_audit.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = int(row["tablet_label_id"])
            if key in ids:
                assert key not in labels
                labels[key] = float(row["Target_Hardness"])
    assert set(labels) == ids and np.isfinite(list(labels.values())).all()
    return labels


def batch_mae(y, prediction, groups):
    return float(pd.Series(np.abs(y - prediction)).groupby(groups).mean().mean())


def train_student(x, y, val_x, val_y, groups, output):
    model = ActionStageStudent(13, 5, 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    center, scale = float(y.mean()), max(float(y.std()), 1e-6)
    loader = DataLoader(TensorDataset(torch.tensor(x, dtype=torch.float32),
                                      torch.tensor((y - center) / scale, dtype=torch.float32)),
                        batch_size=32, shuffle=True)
    best_epoch, best_loss, best_state = 0, np.inf, None
    rows = []
    for epoch in range(1, 81):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = torch.mean((model(bx).flatten() - by) ** 2)
            loss.backward()
            optimizer.step()
        metric = batch_mae(val_y, predict(model, val_x) * scale + center, groups)
        rows.append({"epoch": epoch, "validation_batch_mae_kp": metric})
        if metric < best_loss:
            best_epoch, best_loss, best_state = epoch, metric, deepcopy(model.state_dict())
        if epoch - best_epoch >= 12:
            break
    pd.DataFrame(rows).to_csv(output / "student_curve.csv", index=False)
    model.load_state_dict(best_state)
    return model, center, scale, best_epoch, epoch


def inference_checks(model, fit_x, center, scale, fit_ids):
    rng = np.random.default_rng(0)
    synthetic = rng.normal(size=(7, 118)).astype("float32")
    stages = {}
    hooks = [layer.register_forward_pre_hook(lambda _, args, tag=tag:
                                             stages.update({tag: list(args[0].shape)}))
             for tag, layer in (("feeder", model.stage1), ("blender", model.stage2), ("action", model.action))]
    model.train()
    model.zero_grad()
    output = model(torch.tensor(synthetic))
    (output.flatten() - torch.arange(7, dtype=torch.float32)).square().mean().backward()
    assert stages == {"feeder": [7, 5, 13], "blender": [7, 4, 13], "action": [7, 1]}
    assert list(output.shape) == [7, 1]
    for hook in hooks:
        hook.remove()
    for layer in (model.stage1, model.stage2, model.action, model.cross_stage, model.head):
        gradients = [parameter.grad for parameter in layer.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in gradients)
        assert any(g.abs().max() > 0 for g in gradients)
    modified = synthetic.copy()
    modified[:, -1] += 0.7
    assert np.array_equal(modified[:, :-1], synthetic[:, :-1])
    assert np.max(np.abs(predict(model, modified) - predict(model, synthetic))) > 0
    records = []
    for source, data, ids in (("synthetic", synthetic, np.arange(7)), ("fit", fit_x, fit_ids)):
        ref = predict(model, data) * scale + center
        permutations = {"reverse_samples": np.arange(len(data))[::-1], "permute_samples": rng.permutation(len(data)),
                        "change_slot": np.roll(np.arange(len(data)), 1)}
        trials = {}
        for name, order in permutations.items():
            trials[name] = (predict(model, data[order]) * scale + center)[np.argsort(order)]
        for chunk in [1, 3, 16]:
            trials[f"chunk_{chunk}"] = np.concatenate(
                [predict(model, data[i:i+chunk]) * scale + center for i in range(0, len(data), chunk)])
        for name, values in trials.items():
            diffs = np.abs(ref - values)
            bad = ids[diffs > 1e-5]
            records.append({"input": source, "test": name, "max_abs_kp": float(diffs.max()),
                            "exceedances": len(bad), "worst_id": int(ids[diffs.argmax()]),
                            "exceeded_ids": ",".join(map(str, bad))})
        time_reversed = data.copy()
        time_reversed[:, :65] = data[:, :65].reshape(-1, 13, 5)[:, ::-1].reshape(-1, 65)
        time_reversed[:, 65:117] = data[:, 65:117].reshape(-1, 13, 4)[:, ::-1].reshape(-1, 52)
        records.append({"input": source, "test": "reverse_time_diagnostic",
                        "max_abs_kp": float(np.max(np.abs(ref - (predict(model, time_reversed) * scale + center))))})
    return records, stages


def local_candidates(actions, previous):
    low, high = np.quantile(actions, [.05, .95])
    pool = {round(float(a), 10): "quantile" for a in np.quantile(actions, [.1, .3, .5, .7, .9])}
    if low <= previous <= high:
        pool[round(float(previous), 10)] = "hold"
    return float(low), float(high), pool


def selections(rows, fold, measurement):
    historical = rows[0]
    available = [r for r in rows[1:] if r["eligible"]]
    held = next((r for r in available if r["source"] == "hold"), None)
    index = int.from_bytes(hashlib.sha256(f"{fold}|{measurement}".encode()).digest()[:8], "big")
    return {
        "Historical": historical,
        "Hold": held,
        "Random Local": available[index % len(available)] if available else None,
        "Pure Nominal": min(available, key=lambda r: (r["Q"], r["movement_mm"], r["action_mm"]), default=None),
        "Penalized Nominal": min(available, key=lambda r: (r["score"], r["movement_mm"], r["action_mm"]), default=None),
        "Robust Synthetic Radius": min(available, key=lambda r: (r["robust_smoke_score"], r["movement_mm"], r["action_mm"]), default=None)
    }


def conformal(residuals, scale, groups, alpha, batch_max):
    scores = np.asarray(residuals) / np.maximum(np.asarray(scale), .05)
    if batch_max:
        scores = pd.Series(scores).groupby(groups).max().to_numpy()
    ordered = np.sort(scores)
    rank = int(np.ceil((len(ordered) + 1) * (1 - alpha)))
    return (float(ordered[rank - 1]) if 1 <= rank <= len(ordered) else np.inf,
            rank, len(ordered), float(ordered[-1]) if len(ordered) else np.nan,
            float(ordered[-2]) if len(ordered) >= 2 else np.nan)


def calibration_checks(output):
    groups = np.repeat(np.arange(14), 2)
    sigma = np.tile([.5, 2.], 14)
    unit_scores = np.arange(1, 29) / 10
    residual = sigma * unit_scores
    records = []
    synthetic_q90_u1 = None
    for alpha in [.10, .20]:
        for name, scale in [("U0", np.ones(28)), ("U1", sigma)]:
            for batch_max in [False, True]:
                q, rank, n, largest, second = conformal(residual, scale, groups, alpha, batch_max)
                expected = np.sort((residual / scale).reshape(14, 2).max(axis=1)
                                   if batch_max else residual / scale)
                assert n == (14 if batch_max else 28) and rank == int(np.ceil((n + 1) * (1-alpha)))
                assert q == expected[rank - 1] and largest == expected[-1] and second == expected[-2]
                query = np.array([.001, .6, 2.]) if name == "U1" else np.ones(3)
                half = q * np.maximum(query, .05)
                assert np.allclose(half / np.maximum(query, .05), q)
                assert np.allclose(half[0], q * (.05 if name == "U1" else 1.))
                assert np.allclose((14.5 + half) - (14.5 - half), 2 * half)
                query_residual = np.array([half[0]*.5, half[1]*2, half[2]*.5])
                covers = pd.Series(query_residual <= half).groupby([1, 1, 2])
                if alpha == .10 and name == "U1" and batch_max:
                    synthetic_q90_u1 = q
                records.append({"alpha": alpha, "scale": name, "batch_max": batch_max,
                                "rank": rank, "n": n, "q": q, "max": largest, "second": second,
                                "toy_sample_coverage": float((query_residual <= half).mean()),
                                "toy_batch_equal_coverage": float(covers.mean().mean()),
                                "toy_all_covered_batch_rate": float(covers.all().mean()),
                                "example_halfwidth": float(half[0]), "example_width": float(2*half[0])})
    q, rank, n, _, _ = conformal(np.ones(8), np.ones(8), np.arange(8), .1, True)
    assert np.isinf(q) and rank == 9 and n == 8
    pd.DataFrame(records).to_csv(output / "synthetic_calibration.csv", index=False)
    return synthetic_q90_u1


def candidate_checks(output, fit, val, xfit, xval, a_fit, prev, obs, forecasts, chosen, synthetic_q):
    scale = max(float(np.diff(np.quantile(a_fit, [.25, .75]))[0]), .01)
    fit_ids = fit.tablet_label_id.to_numpy()
    state_pair = cdist(xfit, xfit) / np.sqrt(xfit.shape[1])
    excluded = fit.Batch_ID.to_numpy()[:, None] == fit.Batch_ID.to_numpy()
    state_cut = float(np.quantile(np.where(excluded, np.inf, state_pair).min(axis=1), .95))
    joint_fit = np.hypot(state_pair, (a_fit[:, None] - a_fit) / scale)
    joint_fit = np.where(excluded, np.inf, joint_fit).min(axis=1)
    joint_cut = float(np.quantile(joint_fit, .95))
    distance_scale = max(float(np.quantile(joint_fit, .90)), .01)
    cand_rows, diag_rows, strategy_rows = [], [], []
    for i, (sample, v, p, a) in enumerate(zip(val.tablet_label_id, xval, prev, obs)):
        sd = np.linalg.norm(xfit - v, axis=1) / np.sqrt(len(v))
        knn = np.lexsort((fit_ids, sd))[:30]
        local = a_fit[knn]
        low, high, pool = local_candidates(local, p)
        iqr = float(np.diff(np.quantile(local, [.25, .75]))[0])
        values = np.array([a, *sorted(pool)])
        matrix = np.column_stack([np.repeat(v[None], len(values), axis=0), (values - a_fit.mean()) / max(a_fit.std(), 1e-12)])
        preds = {name: fn(matrix) for name, fn in forecasts.items()}
        rows = []
        for j, value in enumerate(values):
            ad = np.abs(value - a_fit) / scale
            joint = np.hypot(sd, ad)
            k = int(np.lexsort((fit_ids, joint))[0])
            move = abs(value - p)
            quality = abs(preds[chosen][j] - 14.5)
            source = "observed" if j == 0 else pool[value]
            eligible = j > 0 and sd.min() <= state_cut and low-1e-10 <= value <= high+1e-10
            sigma = max(float(joint[k])/distance_scale, .05)
            synth_half = synthetic_q * sigma
            robust = max(abs(preds[chosen][j]-synth_half-14.5), abs(preds[chosen][j]+synth_half-14.5))
            row = {"fold": 1, "role": "validation", "tablet_label_id": sample, "Batch_ID": val.Batch_ID.iloc[i],
                   "candidate_id": j, "source": source, "eligible": eligible,
                   "reject_reason": ("historical_reference" if j == 0 else
                                     "state_support" if sd.min() > state_cut else "" if eligible else "action_band"),
                   "action_mm": value, "a_prev_mm": p, "a_obs_mm": a,
                   "neighbor_ids": ",".join(map(str, fit_ids[knn])), "local_q05": low, "local_q95": high,
                   "local_iqr": iqr, "state_nn_distance": float(sd.min()), "state_cutoff": state_cut,
                   "joint_distance": joint[k], "state_component": sd[k], "action_component": ad[k],
                   "joint_tail": joint[k] > joint_cut, "joint_neighbor_id": fit_ids[k],
                   "movement_mm": move, "movement_observed_mm": abs(value-a), "Q": quality,
                   "score": quality + .25 * move / max(iqr, .01), "sigma_U1": sigma,
                   "synthetic_halfwidth_kp": synth_half,
                   "robust_smoke_score": robust + .25 * move / max(iqr, .01),
                   **{name+"_kp": pred[j] for name, pred in preds.items()}}
            rows.append(row)
        assert not rows[0]["eligible"] and all(r["source"] != "observed" for r in rows[1:])
        assert np.allclose([r["joint_distance"] for r in rows],
                           [np.hypot(r["state_component"], r["action_component"]) for r in rows])
        replay = all(np.array_equal(matrix[:, col], np.repeat(v[col], len(matrix))) for col in range(len(v)))
        assert replay
        cand_rows.extend(rows)
        for method, row in selections(rows, 1, sample).items():
            strategy_rows.append({"tablet_label_id": sample, "Batch_ID": val.Batch_ID.iloc[i], "strategy": method,
                                  "available": row is not None, "reason": "" if row else
                                  ("state_support" if sd.min() > state_cut else
                                   "hold_outside_band" if method == "Hold" else "empty_supported_pool"),
                                  "candidate_id": row["candidate_id"] if row else None,
                                  "quality_improvement_kp": rows[0]["Q"] - row["Q"] if row else None,
                                  "delta_joint_distance": row["joint_distance"]-rows[0]["joint_distance"] if row else None,
                                  "move_mm": row["movement_mm"] if row else None})
        diag = {"tablet_label_id": sample, "Batch_ID": val.Batch_ID.iloc[i], "n_candidates": len(pool),
                "n_eligible": sum(r["eligible"] for r in rows), "local_iqr_mm": iqr}
        for name, pred in preds.items():
            span = np.ptp(pred[1:])
            diag.update({f"{name}_range_kp": span, f"{name}_constant": span <= 1e-6,
                         f"{name}_near_constant": span <= .01})
        for lhs, rhs in itertools.combinations(preds, 2):
            ranks = [rankdata(np.abs(preds[name][1:]-14.5)) for name in (lhs, rhs)]
            diag[f"spearman_{lhs}_{rhs}"] = np.corrcoef(ranks)[0, 1] if all(np.ptp(r) for r in ranks) else np.nan
        diag_rows.append(diag)
    empty = selections([cand_rows[0]], 1, 0)
    assert all(r is None for name, r in empty.items() if name != "Historical")
    assert len(local_candidates(np.repeat(2., 30), 2.)[2]) == 1
    assert len(local_candidates(np.repeat(2., 30), 3.)[2]) == 1
    for name, rows in [("validation_candidates", cand_rows), ("validation_candidate_diagnostics", diag_rows),
                       ("validation_selections", strategy_rows)]:
        pd.DataFrame(rows).to_csv(output / f"{name}.csv", index=False)


def smoke(tag):
    started = time.perf_counter()
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    assert all(digest(ROOT.parent / p) == h for p, h in protocol["sha256"].items())
    output = OUT / tag
    output.mkdir(exist_ok=False)
    torch.manual_seed(0)
    torch.set_num_threads(2)
    roles = pd.read_csv(OUT / "fold_roles.csv", parse_dates=["T", "tau"])
    machine = pd.read_csv(MACHINE, usecols=["row_idx", "Batch_ID", "TimeStamp", FILL, *FEEDER, *BLENDER],
                          parse_dates=["TimeStamp"]).set_index("row_idx")
    assert machine.index.is_unique
    cohort = roles.loc[roles.fold.eq(1)].sort_values("tablet_label_id").reset_index(drop=True)
    all_x, all_prev, all_obs = features(cohort, machine)
    audit = cohort.assign(a_prev_mm=all_prev, a_obs_mm=all_obs,
                          feeder_last_right=cohort["T"]-pd.Timedelta(minutes=2),
                          blender_last_right=cohort.tau)
    audit.to_csv(output / "window_provenance_no_labels.csv", index=False)
    fit_mask, val_mask = cohort.role.eq("fit"), cohort.role.eq("validation")
    fit, val = cohort.loc[fit_mask].reset_index(drop=True), cohort.loc[val_mask].reset_index(drop=True)
    ids = set(fit.tablet_label_id) | set(val.tablet_label_id)
    assert not ids.intersection(cohort.loc[~(fit_mask | val_mask), "tablet_label_id"])
    target = read_allowed_labels(ids)
    yf, yv = [part.tablet_label_id.map(target).to_numpy() for part in (fit, val)]
    groups = val.Batch_ID.to_numpy()
    imputer = SimpleImputer(keep_empty_features=True).fit(all_x[fit_mask])
    scaler = StandardScaler().fit(imputer.transform(all_x[fit_mask]))
    sf, sv = [scaler.transform(imputer.transform(all_x[mask])) for mask in (fit_mask, val_mask)]
    af, av = all_obs[fit_mask], all_obs[val_mask]
    amean, astd = float(af.mean()), max(float(af.std()), 1e-12)
    xf, xv = [np.column_stack([s, (a-amean)/astd]) for s, a in [(sf, af), (sv, av)]]
    models = {}
    for name in ("rf", "hgb"):
        for arm, data in [("state_action", xf), ("state_only", sf)]:
            estimator = gate.tree_model(name, 0)
            if name == "rf":
                estimator.set_params(n_jobs=1)
            models[f"{name}_{arm}"] = estimator.fit(data, yf)
    student, center, spread, best_epoch, ran = train_student(xf, yf, xv, yv, groups, output)
    joblib.dump({"imputer": imputer, "scaler": scaler, "action_mean": amean, "action_std": astd,
                 "models": models}, output / "trees_and_preprocessing.joblib")
    torch.save({"state": student.state_dict(), "target_mean": center, "target_std": spread, "best_epoch": best_epoch},
               output / "action_stage.pt")
    replay = joblib.load(output / "trees_and_preprocessing.joblib")
    assert np.array_equal(replay["scaler"].transform(replay["imputer"].transform(all_x[val_mask])), sv)
    restored = ActionStageStudent(13, 5, 4)
    payload = torch.load(output / "action_stage.pt", weights_only=True)
    restored.load_state_dict(payload["state"])
    for name, model in models.items():
        val_data = sv if name.endswith("state_only") else xv
        assert np.array_equal(model.predict(val_data), replay["models"][name].predict(val_data))
    assert np.array_equal(predict(student, xv)*spread+center,
                          predict(restored, xv)*payload["target_std"]+payload["target_mean"])
    checks, axes = inference_checks(restored, xf, center, spread, fit.tablet_label_id.to_numpy())
    pd.DataFrame(checks).to_csv(output / "inference_checks.csv", index=False)
    assert all(row.get("exceedances", 0) == 0 for row in checks)
    forecasts = {"rf": models["rf_state_action"].predict, "hgb": models["hgb_state_action"].predict,
                 "action_stage": lambda data: predict(restored, data)*spread+center}
    predicted = {name: fn(xv) for name, fn in forecasts.items()}
    predicted.update({name+"_state_only": models[name+"_state_only"].predict(sv) for name in ("rf", "hgb")})
    metrics = {name: batch_mae(yv, pred, groups) for name, pred in predicted.items()}
    best = min(metrics[name] for name in forecasts)
    chosen = next(name for name in forecasts if metrics[name] <= best + .01)
    val_preds = val[["tablet_label_id", "Batch_ID"]].assign(observed_kp=yv, **predicted)
    val_preds.to_csv(output / "validation_predictions.csv", index=False)
    deltas = []
    for family in ("rf", "hgb"):
        for batch in np.unique(groups):
            mask = groups == batch
            d = np.abs(yv[mask] - predicted[family][mask]) - np.abs(yv[mask] - predicted[family+"_state_only"][mask])
            deltas.append({"fold": 1, "seed": 0, "Batch_ID": batch, "family": family,
                           "samples": int(mask.sum()), "action_minus_only_kp": float(np.mean(d))})
    pd.DataFrame(deltas).to_csv(output / "validation_action_increment_by_batch.csv", index=False)
    pd.DataFrame([{"fold": 1, "seed": 0, "family": name, "state_action_mae_kp": metrics[name],
                   "state_only_mae_kp": metrics[name+"_state_only"],
                   "action_minus_only_kp": metrics[name]-metrics[name+"_state_only"]} for name in ("rf", "hgb")]).to_csv(
                       output / "validation_action_increment_by_fold.csv", index=False)
    synthetic_q = calibration_checks(output)
    candidate_checks(output, fit, val, sf, sv, af, all_prev[val_mask], av, forecasts, chosen, synthetic_q)
    event = audit.assign(abs_fill_change_mm=np.abs(all_obs-all_prev))[["tablet_label_id", "Batch_ID", "abs_fill_change_mm"]]
    event.to_csv(output / "cohort_fill_change_no_labels.csv", index=False)
    assert (len(event), event.Batch_ID.nunique()) == (393, 67)
    activity = pd.read_csv(MACHINE, usecols=["row_idx", "TimeStamp", "Batch_ID", FILL, "Main compression force_p"],
                           parse_dates=["TimeStamp"]).sort_values("row_idx")
    active = activity["Main compression force_p"].gt(5) & activity[FILL].gt(1)
    same_interval = activity.Batch_ID.eq(activity.Batch_ID.shift())
    consecutive = activity.TimeStamp.diff().eq(pd.Timedelta(minutes=1))
    valid = active & active.shift(1, fill_value=False) & same_interval & consecutive
    activity["fill_change_mm"] = activity[FILL].diff()
    activity.loc[valid, ["row_idx", "TimeStamp", "Batch_ID", "fill_change_mm"]].to_csv(
        output / "active_grid_fill_changes.csv", index=False)
    elapsed = time.perf_counter() - started
    files = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
    save_json(output / "complete.json", {"status": "passed", "fold": 1, "seed": 0, "runtime_seconds": elapsed,
              "python": platform.python_version(), "sklearn": sklearn.__version__, "torch": str(torch.__version__),
              "labels_accessed": {"fit": len(yf), "validation": len(yv), "calibration": 0, "test": 0},
              "axes": axes, "checkpoint_replay_max_kp": 0, "student_best_epoch": best_epoch, "student_epochs": ran,
              "validation_batch_mae_kp": metrics, "smoke_selected_family": chosen,
              "files_sha256": files})
    print(f"EXP-03P smoke passed in {elapsed:.2f}s, selected {chosen}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "smoke"])
    parser.add_argument("--tag", default="smoke_fold1_seed0")
    args = parser.parse_args()
    if args.mode == "freeze":
        freeze()
    else:
        if Path(args.tag).name != args.tag:
            parser.error("tag must be one directory name")
        smoke(args.tag)
