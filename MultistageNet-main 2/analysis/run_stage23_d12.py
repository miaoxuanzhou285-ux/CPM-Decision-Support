"""D12 five-fold execution. Train, replay, calibrate and test are separate phases."""
import argparse
import hashlib
import itertools
import json
import platform
import time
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

import run_exp03p_entered_floor as r2

ROOT = r2.ROOT
DEFAULT = ROOT / "save/analysis/stage23_d12_r2_full"
FAMILIES = ["rf", "hgb", "action_stage"]
ARMS = FAMILIES + ["rf_state_only", "hgb_state_only"]
SEEDS = (0, 1, 2)
KEY = ["fold", "role", "tablet_label_id", "Batch_ID"]
STRATEGIES = ("Historical", "Hold", "Random Local", "Pure Nominal", "Penalized Nominal")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def files_under(root, files):
    return {str(p.relative_to(root)).replace("\\", "/"): r2.digest(p) for p in sorted(files)}


def verify(root, manifest):
    for name, digest in manifest.items():
        assert r2.digest(root / name) == digest, name


def inputs():
    frozen = read_json(r2.OUT / "protocol.json")
    verify(ROOT.parent, frozen["sha256"])
    roles = pd.read_csv(r2.OUT / "fold_roles.csv", parse_dates=["T", "tau"])
    assert len(roles) == 1965 and roles.groupby(["fold", "Batch_ID"]).role.nunique().eq(1).all()
    assert roles.query("role=='test'").tablet_label_id.is_unique
    machine = pd.read_csv(r2.MACHINE, usecols=["row_idx", "Batch_ID", "TimeStamp", r2.FILL, *r2.FEEDER, *r2.BLENDER],
                          parse_dates=["TimeStamp"]).set_index("row_idx")
    assert machine.index.is_unique
    return roles, machine


def ordered(roles, fold):
    return roles[roles.fold.eq(fold)].sort_values("tablet_label_id").reset_index(drop=True)


def design(part, machine, prep=None):
    state, prev, obs = r2.features(part, machine)
    fit = part.role.eq("fit")
    if prep is None:
        imputer = SimpleImputer(keep_empty_features=True).fit(state[fit])
        scaler = StandardScaler().fit(imputer.transform(state[fit]))
        prep = {"imputer": imputer, "scaler": scaler, "action_mean": float(obs[fit].mean()),
                "action_std": max(float(obs[fit].std()), 1e-12)}
    z = prep["scaler"].transform(prep["imputer"].transform(state))
    x = with_action(z, obs, prep)
    return z, x, prev, obs, prep


def with_action(state, actions, prep):
    return np.column_stack([state, (actions - prep["action_mean"]) / prep["action_std"]])


def arm_predictions(trees, student, mean, scale, x):
    return {**{name: model.predict(x[:, :-1] if name.endswith("only") else x) for name, model in trees.items()},
            "action_stage": r2.predict(student, x) * scale + mean}


def candidate_rows(part, z, prev, obs, prep, predict_families, chosen):
    fit = part.role.eq("fit").to_numpy()
    zfit, afit = z[fit], obs[fit]
    fit_ids = part.tablet_label_id.to_numpy()[fit]
    fit_batches = part.Batch_ID.to_numpy()[fit]
    action_scale = max(float(np.diff(np.quantile(afit, [.25, .75]))[0]), .01)
    distance = cdist(zfit, zfit) / np.sqrt(zfit.shape[1])
    excluded = fit_batches[:, None] == fit_batches
    fit_state_min = np.where(excluded, np.inf, distance).min(axis=1)
    fit_joint_min = np.where(excluded, np.inf,
                             np.hypot(distance, (afit[:, None] - afit) / action_scale)).min(axis=1)
    state_cut = float(np.quantile(fit_state_min, .95))
    joint_cut = float(np.quantile(fit_joint_min, .95))
    u1_scale = max(float(np.quantile(fit_joint_min, .90)), .01)
    rows, diagnostics = [], []
    for i in np.flatnonzero(~fit):
        meta = part.iloc[i]
        sd = np.linalg.norm(zfit - z[i], axis=1) / np.sqrt(zfit.shape[1])
        nn = np.lexsort((fit_ids, sd))[:30]
        local = afit[nn]
        low, high, pool = r2.local_candidates(local, prev[i])
        iqr = float(np.diff(np.quantile(local, [.25, .75]))[0])
        actions = np.array([obs[i], *sorted(pool)])
        matrix = with_action(np.repeat(z[i:i+1], len(actions), axis=0), actions, prep)
        pred = predict_families(matrix)
        eligible_count = 0
        for j, a in enumerate(actions):
            ad = np.abs(a - afit) / action_scale
            joint = np.hypot(sd, ad)
            nearest = np.lexsort((fit_ids, joint))[0]
            source = "observed" if j == 0 else pool[a]
            eligible = j > 0 and sd.min() <= state_cut and low-1e-10 <= a <= high+1e-10
            eligible_count += int(eligible)
            move = abs(a - prev[i])
            q = abs(pred[chosen][j] - 14.5)
            rows.append({**{key: meta[key] for key in KEY}, "candidate_id": j, "source": source,
                         "eligible": eligible, "reject_reason": "historical_reference" if j == 0 else
                         "state_support" if sd.min() > state_cut else "" if eligible else "action_band",
                         "action_mm": a, "a_prev_mm": prev[i], "a_obs_mm": obs[i],
                         "neighbor_ids": ",".join(map(str, fit_ids[nn])),
                         "local_q05": low, "local_q95": high, "local_iqr": iqr,
                         "state_nn_distance": sd.min(), "state_cutoff": state_cut,
                         "joint_distance": joint[nearest], "state_component": sd[nearest],
                         "action_component": ad[nearest], "joint_tail": joint[nearest] > joint_cut,
                         "joint_neighbor_id": fit_ids[nearest], "movement_mm": move,
                         "movement_observed_mm": abs(a-obs[i]), "movement_scaled": move / max(iqr, .01),
                         "Q": q, "score": q+.25*move/max(iqr, .01),
                         "sigma_U1": max(joint[nearest]/u1_scale, .05),
                         "prediction_kp": pred[chosen][j], "family": chosen,
                         **{name+"_kp": y[j] for name, y in pred.items()}})
        diag = {**{key: meta[key] for key in KEY}, "n_candidates": len(pool),
                "n_eligible": eligible_count, "local_iqr_mm": iqr, "candidate_span_mm": np.ptp(actions[1:])}
        for name, y in pred.items():
            span = np.ptp(y[1:])
            diag.update({name+"_range_kp": span, name+"_constant": span <= 1e-6,
                         name+"_near_constant": span <= .01})
        for lhs, rhs in itertools.combinations(FAMILIES, 2):
            ranks = [rankdata(np.abs(pred[name][1:] - 14.5)) for name in (lhs, rhs)]
            diag[f"spearman_{lhs}_{rhs}"] = np.corrcoef(ranks)[0, 1] if all(np.ptp(v) for v in ranks) else np.nan
        diagnostics.append(diag)
    scales = {"fold": int(part.fold.iloc[0]), "support_state_q95": state_cut, "support_joint_q95": joint_cut,
              "joint_fit_q90_floor": u1_scale, "action_fit_iqr_floor_mm": action_scale,
              "fit_windows": len(afit), "fit_batches": len(np.unique(fit_batches))}
    return pd.DataFrame(rows), pd.DataFrame(diagnostics), scales


def get_labels(frame, allowed_roles):
    assert set(frame.role.unique()) == set(allowed_roles)
    return frame.tablet_label_id.map(r2.read_allowed_labels(set(frame.tablet_label_id))).to_numpy()


def train(out):
    roles, machine = inputs()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    r2.save_json(out / "execution_protocol.json", {
        "base": r2.digest(r2.OUT / "protocol.json"), "roles": r2.digest(r2.OUT / "fold_roles.csv"),
        "scope": "D12; five folds and three seeds; U0/U1 only; same-source exploratory",
        "code": files_under(Path(__file__).parent, [Path(__file__), Path(__file__).with_name("summarize_stage23_d12.py")]),
        "python": platform.python_version(), "torch": str(torch.__version__), "sklearn": sklearn.__version__,
        "test_order": "checked training manifest + independent replay + checked calibration manifest before Test read",
        "analysis": {"bootstrap": "10000 paired Batch_ID draws, percentile 95% descriptive, seed 1203",
                     "H3 residual": "fold reference joint q95 high/low; overall and within-fold rank Spearman; equal-Batch bootstrap",
                     "H4": "same Test keys for all cells; same eligible candidate pool, same movement cost; report support layers",
                     "robust": "for each alpha and cell, argmin Q + interval halfwidth + .25*movement_scaled",
                     "missing": "include acceptance denominators, omit unavailable outcomes from estimates and report common subsets"},
        "u3_note": "Validation family spread q90 is a pending simplification versus Fit inner out-of-fold spread estimation"})
    selection, access, curve_record, inv_rows = [], [], [], []
    all_predictions, all_ensembles, all_candidates, all_diags, scales = [], [], [], [], []
    for fold in range(1, 6):
        part = ordered(roles, fold)
        z, x, prev, obs, prep = design(part, machine)
        fit, val = (part.role.eq(role).to_numpy() for role in ["fit", "validation"])
        allowed = part.loc[fit | val, KEY].copy()
        allowed["observed_kp"] = get_labels(allowed, ("fit", "validation"))
        yf = allowed.loc[allowed.role.eq("fit"), "observed_kp"].to_numpy()
        yv = allowed.loc[allowed.role.eq("validation"), "observed_kp"].to_numpy()
        groups = part.Batch_ID.to_numpy()[val]
        folder = out / f"fold_{fold}"
        folder.mkdir()
        joblib.dump(prep, folder / "preprocessing.joblib")
        allowed.to_csv(folder / "fit_validation_targets.csv", index=False)
        points, bundle = [], []
        for seed in SEEDS:
            torch.manual_seed(seed)
            seed_dir = folder / f"seed_{seed}"
            seed_dir.mkdir()
            trees = {}
            for name in ARMS:
                if name == "action_stage":
                    continue
                family = name.split("_")[0]
                estimator = r2.gate.tree_model(family, seed)
                if family == "rf":
                    estimator.set_params(n_jobs=1)
                trees[name] = estimator.fit(z[fit] if name.endswith("only") else x[fit], yf)
            student, mu, sigma, best, ran = r2.train_student(x[fit], yf, x[val], yv, groups, seed_dir)
            student.eval()
            joblib.dump(trees, seed_dir / "trees.joblib")
            torch.save({"state": student.state_dict(), "target_mean": mu, "target_std": sigma,
                        "best_epoch": best}, seed_dir / "action_stage.pt")
            pred = arm_predictions(trees, student, mu, sigma, x)
            points.append(pd.DataFrame(pred))
            bundle.append((trees, student, mu, sigma))
            checks, axes = r2.inference_checks(student, x[fit], mu, sigma, part.tablet_label_id.to_numpy()[fit])
            assert axes == {"feeder": [7, 5, 13], "blender": [7, 4, 13], "action": [7, 1]}
            assert all(r.get("exceedances", 0) == 0 for r in checks)
            inv_rows.extend(dict(fold=fold, seed=seed, **r) for r in checks)
            all_predictions.append(part[KEY].assign(seed=seed, **pred))
            curve_record.append({"fold": fold, "seed": seed, "student_best_epoch": best, "student_epochs": ran})
        ensemble = {name: np.stack([p[name].to_numpy() for p in points]).mean(axis=0) for name in ARMS}
        mae = {name: r2.batch_mae(yv, y[val], groups) for name, y in ensemble.items()}
        best = min(mae[name] for name in FAMILIES)
        chosen = next(name for name in FAMILIES if mae[name] <= best + .01)
        frozen = part[KEY].assign(**ensemble, prediction_kp=ensemble[chosen], family=chosen)
        all_ensembles.append(frozen)
        selection.extend({"fold": fold, "arm": name, "validation_batch_mae_kp": mae[name],
                          "family_selected": name == chosen, "gap_from_best_family_kp": mae[name]-best}
                         for name in ARMS)
        access.append({"fold": fold, "fit": int(fit.sum()), "validation": int(val.sum()), "calibration": 0, "test": 0})

        def predict_families(matrix):
            members = [arm_predictions(*b, matrix) for b in bundle]
            return {name: np.stack([m[name] for m in members]).mean(axis=0) for name in FAMILIES}

        cand, diag, scale = candidate_rows(part, z, prev, obs, prep, predict_families, chosen)
        observed = cand[cand.candidate_id.eq(0)].merge(frozen, on=KEY, suffixes=("_cand", "_point"),
                                                       validate="one_to_one")
        for name in FAMILIES:
            assert np.allclose(observed[name+"_kp"], observed[name], rtol=0, atol=1e-5)
        all_candidates.append(cand)
        all_diags.append(diag)
        scales.append(scale)
        print(f"Fold {fold} trained, validation choice {chosen}; held-out labels untouched.", flush=True)
    outputs = {"seed_predictions_blind": pd.concat(all_predictions), "predictions_blind": pd.concat(all_ensembles),
               "model_selection": pd.DataFrame(selection), "label_access_train": pd.DataFrame(access),
               "training_epochs": pd.DataFrame(curve_record), "inference_checks": pd.DataFrame(inv_rows),
               "candidates_blind": pd.concat(all_candidates), "candidate_diagnostics": pd.concat(all_diags),
               "fit_scales": pd.DataFrame(scales)}
    for name, table in outputs.items():
        table.to_csv(out / f"{name}.csv", index=False)
    r2.save_json(out / "trained.json", {"wall_seconds": time.perf_counter()-started,
                                      "files": files_under(out, (p for p in out.rglob("*") if p.is_file()))})


def read_verified(out, name):
    path = out / name
    info = read_json(path)
    verify(out, info["files"])
    return info


def verify_execution_code(out):
    planned = read_json(out / "execution_protocol.json")["code"]
    repair = out / "calibration_engineering_repair.json"
    if not repair.exists():
        verify(Path(__file__).parent, planned)
        return None
    record = read_json(repair)
    assert record["trained_hash"] == r2.digest(out / "trained.json")
    assert r2.digest(out / "runner_train_replay_frozen.py") == planned[Path(__file__).name]
    verify(Path(__file__).parent, {**planned, Path(__file__).name: record["repaired_runner_sha256"]})
    return r2.digest(repair)


def replay(out):
    read_verified(out, "trained.json")
    roles, machine = inputs()
    stored = pd.read_csv(out / "seed_predictions_blind.csv")
    selection = pd.read_csv(out / "model_selection.csv")
    records = []
    for fold in range(1, 6):
        part = ordered(roles, fold)
        folder = out / f"fold_{fold}"
        _, x, _, _, _ = design(part, machine, joblib.load(folder / "preprocessing.joblib"))
        val = part.role.eq("validation").to_numpy()
        truth = pd.read_csv(folder / "fit_validation_targets.csv").query("role=='validation'")
        assert np.array_equal(truth.tablet_label_id, part.tablet_label_id[val])
        family_points = []
        for seed in SEEDS:
            sub = folder / f"seed_{seed}"
            checkpoint = torch.load(sub / "action_stage.pt", weights_only=True)
            student = r2.ActionStageStudent(13, 5, 4)
            student.load_state_dict(checkpoint["state"])
            pred = arm_predictions(joblib.load(sub / "trees.joblib"), student, checkpoint["target_mean"],
                                   checkpoint["target_std"], x)
            ref = stored.query("fold==@fold and seed==@seed").reset_index(drop=True)
            assert np.array_equal(ref.tablet_label_id, part.tablet_label_id)
            curve = pd.read_csv(sub / "student_curve.csv")
            val_mae = r2.batch_mae(truth.observed_kp.to_numpy(), pred["action_stage"][val],
                                  truth.Batch_ID.to_numpy())
            assert checkpoint["best_epoch"] == int(curve.loc[curve.validation_batch_mae_kp.idxmin(), "epoch"])
            assert abs(val_mae-curve.validation_batch_mae_kp.min()) <= 1e-5
            for name, values in pred.items():
                delta = abs(values-ref[name].to_numpy())
                assert delta.max() <= 1e-5
                records.append({"fold": fold, "seed": seed, "arm": name, "rows": len(delta),
                                "max_abs_kp": delta.max(), "worst_id": part.tablet_label_id.iloc[delta.argmax()]})
            family_points.append(pred)
        for name in ARMS:
            ensemble = np.stack([p[name] for p in family_points]).mean(axis=0)
            metric = r2.batch_mae(truth.observed_kp.to_numpy(), ensemble[val], truth.Batch_ID.to_numpy())
            assert abs(metric-selection.query("fold==@fold and arm==@name").validation_batch_mae_kp.item()) <= 1e-5
    replay_file = out / "independent_replay.csv"
    pd.DataFrame(records).to_csv(replay_file, index=False)
    r2.save_json(out / "replayed.json", {"trained_hash": r2.digest(out / "trained.json"),
                                        "files": files_under(out, [replay_file])})


def calibration(out):
    read_verified(out, "trained.json")
    assert read_verified(out, "replayed.json")["trained_hash"] == r2.digest(out / "trained.json")
    repair = verify_execution_code(out)
    candidates = pd.read_csv(out / "candidates_blind.csv")
    obs = candidates.query("candidate_id==0 and role=='calibration'").copy()
    tables, thresholds, maxima = [], [], []
    for fold, part in obs.groupby("fold"):
        part = part.copy()
        part["observed_kp"] = get_labels(part, ("calibration",))
        part["abs_error_kp"] = abs(part.prediction_kp-part.observed_kp)
        assert part.Batch_ID.nunique() == 14
        for name in ("U0", "U1"):
            sigmas = np.ones(len(part)) if name == "U0" else part.sigma_U1.to_numpy()
            part["score_"+name] = part.abs_error_kp / sigmas
            max_scores = part.groupby("Batch_ID")["score_"+name].max().reset_index(name="max_score")
            maxima.append(max_scores.assign(fold=fold, scale=name))
            for alpha, mode in itertools.product((.10, .20), ("pooled", "batch_max")):
                # r2 groups a newly created Series. A positional array prevents index alignment.
                q, k, n, maximum, second = r2.conformal(part.abs_error_kp, sigmas, part.Batch_ID.to_numpy(),
                                                         alpha, mode=="batch_max")
                assert n == (14 if mode == "batch_max" else len(part))
                assert np.isfinite(q)
                thresholds.append(dict(fold=fold, scale=name, alpha=alpha, aggregation=mode,
                                       q=q, rank=k, n=n, maximum=maximum, second=second))
        tables.append(part)
    result = {"calibration_scores": pd.concat(tables), "thresholds": pd.DataFrame(thresholds),
              "calibration_batch_max": pd.concat(maxima)}
    for name, table in result.items():
        table.to_csv(out / f"{name}.csv", index=False)
    r2.save_json(out / "calibrated.json", {"trained_hash": r2.digest(out / "trained.json"),
                                          "replayed_hash": r2.digest(out / "replayed.json"),
                                          "calibration_engineering_repair_hash": repair,
                                          "calibration_label_rows": len(obs), "test_label_rows": 0,
                                          "files": files_under(out, [out / (n+".csv") for n in result])})


def selection_table(candidates):
    rows = []
    for key, part in candidates.groupby(KEY, sort=False):
        part = part.sort_values("candidate_id")
        observed = part.iloc[0]
        assert observed.source == "observed" and not observed.eligible
        records = part.assign(robust_smoke_score=part.score).to_dict("records")
        selected = r2.selections(records, int(observed.fold), int(observed.tablet_label_id))
        for name in STRATEGIES:
            row = selected[name]
            result = {"strategy": name, "available": row is not None,
                      "reason": "" if row else "state_support" if observed.state_nn_distance > observed.state_cutoff else
                      "hold_outside_band" if name == "Hold" else "empty_supported_pool"}
            if row is not None:
                result.update(candidate_id=row["candidate_id"], quality_improvement_kp=observed.Q-row["Q"],
                              delta_joint_distance=row["joint_distance"]-observed.joint_distance,
                              movement_mm=row["movement_mm"], movement_observed_mm=row["movement_observed_mm"],
                              objective_improvement_kp=observed.score-row["score"])
            rows.append(dict(zip(KEY, key), **result))
    result = pd.DataFrame(rows)
    available = result.pivot(index=KEY, columns="strategy", values="available")
    for name, arms in [("all_five_common", list(STRATEGIES)), ("search_common", [s for s in STRATEGIES if s!="Hold"])]:
        result = result.merge(available[arms].all(axis=1).rename(name).reset_index(), on=KEY, validate="many_to_one")
    return result


def test(out):
    read_verified(out, "trained.json")
    read_verified(out, "replayed.json")
    calibration_manifest = read_verified(out, "calibrated.json")
    assert calibration_manifest["trained_hash"] == r2.digest(out / "trained.json")
    assert calibration_manifest["replayed_hash"] == r2.digest(out / "replayed.json")
    assert calibration_manifest["calibration_engineering_repair_hash"] == verify_execution_code(out)
    candidates = pd.read_csv(out / "candidates_blind.csv").query("role=='test'").copy()
    obs = candidates.query("candidate_id==0").copy()
    assert len(obs) == 393 and obs.tablet_label_id.is_unique and obs.Batch_ID.nunique() == 67
    # Build all model-conditional outputs before the Test truth is materialized.
    strategies = selection_table(candidates)
    intervals, comparison = [], []
    for spec in pd.read_csv(out / "thresholds.csv").itertuples(index=False):
        p = candidates[candidates.fold.eq(spec.fold)].copy()
        p["scale"], p["aggregation"], p["alpha"] = spec.scale, spec.aggregation, spec.alpha
        p["sigma_eff"] = 1. if spec.scale == "U0" else p.sigma_U1
        p["half_width_kp"] = spec.q * p.sigma_eff
        p["lower_kp"] = p.prediction_kp - p.half_width_kp
        p["upper_kp"] = p.prediction_kp + p.half_width_kp
        p["width_kp"] = 2 * p.half_width_kp
        p["worst_quality_kp"] = np.maximum(abs(p.lower_kp-14.5), abs(p.upper_kp-14.5))
        p["robust_cost_kp"] = p.score + p.half_width_kp
        intervals.append(p)
        for key, rows in p.groupby(KEY, sort=False):
            eligible = rows[rows.eligible]
            rec = dict(zip(KEY,key), scale=spec.scale, aggregation=spec.aggregation,
                       alpha=spec.alpha, available=not eligible.empty,
                       reject_reason="" if not eligible.empty else
                       "state_support" if rows.state_nn_distance.iloc[0] > rows.state_cutoff.iloc[0] else "empty_supported_pool")
            if not eligible.empty:
                nominal = eligible.sort_values(["score", "movement_mm", "action_mm"]).iloc[0]
                robust = nominal if spec.scale == "U0" else eligible.sort_values(
                    ["robust_cost_kp", "movement_mm", "action_mm"]).iloc[0]
                rec.update(nominal_id=nominal.candidate_id, robust_id=robust.candidate_id,
                           changed=nominal.candidate_id != robust.candidate_id)
                for col in ("Q","score","robust_cost_kp","worst_quality_kp","half_width_kp","joint_distance","movement_mm"):
                    rec[col+"_nominal"] = nominal[col]
                    rec[col+"_robust"] = robust[col]
                    rec[col+"_delta"] = robust[col]-nominal[col]
                assert robust.robust_cost_kp <= nominal.robust_cost_kp + 1e-12
                assert rec["score_delta"] >= -1e-12
                if spec.scale == "U0":
                    assert rec["half_width_kp_delta"] == 0 and abs(rec["score_delta"]) < 1e-12
            comparison.append(rec)
    intervals = pd.concat(intervals, ignore_index=True)
    pre = {"h3_strategies": strategies, "candidate_intervals": intervals, "robust_comparison": pd.DataFrame(comparison)}
    for name, table in pre.items():
        table.to_csv(out / f"{name}.csv", index=False)
    r2.save_json(out / "test_pretruth.json", {"calibrated_hash": r2.digest(out / "calibrated.json"),
                                            "files": files_under(out, [out / (n+".csv") for n in pre])})
    obs["observed_kp"] = get_labels(obs, ("test",))
    obs["abs_error_kp"] = abs(obs.prediction_kp-obs.observed_kp)
    actual = intervals.query("candidate_id==0").merge(obs[KEY+["observed_kp","abs_error_kp"]], on=KEY, validate="many_to_one")
    actual["covered"] = actual.abs_error_kp <= actual.half_width_kp
    obs.to_csv(out / "test_observed.csv", index=False)
    actual.to_csv(out / "test_observed_intervals.csv", index=False)
    r2.save_json(out / "tested.json", {"pretruth_hash": r2.digest(out / "test_pretruth.json"),
                                      "test_label_rows": len(obs),
                                      "files": files_under(out,[out/"test_observed.csv",out/"test_observed_intervals.csv"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["train", "replay", "calibrate", "test"])
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(2)
    {"train": train, "replay": replay, "calibrate": calibration, "test": test}[args.phase](args.out.resolve())
