"""Final research-only stage-2 candidate framework for DatasetV5_60s.

The experiment puts HGB, RF, and the strict Action-Conditional Stage student on
the same fold-local state/action support.  Fit, early-stopping validation,
conformal calibration, and outer test batches are disjoint.  Candidate effects
remain model-conditional: this script does not estimate causal effects, policy
value, executable settings, CIO, MPC, or closed-loop control.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset_v5_60s"
OUT = ROOT / "save" / "analysis"
ACTION_PATH = ROOT / "analysis" / "evaluate_dataset_v5_60s_action_conditional_student.py"
sys.path.insert(0, str(ROOT))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


action = load_module("action_student_base", ACTION_PATH)
base, gate, structure = action.base, action.gate, action.structure


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seq_len", type=int, default=13)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--folds", default="")
    p.add_argument("--weak_weight", type=float, default=0.2)
    p.add_argument("--pseudo_weight", type=float, default=0.5)
    p.add_argument("--confidence_quantile", type=float, default=0.75)
    p.add_argument("--max_pseudo_windows", type=int, default=3000)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--local_neighbors", type=int, default=30)
    p.add_argument("--conformal_neighbors", type=int, default=20)
    p.add_argument("--quantiles", default="0.1,0.3,0.5,0.7,0.9")
    p.add_argument("--alpha", type=float, default=0.10)
    p.add_argument("--support_quantile", type=float, default=0.95)
    p.add_argument("--action_support_low", type=float, default=0.05)
    p.add_argument("--action_support_high", type=float, default=0.95)
    p.add_argument("--disagreement_quantile", type=float, default=0.90)
    p.add_argument("--uncertainty_quantile", type=float, default=0.90)
    p.add_argument("--move_weight", type=float, default=0.25)
    p.add_argument("--disagreement_weight", type=float, default=1.0)
    p.add_argument("--uncertainty_weight", type=float, default=0.5)
    p.add_argument("--result_tag", default="final_common_support")
    return p.parse_args()


def fit_transformer(x):
    imputer = SimpleImputer(keep_empty_features=True)
    scaler = StandardScaler()
    transformed = scaler.fit_transform(imputer.fit_transform(x))
    return imputer, scaler, transformed


def transform(imputer, scaler, x):
    return scaler.transform(imputer.transform(x))


def split_outer_train(indices, groups, seed, fold):
    """Disjoint fit/validation/calibration split by Batch_ID."""
    unique = np.unique(groups[indices]).copy()
    rng = np.random.default_rng(seed * 1009 + fold * 9173 + 17)
    rng.shuffle(unique)
    n = len(unique)
    n_cal = max(1, int(round(0.20 * n)))
    n_val = max(1, int(round(0.20 * n)))
    if n_cal + n_val >= n:
        n_cal = n_val = 1
    cal_groups = set(unique[:n_cal].tolist())
    val_groups = set(unique[n_cal:n_cal + n_val].tolist())
    fit_groups = set(unique[n_cal + n_val:].tolist())
    fit_idx = np.asarray([i for i in indices if groups[i] in fit_groups], dtype=int)
    val_idx = np.asarray([i for i in indices if groups[i] in val_groups], dtype=int)
    cal_idx = np.asarray([i for i in indices if groups[i] in cal_groups], dtype=int)
    if min(len(fit_idx), len(val_idx), len(cal_idx)) == 0:
        raise RuntimeError("Empty fit/validation/calibration split")
    return fit_idx, val_idx, cal_idx


def self_support_threshold(state, quantile):
    nn = NearestNeighbors(n_neighbors=min(2, len(state))).fit(state)
    dist = nn.kneighbors(state, return_distance=True)[0]
    values = dist[:, 1] if dist.shape[1] > 1 else dist[:, 0]
    return float(np.quantile(values, quantile))


def conformal_quantile(residuals, alpha):
    residuals = np.asarray(residuals, dtype=float)
    n = len(residuals)
    if n == 0:
        return np.nan
    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    try:
        return float(np.quantile(residuals, level, method="higher"))
    except TypeError:
        return float(np.quantile(residuals, level, interpolation="higher"))


def local_q(joint_cal, residuals, joint_candidates, neighbors, alpha, fallback):
    if len(joint_cal) == 0:
        return np.full(len(joint_candidates), fallback, dtype=float)
    k = min(max(2, neighbors), len(joint_cal))
    nn = NearestNeighbors(n_neighbors=k).fit(joint_cal)
    idx = nn.kneighbors(joint_candidates, return_distance=False)
    return np.asarray([conformal_quantile(residuals[row], alpha) for row in idx], dtype=float)


def direction_code(candidate_pred, observed_pred, tolerance=0.02):
    delta = np.asarray(candidate_pred) - float(observed_pred)
    return np.where(delta > tolerance, 1, np.where(delta < -tolerance, -1, 0)).astype(int)


def consensus_flags(hgb_dir, rf_dir, stage_dir):
    tree = (hgb_dir == rf_dir) & (hgb_dir != 0)
    stage_not_opposed = (stage_dir == hgb_dir) | (stage_dir == 0)
    return tree, tree & stage_not_opposed


def rejection_reason(support_ok, uncertainty_ok, disagreement_ok, consensus_ok):
    reasons = []
    if not support_ok:
        reasons.append("support")
    if not uncertainty_ok:
        reasons.append("uncertainty")
    if not disagreement_ok:
        reasons.append("disagreement")
    if not consensus_ok:
        reasons.append("consensus")
    return "accepted" if not reasons else "+".join(reasons)


def main():
    args = parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    selected_folds = {int(x) for x in args.folds.split(",") if x.strip()}
    candidate_quantiles = np.asarray([float(x) for x in args.quantiles.split(",") if x.strip()])

    stages = base.stage_features()
    stage1_width, stage2_width = len(stages["Stage1"]), len(stages["Stage2"])
    machine = pd.read_csv(DATA / "machine_60s_no_rtd.csv", low_memory=False).sort_values("row_idx").reset_index(drop=True)
    matched_raw = base.read_matched()
    weak_raw = base.read_weak({"entered_minus_0m", "entered_minus_5m", "entered_minus_10m", "entered_minus_15m", "entered_minus_30m"})
    matched, x_matched_full, stage_slices, stage_widths = base.build_windows(matched_raw, machine, stages, args.seq_len)
    weak, x_weak_full, _, _ = base.build_windows(weak_raw, machine, stages, args.seq_len)
    matched_mask = gate.same_batch_filter(matched, machine, args.seq_len)
    weak_mask = gate.same_batch_filter(weak, machine, args.seq_len)
    matched, x_matched_full = matched.loc[matched_mask].reset_index(drop=True), x_matched_full[matched_mask]
    weak, x_weak_full = weak.loc[weak_mask].reset_index(drop=True), x_weak_full[weak_mask]
    x_matched = action.strict_features(x_matched_full, stage_slices, stage_widths, args.seq_len)
    # Strictly earlier, same-window/same-batch t=-120 proxy.  This is emitted
    # only for the Stage-3 inverse-rationalization audit and is never a model input.
    x_matched_previous_action = gate.feature_variants(
        x_matched_full, stage_slices, stage_widths, args.seq_len,
        "fill_depth_lagged", "strict_pre_action",
    )[:, -1]
    x_weak = action.strict_features(x_weak_full, stage_slices, stage_widths, args.seq_len)
    y_matched = matched["Target_Hardness"].to_numpy(float) - 14.5
    y_weak = weak["Target_Hardness"].to_numpy(float) - 14.5
    groups = matched["Batch_ID"].to_numpy(int)

    prediction_rows, candidate_rows, selection_rows, fold_rows, io_candidate_rows = [], [], [], [], []
    outer = GroupKFold(n_splits=base.N_SPLITS)
    split_cache = list(outer.split(x_matched, y_matched, groups))

    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        for fold, (outer_train_idx, test_idx) in enumerate(split_cache, 1):
            if selected_folds and fold not in selected_folds:
                continue
            fit_idx, val_idx, cal_idx = split_outer_train(outer_train_idx, groups, seed, fold)
            fit_batches = set(matched.loc[fit_idx, "Batch_ID"].astype(int))
            heldout = set(matched.loc[np.concatenate([val_idx, cal_idx, test_idx]), "tablet_label_id"].astype(int))
            weak_idx = np.flatnonzero((
                weak["Batch_ID"].astype(int).isin(fit_batches)
                & ~weak["tablet_label_id"].astype(int).isin(heldout)
            ).to_numpy())
            fit_x = np.concatenate([x_matched[fit_idx], x_weak[weak_idx]])
            fit_y = np.concatenate([y_matched[fit_idx], y_weak[weak_idx]])
            fit_w = np.concatenate([np.ones(len(fit_idx)), np.full(len(weak_idx), args.weak_weight)])
            val_raw, cal_raw, test_raw = x_matched[val_idx], x_matched[cal_idx], x_matched[test_idx]
            val_y, cal_y, test_y = y_matched[val_idx], y_matched[cal_idx], y_matched[test_idx]

            tree_imputer, tree_scaler, tree_fit = fit_transformer(fit_x)
            tree_val = transform(tree_imputer, tree_scaler, val_raw)
            tree_cal = transform(tree_imputer, tree_scaler, cal_raw)
            tree_test = transform(tree_imputer, tree_scaler, test_raw)
            hgb = gate.tree_model("hgb", seed).fit(tree_fit, fit_y, sample_weight=fit_w)
            rf = gate.tree_model("rf", seed).fit(tree_fit, fit_y, sample_weight=fit_w)

            pseudo_full, _ = structure.build_unlabeled_anchor_windows(
                machine, stages, args.seq_len, fit_batches, seed * 100 + fold, args.max_pseudo_windows
            )
            pseudo_x = action.strict_features(pseudo_full, stage_slices, stage_widths, args.seq_len)
            tree_pseudo = transform(tree_imputer, tree_scaler, pseudo_x)
            hgb_pseudo, rf_pseudo = hgb.predict(tree_pseudo), rf.predict(tree_pseudo)
            pseudo_dis = np.abs(hgb_pseudo - rf_pseudo)
            keep = pseudo_dis <= np.quantile(pseudo_dis, args.confidence_quantile)
            pseudo_x = pseudo_x[keep]
            pseudo_y = 0.5 * (hgb_pseudo[keep] + rf_pseudo[keep])
            student_train_raw = np.concatenate([fit_x, pseudo_x])
            student_train_y = np.concatenate([fit_y, pseudo_y])
            student_train_w = np.concatenate([fit_w, np.full(len(pseudo_y), args.pseudo_weight)])
            student_imputer, student_scaler, student_train = fit_transformer(student_train_raw)
            student_val = transform(student_imputer, student_scaler, val_raw)
            student_cal = transform(student_imputer, student_scaler, cal_raw)
            student_test = transform(student_imputer, student_scaler, test_raw)
            train_y_std, val_y_std, target_mean, target_std = action.standardize_target(student_train_y, val_y)
            torch.manual_seed(seed * 100 + fold)
            stage_model = action.ActionStageStudent(args.seq_len, stage1_width, stage2_width)
            best_epoch = action.train_model(
                stage_model, student_train, train_y_std, student_train_w,
                student_val, val_y_std, args.epochs, args.patience,
            )

            model_preds = {
                "hgb": {"val": hgb.predict(tree_val), "cal": hgb.predict(tree_cal), "test": hgb.predict(tree_test)},
                "rf": {"val": rf.predict(tree_val), "cal": rf.predict(tree_cal), "test": rf.predict(tree_test)},
                "action_stage": {
                    "val": action.predict(stage_model, student_val) * target_std + target_mean,
                    "cal": action.predict(stage_model, student_cal) * target_std + target_mean,
                    "test": action.predict(stage_model, student_test) * target_std + target_mean,
                },
            }
            global_q = {}
            cal_residuals = {}
            for name, parts in model_preds.items():
                residual = np.abs(cal_y - parts["cal"])
                cal_residuals[name] = residual
                global_q[name] = conformal_quantile(residual, args.alpha)
                for split_name, indices, truth in (("cal", cal_idx, cal_y), ("test", test_idx, test_y)):
                    pred = parts[split_name]
                    for j, sample_i in enumerate(indices):
                        prediction_rows.append({
                            "seed": seed, "fold": fold, "split": split_name, "model": name,
                            "sample_id": int(sample_i), "Batch_ID": int(groups[sample_i]),
                            "y_deviation": float(truth[j]), "prediction": float(pred[j]),
                            "abs_error": float(abs(truth[j] - pred[j])), "global_conformal_q": global_q[name],
                            "global_interval_covers": bool(abs(truth[j] - pred[j]) <= global_q[name]),
                        })

            val_stack = np.column_stack([model_preds[n]["val"] for n in ("hgb", "rf", "action_stage")])
            val_spread = np.ptp(val_stack, axis=1)
            disagreement_limit = float(np.quantile(val_spread, args.disagreement_quantile))
            context_limit = self_support_threshold(tree_fit[:, :-1], args.support_quantile)
            fit_nn = NearestNeighbors(n_neighbors=min(args.local_neighbors, len(tree_fit))).fit(tree_fit[:, :-1])
            cal_joint = np.column_stack([tree_cal[:, :-1], tree_cal[:, -1]])
            # Compare candidate-local conformal widths with the same statistic on
            # held-out calibration observations, rather than with raw residuals.
            cal_local_widths = []
            for name in ("hgb", "rf", "action_stage"):
                cal_local_widths.append(local_q(
                    cal_joint, cal_residuals[name], cal_joint,
                    args.conformal_neighbors, args.alpha, global_q[name],
                ))
            cal_worst_local_q = np.maximum.reduce(cal_local_widths)
            uncertainty_limit = float(np.quantile(cal_worst_local_q, args.uncertainty_quantile))

            # Stage-3 handoff table.  Generate candidates independently under the
            # current fold's frozen surrogates for calibration and outer test.
            # Calibration actions may later fit theta without using calibration y;
            # test actions remain evaluation-only.  Multiple grids are emitted for
            # predeclared candidate-density sensitivity.  Observed and strictly
            # previous/no-change proxies are explicit candidates when supported.
            io_grids = {
                "q5": np.asarray([0.10, 0.30, 0.50, 0.70, 0.90]),
                "q9": np.linspace(0.10, 0.90, 9),
                "q19": np.linspace(0.05, 0.95, 19),
            }
            for io_split, io_idx, io_raw, io_tree, io_student in (
                ("cal", cal_idx, cal_raw, tree_cal, student_cal),
                ("test", test_idx, test_raw, tree_test, student_test),
            ):
                for io_local_i, io_sample_i in enumerate(io_idx):
                    io_dist, io_neighbor_idx = fit_nn.kneighbors(
                        io_tree[io_local_i:io_local_i + 1, :-1], return_distance=True
                    )
                    io_context_distance = float(io_dist[0, 0])
                    io_neighbor_idx = io_neighbor_idx[0]
                    io_local_actions = fit_x[io_neighbor_idx, -1]
                    io_low, io_high = np.quantile(
                        io_local_actions, [args.action_support_low, args.action_support_high]
                    )
                    io_observed = float(io_raw[io_local_i, -1])
                    io_previous = float(x_matched_previous_action[io_sample_i])
                    io_scale = max(float(np.subtract(*np.quantile(io_local_actions, [0.75, 0.25]))), 1e-6)
                    io_base = bool(
                        io_low <= io_observed <= io_high
                        and io_context_distance <= context_limit
                    )
                    for io_grid_name, io_quantiles in io_grids.items():
                        value_source = [(float(v), "local_quantile") for v in np.quantile(io_local_actions, io_quantiles)]
                        value_source.append((io_observed, "observed"))
                        if io_low <= io_previous <= io_high:
                            value_source.append((io_previous, "previous_no_change"))
                        # Deduplicate while preserving observed identity, then previous.
                        source_priority = {"observed": 0, "previous_no_change": 1, "local_quantile": 2}
                        dedup = {}
                        for value, source in value_source:
                            key = round(value, 10)
                            if key not in dedup or source_priority[source] < source_priority[dedup[key][1]]:
                                dedup[key] = (value, source)
                        value_source = sorted(dedup.values(), key=lambda z: z[0])
                        io_values = np.asarray([z[0] for z in value_source], dtype=float)
                        io_sources = [z[1] for z in value_source]
                        io_candidate_raw = np.repeat(io_raw[io_local_i:io_local_i + 1], len(io_values), axis=0)
                        io_candidate_raw[:, -1] = io_values
                        io_tree_candidate = transform(tree_imputer, tree_scaler, io_candidate_raw)
                        io_student_candidate = transform(student_imputer, student_scaler, io_candidate_raw)
                        io_curves = {
                            "hgb": hgb.predict(io_tree_candidate),
                            "rf": rf.predict(io_tree_candidate),
                            "action_stage": action.predict(stage_model, io_student_candidate) * target_std + target_mean,
                        }
                        io_joint = np.column_stack([io_tree_candidate[:, :-1], io_tree_candidate[:, -1]])
                        io_local_q = {
                            name: local_q(cal_joint, cal_residuals[name], io_joint,
                                          args.conformal_neighbors, args.alpha, global_q[name])
                            for name in io_curves
                        }
                        io_stack = np.column_stack([io_curves[n] for n in ("hgb", "rf", "action_stage")])
                        io_ensemble = io_stack.mean(axis=1)
                        io_spread = np.ptp(io_stack, axis=1)
                        io_worst_q = np.maximum.reduce([io_local_q[n] for n in io_curves])
                        for j, (value, source) in enumerate(value_source):
                            uncertainty_ok = bool(io_worst_q[j] <= uncertainty_limit)
                            disagreement_ok = bool(io_spread[j] <= disagreement_limit)
                            io_candidate_rows.append({
                                "seed": seed, "fold": fold, "split": io_split,
                                "sample_id": int(io_sample_i), "Batch_ID": int(groups[io_sample_i]),
                                "grid": io_grid_name, "candidate_source": source,
                                "candidate_fill_depth_proxy": float(value),
                                "observed_fill_depth_proxy": io_observed,
                                "previous_fill_depth_tminus120": io_previous,
                                "previous_in_local_support": bool(io_low <= io_previous <= io_high),
                                "local_action_iqr": io_scale,
                                "local_support_q05": float(io_low), "local_support_q95": float(io_high),
                                "context_distance": io_context_distance, "context_distance_limit": context_limit,
                                "base_support_pass": io_base,
                                "hgb_prediction": float(io_curves["hgb"][j]),
                                "rf_prediction": float(io_curves["rf"][j]),
                                "action_stage_prediction": float(io_curves["action_stage"][j]),
                                "ensemble_prediction": float(io_ensemble[j]),
                                "model_spread": float(io_spread[j]),
                                "worst_local_q": float(io_worst_q[j]),
                                "uncertainty_limit": uncertainty_limit,
                                "uncertainty_pass": uncertainty_ok,
                                "disagreement_limit": disagreement_limit,
                                "disagreement_pass": disagreement_ok,
                                "strict_gate_pass": bool(io_base and uncertainty_ok and disagreement_ok),
                            })

            fold_candidate_rows = []
            for local_i, sample_i in enumerate(test_idx):
                context_dist, neighbor_idx = fit_nn.kneighbors(
                    tree_test[local_i:local_i + 1, :-1], return_distance=True
                )
                context_distance = float(context_dist[0, 0])
                neighbor_idx = neighbor_idx[0]
                local_actions_raw = fit_x[neighbor_idx, -1]
                candidates = np.unique(np.quantile(local_actions_raw, candidate_quantiles))
                support_low, support_high = np.quantile(
                    local_actions_raw, [args.action_support_low, args.action_support_high]
                )
                observed = float(test_raw[local_i, -1])
                move_scale = max(float(np.subtract(*np.quantile(local_actions_raw, [0.75, 0.25]))), 1e-6)
                candidate_raw = np.repeat(test_raw[local_i:local_i + 1], len(candidates), axis=0)
                candidate_raw[:, -1] = candidates
                tree_candidate = transform(tree_imputer, tree_scaler, candidate_raw)
                student_candidate = transform(student_imputer, student_scaler, candidate_raw)
                curves = {
                    "hgb": hgb.predict(tree_candidate),
                    "rf": rf.predict(tree_candidate),
                    "action_stage": action.predict(stage_model, student_candidate) * target_std + target_mean,
                }
                observed_pred = {name: model_preds[name]["test"][local_i] for name in curves}
                joint_candidate = np.column_stack([tree_candidate[:, :-1], tree_candidate[:, -1]])
                local_uncertainty = {
                    name: local_q(
                        cal_joint, cal_residuals[name], joint_candidate,
                        args.conformal_neighbors, args.alpha, global_q[name],
                    ) for name in curves
                }
                ensemble = np.mean(np.column_stack([curves[n] for n in curves]), axis=1)
                spread = np.ptp(np.column_stack([curves[n] for n in curves]), axis=1)
                worst_uncertainty = np.maximum.reduce([local_uncertainty[n] for n in curves])
                hgb_dir = direction_code(curves["hgb"], observed_pred["hgb"])
                rf_dir = direction_code(curves["rf"], observed_pred["rf"])
                stage_dir = direction_code(curves["action_stage"], observed_pred["action_stage"])
                tree_consensus, three_consensus = consensus_flags(hgb_dir, rf_dir, stage_dir)
                support_base = bool(
                    len(candidates) >= 2
                    and support_low <= observed <= support_high
                    and context_distance <= context_limit
                )
                for k, candidate in enumerate(candidates):
                    row = {
                        "seed": seed, "fold": fold, "sample_id": int(sample_i), "Batch_ID": int(groups[sample_i]),
                        "candidate_index": k, "candidate_fill_depth_proxy": float(candidate),
                        "observed_fill_depth_proxy": observed, "candidate_delta": float(candidate - observed),
                        "candidate_count": int(len(candidates)), "local_neighbor_count": int(len(neighbor_idx)),
                        "local_support_q05": float(support_low), "local_support_q95": float(support_high),
                        "observed_in_local_support": bool(support_low <= observed <= support_high),
                        "context_distance": context_distance, "context_distance_limit": context_limit,
                        "context_in_support": bool(context_distance <= context_limit), "base_support_pass": support_base,
                        "hgb_prediction": float(curves["hgb"][k]), "rf_prediction": float(curves["rf"][k]),
                        "action_stage_prediction": float(curves["action_stage"][k]),
                        "ensemble_prediction": float(ensemble[k]), "model_spread": float(spread[k]),
                        "disagreement_limit": disagreement_limit,
                        "hgb_local_q": float(local_uncertainty["hgb"][k]),
                        "rf_local_q": float(local_uncertainty["rf"][k]),
                        "action_stage_local_q": float(local_uncertainty["action_stage"][k]),
                        "worst_local_q": float(worst_uncertainty[k]), "uncertainty_limit": uncertainty_limit,
                        "hgb_direction": int(hgb_dir[k]), "rf_direction": int(rf_dir[k]),
                        "action_stage_direction": int(stage_dir[k]),
                        "tree_direction_consensus": bool(tree_consensus[k]),
                        "three_model_direction_consensus": bool(three_consensus[k]),
                        "nominal_error": float(abs(ensemble[k])),
                        "worst_case_error": float(max(abs(curves[n][k]) + local_uncertainty[n][k] for n in curves)),
                        "move_scaled": float(abs(candidate - observed) / move_scale),
                        "observed_hardness_deviation_diagnostic_only": float(test_y[local_i]),
                    }
                    row["disagreement_pass"] = bool(row["model_spread"] <= disagreement_limit)
                    row["uncertainty_pass"] = bool(row["worst_local_q"] <= uncertainty_limit)
                    row["strict_candidate_pass"] = bool(
                        support_base and row["disagreement_pass"] and row["uncertainty_pass"]
                        and row["three_model_direction_consensus"]
                    )
                    fold_candidate_rows.append(row)
                    candidate_rows.append(row)

                sample_candidates = pd.DataFrame(fold_candidate_rows)
                sample_candidates = sample_candidates[
                    (sample_candidates["sample_id"] == int(sample_i))
                    & (sample_candidates["seed"] == seed)
                    & (sample_candidates["fold"] == fold)
                ].copy()
                observed_ensemble = float(np.mean([observed_pred[n] for n in curves]))
                rng = np.random.default_rng(seed * 100000 + fold * 1000 + int(sample_i))
                scores = {
                    "random_local": rng.random(len(sample_candidates)),
                    "ensemble_greedy": sample_candidates["nominal_error"].to_numpy(),
                    "risk_regularized": (
                        sample_candidates["nominal_error"].to_numpy()
                        + args.disagreement_weight * sample_candidates["model_spread"].to_numpy()
                        + args.uncertainty_weight * sample_candidates["worst_local_q"].to_numpy()
                        + args.move_weight * sample_candidates["move_scaled"].to_numpy()
                    ),
                    "uncertainty_worst_case": sample_candidates["worst_case_error"].to_numpy(),
                }
                for strategy in ("observed_proxy", "random_local", "ensemble_greedy", "risk_regularized", "uncertainty_worst_case", "consensus_only"):
                    if strategy == "observed_proxy":
                        selected = None
                        selected_value = observed
                        selected_pred = observed_ensemble
                        support_ok = support_base
                        uncertainty_ok = bool(max(global_q.values()) <= uncertainty_limit)
                        observed_spread = float(np.ptp([observed_pred[n] for n in curves]))
                        disagreement_ok = bool(observed_spread <= disagreement_limit)
                        consensus_ok = True
                        selected_spread = observed_spread
                        selected_uncertainty = float(max(global_q.values()))
                    else:
                        eligible = np.ones(len(sample_candidates), dtype=bool)
                        score_name = strategy
                        if strategy == "consensus_only":
                            score_name = "uncertainty_worst_case"
                            eligible = sample_candidates["three_model_direction_consensus"].to_numpy(bool)
                        eligible &= sample_candidates["base_support_pass"].to_numpy(bool)
                        if not np.any(eligible):
                            selected = None
                            selected_value = np.nan
                            selected_pred = np.nan
                            support_ok = support_base
                            uncertainty_ok = disagreement_ok = consensus_ok = False
                            selected_spread = selected_uncertainty = np.nan
                        else:
                            idx = np.flatnonzero(eligible)[np.argmin(scores[score_name][eligible])]
                            selected = sample_candidates.iloc[int(idx)]
                            selected_value = float(selected["candidate_fill_depth_proxy"])
                            selected_pred = float(selected["ensemble_prediction"])
                            support_ok = bool(selected["base_support_pass"])
                            uncertainty_ok = bool(selected["uncertainty_pass"])
                            disagreement_ok = bool(selected["disagreement_pass"])
                            consensus_ok = bool(selected["three_model_direction_consensus"])
                            selected_spread = float(selected["model_spread"])
                            selected_uncertainty = float(selected["worst_local_q"])
                    accepted = bool(support_ok and uncertainty_ok and disagreement_ok and consensus_ok)
                    selection_rows.append({
                        "seed": seed, "fold": fold, "sample_id": int(sample_i), "Batch_ID": int(groups[sample_i]),
                        "strategy": strategy, "research_only_accept": accepted,
                        "rejection_reason": rejection_reason(support_ok, uncertainty_ok, disagreement_ok, consensus_ok),
                        "observed_fill_depth_proxy": observed, "selected_fill_depth_proxy": selected_value,
                        "selected_proxy_delta": float(selected_value - observed) if np.isfinite(selected_value) else np.nan,
                        "observed_ensemble_deviation": observed_ensemble,
                        "selected_ensemble_deviation": selected_pred,
                        "observed_nominal_error": abs(observed_ensemble),
                        "selected_nominal_error": abs(selected_pred) if np.isfinite(selected_pred) else np.nan,
                        "model_implied_error_difference_vs_observed": (
                            abs(selected_pred) - abs(observed_ensemble) if np.isfinite(selected_pred) else np.nan
                        ),
                        "selected_model_spread": selected_spread,
                        "selected_worst_local_q": selected_uncertainty,
                        "support_pass": support_ok, "uncertainty_pass": uncertainty_ok,
                        "disagreement_pass": disagreement_ok, "three_model_consensus_pass": consensus_ok,
                        "candidate_count": int(len(candidates)), "context_distance": context_distance,
                        "observed_hardness_deviation_diagnostic_only": float(test_y[local_i]),
                    })

            for name in model_preds:
                fold_rows.append({
                    "seed": seed, "fold": fold, "model": name,
                    "test_mae": mean_absolute_error(test_y, model_preds[name]["test"]),
                    "test_r2": r2_score(test_y, model_preds[name]["test"]),
                    "calibration_coverage": float(np.mean(np.abs(cal_y - model_preds[name]["cal"]) <= global_q[name])),
                    "test_observed_action_coverage": float(np.mean(np.abs(test_y - model_preds[name]["test"]) <= global_q[name])),
                    "global_conformal_q": global_q[name], "best_epoch": best_epoch if name == "action_stage" else 0,
                    "n_fit_matched": len(fit_idx), "n_fit_weak": len(weak_idx), "n_validation": len(val_idx),
                    "n_calibration": len(cal_idx), "n_test": len(test_idx), "n_pseudo": len(pseudo_y),
                    "disagreement_limit": disagreement_limit, "uncertainty_limit": uncertainty_limit,
                })
            print(f"seed={seed} fold={fold} test={len(test_idx)} cal={len(cal_idx)} epoch={best_epoch}")

    predictions = pd.DataFrame(prediction_rows)
    candidates = pd.DataFrame(candidate_rows)
    selections = pd.DataFrame(selection_rows)
    folds = pd.DataFrame(fold_rows)
    accepted = selections[selections["research_only_accept"]].copy()
    summary = selections.groupby("strategy").agg(
        possible_rows=("strategy", "size"), accepted_rows=("research_only_accept", "sum"),
        mean_selected_nominal_error=("selected_nominal_error", "mean"),
        mean_model_implied_difference=("model_implied_error_difference_vs_observed", "mean"),
        mean_abs_proxy_delta=("selected_proxy_delta", lambda s: float(np.nanmean(np.abs(s)))),
        mean_model_spread=("selected_model_spread", "mean"), mean_worst_local_q=("selected_worst_local_q", "mean"),
    ).reset_index()
    summary["acceptance_rate"] = summary["accepted_rows"] / summary["possible_rows"]
    accepted_summary = accepted.groupby("strategy").agg(
        accepted_mean_selected_nominal_error=("selected_nominal_error", "mean"),
        accepted_mean_model_implied_difference=("model_implied_error_difference_vs_observed", "mean"),
        accepted_mean_abs_proxy_delta=("selected_proxy_delta", lambda s: float(np.mean(np.abs(s)))),
        accepted_mean_model_spread=("selected_model_spread", "mean"),
        accepted_mean_worst_local_q=("selected_worst_local_q", "mean"),
    ).reset_index()
    summary = summary.merge(accepted_summary, on="strategy", how="left")
    model_summary = folds.groupby("model").agg(
        runs=("fold", "size"), test_mae_mean=("test_mae", "mean"), test_mae_std=("test_mae", "std"),
        test_r2_mean=("test_r2", "mean"), observed_action_coverage_mean=("test_observed_action_coverage", "mean"),
        conformal_q_mean=("global_conformal_q", "mean"),
    ).reset_index()
    rejection_summary = selections.groupby(["strategy", "rejection_reason"]).size().rename("rows").reset_index()

    stem = OUT / f"dataset_v5_60s_final_candidate_{args.result_tag}"
    predictions.to_csv(f"{stem}_predictions.csv", index=False)
    candidates.to_csv(f"{stem}_candidates.csv", index=False)
    selections.to_csv(f"{stem}_selections.csv", index=False)
    folds.to_csv(f"{stem}_folds.csv", index=False)
    summary.to_csv(f"{stem}_strategy_summary.csv", index=False)
    model_summary.to_csv(f"{stem}_model_summary.csv", index=False)
    rejection_summary.to_csv(f"{stem}_rejection_summary.csv", index=False)
    pd.DataFrame(io_candidate_rows).to_csv(f"{stem}_stage3_handoff_candidates.csv", index=False)
    protocol = {
        "dataset": "dataset_v5_60s; strictly same-batch matched labels",
        "outer_evaluation": "GroupKFold(Batch_ID), 5 folds x requested seeds",
        "inner_partition": "disjoint fit/validation/calibration batches; validation only for neural early stopping; calibration only for conformal residuals",
        "state": "Stage1/Stage2 histories only",
        "action_proxy": "single Fill Depth t=-60s historical proxy through a separate port; not a confirmed command/setpoint",
        "models": ["HGB", "RF", "Action-Conditional Stage student"],
        "candidate_support": "fit-only nearest-state local observed actions, quantile candidates; observed action must lie in local q05-q95 and context inside fit q95",
        "conformal": "finite-sample split-conformal marginal intervals on observed calibration actions; candidate-local kNN residual widths are uncertainty indicators, not counterfactual coverage guarantees",
        "reject": "support, candidate-local uncertainty, three-model spread, and direction-consensus gates",
        "claim_boundary": "research-only model-conditional candidate ranking; no causal effect, policy value, optimal setting, executable recommendation, CIO, MPC, or control claim",
        "parameters": vars(args),
        "stage3_handoff": "calibration and test candidates under each fold's same frozen surrogates; q5/q9/q19 plus observed and supported previous/no-change; calibration actions may fit theta without calibration y",
    }
    Path(f"{stem}_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nMODEL SUMMARY\n", model_summary.round(4).to_string(index=False))
    print("\nSTRATEGY SUMMARY\n", summary.round(4).to_string(index=False))
    print("\nREJECTIONS\n", rejection_summary.to_string(index=False))


if __name__ == "__main__":
    main()
