"""Event-based Fill Depth qualification using frozen fold-local surrogates.

The decision unit is a balanced pair of a Fill change event and a same-batch
hold opportunity.  Context uses the same Stage1/Stage2 information boundary as
the action-conditional surrogate.  Candidate deltas come only from fit-batch
historical changes.  This is an identifiability audit, not causal policy value,
an executable command, or CIO.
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
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset_v5_60s"
OUT = ROOT / "save" / "analysis"
FINAL_PATH = ROOT / "analysis" / "evaluate_dataset_v5_60s_final_candidate_framework.py"
sys.path.insert(0, str(ROOT))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


final = load_module("final_candidate_base", FINAL_PATH)
action, base, gate, structure = final.action, final.base, final.gate, final.structure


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
    p.add_argument("--quality_neighbors", type=int, default=30)
    p.add_argument("--event_neighbors", type=int, default=15)
    p.add_argument("--support_quantile", type=float, default=0.95)
    p.add_argument("--result_tag", default="formal")
    return p.parse_args()


SPECS = {
    "clean_0p02": {"threshold": .02, "exclude_events": True},
    "clean_0p05": {"threshold": .05, "exclude_events": True},
    "clean_0p10": {"threshold": .10, "exclude_events": True},
    "base_0p05": {"threshold": .05, "exclude_events": False},
}


def bad_time_mask(machine):
    bad = np.zeros(len(machine), dtype=bool)
    log = pd.read_csv(DATA / "logbook_events_v5.csv", low_memory=False)
    log["TimeStamp"] = pd.to_datetime(log["TimeStamp"])
    pattern = r"(?i)stop|pause|restart|alarm|refill|error|failure|empty|clean"
    times = list(log.loc[log["event_text"].astype(str).str.contains(pattern, regex=True, na=False), "TimeStamp"])
    drum = pd.read_csv(DATA / "event_drum_change_v5.csv", low_memory=False)
    times += list(pd.to_datetime(drum["refill_time"], errors="coerce").dropna())
    for t in times:
        bad |= (machine["TimeStamp"].sub(t).abs() <= pd.Timedelta("5min")).to_numpy()
    return bad


def valid_window_mask(machine, seq_len):
    # For action at row i, pseudo-anchor row is i+1. Stage1 begins at i-14
    # under the frozen 180/60/60 RTD and seq_len=13.
    result = np.zeros(len(machine), dtype=bool)
    back = seq_len + 1
    batches = pd.to_numeric(machine["Batch_ID"], errors="coerce")
    for i in range(back, len(machine)):
        window = batches.iloc[i - back:i + 1]
        result[i] = len(window) == back + 1 and window.notna().all() and window.nunique() == 1
    return result


def build_spec_records(machine, spec_name, threshold, exclude_events, seq_len, allowed_batches):
    fill = machine["Compression cycle fill depth_p"].to_numpy(float)
    delta = np.r_[np.nan, np.diff(fill)]
    active = (
        machine["Main compression force_p"].to_numpy(float) > 5
    ) & (
        fill > 1
    ) & (
        machine["Filling Shoe M20M13 speed_p"].to_numpy(float) > 0
    )
    same = machine["Batch_ID"].eq(machine["Batch_ID"].shift()).to_numpy()
    valid = active & np.r_[False, active[:-1]] & same & valid_window_mask(machine, seq_len)
    valid &= machine["Batch_ID"].isin(allowed_batches).to_numpy()
    if exclude_events:
        valid &= ~bad_time_mask(machine)

    events = valid & (np.abs(delta) > threshold)
    holds = valid & (np.abs(delta) <= .005)
    # Hold controls must be at least five minutes away from any qualifying change.
    near_event = np.zeros(len(machine), dtype=bool)
    for batch_id, group in machine.groupby("Batch_ID", sort=False):
        idx = group.index.to_numpy()
        local = pd.Series(events[idx].astype(int)).rolling(11, center=True, min_periods=1).max().to_numpy(bool)
        near_event[idx] = local
    holds &= ~near_event

    pairs = []
    used_holds = set()
    for batch_id in sorted(machine.loc[events, "Batch_ID"].astype(int).unique()):
        event_idx = np.flatnonzero(events & machine["Batch_ID"].eq(batch_id).to_numpy())
        hold_idx = np.flatnonzero(holds & machine["Batch_ID"].eq(batch_id).to_numpy())
        for event_i in event_idx:
            available = np.asarray([x for x in hold_idx if x not in used_holds], dtype=int)
            if len(available) == 0:
                continue
            hold_i = int(available[np.argmin(np.abs(available - event_i))])
            used_holds.add(hold_i)
            pairs.append((int(event_i), "change"))
            pairs.append((hold_i, "hold"))

    decisions = []
    for decision_id, (i, decision_type) in enumerate(pairs):
        decisions.append({
            "spec": spec_name, "decision_id": decision_id, "machine_index": i,
            "row_idx": i + 1, "Batch_ID": int(machine.loc[i, "Batch_ID"]),
            "event_time": machine.loc[i, "TimeStamp"], "decision_type": decision_type,
            "previous_fill": float(fill[i - 1]), "observed_fill": float(fill[i]),
            "observed_delta": float(delta[i]),
        })
    event_library = pd.DataFrame({
        "spec": spec_name,
        "library_id": np.arange(int(events.sum())),
        "machine_index": np.flatnonzero(events),
    })
    if len(event_library):
        event_library["row_idx"] = event_library["machine_index"] + 1
        event_library["Batch_ID"] = machine.loc[event_library["machine_index"], "Batch_ID"].to_numpy(int)
        event_library["event_time"] = machine.loc[event_library["machine_index"], "TimeStamp"].to_numpy()
        event_library["previous_fill"] = fill[event_library["machine_index"].to_numpy() - 1]
        event_library["observed_fill"] = fill[event_library["machine_index"].to_numpy()]
        event_library["observed_delta"] = delta[event_library["machine_index"].to_numpy()]
    return pd.DataFrame(decisions), event_library


def attach_features(meta, machine, stages, seq_len, id_col):
    if len(meta) == 0:
        return meta, np.empty((0, 0))
    labels = meta.copy()
    labels["Target_Hardness"] = 0.0
    labels["tablet_label_id"] = labels[id_col]
    built, full, stage_slices, stage_widths = base.build_windows(labels, machine, stages, seq_len)
    if len(built) != len(meta):
        raise RuntimeError(f"Event window loss: {len(meta)} -> {len(built)}")
    strict = action.strict_features(full, stage_slices, stage_widths, seq_len)
    return built.drop(columns=["Target_Hardness", "tablet_label_id"]), strict


def candidate_predictions(model_pack, raw):
    tree = final.transform(model_pack["tree_imputer"], model_pack["tree_scaler"], raw)
    student = final.transform(model_pack["student_imputer"], model_pack["student_scaler"], raw)
    curves = {
        "hgb": model_pack["hgb"].predict(tree),
        "rf": model_pack["rf"].predict(tree),
        "action_stage": action.predict(model_pack["stage_model"], student) * model_pack["target_std"] + model_pack["target_mean"],
    }
    return tree, curves


def main():
    args = parse_args()
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    selected_folds = {int(x) for x in args.folds.split(",") if x.strip()}
    stages = base.stage_features()
    stage1_width, stage2_width = len(stages["Stage1"]), len(stages["Stage2"])
    machine = pd.read_csv(DATA / "machine_60s_no_rtd.csv", low_memory=False).sort_values("row_idx").reset_index(drop=True)
    machine["TimeStamp"] = pd.to_datetime(machine["TimeStamp"])
    matched_raw = base.read_matched()
    weak_raw = base.read_weak({"entered_minus_0m", "entered_minus_5m", "entered_minus_10m", "entered_minus_15m", "entered_minus_30m"})
    matched, x_matched_full, stage_slices, stage_widths = base.build_windows(matched_raw, machine, stages, args.seq_len)
    weak, x_weak_full, _, _ = base.build_windows(weak_raw, machine, stages, args.seq_len)
    matched_mask = gate.same_batch_filter(matched, machine, args.seq_len)
    weak_mask = gate.same_batch_filter(weak, machine, args.seq_len)
    matched, x_matched_full = matched.loc[matched_mask].reset_index(drop=True), x_matched_full[matched_mask]
    weak, x_weak_full = weak.loc[weak_mask].reset_index(drop=True), x_weak_full[weak_mask]
    x_matched = action.strict_features(x_matched_full, stage_slices, stage_widths, args.seq_len)
    x_weak = action.strict_features(x_weak_full, stage_slices, stage_widths, args.seq_len)
    y_matched = matched["Target_Hardness"].to_numpy(float) - 14.5
    y_weak = weak["Target_Hardness"].to_numpy(float) - 14.5
    groups = matched["Batch_ID"].to_numpy(int)
    allowed_batches = set(groups.tolist())

    spec_data = {}
    for name, cfg in SPECS.items():
        decisions, library = build_spec_records(machine, name, cfg["threshold"], cfg["exclude_events"], args.seq_len, allowed_batches)
        decisions, decision_x = attach_features(decisions, machine, stages, args.seq_len, "decision_id")
        library, library_x = attach_features(library, machine, stages, args.seq_len, "library_id")
        spec_data[name] = (decisions, decision_x, library, library_x)

    outer = GroupKFold(n_splits=base.N_SPLITS)
    split_cache = list(outer.split(x_matched, y_matched, groups))
    candidate_rows, fold_rows = [], []
    for seed in seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        for fold, (outer_train_idx, test_idx) in enumerate(split_cache, 1):
            if selected_folds and fold not in selected_folds:
                continue
            fit_idx, val_idx, cal_idx = final.split_outer_train(outer_train_idx, groups, seed, fold)
            fit_batches = set(matched.loc[fit_idx, "Batch_ID"].astype(int))
            val_batches = set(matched.loc[val_idx, "Batch_ID"].astype(int))
            cal_batches = set(matched.loc[cal_idx, "Batch_ID"].astype(int))
            test_batches = set(matched.loc[test_idx, "Batch_ID"].astype(int))
            if any(a & b for i, a in enumerate([fit_batches, val_batches, cal_batches, test_batches]) for b in [fit_batches, val_batches, cal_batches, test_batches][i + 1:]):
                raise RuntimeError("Batch overlap")

            heldout = set(matched.loc[np.concatenate([val_idx, cal_idx, test_idx]), "tablet_label_id"].astype(int))
            weak_idx = np.flatnonzero((
                weak["Batch_ID"].astype(int).isin(fit_batches)
                & ~weak["tablet_label_id"].astype(int).isin(heldout)
            ).to_numpy())
            fit_x = np.concatenate([x_matched[fit_idx], x_weak[weak_idx]])
            fit_y = np.concatenate([y_matched[fit_idx], y_weak[weak_idx]])
            fit_w = np.concatenate([np.ones(len(fit_idx)), np.full(len(weak_idx), args.weak_weight)])
            val_raw, val_y = x_matched[val_idx], y_matched[val_idx]

            tree_imputer, tree_scaler, tree_fit = final.fit_transformer(fit_x)
            tree_val = final.transform(tree_imputer, tree_scaler, val_raw)
            hgb = gate.tree_model("hgb", seed).fit(tree_fit, fit_y, sample_weight=fit_w)
            rf = gate.tree_model("rf", seed).fit(tree_fit, fit_y, sample_weight=fit_w)
            pseudo_full, _ = structure.build_unlabeled_anchor_windows(
                machine, stages, args.seq_len, fit_batches, seed * 100 + fold, args.max_pseudo_windows
            )
            pseudo_x = action.strict_features(pseudo_full, stage_slices, stage_widths, args.seq_len)
            tree_pseudo = final.transform(tree_imputer, tree_scaler, pseudo_x)
            hgb_pseudo, rf_pseudo = hgb.predict(tree_pseudo), rf.predict(tree_pseudo)
            keep = np.abs(hgb_pseudo - rf_pseudo) <= np.quantile(np.abs(hgb_pseudo - rf_pseudo), args.confidence_quantile)
            pseudo_x, pseudo_y = pseudo_x[keep], .5 * (hgb_pseudo[keep] + rf_pseudo[keep])
            student_train_raw = np.concatenate([fit_x, pseudo_x])
            student_train_y = np.concatenate([fit_y, pseudo_y])
            student_train_w = np.concatenate([fit_w, np.full(len(pseudo_y), args.pseudo_weight)])
            student_imputer, student_scaler, student_train = final.fit_transformer(student_train_raw)
            student_val = final.transform(student_imputer, student_scaler, val_raw)
            train_y_std, val_y_std, target_mean, target_std = action.standardize_target(student_train_y, val_y)
            torch.manual_seed(seed * 100 + fold)
            stage_model = action.ActionStageStudent(args.seq_len, stage1_width, stage2_width)
            best_epoch = action.train_model(
                stage_model, student_train, train_y_std, student_train_w,
                student_val, val_y_std, args.epochs, args.patience,
            )
            pack = {
                "tree_imputer": tree_imputer, "tree_scaler": tree_scaler,
                "student_imputer": student_imputer, "student_scaler": student_scaler,
                "hgb": hgb, "rf": rf, "stage_model": stage_model,
                "target_mean": target_mean, "target_std": target_std,
            }
            context_limit = final.self_support_threshold(tree_fit[:, :-1], args.support_quantile)
            quality_nn = NearestNeighbors(n_neighbors=min(args.quality_neighbors, len(tree_fit))).fit(tree_fit[:, :-1])

            for spec_name, (decisions, decision_x, library, library_x) in spec_data.items():
                lib_mask = library["Batch_ID"].astype(int).isin(fit_batches).to_numpy()
                if lib_mask.sum() < 5:
                    continue
                lib_meta, lib_raw = library.loc[lib_mask].reset_index(drop=True), library_x[lib_mask]
                lib_tree = final.transform(tree_imputer, tree_scaler, lib_raw)
                event_nn = NearestNeighbors(n_neighbors=min(args.event_neighbors, len(lib_tree))).fit(lib_tree[:, :-1])
                for split_name, split_batches in (("cal", cal_batches), ("test", test_batches)):
                    dec_mask = decisions["Batch_ID"].astype(int).isin(split_batches).to_numpy()
                    dec_meta, dec_raw = decisions.loc[dec_mask].reset_index(drop=True), decision_x[dec_mask]
                    if len(dec_meta) == 0:
                        continue
                    dec_tree = final.transform(tree_imputer, tree_scaler, dec_raw)
                    for j, row in dec_meta.iterrows():
                        quality_dist, quality_idx = quality_nn.kneighbors(dec_tree[j:j + 1, :-1], return_distance=True)
                        quality_idx = quality_idx[0]
                        local_abs = fit_x[quality_idx, -1]
                        abs_low, abs_high = np.quantile(local_abs, [.05, .95])
                        context_distance = float(quality_dist[0, 0])
                        _, event_idx = event_nn.kneighbors(dec_tree[j:j + 1, :-1], return_distance=True)
                        local_delta = lib_meta.loc[event_idx[0], "observed_delta"].to_numpy(float)
                        # Zero is an explicit historically common hold alternative.
                        local_delta_support = np.r_[local_delta, 0.0]
                        delta_low, delta_high = np.quantile(local_delta_support, [.05, .95])
                        delta_low, delta_high = min(0.0, float(delta_low)), max(0.0, float(delta_high))
                        delta_iqr = max(float(np.subtract(*np.quantile(local_delta_support, [.75, .25]))), 1e-6)
                        value_source = [(float(v), "local_delta_quantile") for v in np.quantile(local_delta, [.1, .3, .5, .7, .9])]
                        value_source += [(0.0, "no_change"), (float(row["observed_delta"]), "observed")]
                        priority = {"observed": 0, "no_change": 1, "local_delta_quantile": 2}
                        dedup = {}
                        for value, source in value_source:
                            key = round(value, 10)
                            if key not in dedup or priority[source] < priority[dedup[key][1]]:
                                dedup[key] = (value, source)
                        value_source = sorted(dedup.values(), key=lambda z: z[0])
                        deltas = np.asarray([z[0] for z in value_source])
                        absolute = float(row["previous_fill"]) + deltas
                        raw_candidates = np.repeat(dec_raw[j:j + 1], len(deltas), axis=0)
                        raw_candidates[:, -1] = absolute
                        _, curves = candidate_predictions(pack, raw_candidates)
                        stack = np.column_stack([curves[n] for n in ("hgb", "rf", "action_stage")])
                        ensemble, spread = stack.mean(axis=1), np.ptp(stack, axis=1)
                        observed_base = bool(
                            context_distance <= context_limit
                            and abs_low <= float(row["observed_fill"]) <= abs_high
                            and delta_low <= float(row["observed_delta"]) <= delta_high
                        )
                        for k, (candidate_delta, source) in enumerate(value_source):
                            candidate_support = bool(abs_low <= absolute[k] <= abs_high and delta_low <= candidate_delta <= delta_high)
                            candidate_rows.append({
                                "seed": seed, "fold": fold, "split": split_name, "spec": spec_name,
                                "decision_id": int(row["decision_id"]), "Batch_ID": int(row["Batch_ID"]),
                                "event_time": row["event_time"], "decision_type": row["decision_type"],
                                "candidate_source": source, "candidate_delta": float(candidate_delta),
                                "candidate_fill": float(absolute[k]), "previous_fill": float(row["previous_fill"]),
                                "observed_delta": float(row["observed_delta"]), "observed_fill": float(row["observed_fill"]),
                                "local_delta_q05": float(delta_low), "local_delta_q95": float(delta_high),
                                "local_delta_iqr": delta_iqr, "local_abs_q05": float(abs_low), "local_abs_q95": float(abs_high),
                                "context_distance": context_distance, "context_limit": context_limit,
                                "observed_base_support": observed_base, "candidate_support": candidate_support,
                                "base_support_pass": bool(observed_base and candidate_support),
                                "hgb_prediction": float(curves["hgb"][k]), "rf_prediction": float(curves["rf"][k]),
                                "action_stage_prediction": float(curves["action_stage"][k]),
                                "ensemble_prediction": float(ensemble[k]), "model_spread": float(spread[k]),
                            })
                fold_rows.append({
                    "seed": seed, "fold": fold, "spec": spec_name,
                    "fit_batches": len(fit_batches), "val_batches": len(val_batches),
                    "cal_batches": len(cal_batches), "test_batches": len(test_batches),
                    "fit_event_library": int(lib_mask.sum()), "best_epoch": best_epoch,
                })
            print(f"seed={seed} fold={fold} epoch={best_epoch}")

    candidates = pd.DataFrame(candidate_rows)
    folds = pd.DataFrame(fold_rows)
    stem = OUT / f"dataset_v5_60s_fill_change_event_{args.result_tag}"
    candidates.to_csv(f"{stem}_candidates.csv", index=False)
    folds.to_csv(f"{stem}_folds.csv", index=False)
    protocol = {
        "stage": "event-based Fill change inverse-optimization qualification handoff",
        "surrogate": "same strict Stage1/Stage2 + absolute Fill action port; HGB/RF/Action Stage",
        "split": "quality-label GroupKFold; disjoint fit/validation/calibration/test batches",
        "event_specs": SPECS,
        "balance": "one unique same-batch hold control per change event; hold at least 5 minutes from a qualifying change",
        "clean_rule": "active press, full same-batch RTD window, and outside +/-5 min of stop/alarm/refill/error/clean log or drum refill",
        "candidate_rule": "fit-batch nearest-event delta quantiles + zero + observed; absolute and delta local support",
        "label_use": "fit/weak quality trains surrogates; validation y early-stops student; calibration/test event decisions use no Hardness",
        "claim_boundary": "historical event-proxy rationalization only; no command, causal, policy-value, executable, optimal, or CIO claim",
        "parameters": vars(args),
    }
    Path(f"{stem}_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"candidate_rows={len(candidates)} records={candidates[['seed','fold','split','spec','decision_id']].drop_duplicates().shape[0]}")


if __name__ == "__main__":
    main()
