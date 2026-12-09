"""Strict pre-action Fill Depth port for stage and flat neural students.

Stage1/Stage2 histories form the state. A single RTD-aligned Fill Depth value is
the only action-proxy input and enters through a separate branch. Results are
predictive and model-conditional only; they are not causal action effects.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset_v5_60s"
OUT = ROOT / "save" / "analysis"
BASE_PATH = ROOT / "analysis" / "evaluate_dataset_v5_60s_weak_supervision.py"
GATE_PATH = ROOT / "analysis" / "evaluate_dataset_v5_60s_action_proxy_gates.py"
STRUCTURE_PATH = ROOT / "analysis" / "evaluate_dataset_v5_60s_student_structure_decision.py"
sys.path.insert(0, str(ROOT))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = load_module("weak_base", BASE_PATH)
gate = load_module("proxy_gate", GATE_PATH)
structure = load_module("structure_base", STRUCTURE_PATH)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seq_len", type=int, default=13)
    p.add_argument("--seeds", default="0")
    p.add_argument("--folds", default="")
    p.add_argument("--weak_weight", type=float, default=0.2)
    p.add_argument("--pseudo_weight", type=float, default=0.5)
    p.add_argument("--confidence_quantile", type=float, default=0.75)
    p.add_argument("--max_pseudo_windows", type=int, default=3000)
    p.add_argument("--supervision", choices=["teacher_distill", "weak_only", "matched_only"], default="teacher_distill")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--local_neighbors", type=int, default=30)
    p.add_argument("--quantiles", default="0.1,0.3,0.5,0.7,0.9")
    p.add_argument("--result_tag", default="probe")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


class ActionStageStudent(nn.Module):
    def __init__(self, seq_len, stage1_width, stage2_width, d_model=32, action_dim=16):
        super().__init__()
        self.seq_len = seq_len
        self.stage1_width = stage1_width
        self.stage2_width = stage2_width
        self.stage1 = self._encoder(stage1_width, d_model)
        self.stage2 = self._encoder(stage2_width, d_model)
        self.cross_stage = nn.Sequential(nn.Linear(2 * d_model, 2 * d_model), nn.GELU(), nn.LayerNorm(2 * d_model))
        self.action = nn.Sequential(nn.Linear(1, action_dim), nn.GELU(), nn.LayerNorm(action_dim))
        self.head = nn.Sequential(nn.Linear(2 * d_model + action_dim, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))

    @staticmethod
    def _encoder(width, d_model):
        return nn.Sequential(
            nn.Conv1d(width, d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.LayerNorm(d_model),
        )

    def forward(self, x):
        s1_end = self.seq_len * self.stage1_width
        s2_end = s1_end + self.seq_len * self.stage2_width
        s1 = x[:, :s1_end].reshape(-1, self.seq_len, self.stage1_width).transpose(1, 2)
        s2 = x[:, s1_end:s2_end].reshape(-1, self.seq_len, self.stage2_width).transpose(1, 2)
        state = self.cross_stage(torch.cat([self.stage1(s1), self.stage2(s2)], dim=1))
        action = self.action(x[:, -1:])
        return self.head(torch.cat([state, action], dim=1))


class ActionFlatStudent(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim=16):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(state_dim, hidden_dim), nn.GELU(), nn.LayerNorm(hidden_dim))
        self.action = nn.Sequential(nn.Linear(1, action_dim), nn.GELU(), nn.LayerNorm(action_dim))
        self.head = nn.Sequential(nn.Linear(hidden_dim + action_dim, 64), nn.GELU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, x):
        return self.head(torch.cat([self.state(x[:, :-1]), self.action(x[:, -1:])], dim=1))


def count_parameters(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def matched_flat(state_dim, target_params):
    best = None
    for hidden in range(16, 257):
        model = ActionFlatStudent(state_dim, hidden)
        candidate = (abs(count_parameters(model) - target_params), hidden, model)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    return best[2]


def strict_features(x, stage_slices, stage_widths, seq_len):
    return gate.feature_variants(x, stage_slices, stage_widths, seq_len, "fill_depth", "strict_pre_action")


def standardize_target(train_y, val_y):
    mean, std = float(np.mean(train_y)), float(np.std(train_y))
    std = std if std >= 1e-6 else 1.0
    return (train_y - mean) / std, (val_y - mean) / std, mean, std


def train_model(model, train_x, train_y, train_w, val_x, val_y, epochs, patience):
    loader = DataLoader(TensorDataset(
        torch.tensor(train_x, dtype=torch.float32),
        torch.tensor(train_y, dtype=torch.float32).reshape(-1, 1),
        torch.tensor(train_w, dtype=torch.float32).reshape(-1, 1),
    ), batch_size=32, shuffle=True)
    val_tx = torch.tensor(val_x, dtype=torch.float32)
    val_ty = torch.tensor(val_y, dtype=torch.float32).reshape(-1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_loss, best_state, best_epoch, stale = np.inf, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by, bw in loader:
            optimizer.zero_grad()
            loss = torch.mean(bw * (model(bx) - by) ** 2)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(torch.mean((model(val_tx) - val_ty) ** 2))
        if val_loss < best_loss - 1e-6:
            best_loss, best_state, best_epoch, stale = val_loss, deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best_state)
    return best_epoch


def predict(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32)).cpu().numpy().reshape(-1)


def existing_keys(path):
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    return set(zip(df["model"], df["seed"], df["fold"]))


def main():
    args = parse_args()
    seeds = [int(v) for v in args.seeds.split(",") if v.strip()]
    selected_folds = {int(v) for v in args.folds.split(",") if v.strip()}
    quantiles = np.asarray([float(v) for v in args.quantiles.split(",") if v.strip()])
    stages = base.stage_features()
    stage1_width, stage2_width = len(stages["Stage1"]), len(stages["Stage2"])
    machine = pd.read_csv(DATA / "machine_60s_no_rtd.csv", low_memory=False).sort_values("row_idx").reset_index(drop=True)
    matched_raw, weak_raw = base.read_matched(), base.read_weak({"entered_minus_0m", "entered_minus_5m", "entered_minus_10m", "entered_minus_15m", "entered_minus_30m"})
    matched, x_matched_full, stage_slices, stage_widths = base.build_windows(matched_raw, machine, stages, args.seq_len)
    weak, x_weak_full, _, _ = base.build_windows(weak_raw, machine, stages, args.seq_len)
    matched_mask, weak_mask = gate.same_batch_filter(matched, machine, args.seq_len), gate.same_batch_filter(weak, machine, args.seq_len)
    matched, x_matched_full = matched.loc[matched_mask].reset_index(drop=True), x_matched_full[matched_mask]
    weak, x_weak_full = weak.loc[weak_mask].reset_index(drop=True), x_weak_full[weak_mask]
    x_matched = strict_features(x_matched_full, stage_slices, stage_widths, args.seq_len)
    x_weak = strict_features(x_weak_full, stage_slices, stage_widths, args.seq_len)
    y_matched, y_weak = matched["Target_Hardness"].to_numpy(float) - 14.5, weak["Target_Hardness"].to_numpy(float) - 14.5
    groups = matched["Batch_ID"].to_numpy(int)

    stem = f"dataset_v5_60s_action_conditional_student_{args.result_tag}"
    run_path, response_path = OUT / f"{stem}_runs.csv", OUT / f"{stem}_candidate_response.csv"
    run_rows = pd.read_csv(run_path).to_dict("records") if args.resume and run_path.exists() else []
    response_rows = pd.read_csv(response_path).to_dict("records") if args.resume and response_path.exists() else []
    done = existing_keys(run_path) if args.resume else set()

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        outer = GroupKFold(n_splits=base.N_SPLITS)
        for fold, (train_val_idx, test_idx) in enumerate(outer.split(x_matched, y_matched, groups), 1):
            if selected_folds and fold not in selected_folds:
                continue
            train_val_groups = groups[train_val_idx]
            inner = GroupKFold(n_splits=min(base.N_SPLITS - 1, len(np.unique(train_val_groups))))
            train_rel, val_rel = next(inner.split(x_matched[train_val_idx], y_matched[train_val_idx], train_val_groups))
            train_idx, val_idx = train_val_idx[train_rel], train_val_idx[val_rel]
            fit_batches = set(matched.loc[train_idx, "Batch_ID"].astype(int))
            heldout_tablets = set(matched.loc[np.concatenate([val_idx, test_idx]), "tablet_label_id"].astype(int))
            weak_idx = np.flatnonzero((weak["Batch_ID"].astype(int).isin(fit_batches) & ~weak["tablet_label_id"].astype(int).isin(heldout_tablets)).to_numpy())
            if args.supervision == "matched_only":
                fit_x, fit_y, fit_w = x_matched[train_idx], y_matched[train_idx], np.ones(len(train_idx))
            else:
                fit_x = np.concatenate([x_matched[train_idx], x_weak[weak_idx]])
                fit_y = np.concatenate([y_matched[train_idx], y_weak[weak_idx]])
                fit_w = np.concatenate([np.ones(len(train_idx)), np.full(len(weak_idx), args.weak_weight)])
            val_x, test_x = x_matched[val_idx], x_matched[test_idx]
            val_y, test_y = y_matched[val_idx], y_matched[test_idx]

            teacher_fit, _, _ = base.preprocess_fold(fit_x, val_x, val_x[:1])
            hgb, rf = gate.tree_model("hgb", seed), gate.tree_model("rf", seed)
            hgb.fit(teacher_fit, fit_y, sample_weight=fit_w)
            rf.fit(teacher_fit, fit_y, sample_weight=fit_w)
            if args.supervision == "teacher_distill":
                pseudo_full, _ = structure.build_unlabeled_anchor_windows(machine, stages, args.seq_len, fit_batches, seed * 100 + fold, args.max_pseudo_windows)
                pseudo_x = strict_features(pseudo_full, stage_slices, stage_widths, args.seq_len)
                _, _, teacher_pseudo = base.preprocess_fold(fit_x, val_x, pseudo_x)
                hgb_pseudo, rf_pseudo = hgb.predict(teacher_pseudo), rf.predict(teacher_pseudo)
                disagreement = np.abs(hgb_pseudo - rf_pseudo)
                keep = disagreement <= np.quantile(disagreement, args.confidence_quantile)
                pseudo_x, pseudo_y = pseudo_x[keep], 0.5 * (hgb_pseudo[keep] + rf_pseudo[keep])
                train_raw = np.concatenate([fit_x, pseudo_x])
                train_y = np.concatenate([fit_y, pseudo_y])
                train_w = np.concatenate([fit_w, np.full(len(pseudo_y), args.pseudo_weight)])
            else:
                pseudo_y = np.asarray([], dtype=float)
                train_raw, train_y, train_w = fit_x, fit_y, fit_w
            train_scaled, val_scaled, test_scaled = base.preprocess_fold(train_raw, val_x, test_x)
            train_y_std, val_y_std, target_mean, target_std = standardize_target(train_y, val_y)

            teacher_test = base.preprocess_fold(fit_x, val_x, test_x)[2]
            teacher_pred = 0.5 * (hgb.predict(teacher_test) + rf.predict(teacher_test))
            teacher_median_raw = test_x.copy()
            teacher_median_raw[:, -1] = np.median(fit_x[:, -1])
            teacher_median = base.preprocess_fold(fit_x, val_x[:1], teacher_median_raw)[2]
            teacher_median_pred = 0.5 * (hgb.predict(teacher_median) + rf.predict(teacher_median))
            if ("teacher_ensemble", seed, fold) not in done:
                run_rows.append({
                    "model": "teacher_ensemble", "seed": seed, "fold": fold,
                    "mae": mean_absolute_error(test_y, teacher_pred), "r2": r2_score(test_y, teacher_pred),
                    "median_action_mae": mean_absolute_error(test_y, teacher_median_pred),
                    "median_action_minus_observed_mae": mean_absolute_error(test_y, teacher_median_pred) - mean_absolute_error(test_y, teacher_pred),
                    "best_epoch": 0, "parameters": 0, "n_pseudo": len(pseudo_y), "supervision": args.supervision,
                    "n_train_matched": len(train_idx), "n_train_weak": len(weak_idx), "n_test": len(test_idx),
                })

            stage_model = ActionStageStudent(args.seq_len, stage1_width, stage2_width)
            flat_model = matched_flat(args.seq_len * (stage1_width + stage2_width), count_parameters(stage_model))
            models = {"action_stage": stage_model, "action_flat": flat_model}
            fitted = {}
            for model_name, model in models.items():
                if (model_name, seed, fold) in done:
                    continue
                torch.manual_seed(seed * 100 + fold)
                epoch = train_model(model, train_scaled, train_y_std, train_w, val_scaled, val_y_std, args.epochs, args.patience)
                pred = predict(model, test_scaled) * target_std + target_mean
                median_raw = test_x.copy()
                median_raw[:, -1] = np.median(fit_x[:, -1])
                median_scaled = base.preprocess_fold(train_raw, val_x[:1], median_raw)[2]
                median_pred = predict(model, median_scaled) * target_std + target_mean
                run_rows.append({
                    "model": model_name, "seed": seed, "fold": fold, "mae": mean_absolute_error(test_y, pred),
                    "r2": r2_score(test_y, pred), "median_action_mae": mean_absolute_error(test_y, median_pred),
                    "median_action_minus_observed_mae": mean_absolute_error(test_y, median_pred) - mean_absolute_error(test_y, pred),
                    "best_epoch": epoch, "parameters": count_parameters(model), "n_pseudo": len(pseudo_y), "supervision": args.supervision,
                    "n_train_matched": len(train_idx), "n_train_weak": len(weak_idx), "n_test": len(test_idx),
                })
                fitted[model_name] = model

            # Resume is intended for completed folds; candidate responses require freshly fitted models.
            if len(fitted) != 2:
                pd.DataFrame(run_rows).to_csv(run_path, index=False)
                continue
            fit_state_scaled = teacher_fit[:, :-1]
            test_state_scaled = teacher_test[:, :-1]
            nn_index = NearestNeighbors(n_neighbors=min(args.local_neighbors, len(fit_x))).fit(fit_state_scaled)
            for local_i, sample_i in enumerate(test_idx):
                neighbor_idx = nn_index.kneighbors(test_state_scaled[local_i:local_i + 1], return_distance=False)[0]
                candidates = np.unique(np.quantile(fit_x[neighbor_idx, -1], quantiles))
                candidate_raw = np.repeat(test_x[local_i:local_i + 1], len(candidates), axis=0)
                candidate_raw[:, -1] = candidates
                teacher_candidate = base.preprocess_fold(fit_x, val_x[:1], candidate_raw)[2]
                teacher_curve = 0.5 * (hgb.predict(teacher_candidate) + rf.predict(teacher_candidate))
                student_candidate = base.preprocess_fold(train_raw, val_x[:1], candidate_raw)[2]
                curves = {"teacher_ensemble": teacher_curve}
                for name, model in fitted.items():
                    curves[name] = predict(model, student_candidate) * target_std + target_mean
                teacher_best = int(np.argmin(np.abs(teacher_curve)))
                for name, curve in curves.items():
                    best = int(np.argmin(np.abs(curve)))
                    response_rows.append({
                        "model": name, "seed": seed, "fold": fold, "sample_id": int(sample_i),
                        "Batch_ID": int(groups[sample_i]), "candidate_count": len(candidates),
                        "candidate_min": float(candidates[0]), "candidate_max": float(candidates[-1]),
                        "prediction_min_action": float(curve[0]), "prediction_max_action": float(curve[-1]),
                        "prediction_range": float(np.max(curve) - np.min(curve)),
                        "low_to_high_direction": int(np.sign(curve[-1] - curve[0])),
                        "greedy_candidate": float(candidates[best]),
                        "greedy_agrees_teacher": bool(best == teacher_best),
                    })
            pd.DataFrame(run_rows).to_csv(run_path, index=False)
            pd.DataFrame(response_rows).to_csv(response_path, index=False)
            print(seed, fold, pd.DataFrame(run_rows).tail(2)[["model", "mae", "r2"]].round(4).to_dict("records"))

    runs, responses = pd.DataFrame(run_rows), pd.DataFrame(response_rows)
    summary = runs.groupby("model").agg(runs=("mae", "count"), mae_mean=("mae", "mean"), mae_std=("mae", "std"), r2_mean=("r2", "mean"), median_action_delta_mean=("median_action_minus_observed_mae", "mean"), parameters=("parameters", "mean")).reset_index()
    response_summary = responses.groupby("model").agg(rows=("sample_id", "count"), mean_prediction_range=("prediction_range", "mean"), median_prediction_range=("prediction_range", "median"), direction_positive_rate=("low_to_high_direction", lambda s: float(np.mean(s > 0))), direction_zero_rate=("low_to_high_direction", lambda s: float(np.mean(s == 0))), greedy_teacher_agreement=("greedy_agrees_teacher", "mean")).reset_index()
    summary.to_csv(OUT / f"{stem}_summary.csv", index=False)
    response_summary.to_csv(OUT / f"{stem}_candidate_response_summary.csv", index=False)
    protocol = {
        "state": "Stage1/Stage2 fixed-RTD histories only", "action_port": "single t=-60s Fill Depth historical proxy, separate branch, entered exactly once",
        "excluded": ["all Stage3 response channels", "Tablet Weight", "Batch_ID as numeric input"],
        "teacher": "fold-local HGB/RF ensemble on identical strict pre-action inputs", "pseudo_filter": f"HGB/RF disagreement q<={args.confidence_quantile}",
        "boundary": "Candidate curves are model-conditional responses, not causal effects, executable actions, CIO, or control.",
    }
    (OUT / f"{stem}_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSUMMARY\n", summary.round(4).to_string(index=False))
    print("\nCANDIDATE RESPONSE\n", response_summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
