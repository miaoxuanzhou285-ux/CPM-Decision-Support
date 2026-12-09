"""Stage I v0.2: Entered-Time-only grouped experiment and prediction audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

import evaluate_dataset_v5_60s_student_structure_decision as legacy


BASE = legacy.base
SEQ = 13
SEEDS = (0, 1, 2)
GROUP_SEEDS = tuple(range(20260710, 20260715))
TEACHER_SEED = 20260710
REPLICATES = 30
BATCH_SIZE = 32
EPOCHS = 80
PATIENCE = 12
STAGES = ('Stage1', 'Stage2', 'Stage3')
PRIMARY = ('real_only', 'gate_and_downweight')
ABLATIONS = ('plain_pseudo', 'gate_only', 'downweight_only')
LABEL_FILE = 'hardness_anchor_entered_shifted.csv'
MACHINE_FILE = 'machine_60s_no_rtd.csv'
OUT = legacy.OUT / 'stage1_entered_floor_v02'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def note(message):
    print(f'{time.strftime("%H:%M:%S")} {message}', flush=True)


def machine_and_labels():
    stages = BASE.stage_features()
    cols = ['row_idx', 'TimeStamp', 'Batch_ID'] + [name for stage in STAGES for name in stages[stage]]
    machine = pd.read_csv(legacy.DATA / MACHINE_FILE, usecols=cols, parse_dates=['TimeStamp'])
    machine = machine.sort_values('row_idx').reset_index(drop=True)
    assert np.array_equal(machine.row_idx.to_numpy(), np.arange(len(machine)))
    assert machine.TimeStamp.diff().iloc[1:].eq(pd.Timedelta(seconds=60)).all()
    raw = pd.read_csv(legacy.DATA / LABEL_FILE, parse_dates=['Entered_Time', 'Anchor_Time'])
    labels = raw.loc[raw.Anchor_Type.eq('entered_minus_0m'), ['tablet_label_id', 'Entered_Time', 'Anchor_Time', 'Entered_Shift_Min', 'Target_Hardness']].copy()
    assert labels.Entered_Shift_Min.eq(0).all() and labels.Entered_Time.eq(labels.Anchor_Time).all()
    assert not labels.tablet_label_id.duplicated().any()
    labels['base_minute'] = labels.Entered_Time.dt.floor('min')
    labels = labels.merge(machine[['TimeStamp', 'row_idx', 'Batch_ID']], how='left', left_on='base_minute', right_on='TimeStamp', validate='many_to_one')
    valid = labels[['row_idx', 'Batch_ID', 'Target_Hardness', 'tablet_label_id']].notna().all(axis=1) & np.isfinite(labels.Target_Hardness)
    cohort, x, slices, widths = BASE.build_windows(labels.loc[valid].reset_index(drop=True), machine, stages, SEQ)
    cohort = cohort.astype({'row_idx': int, 'Batch_ID': int, 'tablet_label_id': int})
    labels['status'] = np.where(valid, 'incomplete_or_cross_batch_window', 'no_grid_or_incomplete_label')
    labels.loc[labels.tablet_label_id.isin(cohort.tablet_label_id), 'status'] = 'included'
    for stage in STAGES:
        prior = pd.Timedelta(seconds=BASE.LAGS[stage])
        labels[f'{stage}_last_bucket_start'] = labels.base_minute - prior
        labels[f'{stage}_last_bucket_right'] = labels[f'{stage}_last_bucket_start'] + pd.Timedelta(seconds=60)
        labels[f'{stage}_first_bucket_start'] = labels[f'{stage}_last_bucket_start'] - pd.Timedelta(minutes=SEQ-1)
        assert labels.loc[valid, f'{stage}_last_bucket_right'].le(labels.loc[valid, 'Entered_Time']).all()
    assert (len(cohort), cohort.Batch_ID.nunique()) == (393, 67)
    return machine, cohort, x, stages, slices, widths, labels


def folds_for(cohort, x):
    y = cohort.Target_Hardness.to_numpy()
    batches = cohort.Batch_ID.to_numpy()
    for fold, (outer_train, test) in enumerate(GroupKFold(5).split(x, y, batches), 1):
        fit_rel, val_rel = next(GroupKFold(4).split(x[outer_train], y[outer_train], batches[outer_train]))
        fit, val = outer_train[fit_rel], outer_train[val_rel]
        cross = np.zeros(len(cohort), dtype=int)
        for inner, (_, hidden) in enumerate(GroupKFold(4).split(x[fit], y[fit], batches[fit]), 1):
            cross[fit[hidden]] = inner
        for left, right in ((fit, val), (fit, test), (val, test)):
            assert not set(batches[left]) & set(batches[right])
            assert not set(cohort.tablet_label_id.iloc[left]) & set(cohort.tablet_label_id.iloc[right])
        yield fold, fit, val, test, cross


def model_design(stages):
    models, original = legacy.make_models(stages, SEQ)
    variables = [v for stage in STAGES for v in stages[stage]]
    design = {
        'physical': {'variables': stages, 'permutation': list(range(len(variables))), 'parameter_count': original['parameter_counts']['multistage']},
        'single_stream': {'parameter_count': original['parameter_counts']['single_stream_temporal'], 'width': original['temporal_d_model']},
        'flat_mlp': {'parameter_count': original['parameter_counts']['flat_mlp'], 'width': original['flat_hidden_dim']},
    }
    for seed in GROUP_SEEDS:
        permutation = np.random.default_rng(seed).permutation(len(variables))
        grouped, start = {}, 0
        for stage in STAGES:
            end = start + len(stages[stage])
            grouped[stage] = [variables[i] for i in permutation[start:end]]
            start = end
        design[f'random_{seed}'] = {'variables': grouped, 'permutation': permutation.tolist(), 'parameter_count': original['target_parameter_count']}
    assert design[f'random_{GROUP_SEEDS[0]}']['permutation'] == original['random_feature_permutation']
    groups = {tuple(frozenset(spec['variables'][stage]) for stage in STAGES) for name, spec in design.items() if name.startswith('random_') or name == 'physical'}
    assert len(groups) == len(GROUP_SEEDS) + 1
    return design


def prepare(path, dataset):
    _, cohort, x, stages, _, _, audit = dataset
    path.mkdir(parents=True, exist_ok=True)
    files = [legacy.DATA / LABEL_FILE, legacy.DATA / MACHINE_FILE, legacy.DATA / 'feature_spec_v5_60s.json', Path(__file__), legacy.BASE_PATH, Path(legacy.__file__)]
    files.extend(sorted((legacy.ROOT / 'model').rglob('*.py')))
    protocol = {
        'version': 'stage1_entered_floor_v02', 'python': platform.python_version(), 'platform': platform.platform(),
        'torch': torch.__version__, 'sklearn': sklearn.__version__, 'pandas': pd.__version__, 'numpy': np.__version__,
        'files_sha256': {str(p.relative_to(legacy.ROOT)): digest(p) for p in files},
        'labels': 'original Entered_Time; exact floor minute grid; no CU data loaded', 'seq_len': SEQ,
        'rt_d_seconds': BASE.LAGS, 'rows': len(cohort), 'batches': cohort.Batch_ID.nunique(),
        'outer_folds': 5, 'fit_validation_scheme': 'first GroupKFold(4) split of outer train', 'teacher_cross_fit_folds': 4,
        'bootstrap_replicates_per_crossfit_fold': REPLICATES, 'trees_per_rf': 300,
        'teacher_seed': TEACHER_SEED, 'optimizer_seeds': SEEDS, 'grouping_seeds': GROUP_SEEDS,
        'primary_conditions': PRIMARY, 'exploratory_conditions': ABLATIONS, 'pseudo_pool_max': 3000,
        'validation_loss': 'pooled standardized real-label MSE', 'max_epochs': EPOCHS, 'patience': PATIENCE,
        'batch_size_real_and_pseudo': BATCH_SIZE, 'learning_rate': .0015, 'weight_decay': .0001,
        'threshold_quantiles': [.75, .75], 'pseudo_base_weight': .5,
        'preprocessing': 'fit_real_only_mean_impute_and_standard_scale; target fit-real mean/std; Teacher preprocess per resample',
        'pseudo_sampling': 'uniform candidate without replacement up to 3000; per-step distinct sample when pool >=32, repeats across steps',
        'confidence_interval': 'batch-paired percentile bootstrap, 10000 draws, fixed seed 20261124, descriptive',
        'primary_h2': 'Physical minus arithmetic mean of five separate Random-group errors; not prediction ensemble',
        'practical_effect_threshold_delta': None, 'maximum_batch_deterioration_tau': None,
        'model_design': model_design(stages),
    }
    entries = []
    for fold, fit, val, test, cross in folds_for(cohort, x):
        for role, indices in [('fit', fit), ('validation', val), ('test', test)]:
            entries.append(cohort.iloc[indices][['tablet_label_id', 'Batch_ID', 'row_idx']].assign(fold=fold, role=role, crossfit_fold=cross[indices]))
    audit.to_csv(path / 'cohort_audit.csv', index=False)
    pd.concat(entries, ignore_index=True).to_csv(path / 'fold_assignment.csv', index=False)
    protocol['manifest_sha256'] = {name: digest(path / name) for name in ['cohort_audit.csv', 'fold_assignment.csv']}
    write_json(path / 'protocol.json', protocol)
    note(f'Frozen {len(cohort)} labels in {cohort.Batch_ID.nunique()} batches, protocol at {path}')


def bootstrap(x, y, groups, query_x, seed):
    rng = np.random.default_rng(seed)
    batches = np.unique(groups)
    indices = {b: np.flatnonzero(groups == b) for b in batches}
    draws, hgb_pred, rf_pred = [], [], []
    for rep in range(REPLICATES):
        sample = rng.choice(batches, len(batches), replace=True)
        draws.append({'replicate': rep + 1, 'HGB_seed': seed + 2 * rep, 'RF_seed': seed + 2 * rep + 1, 'sampled_batches': [int(b) for b in sample]})
        train = np.concatenate([indices[b] for b in sample])
        tx, qx, _ = BASE.preprocess_fold(x[train], query_x, query_x)
        hgb = legacy.hgb_teacher(seed + 2 * rep)
        rf = legacy.rf_teacher(seed + 2 * rep + 1).set_params(n_jobs=1)
        hgb_pred.append(hgb.fit(tx, y[train]).predict(qx))
        rf_pred.append(rf.fit(tx, y[train]).predict(qx))
    members = np.vstack([hgb_pred, rf_pred])
    return np.median(members, axis=0), members.std(axis=0), np.abs(np.mean(hgb_pred, axis=0) - np.mean(rf_pred, axis=0)), draws


def teacher_outputs(machine, cohort, x, stages, fold, fit, test, cross, smoke):
    y = cohort.Target_Hardness.to_numpy()
    batches = cohort.Batch_ID.to_numpy()
    px, meta = legacy.build_unlabeled_anchor_windows(machine, stages, SEQ, batches[fit], seed=0, max_windows=0)
    keep = ~meta.row_idx.isin(cohort.row_idx.iloc[fit]).to_numpy()
    idx = np.flatnonzero(keep)
    if len(idx) > 3000:
        idx = np.sort(np.random.default_rng(TEACHER_SEED + fold).choice(idx, 3000, replace=False))
    candidates = meta.iloc[idx].reset_index(drop=True)
    px = px[idx]
    assert len(candidates) and candidates.Batch_ID.isin(batches[fit]).all()
    cross_map = dict(zip(batches[fit], cross[fit], strict=True))
    candidates['crossfit_fold'] = candidates.Batch_ID.map(cross_map).astype(int)
    audits, predictions = [], []
    for inner in range(1, 5):
        ti = fit[cross[fit] != inner]
        fi = fit[cross[fit] == inner]
        ci = np.flatnonzero(candidates.crossfit_fold.to_numpy() == inner)
        train_batches, target_batches = np.unique(batches[ti]), np.unique(batches[fi])
        assert not set(train_batches) & set(target_batches)
        seed = TEACHER_SEED + 1000 * fold + 100 * inner
        median, spread, disagree, draws = bootstrap(x[ti], y[ti], batches[ti], np.concatenate([px[ci], x[fi]]), seed)
        candidates.loc[ci, 'y_pseudo'] = median[:len(ci)]
        candidates.loc[ci, 'spread'] = spread[:len(ci)]
        candidates.loc[ci, 'disagreement'] = disagree[:len(ci)]
        predictions.append(cohort.iloc[fi][['tablet_label_id', 'Batch_ID', 'Target_Hardness']].assign(crossfit_fold=inner, predicted=median[len(ci):], spread=spread[len(ci):], disagreement=disagree[len(ci):]))
        audits.append({'crossfit_fold': inner, 'train_batches': train_batches.tolist(), 'prediction_batches': target_batches.tolist(), 'model_members': 2 * REPLICATES, 'draws': draws})
        note(f'Fold {fold}: Teacher cross-fit {inner}/4 done')
    assert np.isfinite(candidates[['y_pseudo', 'spread', 'disagreement']]).all().all()
    ds, sp = candidates.disagreement.quantile(.75), candidates.spread.quantile(.75)
    candidates['gate_retained'] = candidates.disagreement.le(ds) & candidates.spread.le(sp)
    assert candidates.gate_retained.any()
    scale = max(candidates.loc[candidates.gate_retained, 'spread'].median(), 1e-8)
    candidates['reliability_weight'] = .5 / (1 + (candidates.spread / scale) ** 2)
    candidates['full_weight'] = candidates.reliability_weight.where(candidates.gate_retained, 0)
    candidates['fold'] = fold
    candidates['teacher_members'] = 2 * REPLICATES
    pred_bench = {}
    if not smoke:
        train_x, test_x, _ = BASE.preprocess_fold(x[fit], x[test], x[test])
        seed = TEACHER_SEED + 1000 * fold
        models = {'hgb': legacy.hgb_teacher(seed), 'rf': legacy.rf_teacher(seed + 1).set_params(n_jobs=1)}
        pred_bench = {name: model.fit(train_x, y[fit]).predict(test_x) for name, model in models.items()}
        pred_bench['bootstrap_teacher'], _, _, draws = bootstrap(x[fit], y[fit], batches[fit], x[test], seed)
        audits.append({'crossfit_fold': 0, 'train_batches': np.unique(batches[fit]).tolist(), 'prediction_batches': np.unique(batches[test]).tolist(), 'model_members': 2 * REPLICATES, 'draws': draws})
        note(f'Fold {fold}: Teacher benchmark done; pseudo retained {candidates.gate_retained.sum()}/{len(candidates)}')
    return candidates, px, pd.concat(predictions, ignore_index=True), audits, {'disagreement_q75': ds, 'spread_q75': sp, 'scale': scale}, pred_bench


def new_model(name, spec, input_width):
    if name == 'flat_mlp':
        return legacy.FlatMLP(SEQ * input_width, spec['width'])
    if name == 'single_stream':
        return legacy.SingleStreamTemporal(input_width, SEQ, spec['width'])
    return legacy.MultistageNet(legacy.multistage_config(SEQ), {**spec['variables'], 'target': ['Target_Hardness']})


def student_train(model, fx, fy, vx, vy, px, py, pw, seed):
    weight_sum = 0.
    count = 0
    exposures = np.zeros(len(px), dtype=int)
    real_rng = np.random.default_rng(seed)
    pseudo_rng = np.random.default_rng(10000 + seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0015, weight_decay=1e-4)
    best, wait, best_epoch = np.inf, 0, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = real_rng.permutation(len(fx))
        for start in range(0, len(order), BATCH_SIZE):
            ri = order[start:start + BATCH_SIZE]
            bx, by = fx[ri], fy[ri]
            w = torch.ones(len(ri))
            if len(pw):
                pi = pseudo_rng.choice(len(pw), min(BATCH_SIZE, len(pw)), replace=False)
                bx, by, w = torch.cat((bx, px[pi])), torch.cat((by, py[pi])), torch.cat((w, pw[pi]))
                exposures[pi] += 1
                weight_sum += float(pw[pi].sum())
            optimizer.zero_grad()
            loss = ((model(bx).reshape(-1) - by).square() * w).sum() / w.sum()
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss at epoch {epoch}')
            loss.backward()
            optimizer.step()
            count += 1
        model.eval()
        with torch.no_grad():
            loss = float((model(vx).reshape(-1) - vy).square().mean())
        history.append(loss)
        if loss < best - 1e-4:
            best, best_epoch, wait = loss, epoch, 0
            state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(state)
    return {'epochs': epoch, 'best_epoch': best_epoch, 'updates': count, 'validation_mse_scaled': best,
            'pseudo_exposures': int(exposures.sum()), 'pseudo_distinct_exposed': int((exposures > 0).sum()),
            'pseudo_cumulative_weight': weight_sum, 'real_exposures': epoch * len(fx)}, exposures, history


def train_fold(path, dataset, selected, smoke, mechanisms):
    machine, cohort, x, stages, slices, widths, _ = dataset
    y = cohort.Target_Hardness.to_numpy()
    fold, fit, val, test, cross = next(item for item in folds_for(cohort, x) if item[0] == selected)
    protocol = json.loads((path / 'protocol.json').read_text(encoding='utf-8'))
    for name, expected in protocol['files_sha256'].items():
        if digest(legacy.ROOT / name) != expected:
            raise ValueError(f'Input changed since freeze: {name}')
    output = path / ('smoke' if smoke else f'fold_{fold}')
    output.mkdir(exist_ok=False)
    manifest, px, honest, audits, thresholds, benchmarks = teacher_outputs(machine, cohort, x, stages, fold, fit, test, cross, smoke)
    manifest.to_csv(output / 'pseudo_manifest.csv', index=False)
    honest.to_csv(output / 'crossfit_real_predictions.csv', index=False)
    write_json(output / 'teacher_audit.json', {'fold': fold, 'thresholds': thresholds, 'splits': audits})
    split = len(val)
    fx, joined, sx = BASE.preprocess_fold(x[fit], np.concatenate([x[val], x[test] if not smoke else x[val][:0]]), px)
    center, scale = y[fit].mean(), max(y[fit].std(), 1e-6)
    targets = [torch.tensor((arr - center) / scale, dtype=torch.float32) for arr in [y[fit], y[val], manifest.y_pseudo.to_numpy()]]
    sequences = [BASE.to_multistage(arr, slices, widths, SEQ) for arr in [fx, joined[:split], joined[split:], sx]]
    target_rows = cohort.iloc[test][['tablet_label_id', 'Batch_ID', 'Target_Hardness']].copy()
    records, predictions, exposure_rows, curves = [], [], [], []
    for name, pred in benchmarks.items():
        predictions.append(target_rows.assign(fold=fold, model=name, condition='teacher', seed=-1, predicted=pred))
    gate = manifest.gate_retained.to_numpy()
    conditions = {
        'real_only': (np.zeros(len(manifest), dtype=bool), np.zeros(len(manifest))),
        'gate_and_downweight': (gate, manifest.reliability_weight.to_numpy()),
        'plain_pseudo': (np.ones(len(manifest), dtype=bool), np.full(len(manifest), .5)),
        'gate_only': (gate, np.full(len(manifest), .5)),
        'downweight_only': (np.ones(len(manifest), dtype=bool), manifest.reliability_weight.to_numpy())}
    design = protocol['model_design']
    model_names = ['physical'] if smoke else list(design)
    for name in model_names:
        spec = design[name]
        permuted = [seq[:, :, spec['permutation']] if 'permutation' in spec else seq for seq in sequences]
        tf, tv, tt, tp = [torch.tensor(seq, dtype=torch.float32) for seq in permuted]
        fy, vy, py = targets
        for condition in PRIMARY + (ABLATIONS if mechanisms and name == 'physical' and not smoke else ()):
            selected, weights = conditions[condition]
            pweight = torch.tensor(weights[selected], dtype=torch.float32)
            for seed in (0,) if smoke else SEEDS:
                BASE.set_seed(seed)
                model = new_model(name, spec, tf.shape[2])
                assert legacy.count_parameters(model) == spec['parameter_count']
                stats, exposures, history = student_train(model, tf, fy, tv, vy, tp[selected], py[selected], pweight, seed)
                key = {'fold': fold, 'model': name, 'condition': condition, 'seed': seed}
                records.append({**key, **stats, 'parameter_count': spec['parameter_count'], 'candidate_count': int(selected.sum()), 'candidate_weight_sum': float(weights[selected].sum())})
                curves.extend({**key, 'epoch': epoch, 'validation_mse_scaled': loss} for epoch, loss in enumerate(history, 1))
                if len(exposures):
                    exp = manifest.loc[selected, ['Batch_ID', 'row_idx']].copy()
                    exp['exposures'] = exposures
                    exp['weighted_exposures'] = exposures * weights[selected]
                    by = exp.groupby('Batch_ID', as_index=False).agg(pseudo_exposures=('exposures', 'sum'), weighted_exposures=('weighted_exposures', 'sum'))
                    exposure_rows.append(by.assign(**key))
                if not smoke:
                    with torch.no_grad():
                        pred = model(tt).reshape(-1).numpy() * scale + center
                    predictions.append(target_rows.assign(**key, predicted=pred))
            note(f'Fold {fold}: {name} / {condition} complete')
    pd.DataFrame(records).to_csv(output / 'runs.csv', index=False)
    pd.DataFrame(curves).to_csv(output / 'validation_curves.csv', index=False)
    if exposure_rows:
        pd.concat(exposure_rows, ignore_index=True).to_csv(output / 'batch_pseudo_exposure.csv', index=False)
    if predictions:
        pd.concat(predictions, ignore_index=True).to_csv(output / 'predictions.csv', index=False)
    write_json(output / 'complete.json', {'fold': fold, 'smoke': smoke, 'formal_test_predictions': not smoke, 'students': len(records),
                                        'pseudo_manifest_sha256': digest(output / 'pseudo_manifest.csv'), 'actual_test_count': None if smoke else len(test)})


def interval(deltas):
    indices = np.random.default_rng(20261124).integers(len(deltas), size=(10000, len(deltas)))
    return np.quantile(np.asarray(deltas)[indices].mean(axis=1), [.025, .975]).tolist()


def summarize(path):
    parts = [path / f'fold_{i}' for i in range(1, 6)]
    assert all((p / 'complete.json').is_file() for p in parts)
    predictions = pd.concat([pd.read_csv(p / 'predictions.csv') for p in parts], ignore_index=True)
    assert not predictions.duplicated(['model', 'condition', 'seed', 'tablet_label_id']).any()
    assert predictions.groupby(['model', 'condition', 'seed']).size().eq(393).all()
    predictions['absolute_error'] = (predictions.Target_Hardness - predictions.predicted).abs()
    assert np.isfinite(predictions.absolute_error).all()
    predictions.to_csv(path / 'predictions.csv', index=False)
    runs = pd.concat([pd.read_csv(p / 'runs.csv') for p in parts], ignore_index=True)
    runs.to_csv(path / 'runs.csv', index=False)
    batch = predictions.groupby(['model', 'condition', 'fold', 'Batch_ID'], as_index=False).agg(batch_mae=('absolute_error', 'mean'), labels=('tablet_label_id', 'nunique'))
    batch.to_csv(path / 'batch_errors.csv', index=False)
    rows = []
    for (model, condition), group in predictions.groupby(['model', 'condition']):
        b = batch.query('model == @model and condition == @condition')
        worst = b.loc[b.batch_mae.idxmax()]
        scores = {str(seed): r2_score(part.Target_Hardness, part.predicted) for seed, part in group.groupby('seed')}
        rows.append({'model': model, 'condition': condition, 'batch_equal_mae': b.batch_mae.mean(), 'sample_equal_mae': group.absolute_error.mean(),
                     'worst_batch_mae': worst.batch_mae, 'worst_batch_id': int(worst.Batch_ID), 'worst_batch_labels': int(worst.labels),
                     'r2_mean_across_seeds': np.mean(list(scores.values())), 'r2_by_seed': json.dumps(scores)})
    pd.DataFrame(rows).to_csv(path / 'metrics.csv', index=False)
    wide = batch.pivot(index=['fold', 'Batch_ID'], columns=['model', 'condition'], values='batch_mae')
    counts = batch.drop_duplicates(['fold', 'Batch_ID']).set_index(['fold', 'Batch_ID']).labels
    deltas, detail = [], []
    for name in wide.columns.get_level_values(0).unique():
        if (name, 'real_only') in wide:
            for condition in PRIMARY[1:] + ABLATIONS:
                if (name, condition) in wide:
                    detail.append(('h1' if condition == PRIMARY[1] else 'exploratory', f'{name}: {condition} minus real_only', wide[name, condition] - wide[name, 'real_only']))
    target = wide['physical', PRIMARY[1]]
    controls = [f'random_{seed}' for seed in GROUP_SEEDS]
    detail.append(('h2_primary', 'physical minus mean of five random group errors', target - wide[[(name, PRIMARY[1]) for name in controls]].mean(axis=1)))
    detail.extend(('h2_secondary', f'physical minus {name}', target - wide[name, PRIMARY[1]]) for name in controls + ['flat_mlp', 'single_stream'])
    contrast_rows = []
    for hypothesis, contrast, difference in detail:
        assert len(difference) == 67 and difference.notna().all()
        lo, hi = interval(difference)
        worst = difference.idxmax()
        deltas.append({'hypothesis': hypothesis, 'contrast': contrast, 'delta_batch_equal_mae': difference.mean(), 'ci95_low_descriptive': lo,
                       'ci95_high_descriptive': hi, 'improved_batches': int(difference.lt(0).sum()), 'worsened_batches': int(difference.gt(0).sum()),
                       'worst_batch_delta': difference.loc[worst], 'worst_batch_id': worst[1], 'worst_batch_labels': counts.loc[worst]})
        contrast_rows.append(difference.rename('delta_mae').reset_index().assign(hypothesis=hypothesis, contrast=contrast))
    pd.DataFrame(deltas).to_csv(path / 'contrasts.csv', index=False)
    paired = pd.concat(contrast_rows, ignore_index=True)
    paired.to_csv(path / 'paired_batch_differences.csv', index=False)
    paired.groupby(['hypothesis', 'contrast', 'fold'], as_index=False).delta_mae.mean().to_csv(path / 'paired_fold_differences.csv', index=False)
    write_json(path / 'complete.json', {'folds': list(range(1, 6)), 'labels': 393, 'batches': 67, 'predictions': len(predictions),
                                        'student_runs': len(runs), 'metrics_sha256': digest(path / 'metrics.csv'), 'contrasts_sha256': digest(path / 'contrasts.csv')})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['prepare', 'smoke', 'fold', 'summarize'])
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--mechanisms', action='store_true')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.mode == 'summarize':
            summarize(args.out)
            return
        dataset = machine_and_labels()
        if args.mode == 'prepare':
            prepare(args.out, dataset)
        else:
            train_fold(args.out, dataset, args.fold, args.mode == 'smoke', args.mechanisms)


if __name__ == '__main__':
    main()
