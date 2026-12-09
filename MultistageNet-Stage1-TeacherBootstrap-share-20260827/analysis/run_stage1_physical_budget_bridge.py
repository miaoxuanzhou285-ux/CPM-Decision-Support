"""Explore the interaction between optimizer budget and pseudo supervision in Physical."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_stage1_entered_floor as original


ROOT = original.legacy.ROOT
SOURCE = original.OUT
OUT = SOURCE.with_name('stage1_physical_budget_bridge')
FOLDS = (1, 2, 3, 4, 5)
CAPS = (80, 704)
CELLS = {'A': (original.PRIMARY[0], CAPS[0]), 'B': (original.PRIMARY[1], CAPS[0]),
         'C': (original.PRIMARY[0], CAPS[1]), 'D': (original.PRIMARY[1], CAPS[1])}
TOLERANCE = 1e-4
ROLE_NAMES = ('fit', 'validation', 'test')


def validation_improved(loss, incumbent):
    return loss < incumbent - TOLERANCE


def train_trajectory(model, fx, fy, vx, vy, px, py, pw, seed, caps):
    """Train one trajectory and capture the selected snapshot at each cap."""
    batch_size = original.BATCH_SIZE
    steps_per_epoch = (len(fx) + batch_size - 1) // batch_size
    if not caps or tuple(sorted(set(caps))) != caps or any(cap <= 0 or cap % steps_per_epoch for cap in caps):
        raise ValueError('Budget caps must be distinct positive full real-label traversals')
    real_rng = np.random.default_rng(seed)
    pseudo_rng = np.random.default_rng(10000 + seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0015, weight_decay=1e-4)
    exposures = np.zeros(len(px), dtype=int)
    weight_sum, updates = 0., 0
    best_loss, best_step = np.inf, None
    checkpoints, history = {}, []
    for epoch in range(1, caps[-1] // steps_per_epoch + 1):
        model.train()
        order = real_rng.permutation(len(fx))
        for start in range(0, len(order), batch_size):
            ri = order[start:start + batch_size]
            bx, by = fx[ri], fy[ri]
            weights = torch.ones(len(ri))
            if len(pw):
                pi = pseudo_rng.choice(len(pw), min(batch_size, len(pw)), replace=False)
                bx = torch.cat((bx, px[pi]))
                by = torch.cat((by, py[pi]))
                weights = torch.cat((weights, pw[pi]))
                exposures[pi] += 1
                weight_sum += float(pw[pi].sum())
            optimizer.zero_grad()
            loss = ((model(bx).reshape(-1) - by).square() * weights).sum() / weights.sum()
            if not torch.isfinite(loss):
                raise ValueError(f'Nonfinite training loss after {updates} updates')
            loss.backward()
            optimizer.step()
            updates += 1
        model.eval()
        with torch.no_grad():
            validation = float((model(vx).reshape(-1) - vy).square().mean())
        if not np.isfinite(validation):
            raise ValueError(f'Nonfinite validation loss after {updates} updates')
        changed = validation_improved(validation, best_loss)
        if changed:
            best_loss, best_step = validation, updates
            best_state = {key: tensor.detach().clone() for key, tensor in model.state_dict().items()}
        history.append({'epoch': epoch, 'updates': updates, 'validation_mse_scaled': validation,
                        'improved': changed, 'selected_updates': best_step})
        if updates in caps:
            summary = {'updates': updates, 'selected_updates': best_step, 'validation_mse_scaled': best_loss,
                       'real_exposures': epoch * len(fx), 'pseudo_exposures': int(exposures.sum()),
                       'pseudo_distinct_exposed': int((exposures > 0).sum()), 'pseudo_cumulative_weight': weight_sum}
            checkpoints[updates] = {'summary': summary, 'state': best_state}
    return checkpoints, history


def validate_manifest(manifest, cohort, fit, cross, machine, fold):
    fit_cohort = cohort.iloc[fit]
    lookup = dict(zip(fit_cohort.Batch_ID, cross[fit], strict=True))
    if manifest.row_idx.duplicated().any() or not manifest.Batch_ID.isin(fit_cohort.Batch_ID).all():
        raise ValueError('Candidates must be unique and inside the fit Batch pool')
    if manifest.row_idx.isin(fit_cohort.row_idx).any():
        raise ValueError('Pseudo manifest contains a frozen real-label row')
    if not manifest.row_idx.isin(machine.index).all() or not np.array_equal(machine.loc[manifest.row_idx, 'Batch_ID'], manifest.Batch_ID):
        raise ValueError('Pseudo row-to-Batch mapping changed')
    if not manifest.crossfit_fold.eq(manifest.Batch_ID.map(lookup)).all() or not manifest.crossfit_fold.between(1, 4).all():
        raise ValueError('Candidate crossfit fold differs from frozen fit assignment')
    expected_weight = manifest.reliability_weight.where(manifest.gate_retained, 0)
    if (not manifest.fold.eq(fold).all() or not manifest.teacher_members.eq(60).all()
            or not np.isfinite(manifest.y_pseudo).all() or not manifest.reliability_weight.between(0, .5, inclusive='right').all()
            or not manifest.full_weight.eq(expected_weight).all() or not manifest.gate_retained.any()):
        raise ValueError('Pseudo manifest has invalid condition, targets, weights, or model metadata')


def batch_contrasts(wide):
    return pd.DataFrame({'B_minus_A': wide.B - wide.A, 'D_minus_C': wide.D - wide.C,
                         'C_minus_A': wide.C - wide.A, 'D_minus_B': wide.D - wide.B,
                         'interaction': (wide.D - wide.C) - (wide.B - wide.A)}, index=wide.index)


def formal_evidence(dataset):
    machine, cohort, x, stages, _, _, _ = dataset
    protocol = json.loads((SOURCE / 'protocol.json').read_text(encoding='utf-8'))
    if protocol['version'] != 'stage1_entered_floor_v02' or tuple(protocol['optimizer_seeds']) != original.SEEDS:
        raise ValueError('Unexpected v0.2 source protocol or seeds')
    for name, expected in protocol['files_sha256'].items():
        if original.digest(ROOT / name) != expected:
            raise ValueError(f'Formal source file hash changed: {name}')
    for name, expected in protocol['manifest_sha256'].items():
        if original.digest(SOURCE / name) != expected:
            raise ValueError(f'Formal assignment hash changed: {name}')
    for stage in original.STAGES:
        if list(stages[stage]) != protocol['model_design']['physical']['variables'][stage]:
            raise ValueError(f'Physical variables changed: {stage}')
    assignments = pd.read_csv(SOURCE / 'fold_assignment.csv')
    parts = list(original.folds_for(cohort, x))
    for fold, fit, val, test, cross in parts:
        frozen = assignments.loc[assignments.fold.eq(fold)].reset_index(drop=True)
        rebuilt = pd.concat([cohort.iloc[indices][['tablet_label_id', 'Batch_ID', 'row_idx']].assign(fold=fold, role=role, crossfit_fold=cross[indices])
                             for role, indices in zip(ROLE_NAMES, (fit, val, test), strict=True)], ignore_index=True)
        pd.testing.assert_frame_equal(rebuilt[frozen.columns], frozen)
    return protocol, parts


def load_pseudo(machine, cohort, stages, part):
    fold, fit, _, _, cross = part
    folder = SOURCE / f'fold_{fold}'
    file = folder / 'pseudo_manifest.csv'
    source_seal = json.loads((folder / 'complete.json').read_text(encoding='utf-8'))
    if source_seal['smoke'] or not source_seal['formal_test_predictions'] or original.digest(file) != source_seal['pseudo_manifest_sha256']:
        raise ValueError(f'Fold {fold}: frozen pseudo manifest hash mismatch')
    manifest = pd.read_csv(file, float_precision='round_trip')
    if len(manifest) != 3000:
        raise ValueError(f'Fold {fold}: frozen pseudo candidate count changed')
    validate_manifest(manifest, cohort, fit, cross, machine, fold)
    selected = manifest.loc[manifest.gate_retained].reset_index(drop=True)
    rebuilt, features, _, _ = original.BASE.build_windows(selected, machine, stages, original.SEQ)
    pd.testing.assert_frame_equal(rebuilt[['row_idx', 'Batch_ID']], selected[['row_idx', 'Batch_ID']])
    return selected, features, source_seal['pseudo_manifest_sha256']


def freeze(path, dataset, source_protocol, parts):
    machine, cohort, _, stages, _, _, _ = dataset
    read_only = [file for file in SOURCE.rglob('*') if file.is_file()]
    hashes = {str(file.relative_to(SOURCE)): original.digest(file) for file in sorted(read_only)}
    selected_counts = {}
    for part in parts:
        chosen, _, _ = load_pseudo(machine, cohort, stages, part)
        selected_counts[str(part[0])] = len(chosen)
    spec = {'name': 'stage1_physical_budget_bridge', 'status': 'exploratory',
            'motive': 'Compare low and high optimizer caps, with versus without the complete frozen pseudo-supervision arm.',
            'budget_provenance': 'Main-thread exploratory choice: 80 and 704, 10 and 88 complete real-label traversals; long anchored near the historical 693 updates before viewing bridge test results.',
            'validation_schedule_updates': 8,
            'checkpoint_rule': 'Scan the shared prefix from earliest to latest. Validation mean of squared standardized errors. Replace the incumbent only when MSE < incumbent MSE - 0.0001; keep the earlier checkpoint for ties or smaller improvements. Select separately within each cap. No early stopping.',
            'conditions': CELLS, 'folds': FOLDS, 'seeds': original.SEEDS, 'cohort': {'labels': 393, 'batches': 67},
            'teacher': 'Reuse v0.2 out-of-batch cross-fitted manifests. No new Teacher fit.',
            'optimizer': {'name': 'Adam', 'learning_rate': .0015, 'weight_decay': 1e-4, 'real_batch_size': 32, 'pseudo_batch_size': 32,
                          'loss': 'per-step weighted MSE, normalized by total real plus pseudo sample weights'},
            'preprocessing': source_protocol['preprocessing'],
            'resampling': 'v0.2 real RNG=seed and pseudo RNG=10000+seed; identical steps share trajectory and validation values',
            'bootstrap_ci': source_protocol['confidence_interval'], 'source_dir': str(SOURCE.relative_to(ROOT)), 'source_sha256': hashes,
            'pseudo_selected_rows': selected_counts, 'script_sha256': original.digest(Path(__file__)),
            'model': source_protocol['model_design']['physical'],
            'environment': {'python': platform.python_version(), 'torch': torch.__version__, 'intraop_threads_per_fold': 1}}
    path.mkdir(parents=True, exist_ok=True)
    with (path / 'protocol.json').open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(spec, ensure_ascii=False, indent=2) + '\n')
    original.note(f'Frozen Physical bridge caps, 5 folds and {len(hashes)} read-only formal source hashes')


def check_source(spec):
    if original.digest(Path(__file__)) != spec['script_sha256']:
        raise ValueError('Bridge code changed after freeze')
    for name, digest in spec['source_sha256'].items():
        if original.digest(SOURCE / name) != digest:
            raise ValueError(f'Existing formal artifact changed after freeze: {name}')


def run_fold(path, dataset, source_protocol, part, smoke):
    machine, cohort, x, stages, slices, widths, _ = dataset
    fold, fit, val, test, _ = part
    if (len(fit) + original.BATCH_SIZE - 1) // original.BATCH_SIZE != 8:
        raise ValueError('Bridge requires the frozen eight-step real-label traversal')
    manifest, px, manifest_hash = load_pseudo(machine, cohort, stages, part)
    caps = (8, 16) if smoke else CAPS
    y = cohort.Target_Hardness.to_numpy()
    query = x[val] if smoke else np.concatenate([x[val], x[test]])
    fx, transformed, px = original.BASE.preprocess_fold(x[fit], query, px)
    center, scale = y[fit].mean(), max(y[fit].std(), 1e-6)

    def sequence(flat):
        return torch.tensor(original.BASE.to_multistage(flat, slices, widths, original.SEQ), dtype=torch.float32)

    fx, vx, px = sequence(fx), sequence(transformed[:len(val)]), sequence(px)
    fy, vy, py = [torch.tensor((values - center) / scale, dtype=torch.float32)
                  for values in [y[fit], y[val], manifest.y_pseudo.to_numpy()]]
    pw = torch.tensor(manifest.full_weight.to_numpy(), dtype=torch.float32)
    spec = source_protocol['model_design']['physical']
    output = path / ('smoke' if smoke else f'fold_{fold}')
    output.mkdir(exist_ok=False)
    runs, predictions, curves = [], [], []
    old_curves = pd.read_csv(SOURCE / f'fold_{fold}/validation_curves.csv').query('model == "physical"')
    for condition in original.PRIMARY:
        additive = condition == original.PRIMARY[1]
        selected = slice(None) if additive else slice(0, 0)
        for seed in (0,) if smoke else original.SEEDS:
            original.BASE.set_seed(seed)
            model = original.new_model('physical', spec, fx.shape[2])
            if original.legacy.count_parameters(model) != spec['parameter_count']:
                raise ValueError('Frozen Physical architecture parameter count changed')
            checkpoints, history = train_trajectory(model, fx, fy, vx, vy, px[selected], py[selected], pw[selected], seed, caps)
            trajectory = f'fold_{fold}-{condition}-{seed}'
            key = {'fold': fold, 'condition': condition, 'seed': seed, 'trajectory': trajectory}
            curves.extend({**key, **row} for row in history)
            old = old_curves.query('condition == @condition and seed == @seed').sort_values('epoch').validation_mse_scaled.to_numpy()
            prefix = np.asarray([row['validation_mse_scaled'] for row in history[:len(old)]])
            prefix_max_diff = float(np.max(np.abs(prefix - old[:len(prefix)])))
            if prefix_max_diff > 1e-6:
                raise ValueError(f'{trajectory}: reproduced v0.2 validation prefix changed by {prefix_max_diff:.4g}')
            design_cells = [cell for cell, (label, _) in CELLS.items() if label == condition]
            for cell, cap in zip(design_cells, caps, strict=True):
                checkpoint = checkpoints[cap]
                ckpt = output / f'{cell}_seed_{seed}.pt'
                torch.save({'config': {**key, 'cell': cell, 'cap': cap}, **checkpoint}, ckpt)
                run = {**key, 'cell': cell, 'budget_cap': cap, **checkpoint['summary'],
                       'source_prefix_validation_rounds': len(prefix), 'source_prefix_max_abs_diff': prefix_max_diff,
                       'candidate_count': len(pw) if additive else 0, 'candidate_weight_sum': float(pw.sum()) if additive else 0.,
                       'checkpoint_sha256': original.digest(ckpt)}
                runs.append(run)
                if not smoke:
                    model.load_state_dict(checkpoint['state'])
                    model.eval()
                    with torch.no_grad():
                        predicted = model(sequence(transformed[len(val):])).reshape(-1).numpy() * scale + center
                    rows = cohort.iloc[test][['tablet_label_id', 'Batch_ID', 'Target_Hardness']]
                    predictions.append(rows.assign(fold=fold, seed=seed, cell=cell, predicted=predicted))
            original.note(f'Fold {fold} | {condition} | seed {seed} | {caps[-1]} updates completed')
    pd.DataFrame(runs).to_csv(output / 'runs.csv', index=False)
    pd.DataFrame(curves).to_csv(output / 'validation_curves.csv', index=False)
    if not smoke:
        pd.concat(predictions, ignore_index=True).to_csv(output / 'predictions.csv', index=False)
    original.write_json(output / 'complete.json', {'fold': fold, 'smoke': smoke, 'test_predictions': not smoke,
                                                  'trajectories': len(runs) // 2, 'budget_snapshots': len(runs),
                                                  'source_pseudo_manifest_sha256': manifest_hash})


def summarize(path):
    parts = [path / f'fold_{i}' for i in FOLDS]
    prediction_parts, run_parts, curve_parts = [], [], []
    assignment = pd.read_csv(SOURCE / 'fold_assignment.csv').query('role == "test"')
    key = ['cell', 'seed', 'fold', 'Batch_ID', 'tablet_label_id']
    for part in parts:
        seal = json.loads((part / 'complete.json').read_text(encoding='utf-8'))
        fold = seal['fold']
        if seal['smoke'] or not seal['test_predictions'] or seal['trajectories'] != 6:
            raise ValueError(f'Invalid completion seal: {part}')
        predictions = pd.read_csv(part / 'predictions.csv')
        runs = pd.read_csv(part / 'runs.csv')
        curves = pd.read_csv(part / 'validation_curves.csv')
        expected = assignment.loc[assignment.fold.eq(fold), key[2:]].sort_values(key[2:]).reset_index(drop=True)
        for _, per_cell in predictions.groupby(key[:2]):
            pd.testing.assert_frame_equal(per_cell[key[2:]].sort_values(key[2:]).reset_index(drop=True), expected)
        if predictions.duplicated(key).any() or len(predictions) != 12 * len(expected) or len(runs) != 12 or len(curves) != 6 * 88:
            raise ValueError(f'Incomplete or duplicate prediction, run or validation records: {part}')
        for run in runs.itertuples():
            states = torch.load(part / f'{run.cell}_seed_{run.seed}.pt', weights_only=True)
            history = curves.query('trajectory == @run.trajectory').sort_values('updates')
            if history.updates.tolist() != list(range(8, 705, 8)):
                raise ValueError(f'Irregular validation schedule: {run.trajectory}')
            best_loss = np.inf
            for row in history.loc[history.updates.le(run.budget_cap)].itertuples():
                if validation_improved(row.validation_mse_scaled, best_loss):
                    best_loss, best_updates = row.validation_mse_scaled, row.updates
            if (not np.isclose(best_loss, run.validation_mse_scaled, rtol=0, atol=1e-12) or best_updates != run.selected_updates
                    or run.selected_updates != states['summary']['selected_updates']
                    or original.digest(part / f'{run.cell}_seed_{run.seed}.pt') != run.checkpoint_sha256):
                raise ValueError(f'Selection or saved checkpoint mismatch: {run.trajectory} {run.cell}')
        prediction_parts.append(predictions)
        run_parts.append(runs)
        curve_parts.append(curves)
    predictions = pd.concat(prediction_parts, ignore_index=True)
    predictions['absolute_error'] = (predictions.predicted - predictions.Target_Hardness).abs()
    if len(predictions) != 4716 or not np.isfinite(predictions.absolute_error).all():
        raise ValueError('The bridge should have 4 conditions x 3 seeds x 393 finite predictions')
    predictions.to_csv(path / 'predictions.csv', index=False)
    pd.concat(run_parts, ignore_index=True).to_csv(path / 'runs.csv', index=False)
    pd.concat(curve_parts, ignore_index=True).to_csv(path / 'validation_curves.csv', index=False)
    batch = predictions.groupby(['fold', 'Batch_ID', 'cell'], as_index=False).absolute_error.mean()
    wide = batch.pivot(index=['fold', 'Batch_ID'], columns='cell', values='absolute_error')
    if len(wide) != 67 or wide.isna().any().any():
        raise ValueError('Batch metrics must have exactly 67 complete matched rows')
    wide.to_csv(path / 'batch_mae.csv')
    cell_stats = pd.DataFrame({'batch_equal_mae': wide.mean(), 'sample_equal_mae': predictions.groupby('cell').absolute_error.mean()})
    cell_stats.to_csv(path / 'metrics.csv')
    deltas = batch_contrasts(wide)
    deltas.to_csv(path / 'paired_batch_differences.csv')
    deltas.groupby('fold').mean().to_csv(path / 'paired_fold_differences.csv')
    results = []
    for name, values in deltas.items():
        lower, upper = original.interval(values.to_numpy())
        fold_delta = values.groupby('fold').mean()
        results.append({'contrast': name, 'delta_batch_equal_mae': values.mean(), 'ci95_low_descriptive': lower,
                        'ci95_high_descriptive': upper, 'negative_batches': int(values.lt(0).sum()),
                        'negative_folds': int(fold_delta.lt(0).sum()), 'positive_folds': int(fold_delta.gt(0).sum())})
    pd.DataFrame(results).to_csv(path / 'contrasts.csv', index=False)
    original.write_json(path / 'complete.json', {'folds': FOLDS, 'labels': 393, 'batches': 67, 'test_predictions': len(predictions),
                                                'trajectories': 30, 'checkpoint_count': 60,
                                                'metrics_sha256': original.digest(path / 'metrics.csv'),
                                                'contrasts_sha256': original.digest(path / 'contrasts.csv')})
    original.note('Verified complete bridge: 30 trajectories, 60 checkpoint snapshots, 4716 matched predictions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'smoke', 'fold', 'summarize'))
    parser.add_argument('--fold', type=int, default=1, choices=FOLDS)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.mode != 'prepare':
            check_source(json.loads((args.out / 'protocol.json').read_text(encoding='utf-8')))
        if args.mode == 'summarize':
            summarize(args.out)
            return
        dataset = original.machine_and_labels()
        protocol, parts = formal_evidence(dataset)
        if args.mode == 'prepare':
            freeze(args.out, dataset, protocol, parts)
        else:
            run_fold(args.out, dataset, protocol, parts[args.fold - 1], args.mode == 'smoke')


if __name__ == '__main__':
    main()
