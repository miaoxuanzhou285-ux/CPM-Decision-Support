"""Physical pseudo-label weight-dose exploration at the frozen 704-step budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_stage1_physical_budget_bridge as bridge


BASE = bridge.original
OUT = bridge.OUT.with_name('stage1_physical_weight_dose')
CAP = 704
DOSES = {'E': 3.68, 'F': 7.72}
BASELINES = {'C': 0., 'D': 1.}
TEST_KEYS = ['fold', 'Batch_ID', 'tablet_label_id']
RECORD_KEYS = ['fold', 'seed', 'cell']


def scale_weights(weights, multiplier):
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError('A pseudo weight multiplier must be positive and finite')
    return weights * multiplier


def cumulative_weights(weights, seed, marks):
    """Replay the frozen pseudo-batch sampler to audit cumulative exposures."""
    sampler = np.random.default_rng(10000 + seed)
    result, total = {}, 0.
    for step in range(1, max(marks) + 1):
        indices = sampler.choice(len(weights), min(BASE.BATCH_SIZE, len(weights)), replace=False)
        total += float(weights[indices].sum())
        if step in marks:
            result[step] = total
    return result


def dose_contrasts(wide):
    return pd.DataFrame({'E_minus_D': wide.E - wide.D, 'F_minus_D': wide.F - wide.D,
                         'F_minus_E': wide.F - wide.E, 'E_minus_C': wide.E - wide.C,
                         'F_minus_C': wide.F - wide.C}, index=wide.index)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify_keys(predictions):
    expected = pd.read_csv(bridge.SOURCE / 'fold_assignment.csv').query('role == "test"')[TEST_KEYS]
    expected = expected.sort_values(TEST_KEYS).reset_index(drop=True)
    for _, values in predictions.groupby(['seed', 'cell']):
        pd.testing.assert_frame_equal(values[TEST_KEYS].sort_values(TEST_KEYS).reset_index(drop=True), expected)
    if predictions.duplicated(['seed', 'cell', *TEST_KEYS]).any():
        raise ValueError('Duplicate prediction keys')
    if not np.isfinite(predictions[['predicted', 'Target_Hardness']].to_numpy()).all():
        raise ValueError('Nonfinite held-out prediction or target')


def frozen_baselines():
    seal = load_json(bridge.OUT / 'complete.json')
    verify = ['metrics', 'contrasts']
    if (seal['trajectories'], seal['test_predictions'], seal['labels'], seal['batches']) != (30, 4716, 393, 67):
        raise ValueError('Incomplete bridge source')
    for name in verify:
        if BASE.digest(bridge.OUT / f'{name}.csv') != seal[f'{name}_sha256']:
            raise ValueError(f'Changed bridge source: {name}')
    records = pd.read_csv(bridge.OUT / 'runs.csv', float_precision='round_trip').query('cell in ["C", "D"]').copy()
    pooled = pd.read_csv(bridge.OUT / 'predictions.csv', float_precision='round_trip').query('cell in ["C", "D"]').copy()
    parts = pd.concat([pd.read_csv(bridge.OUT / f'fold_{i}/predictions.csv', float_precision='round_trip') for i in bridge.FOLDS])
    parts = parts.query('cell in ["C", "D"]')
    sort = ['seed', 'cell', *TEST_KEYS]
    pd.testing.assert_frame_equal(pooled[list(parts.columns)].sort_values(sort).reset_index(drop=True),
                                  parts.sort_values(sort).reset_index(drop=True))
    if len(records) != 30 or records.duplicated(RECORD_KEYS).any() or not records.updates.eq(CAP).all() or len(pooled) != 2358:
        raise ValueError('Unexpected baseline budgets, records or cohort')
    verify_keys(pooled)
    recomputed = (pooled.predicted - pooled.Target_Hardness).abs().groupby([pooled.cell, pooled.fold, pooled.Batch_ID]).mean().groupby('cell').mean()
    published = pd.read_csv(bridge.OUT / 'metrics.csv').set_index('cell').loc[list(BASELINES), 'batch_equal_mae']
    np.testing.assert_allclose(recomputed, published, atol=1e-12, rtol=0)
    return pooled, records


def freeze(path, dataset, parts):
    bridge_spec = load_json(bridge.OUT / 'protocol.json')
    bridge.check_source(bridge_spec)
    frozen_baselines()
    machine, cohort, _, stages, _, _, _ = dataset
    selected = {str(part[0]): len(bridge.load_pseudo(machine, cohort, stages, part)[0]) for part in parts}
    hashes = {str(file.relative_to(bridge.ROOT)): BASE.digest(file)
              for folder in (bridge.SOURCE, bridge.OUT) for file in sorted(folder.rglob('*')) if file.is_file()}
    for entry in (Path(bridge.__file__), Path(BASE.__file__), Path(__file__)):
        hashes[str(entry.relative_to(bridge.ROOT))] = BASE.digest(entry)
    spec = {'version': 'stage1_physical_weight_dose', 'status': 'exploratory', 'labels': 393, 'batches': 67,
            'folds': bridge.FOLDS, 'optimizer_seeds': BASE.SEEDS, 'updates': CAP, 'validation_period_updates': 8,
            'checkpoint_rule': bridge_spec['checkpoint_rule'], 'optimizer': bridge_spec['optimizer'],
            'preprocessing': bridge_spec['preprocessing'], 'resampling': bridge_spec['resampling'],
            'condition_multipliers': {**BASELINES, **DOSES}, 'real_label_weight': 1,
            'dose_operation': 'Multiply the frozen retained pseudo-label full weight by the exact nominal constant before training. No clipping. Reuse original C and D test predictions.',
            'inference': 'Descriptive paired Batch bootstrap, 10000 draws, seed 20261124, no multiple-testing adjustment.',
            'source_sha256': hashes, 'selected_pseudo_rows': selected}
    path.mkdir(parents=True, exist_ok=True)
    with (path / 'protocol.json').open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(spec, ensure_ascii=False, indent=2) + '\n')
    BASE.note(f'Frozen weight-dose experiment and {len(hashes)} dependency hashes')


def check_source(spec):
    for file, sha in spec['source_sha256'].items():
        if BASE.digest(bridge.ROOT / file) != sha:
            raise ValueError(f'Frozen dependency changed: {file}')


def run_fold(path, dataset, source_protocol, part, smoke):
    machine, cohort, x, stages, slices, widths, _ = dataset
    fold, fit, val, test, _ = part
    if (len(fit) + BASE.BATCH_SIZE - 1) // BASE.BATCH_SIZE != 8:
        raise ValueError('Expected eight updates per real-label traversal')
    manifest, raw_pseudo, manifest_hash = bridge.load_pseudo(machine, cohort, stages, part)
    query = x[val] if smoke else np.concatenate([x[val], x[test]])
    fit_x, query_x, pseudo_x = BASE.BASE.preprocess_fold(x[fit], query, raw_pseudo)
    y = cohort.Target_Hardness.to_numpy()
    center, scale = y[fit].mean(), max(y[fit].std(), 1e-6)

    def tensor(values):
        return torch.tensor(values, dtype=torch.float32)

    def sequence(values):
        return tensor(BASE.BASE.to_multistage(values, slices, widths, BASE.SEQ))

    fx, vx, px = sequence(fit_x), sequence(query_x[:len(val)]), sequence(pseudo_x)
    fy, vy, py = [tensor((a - center) / scale) for a in (y[fit], y[val], manifest.y_pseudo.to_numpy())]
    original_weights = tensor(manifest.full_weight.to_numpy())
    physical = source_protocol['model_design']['physical']
    cap = 16 if smoke else CAP
    folder = path / ('smoke' if smoke else f'fold_{fold}')
    folder.mkdir(exist_ok=False)
    runs, histories, predictions = [], [], []
    reference_runs = pd.read_csv(bridge.OUT / f'fold_{fold}/runs.csv', float_precision='round_trip').query('cell == "D"').set_index('seed')
    doses = {**DOSES, 'D_control': 1.} if smoke else DOSES
    for cell, multiplier in doses.items():
        weights = scale_weights(original_weights, multiplier)
        for seed in (0,) if smoke else BASE.SEEDS:
            BASE.BASE.set_seed(seed)
            model = BASE.new_model('physical', physical, fx.shape[2])
            if BASE.legacy.count_parameters(model) != physical['parameter_count']:
                raise ValueError('Unexpected Physical parameter count')
            checkpoints, history = bridge.train_trajectory(model, fx, fy, vx, vy, px, py, weights, seed, (cap,))
            checkpoint = checkpoints[cap]
            record = checkpoint['summary']
            marks = (record['selected_updates'], cap)
            replay = cumulative_weights(weights, seed, marks)
            baseline_replay = cumulative_weights(original_weights, seed, (cap,))
            if not np.isclose(replay[cap], record['pseudo_cumulative_weight'], atol=1e-10, rtol=0):
                raise ValueError('Dose sampled weights changed relative to replay')
            if not np.isclose(replay[cap] / baseline_replay[cap], multiplier, atol=1e-6, rtol=0):
                raise ValueError('Unexpected realized multiplier')
            if not smoke and not np.isclose(baseline_replay[cap], reference_runs.loc[seed, 'pseudo_cumulative_weight'], atol=1e-9, rtol=0):
                raise ValueError('Frozen D pseudo sampler replay differs')
            prefix_max_error = None
            if cell == 'D_control':
                original_curve = pd.read_csv(bridge.OUT / f'fold_{fold}/validation_curves.csv').query('condition == "gate_and_downweight" and seed == @seed')
                difference = original_curve.head(cap // 8).validation_mse_scaled.to_numpy() - [v['validation_mse_scaled'] for v in history]
                prefix_max_error = float(np.abs(difference).max())
                if prefix_max_error > 1e-6:
                    raise ValueError('D control smoke validation prefix changed')
            key = {'fold': fold, 'seed': seed, 'cell': cell, 'multiplier': multiplier}
            checkpoint_path = folder / f'{cell}_seed_{seed}.pt'
            torch.save({'config': key, **checkpoint}, checkpoint_path)
            runs.append({**key, **record, 'pseudo_to_real_weight_704_or_smoke_cap': replay[cap] / record['real_exposures'],
                         'pseudo_to_real_weight_selected': replay[marks[0]] / (marks[0] // 8 * len(fit)),
                         'realized_multiplier': replay[cap] / baseline_replay[cap], 'D_control_prefix_error': prefix_max_error,
                         'checkpoint_sha256': BASE.digest(checkpoint_path)})
            histories.extend({**key, **row} for row in history)
            if not smoke:
                model.load_state_dict(checkpoint['state'])
                model.eval()
                with torch.no_grad():
                    prediction = model(sequence(query_x[len(val):])).reshape(-1).numpy() * scale + center
                predictions.append(cohort.iloc[test][['tablet_label_id', 'Batch_ID', 'Target_Hardness']].assign(**key, predicted=prediction))
            BASE.note(f'Fold {fold} | {cell} | seed {seed} | {cap} updates completed')
    pd.DataFrame(runs).to_csv(folder / 'runs.csv', index=False)
    pd.DataFrame(histories).to_csv(folder / 'validation_curves.csv', index=False)
    if not smoke:
        pd.concat(predictions, ignore_index=True).to_csv(folder / 'predictions.csv', index=False)
    BASE.write_json(folder / 'complete.json', {'fold': fold, 'smoke': smoke, 'test_predictions': not smoke,
                                             'trajectories': len(runs), 'pseudo_source_sha256': manifest_hash})


def summarize(path):
    primary, baselines = frozen_baselines()
    base_runs = baselines.assign(multiplier=baselines.cell.map(BASELINES), provenance='reused_bridge_C_D')
    parts = [path / f'fold_{fold}' for fold in bridge.FOLDS]
    rows, curves, records = [], [], []
    for folder in parts:
        seal = load_json(folder / 'complete.json')
        runs = pd.read_csv(folder / 'runs.csv', float_precision='round_trip')
        curve = pd.read_csv(folder / 'validation_curves.csv', float_precision='round_trip')
        if seal['smoke'] or not seal['test_predictions'] or len(runs) != 6 or seal['trajectories'] != 6 or len(curve) != 528:
            raise ValueError(f'Incomplete fold result: {folder}')
        if not runs.updates.eq(CAP).all() or not runs.pseudo_exposures.eq(CAP * 32).all():
            raise ValueError(f'Unequal or incomplete approved optimizer budget: {folder}')
        for run in runs.itertuples():
            values = curve.query('cell == @run.cell and seed == @run.seed').sort_values('updates')
            if values.updates.tolist() != list(range(8, CAP + 1, 8)):
                raise ValueError('Validation schedule changed')
            best_loss = np.inf
            for row in values.itertuples():
                if bridge.validation_improved(row.validation_mse_scaled, best_loss):
                    best_loss, best_updates = row.validation_mse_scaled, row.updates
            ckpt = folder / f'{run.cell}_seed_{run.seed}.pt'
            saved = torch.load(ckpt, weights_only=True)['summary']
            if (best_updates != run.selected_updates or best_updates != saved['selected_updates']
                    or not np.isclose(best_loss, run.validation_mse_scaled, atol=1e-12, rtol=0)
                    or BASE.digest(ckpt) != run.checkpoint_sha256):
                raise ValueError('Validation-selected checkpoint mismatch')
        rows.append(pd.read_csv(folder / 'predictions.csv', float_precision='round_trip'))
        curves.append(curve)
        records.append(runs.assign(provenance='new_weight_dose_fit'))
    predictions = pd.concat([primary.assign(multiplier=primary.cell.map(BASELINES), provenance='reused_bridge_C_D'),
                             pd.concat(rows).assign(provenance='new_weight_dose_fit')], ignore_index=True)
    verify_keys(predictions)
    if len(predictions) != 4716 or predictions.groupby(TEST_KEYS).Target_Hardness.nunique().ne(1).any():
        raise ValueError('Dose predictions do not use the paired frozen target population')
    predictions['absolute_error'] = (predictions.predicted - predictions.Target_Hardness).abs()
    predictions.to_csv(path / 'predictions.csv', index=False)
    pd.concat(curves, ignore_index=True).to_csv(path / 'validation_curves.csv', index=False)
    pd.concat([base_runs, *records], ignore_index=True).to_csv(path / 'runs.csv', index=False)
    batch = predictions.groupby(['fold', 'Batch_ID', 'cell']).absolute_error.mean().unstack('cell')
    if len(batch) != 67 or batch.isna().any().any():
        raise ValueError('Expected 67 complete paired Batch rows')
    batch.to_csv(path / 'batch_mae.csv')
    batch_count = predictions.groupby(['fold', 'Batch_ID']).tablet_label_id.nunique()
    pd.DataFrame({'batch_equal_mae': batch.mean(), 'sample_equal_mae': predictions.groupby('cell').absolute_error.mean(),
                  'worst_batch_mae': batch.max()}).to_csv(path / 'metrics.csv')
    deltas = dose_contrasts(batch)
    deltas.to_csv(path / 'paired_batch_differences.csv')
    deltas.groupby('fold').mean().to_csv(path / 'paired_fold_differences.csv')
    reported = []
    for name, values in deltas.items():
        low, high = BASE.interval(values.to_numpy())
        fold_delta = values.groupby('fold').mean()
        worst = values.idxmax()
        reported.append({'contrast': name, 'delta_batch_equal_mae': values.mean(), 'ci95_low_descriptive': low,
                         'ci95_high_descriptive': high, 'negative_batches': int(values.lt(0).sum()),
                         'positive_batches': int(values.gt(0).sum()), 'zero_batches': int(values.eq(0).sum()),
                         'negative_folds': int(fold_delta.lt(0).sum()), 'positive_folds': int(fold_delta.gt(0).sum()),
                         'zero_folds': int(fold_delta.eq(0).sum()), 'max_batch_delta': values.loc[worst],
                         'max_batch_delta_fold': int(worst[0]), 'max_batch_delta_batch': int(worst[1]),
                         'max_batch_delta_labels': int(batch_count.loc[worst])})
    pd.DataFrame(reported).to_csv(path / 'contrasts.csv', index=False)
    hashes = {name: BASE.digest(path / name) for name in ('metrics.csv', 'contrasts.csv', 'predictions.csv')}
    BASE.write_json(path / 'complete.json', {'new_trajectories': 30, 'reused_trajectories': 30, 'labels': 393,
                                            'batches': 67, 'predictions': 4716, 'hashes': hashes})
    BASE.note('Verified dose results: 30 new trajectories and 4716 matched predictions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'smoke', 'fold', 'summarize'))
    parser.add_argument('--fold', default=1, type=int, choices=bridge.FOLDS)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.mode != 'prepare':
            check_source(load_json(args.out / 'protocol.json'))
        if args.mode == 'summarize':
            summarize(args.out)
            return
        dataset = BASE.machine_and_labels()
        source, parts = bridge.formal_evidence(dataset)
        if args.mode == 'prepare':
            freeze(args.out, dataset, parts)
        else:
            run_fold(args.out, dataset, source, parts[args.fold - 1], args.mode == 'smoke')


if __name__ == '__main__':
    main()
