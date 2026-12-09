"""Run the confirmed EXP-X07 time-axis sensitivity experiment."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
import shutil
import time

import numpy as np
import pandas as pd
import sklearn
import torch
from threadpoolctl import threadpool_limits

import run_stage1_entered_floor as v02
import run_stage1_physical_budget_bridge as bridge
import stage1_time_axis_model as fix


ROOT = v02.legacy.ROOT
OLD = v02.OUT
OUT = OLD.with_name('stage1_entered_floor_v02_time_axis_sensitivity')
FOLDS = tuple(range(1, 6))
ARMS = (
    ('physical', 'real_only'), ('physical', 'gate_and_downweight'),
    *((f'random_{seed}', 'gate_and_downweight') for seed in v02.GROUP_SEEDS),
)
BASELINES = (
    ('flat_mlp', 'gate_and_downweight'), ('single_stream', 'gate_and_downweight'),
    ('hgb', 'teacher'), ('rf', 'teacher'), ('bootstrap_teacher', 'teacher'),
)
KEYS = ['fold', 'model', 'condition', 'seed']
TEST_KEYS = ['fold', 'tablet_label_id', 'Batch_ID']
MSE_ATOL = 1e-6
WEIGHT_ATOL = 1e-9


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision='round_trip', **kwargs)


def seal_files(files, base):
    return {str(path.relative_to(base)): v02.digest(path) for path in files}


def check_hashes(base, hashes):
    for name, expected in hashes.items():
        if v02.digest(base / name) != expected:
            raise ValueError(f'SHA-256 mismatch: {base / name}')


def select_arms(table, arms):
    return table.loc[pd.MultiIndex.from_frame(table[['model', 'condition']]).isin(arms)]


def audit_teacher(dataset, part):
    machine, cohort, _, stages, _, _, _ = dataset
    fold, fit, _, test, cross = part
    kept, _, digest = bridge.load_pseudo(machine, cohort, stages, part)
    source = OLD / f'fold_{fold}'
    manifest = read_csv(source / 'pseudo_manifest.csv')
    built, _, _, _ = v02.BASE.build_windows(manifest, machine, stages, v02.SEQ)
    pd.testing.assert_frame_equal(built, manifest)
    audit = read_json(source / 'teacher_audit.json')
    gate = manifest.disagreement.le(manifest.disagreement.quantile(.75)) & manifest.spread.le(manifest.spread.quantile(.75))
    pd.testing.assert_series_equal(gate, manifest.gate_retained, check_names=False)
    scale = max(manifest.loc[gate, 'spread'].median(), 1e-8)
    np.testing.assert_allclose(
        list(audit['thresholds'].values()),
        [manifest.disagreement.quantile(.75), manifest.spread.quantile(.75), scale],
        rtol=0, atol=1e-14,
    )
    np.testing.assert_allclose(manifest.reliability_weight, .5 / (1 + (manifest.spread / scale)**2), rtol=1e-14)
    truth = cohort.iloc[fit][['tablet_label_id', 'Batch_ID', 'Target_Hardness']].assign(crossfit_fold=cross[fit])
    observed = read_csv(source / 'crossfit_real_predictions.csv')
    pd.testing.assert_frame_equal(
        truth.sort_values('tablet_label_id').reset_index(drop=True),
        observed[truth.columns].sort_values('tablet_label_id').reset_index(drop=True),
    )
    assert np.isfinite(observed[['predicted', 'spread', 'disagreement']]).all().all()
    assert audit['fold'] == fold and [s['crossfit_fold'] for s in audit['splits']] == [1, 2, 3, 4, 0]
    for split in audit['splits']:
        inner = split['crossfit_fold']
        train = np.unique(cohort.Batch_ID.iloc[fit[cross[fit] != inner]])
        query = np.unique(cohort.Batch_ID.iloc[fit[cross[fit] == inner] if inner else test])
        assert not set(train) & set(query)
        assert split['train_batches'] == train.tolist() and split['prediction_batches'] == query.tolist()
        assert split['model_members'] == 60 and len(split['draws']) == 30
        seed = v02.TEACHER_SEED + 1000 * fold + 100 * inner
        rng = np.random.default_rng(seed)
        for rep, draw in enumerate(split['draws']):
            assert draw == {
                'replicate': rep + 1, 'HGB_seed': seed + 2 * rep, 'RF_seed': seed + 2 * rep + 1,
                'sampled_batches': rng.choice(train, len(train), replace=True).tolist(),
            }
    return {'fold': fold, 'candidates': len(manifest), 'retained': len(kept), 'sha256': digest, 'audited_draws': 150}


def freeze(dataset, source_protocol, parts):
    bridge_protocol = read_json(bridge.OUT / 'protocol.json')
    check_hashes(OLD, bridge_protocol['source_sha256'])
    dose_protocol = read_json(OLD.with_name('stage1_physical_weight_dose') / 'protocol.json')
    check_hashes(ROOT, dose_protocol['source_sha256'])
    environment = {'python': platform.python_version(), 'platform': platform.platform(), 'torch': str(torch.__version__),
                   'sklearn': sklearn.__version__, 'pandas': pd.__version__, 'numpy': np.__version__}
    assert all(source_protocol[k] == environment[k] for k in ('python', 'torch', 'sklearn', 'pandas', 'numpy'))
    p = read_csv(OLD / 'predictions.csv', usecols=TEST_KEYS + KEYS[1:] + ['predicted'])
    reuse = select_arms(p, BASELINES)
    old_core = select_arms(p, ARMS)
    assert len(reuse) == 3537 and len(old_core) == 8253
    assignments = read_csv(OLD / 'fold_assignment.csv')
    reference = assignments.query('role == "test"')[TEST_KEYS].sort_values(TEST_KEYS).reset_index(drop=True)
    for _, rows in pd.concat([reuse, old_core]).groupby(KEYS[1:]):
        pd.testing.assert_frame_equal(rows[TEST_KEYS].sort_values(TEST_KEYS).reset_index(drop=True), reference)
        assert np.isfinite(rows.predicted).all()
    audits = []
    for part in parts:
        fold = part[0]
        saved = read_csv(OLD / f'fold_{fold}' / 'predictions.csv', usecols=p.columns)
        pd.testing.assert_frame_equal(p[p.fold.eq(fold)].reset_index(drop=True), saved[p.columns])
        audits.append(audit_teacher(dataset, part))
        v02.note(f'Frozen-source audit fold {fold} passed')
    OUT.mkdir(exist_ok=False)
    frozen_dir = OUT / 'frozen'
    frozen_dir.mkdir()
    names = ['cohort_audit.csv', 'fold_assignment.csv', 'protocol.json']
    for fold in FOLDS:
        names += [f'fold_{fold}/{name}' for name in ('pseudo_manifest.csv', 'teacher_audit.json', 'crossfit_real_predictions.csv')]
    for name in names:
        dest = frozen_dir / name
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(OLD / name, dest)
        assert v02.digest(dest) == v02.digest(OLD / name)
    sources = dict(source_protocol['files_sha256'])
    sources.update({
        str((OLD / path).relative_to(ROOT)): digest
        for path, digest in bridge_protocol['source_sha256'].items()
    })
    sources.update(seal_files([Path(__file__), Path(fix.__file__), Path(bridge.__file__)], ROOT))
    protocol = {
        'experiment': 'EXP-X07', 'decision': 'D08', 'status': 'confirmed 2026-11-30 Asia/Shanghai',
        'scope': 'exploratory implementation sensitivity on previously viewed outer tests',
        'condition': 'only positional encoding switches from sample index to time index',
        'folds': FOLDS, 'arms': ARMS, 'reuse_baselines': BASELINES, 'seeds': v02.SEEDS,
        'trainer': 'unchanged v0.2 student_train, use its constants and validation selection',
        'v02_config': 'frozen/protocol.json', 'source_sha256': sources,
        'copy_sha256': seal_files([frozen_dir / name for name in names], OUT),
        'teacher_audit': audits, 'environment': environment,
        'preflight': {'fold': 1, 'seeds': v02.SEEDS, 'arms': ARMS, 'mse_atol': MSE_ATOL,
                      'weight_atol': WEIGHT_ATOL, 'external_predictions': False},
        'evaluation': {'primary_mae': 'equal Batch_ID', 'r2': 'pooled by optimization seed, then mean',
                       'interval': 'paired Batch bootstrap, 10000 draws, seed 20261124',
                       'delta_tau': [None, None]},
    }
    v02.write_json(OUT / 'protocol.json', protocol)
    (OUT / 'protocol.sha256').write_text(v02.digest(OUT / 'protocol.json') + '\n', encoding='ascii')
    v02.note('EXP-X07 frozen')


def check_frozen():
    assert (OUT / 'protocol.sha256').read_text(encoding='ascii').strip() == v02.digest(OUT / 'protocol.json')
    protocol = read_json(OUT / 'protocol.json')
    check_hashes(ROOT, protocol['source_sha256'])
    check_hashes(OUT, protocol['copy_sha256'])


def digest_tensor(tensor):
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def exposure_replay(seed, pool_size, updates):
    rng = np.random.default_rng(10000 + seed)
    count = np.zeros(pool_size, dtype=int)
    if pool_size:
        for _ in range(updates):
            count[rng.choice(pool_size, min(v02.BATCH_SIZE, pool_size), replace=False)] += 1
    return count


def batch_exposures(manifest, total, selected, key):
    rows = manifest[['Batch_ID', 'row_idx']].copy()
    rows['pseudo_exposures'] = total
    rows['weighted_exposures'] = total * manifest.reliability_weight
    rows['selected_pseudo_exposures'] = selected
    rows['selected_weighted_exposures'] = selected * manifest.reliability_weight
    return rows.groupby('Batch_ID', as_index=False).sum(numeric_only=True).drop(columns='row_idx').assign(**key)


def checkpoint_diagnostics(model, tf, tv, tp, yfit, yval, pseudo, center, scale):
    model.eval()
    with torch.inference_mode():
        fit_prediction = model(tf).reshape(-1).numpy() * scale + center
        val_prediction = model(tv).reshape(-1).numpy() * scale + center
        pseudo_prediction = np.concatenate([
            model(batch).reshape(-1).numpy() for batch in tp.split(128)
        ]) * scale + center
    fit_err = np.abs(fit_prediction - yfit)
    val_err = np.abs(val_prediction - yval)
    pseudo_err = np.abs(pseudo_prediction - pseudo.y_pseudo.to_numpy())
    return {
        'fit_real_mae_kp': fit_err.mean(), 'fit_real_rmse_kp': np.sqrt(np.mean(fit_err**2)),
        'validation_real_mae_kp': val_err.mean(), 'validation_real_rmse_kp': np.sqrt(np.mean(val_err**2)),
        'retained_pool_teacher_mae_kp': pseudo_err.mean(),
        'retained_pool_teacher_weighted_mae_kp': np.average(pseudo_err, weights=pseudo.reliability_weight),
    }


def run_fold(dataset, protocol, part, preflight, dest):
    machine, cohort, x, stages, slices, widths, _ = dataset
    fold, fit, val, test, _ = part
    source = OUT / 'frozen' / f'fold_{fold}' / 'pseudo_manifest.csv'
    manifest = read_csv(source).query('gate_retained').reset_index(drop=True)
    rebuilt, px, _, _ = v02.BASE.build_windows(manifest, machine, stages, v02.SEQ)
    pd.testing.assert_frame_equal(rebuilt, manifest)
    y = cohort.Target_Hardness.to_numpy()
    query = x[val] if preflight else np.concatenate([x[val], x[test]])
    fx, joined, sx = v02.BASE.preprocess_fold(x[fit], query, px)
    center, scale = y[fit].mean(), max(y[fit].std(), 1e-6)
    fy, vy, py = [torch.tensor((values - center) / scale, dtype=torch.float32)
                  for values in (y[fit], y[val], manifest.y_pseudo.to_numpy())]
    sequences = [v02.BASE.to_multistage(a, slices, widths, v02.SEQ)
                 for a in (fx, joined[:len(val)], joined[len(val):], sx)]
    steps = (len(fit) + v02.BATCH_SIZE - 1) // v02.BATCH_SIZE
    assert steps == 8
    dest.mkdir(exist_ok=False)
    v02.write_json(dest / 'preprocessing.json', {
        'fit_rows': len(fit), 'validation_rows': len(val), 'fit_target_mean_kp': center, 'fit_target_std_kp': scale,
        'tensor_dtype': 'float32', 'ids_sha256': {name: digest_tensor(torch.tensor(cohort.tablet_label_id.iloc[ix].to_numpy()))
                                                for name, ix in [('fit', fit), ('validation', val)]},
        'input_sha256': {name: digest_tensor(torch.tensor(a, dtype=torch.float32))
                         for name, a in zip(('fit', 'validation', 'pseudo'), (*sequences[:2], sequences[-1]))},
        'pseudo_sha256': v02.digest(source),
    })
    records, curves, predictions, batches = [], [], [], []
    weights = manifest.reliability_weight.to_numpy()
    for name, condition in ARMS:
        spec = protocol['model_design'][name]
        tf, tv, tt, tp = [torch.tensor(a[:, :, spec['permutation']], dtype=torch.float32) for a in sequences]
        selection = slice(None) if condition == 'gate_and_downweight' else slice(0, 0)
        pool = manifest.iloc[selection]
        pweight = torch.tensor(weights[selection], dtype=torch.float32)
        for seed in v02.SEEDS:
            key = dict(fold=fold, model=name, condition=condition, seed=seed)
            v02.BASE.set_seed(seed)
            old_model = v02.new_model(name, spec, tf.shape[2])
            legacy_rng = torch.random.get_rng_state()
            v02.BASE.set_seed(seed)
            model = fix.new_model(name, spec, tf.shape[2])
            assert torch.equal(torch.random.get_rng_state(), legacy_rng)
            initial = old_model.state_dict()
            corrected = model.state_dict()
            assert initial.keys() == corrected.keys() and all(torch.equal(initial[k], corrected[k]) for k in initial)
            assert v02.legacy.count_parameters(model) == spec['parameter_count']
            if preflight:
                model = old_model
            start = time.perf_counter()
            stats, elapsed_exposures, history = v02.student_train(model, tf, fy, tv, vy, tp[selection], py[selection], pweight, seed)
            elapsed = time.perf_counter() - start
            best_steps = stats['best_epoch'] * steps
            assert stats['updates'] == len(history) * steps
            assert np.array_equal(elapsed_exposures, exposure_replay(seed, len(pool), stats['updates']))
            chosen_exposures = exposure_replay(seed, len(pool), best_steps)
            if len(pool):
                batches.append(batch_exposures(pool, elapsed_exposures, chosen_exposures, key))
            record = {
                **key, **stats, 'parameter_count': spec['parameter_count'], 'candidate_count': len(pool),
                'candidate_weight_sum': float(weights[selection].sum()), 'selected_updates': best_steps,
                'selected_real_exposures': stats['best_epoch'] * len(fit), 'selected_pseudo_exposures': int(chosen_exposures.sum()),
                'selected_pseudo_distinct_exposed': int(np.count_nonzero(chosen_exposures)),
                'selected_pseudo_cumulative_weight': float(chosen_exposures @ weights[selection]),
                'rng_after_initialization_sha256': digest_tensor(legacy_rng), 'training_seconds': elapsed,
            }
            with torch.inference_mode():
                selected_mse = float((model(tv).reshape(-1) - vy).square().mean())
            assert abs(selected_mse - stats['validation_mse_scaled']) <= MSE_ATOL
            if not preflight:
                record.update(checkpoint_diagnostics(model, tf, tv, tp, y[fit], y[val], manifest, center, scale))
                checkpoint = dest / f'{name}__{condition}__s{seed}.pt'
                torch.save(model.state_dict(), checkpoint)
                record['checkpoint_sha256'] = v02.digest(checkpoint)
                with torch.inference_mode():
                    pred = model(tt).reshape(-1).numpy() * scale + center
                predictions.append(cohort.iloc[test][['tablet_label_id', 'Batch_ID', 'Target_Hardness']].assign(**key, predicted=pred))
            records.append(record)
            curves.extend({**key, 'epoch': epoch, 'validation_mse_scaled': loss} for epoch, loss in enumerate(history, 1))
            v02.note(f'{dest.name}: {name} {condition} seed={seed} actual={stats["updates"]} selected={best_steps}')
    frames = {'runs.csv': pd.DataFrame(records), 'validation_curves.csv': pd.DataFrame(curves),
              'batch_pseudo_exposure.csv': pd.concat(batches, ignore_index=True)}
    if predictions:
        frames['predictions.csv'] = pd.concat(predictions, ignore_index=True)
    for name, frame in frames.items():
        frame.to_csv(dest / name, index=False)
    return frames


def certify_preflight(dest, frames):
    checks = {}
    for name, frame in frames.items():
        old = select_arms(read_csv(OLD / 'fold_1' / name), ARMS)
        key = KEYS + [key for key in ('epoch', 'Batch_ID') if key in old]
        expected = old.sort_values(key).reset_index(drop=True)
        actual = frame[old.columns].sort_values(key).reset_index(drop=True)
        numeric = [field for field in ('validation_mse_scaled', 'candidate_weight_sum', 'pseudo_cumulative_weight', 'weighted_exposures') if field in old]
        pd.testing.assert_frame_equal(actual.drop(columns=numeric), expected.drop(columns=numeric))
        differences = {}
        for field in numeric:
            maximum = float((actual[field] - expected[field]).abs().max())
            assert maximum <= (MSE_ATOL if field == 'validation_mse_scaled' else WEIGHT_ATOL), (name, field, maximum)
            differences[field] = maximum
        checks[name] = {'rows': len(frame), 'max_abs_differences': differences}
    v02.write_json(dest / 'complete.json', {'status': 'passed', 'fold': 1, 'runs': 21, 'checks': checks,
                                           'protocol_sha256': v02.digest(OUT / 'protocol.json'),
                                           'files_sha256': seal_files(list(dest.glob('*.csv')) + [dest / 'preprocessing.json'], dest)})
    v02.note('Legacy fold 1 preflight passed')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=('freeze', 'preflight', 'fold'))
    cli.add_argument('--fold', type=int, choices=FOLDS, default=1)
    cli.add_argument('--attempt', type=int, default=1, help='Increment for a preserved retry.')
    args = cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.mode != 'freeze':
            check_frozen()
        dataset = v02.machine_and_labels()
        protocol, parts = bridge.formal_evidence(dataset)
        if args.mode == 'freeze':
            freeze(dataset, protocol, parts)
            return
        if args.mode == 'preflight':
            dest = OUT / f'preflight_fold_1_attempt_{args.attempt}'
            certify_preflight(dest, run_fold(dataset, protocol, parts[0], True, dest))
            return
        preflight = OUT / f'preflight_fold_1_attempt_{args.attempt}'
        passed = read_json(preflight / 'complete.json')
        assert passed['status'] == 'passed' and passed['protocol_sha256'] == v02.digest(OUT / 'protocol.json')
        check_hashes(preflight, passed['files_sha256'])
        dest = OUT / f'fold_{args.fold}'
        frames = run_fold(dataset, protocol, parts[args.fold - 1], False, dest)
        v02.write_json(dest / 'complete.json', {
            'fold': args.fold, 'runs': len(frames['runs.csv']), 'prediction_rows': len(frames['predictions.csv']),
            'protocol_sha256': passed['protocol_sha256'], 'files_sha256': seal_files(sorted(dest.iterdir()), dest),
        })


if __name__ == '__main__':
    main()
