"""Audit the EXP-X07 artifacts, recompute paired contrasts, and draw figures."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import run_stage1_exp_x07 as experiment


OUT, OLD, KEYS, TEST_KEYS = experiment.OUT, experiment.OLD, experiment.KEYS, experiment.TEST_KEYS
ARMS, BASELINES = experiment.ARMS, experiment.BASELINES
read_csv, read_json = experiment.read_csv, experiment.read_json
PRIMARY = ('physical', 'gate_and_downweight')
RANDOM = ARMS[2:]
MAE = 'batch_equal_mae_kp'
SAMPLE_MAE = 'sample_equal_mae_kp'
R2 = 'r2_mean_across_seeds'


def check_curve(curve, run):
    assert curve.epoch.tolist() == list(range(1, run.epochs + 1))
    assert np.isfinite(curve.validation_mse_scaled).all()
    best, best_epoch = np.inf, 0
    for epoch, loss in curve[['epoch', 'validation_mse_scaled']].itertuples(index=False):
        if loss < best - 1e-4:
            best, best_epoch = loss, epoch
        if epoch - best_epoch == 12:
            assert epoch == run.epochs
            break
    assert abs(best - run.validation_mse_scaled) <= experiment.MSE_ATOL and best_epoch == run.best_epoch
    assert run.epochs == min(best_epoch + 12, 80)
    assert run.updates == 8 * run.epochs and run.selected_updates == 8 * best_epoch


def load_outputs():
    ref = read_csv(OUT / 'frozen' / 'fold_assignment.csv')
    protocol_hash = experiment.v02.digest(OUT / 'protocol.json')
    preflight = OUT / 'preflight_fold_1_attempt_1'
    passed = read_json(preflight / 'complete.json')
    assert passed['status'] == 'passed' and passed['protocol_sha256'] == protocol_hash
    experiment.check_hashes(preflight, passed['files_sha256'])
    assert read_json(preflight / 'preprocessing.json') == read_json(OUT / 'fold_1' / 'preprocessing.json')
    parts = []
    n_total = 0
    for fold in experiment.FOLDS:
        folder = OUT / f'fold_{fold}'
        seal = read_json(folder / 'complete.json')
        assert seal['fold'] == fold and seal['runs'] == 21 and seal['protocol_sha256'] == protocol_hash
        experiment.check_hashes(folder, seal['files_sha256'])
        r, h, b, p = [read_csv(folder / name) for name in
                      ('runs.csv', 'validation_curves.csv', 'batch_pseudo_exposure.csv', 'predictions.csv')]
        fit_n = len(ref.query('fold == @fold and role == "fit"'))
        reference = ref.query('fold == @fold and role == "test"')[TEST_KEYS].reset_index(drop=True)
        expected = {(fold, name, condition, seed) for name, condition in ARMS for seed in experiment.v02.SEEDS}
        assert len(r) == 21 and set(r[KEYS].itertuples(index=False, name=None)) == expected
        assert len(p) == seal['prediction_rows'] == 21 * len(reference)
        for _, group in p.groupby(KEYS):
            pd.testing.assert_frame_equal(group[TEST_KEYS].reset_index(drop=True), reference)
        for run in r.itertuples(index=False):
            name, condition, seed = run.model, run.condition, run.seed
            key = 'model == @name and condition == @condition and seed == @seed'
            check_curve(h.query(key), run)
            assert run.real_exposures == fit_n * run.epochs and run.selected_real_exposures == fit_n * run.best_epoch
            exposure = b.query(key)
            assert exposure.pseudo_exposures.sum() == run.pseudo_exposures
            assert exposure.selected_pseudo_exposures.sum() == run.selected_pseudo_exposures
            assert abs(exposure.weighted_exposures.sum() - run.pseudo_cumulative_weight) <= 1e-4
            assert abs(exposure.selected_weighted_exposures.sum() - run.selected_pseudo_cumulative_weight) <= 1e-9
            checkpoint = f'{name}__{condition}__s{seed}.pt'
            assert run.checkpoint_sha256 == seal['files_sha256'][checkpoint]
        n_total += len(p)
        parts.append((r, h, b, p))
    assert n_total == 8253
    return [pd.concat(frames, ignore_index=True) for frames in zip(*parts, strict=True)]


def add_error(frame):
    assert np.isfinite(frame[['predicted', 'Target_Hardness']]).all().all()
    return frame.assign(absolute_error=(frame.predicted - frame.Target_Hardness).abs())


def frame_metrics(predictions):
    batch = predictions.groupby(['implementation', 'model', 'condition', 'fold', 'Batch_ID'], as_index=False).agg(
        batch_mae=('absolute_error', 'mean'), labels=('tablet_label_id', 'nunique'),
    )
    records = []
    for (version, model, condition), rows in predictions.groupby(['implementation', 'model', 'condition'], sort=False):
        batches = batch.query('implementation == @version and model == @model and condition == @condition')
        worst = batches.loc[batches.batch_mae.idxmax()]
        r2 = {str(seed): r2_score(g.Target_Hardness, g.predicted) for seed, g in rows.groupby('seed')}
        records.append({
            'implementation': version, 'model': model, 'condition': condition,
            MAE: batches.batch_mae.mean(), SAMPLE_MAE: rows.absolute_error.mean(), R2: np.mean(list(r2.values())),
            'r2_by_seed': json.dumps(r2), 'worst_batch_mae_kp': worst.batch_mae,
            'worst_batch_id': int(worst.Batch_ID), 'worst_batch_fold': int(worst.fold),
            'worst_batch_labels': int(worst.labels), 'labels': rows.tablet_label_id.nunique(),
            'batches': len(batches), 'prediction_rows': len(rows),
        })
    return pd.DataFrame(records), batch


def contrasts(batch):
    wide = batch.pivot(index=['fold', 'Batch_ID'], columns=['implementation', 'model', 'condition'], values='batch_mae')
    labels = batch.drop_duplicates(['fold', 'Batch_ID']).set_index(['fold', 'Batch_ID']).labels
    records, detail = [], []

    def record(kind, name, delta, left, right):
        assert len(delta) == 67 and delta.notna().all()
        lo, hi = experiment.v02.interval(delta)
        worst = delta.idxmax()
        per_fold = delta.groupby('fold').mean()
        records.append({
            'kind': kind, 'contrast': name, 'left': left, 'right': right, 'delta_kp': delta.mean(),
            'ci95_low': lo, 'ci95_high': hi, 'batches_improved': int(delta.lt(0).sum()),
            'batches_worsened': int(delta.gt(0).sum()), 'batches_tied': int(delta.eq(0).sum()),
            'folds_improved': int(per_fold.lt(0).sum()), 'folds_worsened': int(per_fold.gt(0).sum()),
            'folds_tied': int(per_fold.eq(0).sum()), 'worst_delta_kp': delta.loc[worst],
            'worst_fold': worst[0], 'worst_batch_id': worst[1], 'worst_batch_labels': labels.loc[worst],
        })
        detail.append(delta.rename('delta_kp').reset_index().assign(kind=kind, contrast=name))

    for arm in ARMS:
        record('implementation', '/'.join(arm), wide[('corrected', *arm)] - wide[('v0.2', *arm)],
               'corrected', 'v0.2')
    effects = {}
    for version in ('v0.2', 'corrected'):
        phys = wide[(version, *PRIMARY)]
        random_mean = wide[[(version, *arm) for arm in RANDOM]].mean(axis=1)
        effects[version] = {
            'H1': phys - wide[(version, 'physical', 'real_only')],
            'H2': phys - random_mean,
            **{arm[0]: phys - wide[(version, *arm)] for arm in RANDOM},
            **{arm[0]: phys - wide[('reused_v0.2', *arm)] for arm in BASELINES[:2]},
        }
        for name, delta in effects[version].items():
            right = {'H1': 'Physical real only', 'H2': 'mean of five Random-group errors'}.get(name, name)
            record(version, name, delta, 'Physical full pseudo', right)
    for name in effects['corrected']:
        record('effect_change', name, effects['corrected'][name] - effects['v0.2'][name],
               'corrected contrast', 'v0.2 contrast')
    summary = pd.DataFrame(records)
    prior = read_csv(OLD / 'contrasts.csv').set_index('contrast')
    for name, old_label in [('H1', 'physical: gate_and_downweight minus real_only'),
                            ('H2', 'physical minus mean of five random group errors')]:
        row = summary.query('kind == "v0.2" and contrast == @name').iloc[0]
        np.testing.assert_allclose(
            row[['delta_kp', 'ci95_low', 'ci95_high']].astype(float),
            prior.loc[old_label, ['delta_batch_equal_mae', 'ci95_low_descriptive', 'ci95_high_descriptive']].astype(float),
            rtol=0, atol=1e-12,
        )
    details = pd.concat(detail, ignore_index=True)
    folds = details.groupby(['kind', 'contrast', 'fold'], as_index=False).agg(
        delta_kp=('delta_kp', 'mean'), batches=('Batch_ID', 'size'),
        improved=('delta_kp', lambda x: int(x.lt(0).sum())),
        worsened=('delta_kp', lambda x: int(x.gt(0).sum())),
    )
    return summary, details, folds


def arm_label(arm):
    model, condition = arm
    if model == 'physical':
        return 'Physical · real' if condition == 'real_only' else 'Physical · pseudo'
    if model.startswith('random_'):
        return f'Random {model[-2:]}'
    return {'flat_mlp': 'Flat MLP', 'single_stream': 'Single-stream', 'hgb': 'HGB', 'rf': 'RF',
            'bootstrap_teacher': 'Bootstrap Teacher'}[model]


def model_plot(metrics):
    colors = {'v0.2': '#5f6c79', 'corrected': '#a0352b', 'reused_v0.2': '#16606b'}
    metrics = metrics.set_index(['implementation', 'model', 'condition'])
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.9), sharey=True)
    outcomes = (MAE, R2)
    for ax, outcome in zip(axes, outcomes, strict=True):
        for idx, arm in enumerate((*ARMS, *BASELINES)):
            if arm in ARMS:
                before, after = (metrics.at[(version, *arm), outcome] for version in ('v0.2', 'corrected'))
                ax.plot([before, after], [idx, idx], color='#afbbc4', linewidth=1.4, zorder=1)
                for version, value in [('v0.2', before), ('corrected', after)]:
                    ax.scatter(value, idx, color=colors[version], s=35, label=version if idx == 0 else None, zorder=2)
            else:
                ax.scatter(metrics.at[('reused_v0.2', *arm), outcome], idx, marker='D', color=colors['reused_v0.2'],
                           s=26, label='Reused v0.2' if idx == len(ARMS) else None, zorder=2)
        ax.axhline(len(ARMS)-.5, color='#d5dce0', linewidth=1)
        ax.grid(axis='x', color='#e9edef')
        ax.set_xlabel('Batch-equal MAE (kp)' if outcome == MAE else 'Pooled R² (mean across seeds)')
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(range(len(ARMS) + len(BASELINES)), [arm_label(arm) for arm in (*ARMS, *BASELINES)])
    axes[0].invert_yaxis()
    fig.suptitle('Stage I · EXP-X07 model comparison', x=.12, ha='left', fontweight='bold')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right', bbox_to_anchor=(.98, .96), ncol=3, frameon=False)
    fig.text(.12, .012, 'Exploratory comparison on previously viewed outer tests · 393 measurements, 67 production intervals.', fontsize=9, color='#4a5661')
    fig.tight_layout(rect=[0,.055,1,.88])
    fig.savefig(OUT / 'model_comparison.png', dpi=190)
    plt.close(fig)


def paired_plot(summary, folds):
    colors = {'v0.2': '#5f6c79', 'corrected': '#a0352b', 'effect_change': '#16606b'}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    labels = ['v0.2', 'Corrected', 'Corrected effect − v0.2 effect']
    versions = list(colors)
    for axis, contrast in zip(axes, ('H1', 'H2'), strict=True):
        axis.axvline(0, color='#4b5760', linewidth=1, linestyle='--')
        for idx, version in enumerate(versions):
            row = summary.query('kind == @version and contrast == @contrast').iloc[0]
            points = folds.query('kind == @version and contrast == @contrast').delta_kp
            axis.scatter(points, idx + np.linspace(.12, .29, len(points)), s=13, color=colors[version], alpha=.58)
            axis.errorbar(row.delta_kp, idx, xerr=[[row.delta_kp-row.ci95_low], [row.ci95_high-row.delta_kp]],
                          fmt='o', capsize=4, color=colors[version], markersize=6)
        axis.set_ylim(2.58, -.46)
        axis.set_yticks(range(3), labels)
        axis.set_title('H1 · pseudo vs real only' if contrast == 'H1' else 'H2 · Physical vs mean of five Random-group models')
        axis.set_xlabel('Paired change in batch-equal MAE (kp)')
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.tick_params(axis='y', length=0)
        axis.grid(axis='x', color='#e9edef')
    fig.suptitle('Stage I · H1 and H2 paired contrasts', fontweight='bold')
    fig.text(.07, .022, 'Large dots and bars show the mean and descriptive 95% Batch-bootstrap interval. Small dots show fold means.', fontsize=9, color='#4a5661')
    fig.tight_layout(rect=[0,.08,1,.91])
    fig.savefig(OUT / 'paired_h1_h2.png', dpi=190)
    plt.close(fig)


def main():
    experiment.check_frozen()
    runs, curves, exposures, corrected = load_outputs()
    raw = read_csv(OLD / 'predictions.csv')
    before, reuse = experiment.select_arms(raw, ARMS), experiment.select_arms(raw, BASELINES)
    pair_key = [*KEYS, 'tablet_label_id', 'Batch_ID', 'Target_Hardness']
    pd.testing.assert_frame_equal(
        before[pair_key].sort_values(pair_key).reset_index(drop=True),
        corrected[pair_key].sort_values(pair_key).reset_index(drop=True),
    )
    corrected = add_error(corrected)
    before = add_error(before)
    reuse = add_error(reuse)
    metrics, batches = frame_metrics(pd.concat([
        before.assign(implementation='v0.2'), corrected.assign(implementation='corrected'),
        reuse.assign(implementation='reused_v0.2'),
    ], ignore_index=True))
    summary, paired, folds = contrasts(batches)
    stats = metrics.set_index(['implementation', 'model', 'condition'])
    model_changes = summary.query('kind == "implementation"').copy()
    for arm in ARMS:
        name = '/'.join(arm)
        for metric in (MAE, SAMPLE_MAE, R2):
            previous, after = (stats.at[(version, *arm), metric] for version in ('v0.2', 'corrected'))
            for prefix, value in [('v02', previous), ('corrected', after), ('delta', after - previous)]:
                model_changes.loc[model_changes.contrast.eq(name), f'{prefix}_{metric}'] = value
    runs['pseudo_to_real_weight'] = runs.pseudo_cumulative_weight / runs.real_exposures
    runs['selected_pseudo_to_real_weight'] = runs.selected_pseudo_cumulative_weight / runs.selected_real_exposures
    fields = [
        'updates', 'selected_updates', 'real_exposures', 'selected_real_exposures',
        'pseudo_exposures', 'selected_pseudo_exposures', 'pseudo_distinct_exposed', 'selected_pseudo_distinct_exposed',
        'pseudo_cumulative_weight', 'selected_pseudo_cumulative_weight', 'pseudo_to_real_weight',
        'selected_pseudo_to_real_weight', 'fit_real_mae_kp', 'validation_real_mae_kp',
        'retained_pool_teacher_mae_kp', 'retained_pool_teacher_weighted_mae_kp',
    ]
    diagnostics = runs.groupby(['model', 'condition'])[fields].agg(['min', 'median', 'max'])
    diagnostics.columns = [f'{key}_{stat}' for key, stat in diagnostics.columns]
    files = {
        'predictions.csv': corrected, 'reused_predictions.csv': reuse, 'arm_metrics.csv': metrics, 'model_changes.csv': model_changes,
        'batch_errors.csv': batches, 'contrasts.csv': summary, 'paired_batch_differences.csv': paired,
        'paired_fold_differences.csv': folds, 'runs.csv': runs, 'validation_curves.csv': curves,
        'batch_pseudo_exposure.csv': exposures, 'diagnostic_summary.csv': diagnostics.reset_index(),
    }
    for name, data in files.items():
        with (OUT / name).open('x', encoding='utf-8', newline='') as handle:
            data.to_csv(handle, index=False)
    model_plot(metrics)
    paired_plot(summary, folds)
    paths = [OUT / name for name in [*files, 'model_comparison.png', 'paired_h1_h2.png']]
    paths += [OUT / f'fold_{fold}' / 'complete.json' for fold in experiment.FOLDS]
    n = len(runs)
    experiment.v02.write_json(OUT / 'complete.json', {
        'experiment': 'EXP-X07', 'status': 'exploratory complete', 'student_runs': n, 'new_predictions': len(corrected),
        'reused_prediction_rows': len(reuse), 'legacy_core_prediction_reference_rows': len(before),
        'optimizer_updates': int(runs.updates.sum()), 'runtime_sum_seconds': float(runs.training_seconds.sum()),
        'protocol_sha256': experiment.v02.digest(OUT / 'protocol.json'),
        'summarizer_sha256': experiment.v02.digest(Path(__file__)),
        'files_sha256': experiment.seal_files(paths, OUT),
    })
    print(summary.query('contrast in ["H1","H2"]').to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
