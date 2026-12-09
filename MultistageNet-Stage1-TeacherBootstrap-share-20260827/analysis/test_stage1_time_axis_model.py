"""Small CPU acceptance checks. No optimization, Teacher fit, or outer-test targets."""

import argparse
import importlib.util
import json
import platform
from pathlib import Path

import numpy as np
import torch


# Absolute tolerances for FP32 CPU. Model outputs are standardized, not in kp.
PREDICTION_ATOL = 1e-5
ENCODING_ATOL = 1e-6
SEED = 314159


def aligned_predictions(model, inputs, ids, order, chunk_size):
    with torch.inference_mode():
        predictions = torch.cat([model(inputs[chunk]) for chunk in order.split(chunk_size)])
    return predictions[torch.argsort(ids[order])]


def prediction_differences(model, inputs, ids):
    model.eval()
    order = torch.arange(len(inputs))
    perm = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(SEED))
    reference = aligned_predictions(model, inputs, ids, order, len(inputs))
    candidates = {
        'reverse': (order.flip(0), len(inputs)),
        'permutation': (perm, len(inputs)),
        'single': (order, 1),
        'batch_2': (order, 2),
        'batch_7': (order, 7),
        'batch_16': (order, 16),
        'batch_32': (order, 32),
        'batch_64': (order, 64),
    }
    differences = {
        name: float((aligned_predictions(model, inputs, ids, permuted, size) - reference).abs().max())
        for name, (permuted, size) in candidates.items()
    }
    # Keep batch size and the set of windows fixed while moving one window.
    positions = []
    with torch.inference_mode():
        for at in (0, 3, 7, 15):
            batch_order = torch.arange(16)
            batch_order[0], batch_order[at] = batch_order[at].clone(), batch_order[0].clone()
            positions.append(model(inputs[batch_order])[at])
    differences['same_window_new_slot'] = float((torch.stack(positions) - positions[0]).abs().max())
    return differences


def record_prediction_check(results, name, model, inputs, ids, legacy=False):
    differences = prediction_differences(model, inputs, ids)
    failed = [check for check, delta in differences.items() if not np.isfinite(delta) or delta > PREDICTION_ATOL]
    results[name] = {'max_absolute_difference': differences, 'above_tolerance': failed}
    print(name, results[name], flush=True)
    assert bool(failed) == legacy, (name, failed, legacy)


def check_encoding(corrected_type, frozen_type):
    # Distinct sample/time sizes, with sample size even larger than max_len.
    x = torch.zeros(19, 13, 32)
    angle = torch.arange(13, dtype=torch.float64)[:, None] / (
        10000 ** (torch.arange(0, 32, 2, dtype=torch.float64) / 32)
    )
    expected = torch.stack((angle.sin(), angle.cos()), dim=-1).reshape(13, 32)
    corrected = corrected_type(32, .1, max_len=16).eval()(x)
    legacy = frozen_type(32, .1).eval()(x)
    corrected_error = float((corrected - expected).abs().max())
    legacy_error = float((legacy - expected).abs().max())
    assert corrected.shape == x.shape and corrected_error <= ENCODING_ATOL
    assert legacy_error > ENCODING_ATOL
    return {'corrected_oracle_error': corrected_error, 'legacy_oracle_error': legacy_error}


def check_training_and_shapes(model, inputs, widths, verify_actions=False):
    model.train()
    stages = len(widths)
    hidden = model.d_model
    batch, time, _ = inputs.shape
    observed = {}
    hooks = []

    def watch(name, module):
        def observe(_module, args, output):
            output = output if isinstance(output, (tuple, list)) else (output,)
            observed.setdefault(name, []).append((
                [tuple(item.shape) for item in args if isinstance(item, torch.Tensor)],
                [tuple(item.shape) for item in output],
            ))
        hooks.append(module.register_forward_hook(observe))

    for i in range(stages):
        watch(f'stage_{i}_temporal', model.temporal_layers[i])
        watch(f'stage_{i}_embedding', model.linear_embed[i])
    watch('pe', model.PE)
    for i, block in enumerate(model.multistage_layers[0].stagemix):
        watch(f'attention_{i}', block.attention)
        watch(f'norm_{i}', block.layer_norm_curr)
    watch('regressor', model.regressor_layers)
    if verify_actions:
        watch('action_temporal', model.action_temporal_layer)
        watch('action_embedding', model.action_linear_embed)
    try:
        x = inputs.detach().clone().requires_grad_()
        predicted, latent = model(x, return_latent=True)
        loss = (predicted[:, 0] - torch.linspace(-.7, .8, batch)).square().mean()
        loss.backward()
    finally:
        for hook in hooks:
            hook.remove()

    state = (batch, time, hidden)
    for i, width in enumerate(widths):
        stage = (batch, time, width)
        assert observed[f'stage_{i}_temporal'] == [([stage], [stage])]
        assert observed[f'stage_{i}_embedding'] == [([stage], [state])]
    assert observed['pe'] == [([state], [state])] * (stages + int(verify_actions))
    for i in range(stages - 1):
        weights = (batch, model.n_attention_heads, time, time)
        assert observed[f'attention_{i}'] == [([state, state], [state, weights])]
        assert observed[f'norm_{i}'] == [([state], [state])]
        mask = model.multistage_layers[0].stagemix[i].attention.mask
        assert torch.equal(mask, torch.ones(time, time, dtype=torch.bool).triu(1))
    if verify_actions:
        action = (batch, time, len(model.stage3_action_cols))
        assert observed['action_temporal'] == [([action], [action])]
        assert observed['action_embedding'] == [([action], [state])]
    assert observed['regressor'] == [([state], [(batch, 1)])]
    assert predicted.shape == (batch, 1) and latent.shape == (batch, hidden)
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    for stage_gradient in x.grad.split(widths, dim=-1):
        assert torch.count_nonzero(stage_gradient) > 0
    grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    expected_missing = {
        name for name, _ in model.named_parameters()
        if '.action_w.' in name and (
            not verify_actions or f'.stagemix.{model.stage3_idx - 1}.' not in name
        )
    }
    assert set(dict(model.named_parameters())) - set(grads) == expected_missing
    assert all(torch.isfinite(grad).all() for grad in grads.values())
    return {
        'stage_widths': widths,
        'shapes': observed,
        'output': tuple(predicted.shape),
        'latent': tuple(latent.shape),
        'finite_parameter_gradients': len(grads),
        'inactive_action_parameters': sorted(expected_missing),
        'synthetic_target_loss': float(loss.detach()),
    }


def load_fit_windows(v02, protocol):
    import pandas as pd

    assignment = pd.read_csv(v02.OUT / 'fold_assignment.csv')
    fit = assignment.query('fold == 1 and role == "fit"').reset_index(drop=True)
    assert len(fit) == 236 and fit.Batch_ID.nunique() == 41 and fit.tablet_label_id.is_unique
    stages = protocol['model_design']['physical']['variables']
    columns = ['row_idx', 'Batch_ID'] + [column for stage in stages.values() for column in stage]
    machine = pd.read_csv(v02.legacy.DATA / v02.MACHINE_FILE, usecols=columns).sort_values('row_idx')
    machine = machine.reset_index(drop=True)
    assert np.array_equal(machine.row_idx.to_numpy(), np.arange(len(machine)))
    built, x, slices, widths = v02.BASE.build_windows(fit, machine, stages, v02.SEQ)
    assert built.equals(fit)
    scaled, _, _ = v02.BASE.preprocess_fold(x, x[:1], x[:1])
    # At least one leftover at batch size 64. Spread the selected fit rows over the fold.
    take = np.linspace(0, len(fit) - 1, 67, dtype=int)
    ids = torch.tensor(fit.tablet_label_id.iloc[take].to_numpy())
    sequence = v02.BASE.to_multistage(scaled[take], slices, widths, v02.SEQ)
    return torch.tensor(sequence, dtype=torch.float32), ids


def stage_i(results):
    import run_stage1_entered_floor as v02
    from stage1_time_axis_model import TimeAxisMultistageNet, TimeAxisPositionalEncoding, new_model
    from model.layers.PositionalEncoding import PositionalEncoding

    protocol = json.loads((v02.OUT / 'protocol.json').read_text(encoding='utf-8'))
    results['encoding'] = check_encoding(TimeAxisPositionalEncoding, PositionalEncoding)
    fit, fit_ids = load_fit_windows(v02, protocol)
    synth = torch.randn(67, v02.SEQ, fit.shape[-1], generator=torch.Generator().manual_seed(SEED))
    synth_ids = torch.arange(100, 167).flip(0)
    results['checks'] = checks = {}
    results['training'] = training = {}
    results['initialization'] = initialization = {}
    for name, spec in protocol['model_design'].items():
        affected = name == 'physical' or name.startswith('random_')
        for seed in protocol['optimizer_seeds']:
            torch.manual_seed(seed)
            frozen = v02.new_model(name, spec, fit.shape[-1])
            frozen_rng = torch.random.get_rng_state()
            torch.manual_seed(seed)
            corrected = new_model(name, spec, fit.shape[-1])
            assert torch.equal(frozen_rng, torch.random.get_rng_state())
            assert v02.legacy.count_parameters(corrected) == spec['parameter_count']
            after = corrected.state_dict()
            before = frozen.state_dict()
            assert before.keys() == after.keys()
            assert all(torch.equal(before[key], after[key]) for key in before)
        initialization[name] = {'parameters': spec['parameter_count'], 'matching_seeds': protocol['optimizer_seeds']}
        for dataset, inputs, ids in [('synthetic', synth, synth_ids), ('fit', fit, fit_ids)]:
            inputs = inputs[:, :, spec['permutation']] if affected else inputs
            record_prediction_check(checks, f'{name}/{dataset}', corrected, inputs, ids)
            if affected:
                record_prediction_check(checks, f'legacy_{name}/{dataset}', frozen, inputs, ids, legacy=True)
                corrected.zero_grad(set_to_none=True)
                training[f'{name}/{dataset}'] = check_training_and_shapes(corrected, inputs[:5], corrected.stage_w)
            else:
                frozen.eval()
                with torch.inference_mode():
                    assert torch.equal(corrected(inputs), frozen(inputs)), (name, dataset)

    # Exercise the inherited optional action, multi-resolution and context paths with synthetic data.
    config = v02.legacy.multistage_config(v02.SEQ)
    config.update(n_stage=4, use_action_conditioning=True, use_stage3_multires=True,
                  use_context_modulation=True, use_context_output_correction=True)
    stages = {**protocol['model_design']['physical']['variables'], 'Context': ['x'], 'target': ['Target_Hardness']}
    torch.manual_seed(2)
    model = TimeAxisMultistageNet(config, stages)
    optional = torch.cat((synth, synth[:, :, :1]), dim=-1)
    record_prediction_check(checks, 'optional_multistage/synthetic', model, optional, synth_ids)
    training['optional_multistage/synthetic'] = check_training_and_shapes(model, optional[:5], model.stage_w, True)
    results['fit'] = {'fold': 1, 'scaled_with_fit_rows': 236, 'checked_measurement_ids': fit_ids.tolist()}


def stage_ii(results):
    # Import the actual candidate entry in a separate interpreter to avoid model package mixing.
    path = Path(__file__).resolve().parents[2] / 'MultistageNet-main 2' / 'analysis'
    entry = path / 'evaluate_dataset_v5_60s_final_candidate_framework.py'
    spec = importlib.util.spec_from_file_location('stage_ii_entry', entry)
    candidate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(candidate)
    torch.manual_seed(2)
    model = candidate.action.ActionStageStudent(13, 5, 4)
    inputs = torch.randn(67, 13 * (5 + 4) + 1, generator=torch.Generator().manual_seed(SEED))
    results['checks'] = checks = {}
    record_prediction_check(checks, 'strict_action_stage/synthetic', model, inputs, torch.arange(67).flip(0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage-ii', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = {
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'torch': torch.__version__, 'numpy': np.__version__,
                        'device': 'cpu', 'dtype': 'float32', 'torch_threads': torch.get_num_threads()},
        'prediction_atol_standardized': PREDICTION_ATOL,
        'encoding_atol': ENCODING_ATOL,
        'status': 'failed',
    }
    try:
        (stage_ii if args.stage_ii else stage_i)(results)
        results['status'] = 'passed'
    finally:
        if args.report is not None:
            with args.report.open('x', encoding='utf-8') as handle:
                json.dump(results, handle, indent=2, allow_nan=False)
                handle.write('\n')
    print(results['status'], results['environment'])


if __name__ == '__main__':
    main()
