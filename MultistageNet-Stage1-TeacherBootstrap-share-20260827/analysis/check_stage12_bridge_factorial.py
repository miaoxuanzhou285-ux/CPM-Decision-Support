"""Supplemental balanced synthetic check for the state-by-Fill interaction."""

import argparse
import numpy as np
import torch

import run_stage12_bridge as bridge


def check():
    torch.set_num_threads(2)
    torch.manual_seed(1908)
    network = bridge.ActionConditionalPhysicalMultistageNet()
    states = torch.randn(24, 118)
    states[:, :117] = 0
    states[:, 0:65:5] = torch.linspace(-1., 1., 24)[:, None]
    states = states.repeat_interleave(2, dim=0)
    states[:, -1] = torch.tensor([-1., 1.]).repeat(24)
    target = (.4 + .65 * states[:, 0]) * states[:, -1]
    optimizer = torch.optim.Adam(network.parameters(), lr=.003)
    before = np.mean((bridge.predict(network, states) - target.numpy())**2)
    for _ in range(160):
        network.train()
        optimizer.zero_grad()
        (bridge.call_flat(network, states) - target).square().mean().backward()
        optimizer.step()
    fitted = bridge.predict(network, states)
    after = np.mean((fitted - target.numpy())**2)
    contrasts = fitted[1::2] - fitted[::2]
    expected = (target[1::2] - target[::2]).numpy()
    corr = np.corrcoef(contrasts, expected)[0, 1]
    assert after < .65 * before and corr > .8 and contrasts[-1] > contrasts[0]
    return dict(mse_before=float(before), mse_after=float(after),
                contrast_correlation=float(corr), low_state_action_contrast=float(contrasts[0]),
                high_state_action_contrast=float(contrasts[-1]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    result = check()
    if parser.parse_args().write:
        bridge.d12.r2.save_json(bridge.OUT / "synthetic_factorial_interaction_replay.json", result)
    print(result)
