import importlib.util
import unittest

import numpy as np
import pandas as pd
import torch


MODULE = 'run_stage1_physical_budget_bridge'
bridge = None
if importlib.util.find_spec(MODULE):
    bridge = __import__(MODULE)


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(bridge, 'The bridge entry point has not been implemented')
        torch.set_num_threads(1)

    def test_checkpoint_tolerance_preserves_earliest_effective_tie(self):
        self.assertFalse(bridge.validation_improved(.99995, 1.0))
        self.assertFalse(bridge.validation_improved(1.0, 1.0))
        self.assertTrue(bridge.validation_improved(.9998, 1.0))

    def test_long_trajectory_prefix_matches_independent_short_trajectory(self):
        x = torch.arange(10, dtype=torch.float32).reshape(-1, 1) / 10
        y = x.flatten() * 2
        pweight = torch.full((len(x),), .25)
        torch.manual_seed(3)
        first = torch.nn.Linear(1, 1)
        torch.manual_seed(3)
        second = torch.nn.Linear(1, 1)
        long, curve = bridge.train_trajectory(first, x, y, x, y, x, y, pweight, 1, (2, 4))
        short, short_curve = bridge.train_trajectory(second, x, y, x, y, x, y, pweight, 1, (2,))
        self.assertEqual([row['updates'] for row in curve], [1, 2, 3, 4])
        self.assertEqual(curve[:2], short_curve)
        self.assertEqual(long[2]['summary'], short[2]['summary'])
        self.assertEqual(long[4]['summary']['real_exposures'], 40)
        self.assertEqual(long[4]['summary']['pseudo_exposures'], 40)
        for name, value in short[2]['state'].items():
            self.assertTrue(torch.equal(long[2]['state'][name], value))

    def test_reused_candidates_must_be_from_their_frozen_fit_crossfit_fold(self):
        cohort = pd.DataFrame({'row_idx': [3, 5], 'Batch_ID': [1, 2]})
        machine = pd.DataFrame({'row_idx': [3, 4, 5, 6], 'Batch_ID': [1, 1, 2, 2]}).set_index('row_idx', drop=False)
        manifest = pd.DataFrame({'row_idx': [4], 'Batch_ID': [1], 'crossfit_fold': [3], 'y_pseudo': [2.0],
                                 'gate_retained': [True], 'reliability_weight': [.25], 'full_weight': [.25], 'fold': [1],
                                 'teacher_members': [60]})
        bridge.validate_manifest(manifest, cohort, np.array([0]), np.array([3, 0]), machine, 1)
        with self.assertRaisesRegex(ValueError, 'crossfit'):
            bridge.validate_manifest(manifest.assign(crossfit_fold=4), cohort, np.array([0]), np.array([3, 0]), machine, 1)
        with self.assertRaisesRegex(ValueError, 'fit Batch'):
            bridge.validate_manifest(manifest.assign(Batch_ID=2, row_idx=6), cohort, np.array([0]), np.array([3, 0]), machine, 1)

    def test_four_paired_differences_and_interaction(self):
        wide = pd.DataFrame({'A': [1., 2.], 'B': [.5, 2.1], 'C': [.8, 2.3], 'D': [.9, 2.]})
        result = bridge.batch_contrasts(wide)
        np.testing.assert_allclose(result['B_minus_A'], [-.5, .1])
        np.testing.assert_allclose(result['D_minus_C'], [.1, -.3])
        np.testing.assert_allclose(result['C_minus_A'], [-.2, .3])
        np.testing.assert_allclose(result['D_minus_B'], [.4, -.1])
        np.testing.assert_allclose(result['interaction'], [.6, -.4])


if __name__ == '__main__':
    unittest.main()
