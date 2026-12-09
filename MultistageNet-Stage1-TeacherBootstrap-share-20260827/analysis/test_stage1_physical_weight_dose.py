import importlib.util
import unittest

import numpy as np
import pandas as pd
import torch


MODULE = 'run_stage1_physical_weight_dose'
dose = __import__(MODULE) if importlib.util.find_spec(MODULE) else None


class DoseTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(dose, 'Dose entry point has not been implemented')

    def test_weight_multiplier_retains_values_above_one(self):
        weights = torch.tensor([.125, .25, .49])
        for multiplier in (3.68, 7.72):
            scaled = dose.scale_weights(weights, multiplier)
            torch.testing.assert_close(scaled, weights * multiplier)
            self.assertGreater(float(scaled.max()), 1.)
        torch.testing.assert_close(weights, torch.tensor([.125, .25, .49]))

    def test_sampling_replay_with_same_seed_preserves_dose_ratio(self):
        weights = torch.linspace(.1, .4, 100)
        marks = (8, 16)
        base = dose.cumulative_weights(weights, 2, marks)
        higher = dose.cumulative_weights(dose.scale_weights(weights, 7.72), 2, marks)
        for step in marks:
            self.assertAlmostEqual(higher[step] / base[step], 7.72, places=5)

    def test_difference_columns_are_paired_and_signed(self):
        batch = pd.DataFrame({'C': [1., 2.], 'D': [.8, 2.1], 'E': [.7, 1.8], 'F': [.9, 1.9]})
        results = dose.dose_contrasts(batch)
        for name, expected in {'E_minus_D': [-.1, -.3], 'F_minus_D': [.1, -.2], 'F_minus_E': [.2, .1],
                               'E_minus_C': [-.3, -.2], 'F_minus_C': [-.1, -.1]}.items():
            np.testing.assert_allclose(results[name], expected)


if __name__ == '__main__':
    unittest.main()
