"""Checks that the class imbalance is corrected once, not twice.

Run from the project folder with:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from train_classification import get_imbalance_handling

CPU = torch.device("cpu")
# 90 benign and 10 malignant made-up records
RECORDS = [{"label": 0}] * 90 + [{"label": 1}] * 10


class ImbalanceOptionTests(unittest.TestCase):
    def test_default_uses_exactly_one_method(self):
        sampler, pos_weight = get_imbalance_handling(config.IMBALANCE_METHOD, RECORDS, CPU)
        self.assertEqual([sampler is None, pos_weight is None].count(False), 1)

    def test_sampler_option_draws_both_classes_equally_and_leaves_the_loss_alone(self):
        sampler, pos_weight = get_imbalance_handling("sampler", RECORDS, CPU)
        self.assertIsNone(pos_weight)
        weights = sampler.weights
        self.assertAlmostEqual(weights[:90].sum().item(), weights[90:].sum().item())

    def test_pos_weight_option_weights_the_loss_and_leaves_sampling_alone(self):
        sampler, pos_weight = get_imbalance_handling("pos_weight", RECORDS, CPU)
        self.assertIsNone(sampler)
        self.assertEqual(pos_weight.item(), 9.0)  # 90 benign / 10 malignant

    def test_none_option_changes_nothing(self):
        self.assertEqual(get_imbalance_handling("none", RECORDS, CPU), (None, None))

    def test_unknown_option_gives_clear_error(self):
        with self.assertRaisesRegex(ValueError, "IMBALANCE_METHOD"):
            get_imbalance_handling("both", RECORDS, CPU)


if __name__ == "__main__":
    unittest.main()
