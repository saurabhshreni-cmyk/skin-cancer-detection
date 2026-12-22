"""Checks the validation comparison: whole patients are redrawn, and validation rows only.

Run from the project folder with:  python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import compare_validation as compare


def make_table() -> pd.DataFrame:
    """Made-up scores for testing only: 5 patients with 4 images each."""
    rng = np.random.default_rng(0)
    target = np.tile([0, 0, 0, 1], 5)
    return pd.DataFrame(
        {
            "patient_id": np.repeat([f"TEST_{i}" for i in range(5)], 4),
            "target": target,
            compare.ROI: target * 0.5 + rng.random(20) * 0.4,  # always ranks malignant first
            "guess": rng.random(20),
        }
    )


class CompareValidationTests(unittest.TestCase):
    def test_scores_and_differences(self):
        with patch.object(compare, "N_RESAMPLES", 50):
            result = compare.compare_models(make_table(), [compare.ROI, "guess"]).set_index("model")
        self.assertEqual(result.loc[compare.ROI, "roc_auc"], 1.0)
        self.assertEqual(result.loc[compare.ROI, "roi_minus_this_roc_auc"], 0.0)
        self.assertEqual(result.loc[compare.ROI, "diff_roc_auc_high"], 0.0)
        self.assertAlmostEqual(
            result.loc["guess", "roi_minus_this_roc_auc"], 1.0 - result.loc["guess", "roc_auc"]
        )
        self.assertLess(result.loc["guess", "roc_auc_low"], result.loc["guess", "roc_auc_high"])

    def test_each_redraw_keeps_a_patients_images_together(self):
        table = make_table()
        for rows in compare.draw_patients(table, 20):
            counts = np.bincount(rows, minlength=len(table)).reshape(5, 4)
            self.assertEqual(counts[:, 0].sum(), 5)  # five patients drawn, some repeated
            self.assertTrue((counts == counts[:, :1]).all())  # all 4 images, equally often

    def test_refuses_anything_but_the_exact_validation_images(self):
        _, val = compare.load_train_val()
        ids = val["isic_id"].tolist()
        compare.check_validation_only(ids)
        with self.assertRaises(ValueError):
            compare.check_validation_only(ids[:-1] + ["NOT_A_VALIDATION_IMAGE"])

    def test_never_overwrites_an_existing_comparison(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(compare, "OUTPUT_DIR", folder):
            with self.assertRaises(FileExistsError):
                compare.main([])


if __name__ == "__main__":
    unittest.main()
