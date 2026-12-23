"""Checks the metadata-only baseline: no test patients, no answer-revealing columns,
and filling rules learned from training data only.

Run from the project folder with:  python -m unittest discover -s tests -v
"""
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import metadata_baseline as baseline


def make_table(ages: list, sexes: list, sites: list) -> pd.DataFrame:
    """Made-up rows for testing only: two images per patient."""
    n = len(ages)
    return baseline.add_features(
        pd.DataFrame(
            {
                "patient_id": [f"TEST_{i // 2}" for i in range(n)],
                "age_approx": ages,
                "sex": sexes,
                "anatom_site_general_challenge": sites,
                "target": [i % 2 for i in range(n)],
            }
        )
    )


class MetadataBaselineTests(unittest.TestCase):
    def test_real_tables_match_the_split_and_have_no_test_images(self):
        split = pd.read_csv(config.ISIC2020_SPLIT_CSV)
        ids = {name: set(rows["isic_id"]) for name, rows in split.groupby("split")}
        train, val = baseline.load_train_val()
        self.assertEqual(set(train["isic_id"]), ids["train"])
        self.assertEqual(set(val["isic_id"]), ids["val"])

    def test_columns_that_reveal_the_answer_are_never_features(self):
        used = set(baseline.BASE_FEATURES + [baseline.COUNT_FEATURE])
        self.assertEqual(used & {"diagnosis", "benign_malignant", "target", "patient_id"}, set())

    def test_missing_flags_and_images_per_patient(self):
        table = make_table([50, np.nan, 40, 40], ["male", "male", np.nan, "male"], ["torso"] * 4)
        self.assertEqual(table["age_missing"].tolist(), [0, 1, 0, 0])
        self.assertEqual(table["sex_missing"].tolist(), [0, 0, 1, 0])
        self.assertEqual(table["site_missing"].tolist(), [0, 0, 0, 0])
        self.assertEqual(table["images_per_patient"].tolist(), [2, 2, 2, 2])

    def test_filling_rules_come_from_training_data_only(self):
        train = make_table([30, 40, 50, np.nan], ["male", "male", "female", np.nan], ["torso"] * 4)
        val = make_table([90, 90, 90, np.nan], ["female"] * 3 + [np.nan], ["head/neck"] * 4)
        features = baseline.BASE_FEATURES
        prepare = baseline.make_preprocessor(features).fit(train[features])

        self.assertEqual(prepare.named_transformers_["age"]["fill"].statistics_.tolist(), [40])
        self.assertEqual(
            prepare.named_transformers_["category"]["fill"].statistics_.tolist(), ["male", "torso"]
        )
        # Validation has gaps and an unseen body site, but still gives clean numbers
        self.assertTrue(np.isfinite(prepare.transform(val[features])).all())

    def test_evaluate_fits_every_model_on_training_rows_only(self):
        train = make_table([30, 40, 50, 60], ["male", "female"] * 2, ["torso"] * 4)
        val = make_table([70, 80, 90, 85], ["male", "female"] * 2, ["torso"] * 4)
        fitted_on = []
        real_fit = baseline.Pipeline.fit

        def spy_fit(pipeline, rows, target):
            fitted_on.append(rows["age_approx"].tolist())
            return real_fit(pipeline, rows, target)

        # The ranges are not needed here, and redrawing four rows could give one class only
        with patch.object(baseline.Pipeline, "fit", spy_fit), patch.object(
            baseline, "patient_ranges", return_value={}
        ):
            baseline.evaluate(train, val)
        self.assertEqual(fitted_on, [[30, 40, 50, 60]] * 4)  # 2 models, with and without count


if __name__ == "__main__":
    unittest.main()
