"""Checks the combined model: patients never cross folds, and the fixed rules are followed.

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

import combined_model as combined
import config
from metadata_baseline import add_features


def make_table() -> pd.DataFrame:
    """Made-up rows for testing only: 40 patients with 3 images each."""
    rng = np.random.default_rng(0)
    n = 120
    target = np.tile([0, 0, 0, 0, 0, 1], 20)
    table = add_features(
        pd.DataFrame(
            {
                "patient_id": np.repeat([f"TEST_{i}" for i in range(40)], 3),
                "age_approx": rng.choice([30, 50, 70, np.nan], n),
                "sex": rng.choice(["male", "female"], n),
                "anatom_site_general_challenge": rng.choice(["torso", "head/neck"], n),
                "target": target,
            }
        )
    )
    table = combined.add_image_score(table, np.clip(target * 0.3 + rng.random(n) * 0.6, 0, 1))
    # Mixed order: rows sorted by patient could hide folds that ignore patients
    return table.sample(frac=1, random_state=0).reset_index(drop=True)


class CombinedModelTests(unittest.TestCase):
    def test_folds_never_share_a_patient_and_cover_every_row_once(self):
        table = make_table()
        scored = []
        for fit_rows, score_rows in combined.make_folds(table):
            patients = table["patient_id"].to_numpy()
            self.assertEqual(set(patients[fit_rows]) & set(patients[score_rows]), set())
            self.assertGreater(table["target"].to_numpy()[score_rows].sum(), 0)
            scored.extend(score_rows)
        self.assertEqual(sorted(scored), list(range(len(table))))

    def test_each_row_is_scored_by_a_model_that_never_saw_its_patient(self):
        table = make_table()
        seen = []
        real_fit, real_predict = combined.Pipeline.fit, combined.Pipeline.predict_proba

        def spy_fit(pipeline, rows, target):
            pipeline.fitted_patients = set(table.loc[rows.index, "patient_id"])
            return real_fit(pipeline, rows, target)

        def spy_predict(pipeline, rows):
            seen.append(pipeline.fitted_patients & set(table.loc[rows.index, "patient_id"]))
            return real_predict(pipeline, rows)

        with patch.object(combined.Pipeline, "fit", spy_fit), patch.object(
            combined.Pipeline, "predict_proba", spy_predict
        ):
            scores = combined.out_of_fold_scores(table, combined.make_folds(table))
        self.assertEqual(len(seen), 4 * combined.N_FOLDS)
        self.assertEqual(set().union(*seen), set())
        self.assertTrue(all(np.isfinite(s).all() for s in scores.values()))

    def test_features_leave_out_the_count_and_the_answer(self):
        for features in combined.FEATURE_SETS.values():
            self.assertEqual(
                set(features)
                & {"images_per_patient", "diagnosis", "benign_malignant", "target", "patient_id"},
                set(),
            )

    def test_xgboost_must_win_by_more_than_the_margin(self):
        close = {"m_logistic_regression": 0.100, "m_xgboost": 0.109}
        clear = {"m_logistic_regression": 0.100, "m_xgboost": 0.111}
        self.assertEqual(combined.pick_model_type("m", close), "m_logistic_regression")
        self.assertEqual(combined.pick_model_type("m", clear), "m_xgboost")

    def test_combined_is_used_only_if_it_beats_the_image_model(self):
        scores = {"combined_logistic_regression": 0.2, "combined_xgboost": 0.1}
        self.assertEqual(
            combined.choose_model({**scores, combined.ROI: 0.19}), "combined_logistic_regression"
        )
        self.assertEqual(combined.choose_model({**scores, combined.ROI: 0.2}), combined.ROI)

    def test_threshold_is_the_highest_with_enough_recall(self):
        target = np.array([1, 1, 1, 1, 1, 0, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.65, 0.05])
        threshold = combined.highest_threshold_for_recall(target, scores)
        self.assertEqual(threshold, 0.6)  # catches 4 of 5
        self.assertEqual(
            combined.results_at_threshold(target, scores, threshold),
            {"tn": 1, "fp": 1, "fn": 1, "tp": 4, "recall": 0.8, "precision": 0.8},
        )

    def test_real_table_has_exactly_the_validation_images(self):
        split = pd.read_csv(config.ISIC2020_SPLIT_CSV)
        expected = split.loc[split["split"] == "val", "isic_id"]
        fake = pd.DataFrame({"isic_id": expected, combined.IMAGE_RUN: 0.5})
        with patch.object(combined, "load_previous_scores", return_value=fake):
            table = combined.load_validation_table()
        self.assertEqual(sorted(table["isic_id"]), sorted(expected))

    def test_never_overwrites_existing_results(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(combined, "OUTPUT_DIR", folder):
            with self.assertRaises(FileExistsError):
                combined.main()


if __name__ == "__main__":
    unittest.main()
