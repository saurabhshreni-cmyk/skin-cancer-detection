"""Checks the frozen final test on made-up data in a temporary folder.

The real test images are never loaded: setUp points every path at dummy files, and each
run first confirms that the split it is about to score is the dummy one.

Run from the project folder with:  python -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import combined_model as combined
import config
import final_test
import freeze_final_model as freeze
import generate_evaluation_plots as evaluation

MAIN, IMAGE, METADATA = freeze.MAIN_MODEL, freeze.IMAGE_MODEL, freeze.METADATA_MODEL


class FinalTestOnDummyData(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        outputs = os.path.join(self.folder, "outputs")
        self.final_dir = os.path.join(outputs, "final_test")
        self.setup_path = os.path.join(self.folder, "setup.json")
        self.opened = []
        real_imread = cv2.imread

        def spy_imread(path, *args):
            self.opened.append(os.path.basename(path).split("_")[0])
            return real_imread(path, *args)

        for patcher in (
            patch.multiple(
                config,
                OUTPUT_DIR=outputs,
                CHECKPOINT_DIR=os.path.join(self.folder, "checkpoints"),
                ROI_OUTPUT_DIR=os.path.join(self.folder, "crops"),
                ISIC2020_IMG_DIR=os.path.join(self.folder, "not_connected"),
                ISIC2020_SPLIT_CSV=os.path.join(self.folder, "split.csv"),
                ISIC2020_METADATA_CSV=os.path.join(self.folder, "metadata.csv"),
                IMAGE_SIZE=64, BATCH_SIZE=8, LIMIT=None, NUM_WORKERS=0, DEVICE="cpu",
            ),
            patch.object(combined, "OUTPUT_DIR", os.path.join(outputs, "combined_model_v1")),
            patch.object(freeze, "SETUP_PATH", self.setup_path),
            patch.object(final_test, "N_RESAMPLES", 20),
            patch.object(evaluation, "EfficientNet_B0_Weights", Mock(DEFAULT=None)),
            patch("dataset.cv2.imread", spy_imread),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.make_dummy_files()

    def make_dummy_files(self):
        rng = np.random.default_rng(0)
        rows = [
            {
                "image_name": f"{split}_{i}", "patient_id": f"{split}_patient_{i // 2}",
                "sex": rng.choice(["male", "female"]), "age_approx": rng.choice([30, 60, np.nan]),
                "anatom_site_general_challenge": rng.choice(["torso", "head/neck"]),
                "target": int(i % 4 in (0, 3)), "split": split,
            }
            for split in ("train", "val", "test") for i in range(24)
        ]
        table = pd.DataFrame(rows)
        for path in (config.ROI_OUTPUT_DIR, config.CHECKPOINT_DIR, combined.OUTPUT_DIR):
            os.makedirs(path)
        for name in table["image_name"]:
            image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
            cv2.imwrite(os.path.join(config.ROI_OUTPUT_DIR, f"{name}.jpg"), image)
        table.drop(columns="split").to_csv(config.ISIC2020_METADATA_CSV, index=False)
        table.rename(columns={"image_name": "isic_id"})[
            ["isic_id", "patient_id", "target", "split"]
        ].to_csv(config.ISIC2020_SPLIT_CSV, index=False)
        torch.manual_seed(0)
        model = evaluation.build_classifier(torch.device("cpu"))
        torch.save(model.state_dict(), freeze.frozen_files()["image_model"])
        val = table[table["split"] == "val"]
        scores_dir = os.path.join(config.OUTPUT_DIR, combined.IMAGE_RUN, "validation_comparison")
        os.makedirs(scores_dir)
        pd.DataFrame({"isic_id": val["image_name"], combined.ROI: rng.random(len(val))}).to_csv(
            os.path.join(scores_dir, "validation_predictions.csv"), index=False
        )
        pd.DataFrame({"model": [IMAGE, METADATA, MAIN], "threshold": [0.4, 0.5, 0.013777]}).to_csv(
            os.path.join(combined.OUTPUT_DIR, "thresholds.csv"), index=False
        )

    def run_final(self):
        self.assertTrue(config.ISIC2020_SPLIT_CSV.startswith(self.folder))
        self.assertTrue(final_test.output_folder("test").startswith(self.folder))
        final_test.main(["--final-test"])

    def test_freeze_fits_on_validation_rows_only(self):
        fitted = []
        real_fit = Pipeline.fit

        def spy(pipeline, rows, target):
            if "model" in pipeline.named_steps:
                fitted.append(rows)
            return real_fit(pipeline, rows, target)

        expected = combined.load_validation_table()
        with patch.object(Pipeline, "fit", spy):
            freeze.main()
        self.assertEqual(len(fitted), 2)
        for rows in fitted:
            pd.testing.assert_frame_equal(rows, expected[list(rows.columns)])
            self.assertNotIn("images_per_patient", rows.columns)
        with open(self.setup_path, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["thresholds"][MAIN], 0.013777)
        with self.assertRaises(FileExistsError):
            freeze.main()

    def test_final_run_scores_only_test_rows_and_fits_nothing(self):
        freeze.main()
        self.opened.clear()
        before = {name: freeze.sha256(path) for name, path in freeze.frozen_files().items()}
        with patch.object(Pipeline, "fit", side_effect=AssertionError("fitted during final test")):
            self.run_final()
        self.assertEqual(set(self.opened), {"test"})
        after = {name: freeze.sha256(path) for name, path in freeze.frozen_files().items()}
        self.assertEqual(before, after)

        predictions = pd.read_csv(os.path.join(self.final_dir, "predictions.csv"))
        self.assertEqual(sorted(predictions["isic_id"]), sorted(f"test_{i}" for i in range(24)))
        metrics = pd.read_csv(os.path.join(self.final_dir, "metrics.csv")).set_index("model")
        self.assertEqual(list(metrics.index), [MAIN, IMAGE, METADATA])
        self.assertEqual(metrics.loc[MAIN, "role"], "main result")
        # Recompute the main confusion matrix by hand from the saved scores
        flagged, target = predictions[MAIN] >= 0.013777, predictions["target"] == 1
        self.assertEqual(metrics.loc[MAIN, "tp"], (flagged & target).sum())
        self.assertEqual(metrics.loc[MAIN, "fp"], (flagged & ~target).sum())
        for metric in ("roc_auc", "pr_auc", "recall", "precision"):
            row = metrics.loc[MAIN]
            self.assertLessEqual(row[f"{metric}_low"], row[f"{metric}_high"])

    def test_final_run_refuses_a_second_time_before_opening_images(self):
        freeze.main()
        self.run_final()
        path = os.path.join(self.final_dir, "metrics.csv")
        saved = freeze.sha256(path)
        self.opened.clear()
        with patch.object(config, "CLF_RUN_NAME", "another_run"):
            with self.assertRaisesRegex(FileExistsError, "already"):
                self.run_final()
        self.assertEqual(self.opened, [])
        self.assertEqual(freeze.sha256(path), saved)

    def test_a_crash_while_scoring_leaves_no_results_and_can_be_retried(self):
        freeze.main()
        with patch.object(final_test, "score_crops", side_effect=RuntimeError("power cut")):
            with self.assertRaisesRegex(RuntimeError, "power cut"):
                self.run_final()
        self.assertFalse(os.path.exists(self.final_dir))
        self.run_final()

    def test_refuses_if_any_frozen_file_changed(self):
        freeze.main()
        for name, path in freeze.frozen_files().items():
            with self.subTest(name):
                with open(path, "rb") as f:
                    original = f.read()
                with open(path, "ab") as f:
                    f.write(b"\n")
                with self.assertRaisesRegex(ValueError, name):
                    self.run_final()
                with open(path, "wb") as f:
                    f.write(original)
        self.assertFalse(os.path.exists(self.final_dir))

    def test_refuses_to_score_only_part_of_the_test_set(self):
        freeze.main()
        with patch.object(config, "LIMIT", 10):
            with self.assertRaisesRegex(ValueError, "exactly"):
                self.run_final()
        self.assertFalse(os.path.exists(self.final_dir))

    def test_rehearsal_uses_validation_and_does_not_use_up_the_final_run(self):
        freeze.main()
        self.opened.clear()
        final_test.main(["--rehearse"])
        self.assertEqual(set(self.opened), {"val"})
        self.assertFalse(os.path.exists(self.final_dir))
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            final_test.main([])  # nothing happens without choosing a mode


class OneWayInTests(unittest.TestCase):
    def test_the_old_final_test_command_is_gone(self):
        with patch.object(evaluation, "generate_for_experiment") as generate, patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                evaluation.main(["--final-test"])
        generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
