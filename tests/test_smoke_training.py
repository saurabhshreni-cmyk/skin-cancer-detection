"""Smoke test: does the training code run from start to finish?

Trains both classifiers for one epoch on tiny random images in a temporary folder, then
scores the dummy validation images. It checks that the code runs, not how good a model is.
It never uses the real images or the real split, and never runs the final test.

Run from the project folder with:  python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import generate_evaluation_plots as evaluation
import train_classification as training

IMAGES_PER_SPLIT = {"train": 8, "val": 4, "test": 4}
REAL_FOLDERS = [config.CHECKPOINT_DIR, config.OUTPUT_DIR, config.FIGURE_DIR, config.REPORT_DIR]


def list_real_files() -> dict:
    """Name, size and last-changed time of everything directly inside the real folders."""
    return {
        entry.path: (entry.stat().st_size, entry.stat().st_mtime_ns)
        for folder in REAL_FOLDERS
        if os.path.isdir(folder)
        for entry in os.scandir(folder)
    }


def make_dummy_data(folder: str) -> dict:
    """Save random images and a dummy split. Return config values that point to them."""
    paths = {
        "ISIC2020_IMG_DIR": os.path.join(folder, "images"),
        "ROI_OUTPUT_DIR": os.path.join(folder, "crops"),
        "ISIC2020_SPLIT_CSV": os.path.join(folder, "split.csv"),
        "CHECKPOINT_DIR": os.path.join(folder, "checkpoints"),
        "CLF_ROI_RUN_CKPT": os.path.join(folder, "checkpoints", "roi.pth"),
        "CLF_FULL_RUN_CKPT": os.path.join(folder, "checkpoints", "full.pth"),
        "CLF_RUN_DIR": os.path.join(folder, "run"),
    }
    rng = np.random.default_rng(0)
    rows = []
    for split, count in IMAGES_PER_SPLIT.items():
        for i in range(count):
            rows.append({"isic_id": f"{split}_{i}", "target": i % 2, "split": split})
            for key in ("ISIC2020_IMG_DIR", "ROI_OUTPUT_DIR"):
                os.makedirs(paths[key], exist_ok=True)
                image = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
                cv2.imwrite(os.path.join(paths[key], f"{split}_{i}.jpg"), image)
    pd.DataFrame(rows).to_csv(paths["ISIC2020_SPLIT_CSV"], index=False)
    return paths


class SmokeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.paths = make_dummy_data(self.folder)
        self.opened = []
        real_imread = cv2.imread

        def spy_imread(path, *args):
            self.opened.append(path)
            return real_imread(path, *args)

        no_download = Mock(DEFAULT=None)  # random starting weights, so no internet is needed
        settings = dict(
            EPOCHS=1, BATCH_SIZE=4, IMAGE_SIZE=64, LIMIT=None, NUM_WORKERS=0, DEVICE="cpu",
            RUN_ROI_EXPERIMENT=True, RUN_FULL_IMAGE_BASELINE=True,
        )
        for patcher in (
            patch.multiple(config, **self.paths, **settings),
            patch.object(training, "EfficientNet_B0_Weights", no_download),
            patch.object(evaluation, "EfficientNet_B0_Weights", no_download),
            patch("dataset.cv2.imread", spy_imread),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_training_and_validation_run_end_to_end(self):
        real_files_before = list_real_files()

        # Keep the plots real, but note the scores each script passes to them
        with patch.object(
            training, "plot_roc_curve", wraps=training.plot_roc_curve
        ) as training_plot, patch.object(
            evaluation, "plot_roc_curve", wraps=evaluation.plot_roc_curve
        ) as evaluation_plot:
            training.main()
            evaluation.main([])

        # Both models were trained, saved and scored
        for key in ("CLF_ROI_RUN_CKPT", "CLF_FULL_RUN_CKPT"):
            self.assertTrue(os.path.isfile(self.paths[key]))
        run_dir = self.paths["CLF_RUN_DIR"]
        trained = pd.read_csv(os.path.join(run_dir, "training", "validation_metrics.csv"))
        scored = pd.read_csv(os.path.join(run_dir, "evaluation_val", "metrics.csv"))
        self.assertEqual(trained["experiment"].tolist(), ["roi", "full"])
        self.assertEqual(scored["split"].tolist(), ["val", "val"])
        # The right model was saved: reloading it gives every image the same score as in
        # training. Metrics are too coarse here, as a barely trained model ranks at random.
        training_scores = [call.args[1] for call in training_plot.call_args_list]
        reloaded_scores = [call.args[1] for call in evaluation_plot.call_args_list]
        self.assertEqual(len(training_scores), 2)
        np.testing.assert_allclose(reloaded_scores, training_scores, atol=1e-5)

        # Only dummy train and validation images were opened
        self.assertTrue(all(path.startswith(self.folder) for path in self.opened))
        names = {os.path.basename(path).split("_")[0] for path in self.opened}
        self.assertEqual(names, {"train", "val"})
        self.assertFalse(os.path.exists(os.path.join(run_dir, "final_test")))

        # The real checkpoints and outputs are exactly as they were
        self.assertEqual(list_real_files(), real_files_before)


if __name__ == "__main__":
    unittest.main()
