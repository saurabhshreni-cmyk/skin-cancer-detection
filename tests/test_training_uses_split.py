"""Checks that training and tuning never touch the test patients.

Run from the project folder with:  python -m unittest discover -s tests -v
No images are needed: finding an image on disk is replaced with a fake lookup.
"""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import generate_evaluation_plots as evaluation
import train_classification as training
from dataset import build_isic2020_records


class SplitFilterTests(unittest.TestCase):
    def build(self, csv_text: str, split: str) -> list:
        with tempfile.TemporaryDirectory() as folder:
            csv_path = os.path.join(folder, "split.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write(csv_text)
            with patch("dataset._resolve_image_path", side_effect=lambda _, image_id: image_id):
                return build_isic2020_records(csv_path, folder, split=split)

    def test_only_the_requested_split_is_returned(self):
        records = self.build("isic_id,target,split\nA,0,train\nB,1,val\nC,1,test\n", "val")
        self.assertEqual([r["isic_id"] for r in records], ["B"])

    def test_misspelled_split_gives_clear_error(self):
        with self.assertRaisesRegex(ValueError, "validation"):
            self.build("isic_id,target,split\nA,0,train\n", "validation")

    def test_csv_without_split_column_gives_clear_error(self):
        with self.assertRaisesRegex(ValueError, "split"):
            self.build("isic_id,target\nA,0\n", "train")


class ImageFolderTests(unittest.TestCase):
    """The original photos live on an external drive; the ROI crops are on this PC."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.crops = folder.name
        self.missing = os.path.join(folder.name, "unplugged_drive")
        self.csv = os.path.join(folder.name, "split.csv")
        with open(self.csv, "w", encoding="utf-8") as f:
            f.write("isic_id,target,split\nA,0,train\n")
        open(os.path.join(self.crops, "A.jpg"), "w").close()

    def test_crops_load_when_the_original_photos_are_not_connected(self):
        records = build_isic2020_records(self.csv, self.missing, use_crops=True, crop_root=self.crops)
        self.assertEqual([r["image_path"] for r in records], [os.path.join(self.crops, "A.jpg")])

    def test_full_images_still_need_the_original_photos(self):
        with self.assertRaisesRegex(FileNotFoundError, "unplugged_drive"):
            build_isic2020_records(self.csv, self.missing, use_crops=False, crop_root=self.crops)

    def test_missing_crop_folder_gives_clear_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "unplugged_drive"):
            build_isic2020_records(self.csv, self.crops, use_crops=True, crop_root=self.missing)


class SavedSplitIsUsedTests(unittest.TestCase):
    """Uses the real saved split and records every image the code looks for."""

    def setUp(self):
        self.looked_up = []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patcher in (
            patch.object(config, "ISIC2020_IMG_DIR", folder.name),
            patch.object(config, "LIMIT", None),
            patch("dataset._resolve_image_path", side_effect=self.fake_lookup),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        table = pd.read_csv(config.ISIC2020_SPLIT_CSV)
        self.ids = {name: set(rows["isic_id"]) for name, rows in table.groupby("split")}

    def fake_lookup(self, _folder: str, image_id: str) -> str:
        self.looked_up.append(image_id)
        return image_id

    def test_training_uses_train_and_val_and_never_looks_for_a_test_image(self):
        train_records, val_records = training.load_train_val_records(use_crops=False)
        self.assertEqual({r["isic_id"] for r in train_records}, self.ids["train"])
        self.assertEqual({r["isic_id"] for r in val_records}, self.ids["val"])
        self.assertEqual(set(self.looked_up) & self.ids["test"], set())

    def test_evaluation_uses_validation_unless_final_test_is_requested(self):
        self.assertEqual(evaluation.choose_split([]), "val")
        self.assertEqual(evaluation.choose_split(["--final-test"]), "test")

        evaluation.load_records("val", use_crops=False)
        self.assertEqual(set(self.looked_up), self.ids["val"])


class NothingIsOverwrittenTests(unittest.TestCase):
    def test_new_checkpoints_do_not_use_the_old_names(self):
        old = {config.CLF_ROI_BEST_CKPT, config.CLF_FULL_BEST_CKPT}
        new = {config.CLF_ROI_RUN_CKPT, config.CLF_FULL_RUN_CKPT}
        self.assertEqual(len(new), 2)
        self.assertEqual(old & new, set())

    def test_training_stops_if_this_run_already_exists(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(config, "CLF_RUN_DIR", folder), patch.object(
                training, "run_experiment"
            ) as run_experiment:
                with self.assertRaisesRegex(FileExistsError, "CLF_RUN_NAME"):
                    training.main()
            run_experiment.assert_not_called()

    def test_final_test_cannot_be_run_twice(self):
        with tempfile.TemporaryDirectory() as folder:
            os.makedirs(os.path.join(folder, "final_test"))
            with patch.object(config, "CLF_RUN_DIR", folder), patch.object(
                evaluation, "generate_for_experiment"
            ) as generate:
                with self.assertRaisesRegex(FileExistsError, "already been run"):
                    evaluation.main(["--final-test"])
            generate.assert_not_called()

    def test_final_test_refuses_to_score_only_part_of_the_test_set(self):
        with patch.object(config, "LIMIT", 1000), patch.object(
            evaluation, "generate_for_experiment"
        ) as generate:
            with self.assertRaisesRegex(ValueError, "LIMIT"):
                evaluation.main(["--final-test"])
        generate.assert_not_called()

    def test_first_result_is_saved_even_if_the_second_model_crashes(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = os.path.join(folder, "model.pth")
            open(checkpoint, "w").close()
            output_dir = os.path.join(folder, "evaluation_val")
            os.makedirs(output_dir)
            with patch.multiple(
                config,
                CLF_RUN_DIR=folder,
                CLF_ROI_RUN_CKPT=checkpoint,
                CLF_FULL_RUN_CKPT=checkpoint,
                RUN_ROI_EXPERIMENT=True,
                RUN_FULL_IMAGE_BASELINE=True,
            ), patch.object(evaluation, "refuse_to_overwrite"), patch.object(
                evaluation, "generate_for_experiment", side_effect=[{"f1": 0.0}, RuntimeError("crash")]
            ):
                with self.assertRaisesRegex(RuntimeError, "crash"):
                    evaluation.main([])
            saved = pd.read_csv(os.path.join(output_dir, "metrics.csv"))
        self.assertEqual(saved["experiment"].tolist(), ["roi"])


if __name__ == "__main__":
    unittest.main()
