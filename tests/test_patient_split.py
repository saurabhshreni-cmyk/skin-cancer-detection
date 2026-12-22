"""Run from the project folder with:  python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
from dataset import build_isic2020_records, load_isic2020_table
from make_patient_split import assign_splits, patients_in_multiple_splits


def make_fake_patients(n_patients: int = 200, images_each: int = 5) -> pd.DataFrame:
    """Made-up IDs for testing only. Every 10th patient has one malignant image."""
    rows = [
        {
            "isic_id": f"IMG_{p}_{i}",
            "patient_id": f"TEST_{p}",
            "target": int(p % 10 == 0 and i == 0),
        }
        for p in range(n_patients)
        for i in range(images_each)
    ]
    return pd.DataFrame(rows)


class LoaderTests(unittest.TestCase):
    def load(self, text: str) -> pd.DataFrame:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "meta.csv")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            return load_isic2020_table(path)

    def test_image_name_is_renamed_to_isic_id(self):
        df = self.load("image_name,target\nA,0\n")
        self.assertEqual(list(df.columns), ["isic_id", "target"])

    def test_isic_id_still_works(self):
        df = self.load("isic_id,target\nA,1\n")
        self.assertEqual(df["isic_id"].tolist(), ["A"])

    def test_missing_id_column_gives_clear_error(self):
        with self.assertRaisesRegex(ValueError, "isic_id"):
            self.load("something,target\nA,0\n")

    def test_missing_target_column_gives_clear_error(self):
        with self.assertRaisesRegex(ValueError, "target"):
            self.load("image_name\nA\n")

    def test_training_records_work_with_official_column_name(self):
        with tempfile.TemporaryDirectory() as folder:
            csv_path = os.path.join(folder, "meta.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("image_name,target\nA,1\nNO_IMAGE,0\n")
            open(os.path.join(folder, "A.jpg"), "w").close()
            records = build_isic2020_records(csv_path, folder)
        self.assertEqual([(r["isic_id"], r["label"]) for r in records], [("A", 1)])


class SplitLogicTests(unittest.TestCase):
    def test_leak_is_detected(self):
        leaky = pd.DataFrame(
            {"patient_id": ["P1", "P1", "P2"], "split": ["train", "val", "test"]}
        )
        self.assertEqual(patients_in_multiple_splits(leaky), ["P1"])

    def test_new_split_has_no_leak_and_is_repeatable(self):
        df = make_fake_patients()
        first = assign_splits(df)
        self.assertEqual(patients_in_multiple_splits(first), [])
        self.assertTrue(first.equals(assign_splits(df)))
        self.assertNotIn("split", df.columns)  # the input table is not changed


class SavedSplitTests(unittest.TestCase):
    """Checks the saved split CSV. train_classification.py does not read it yet."""

    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(config.ISIC2020_SPLIT_CSV):
            raise FileNotFoundError("Split CSV missing. Run: python make_patient_split.py")
        cls.split = pd.read_csv(config.ISIC2020_SPLIT_CSV)

    def test_no_patient_is_in_two_splits(self):
        self.assertEqual(patients_in_multiple_splits(self.split), [])

    def test_every_image_is_used_exactly_once_with_the_official_values(self):
        columns = ["isic_id", "patient_id", "target"]
        official = load_isic2020_table(config.ISIC2020_METADATA_CSV)[columns]
        saved = self.split[columns]
        self.assertTrue(
            official.sort_values("isic_id", ignore_index=True).equals(
                saved.sort_values("isic_id", ignore_index=True)
            )
        )

    def test_sizes_and_malignant_rates_are_balanced(self):
        overall_rate = self.split["target"].mean()
        for name, wanted in {"train": 0.70, "val": 0.15, "test": 0.15}.items():
            part = self.split[self.split["split"] == name]
            self.assertAlmostEqual(len(part) / len(self.split), wanted, delta=0.02)
            self.assertAlmostEqual(part["target"].mean(), overall_rate, delta=0.003)


if __name__ == "__main__":
    unittest.main()
