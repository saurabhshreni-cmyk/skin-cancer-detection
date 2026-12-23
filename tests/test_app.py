"""Checks the demo app: frozen models, right preparation, nothing saved. Uses made-up photos.

Run from the project folder with:  python -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app
import predict

SKIPPED = {"venv310", ".git", "__pycache__", "roi_crops"}


def make_photo(height: int = 600, width: int = 900) -> np.ndarray:
    """A made-up RGB photo: light skin with a dark spot in the middle."""
    photo = np.full((height, width, 3), (225, 180, 165), np.uint8)
    cv2.circle(photo, (width // 2, height // 2), height // 5, (95, 55, 45), -1)
    return cv2.GaussianBlur(photo, (0, 0), 5)


def to_file(photo: np.ndarray, extension: str = ".png") -> bytes:
    return cv2.imencode(extension, cv2.cvtColor(photo, cv2.COLOR_RGB2BGR))[1].tobytes()


def files_in(folder: str) -> dict:
    """Every file and when it changed, so a test can see that nothing was written."""
    found = {}
    for place, folders, names in os.walk(folder):
        folders[:] = [name for name in folders if name not in SKIPPED]
        found.update({os.path.join(place, n): os.stat(os.path.join(place, n)).st_mtime_ns for n in names})
    return found


class PhotoTests(unittest.TestCase):
    def test_only_the_centre_square_is_used(self):
        photo = make_photo()
        painted = photo.copy()
        painted[:, :150] = painted[:, -150:] = (0, 255, 0)  # outside the 600x600 centre
        prepared = predict.prepare_photo(photo)
        self.assertEqual(prepared.shape, (224, 224, 3))
        np.testing.assert_array_equal(prepared, predict.prepare_photo(painted))

    def test_odd_and_tall_photos_are_trimmed_equally_on_both_sides(self):
        for height, width, wanted in ((1053, 1872, (1053, 1054)), (900, 600, (600, 600))):
            with self.subTest(wanted), patch.object(predict.cv2, "resize", wraps=cv2.resize) as resize:
                predict.prepare_photo(make_photo(height, width))
                self.assertEqual(resize.call_args.args[0].shape[:2], wanted)

    def test_photo_goes_through_384_and_jpeg_like_the_training_copies(self):
        photo = make_photo()
        middle = cv2.resize(photo[:, 150:750], (384, 384), interpolation=cv2.INTER_AREA)
        small = predict.Image.fromarray(predict.through_jpeg(middle)).resize((224, 224), predict.Image.LANCZOS)
        np.testing.assert_array_equal(predict.prepare_photo(photo), predict.through_jpeg(np.asarray(small)))

    def test_colours_are_read_in_the_right_order(self):
        red = np.zeros((400, 400, 3), np.uint8)
        red[..., 0] = 255
        self.assertEqual(predict.read_photo(to_file(red))[0, 0].tolist(), [255, 0, 0])

    def test_bad_files_get_a_clear_message(self):
        for data, message in (
            (b"not a photo", "could not be read"),
            (to_file(make_photo())[:200], "could not be read"),
            (to_file(make_photo(), ".jpg")[:-3000], "could not be read"),  # cut-off JPEG
            (to_file(make_photo(), ".bmp"), "could not be read"),  # renamed file of another kind
            (to_file(make_photo(100, 100)), "too small"),
        ):
            with self.subTest(message), self.assertRaisesRegex(predict.PhotoError, message):
                predict.read_photo(data)
        with patch.object(predict, "MAX_PIXELS", 1000), self.assertRaisesRegex(predict.PhotoError, "too large"):
            predict.read_photo(to_file(make_photo()))


class FrozenPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = predict.FrozenPipeline()

    def test_uses_the_frozen_threshold_and_main_model(self):
        with open(os.path.join(ROOT, "final_test_setup.json"), encoding="utf-8") as f:
            setup = json.load(f)
        self.assertEqual(self.pipeline.main_model, "combined_logistic_regression")
        self.assertEqual(self.pipeline.threshold, setup["thresholds"][self.pipeline.main_model])
        self.assertEqual(self.pipeline.threshold, 0.013777)

    def test_a_changed_model_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.pth")
            with open(path, "wb") as f:
                f.write(b"something else")
            with self.assertRaisesRegex(ValueError, "not the frozen model"):
                predict.read_checked(path, predict.UNET_SHA256)

    def test_patient_columns_are_the_ones_the_model_was_fitted_on(self):
        row = predict.patient_row(50, "female", "torso", 0.2)
        fitted_on = [c for _, _, columns in self.pipeline.combined["prepare"].transformers_ for c in columns]
        self.assertEqual(sorted(row.columns), sorted(fitted_on))

    def test_unknown_values_are_flagged_and_filled_as_in_the_frozen_model(self):
        row = predict.patient_row(None, None, None, 0.2)
        self.assertEqual(row[["age_missing", "sex_missing", "site_missing"]].iloc[0].tolist(), [1, 1, 1])
        filled = self.pipeline.filled_in()
        # Age and sex were never missing when the model was fitted, so their flags have no effect
        self.assertAlmostEqual(
            self.pipeline.combine(0.2, None, None, "torso"),
            self.pipeline.combine(0.2, filled["age"], filled["sex"], "torso"),
        )
        with self.assertRaisesRegex(ValueError, "Sex must be one of"):
            self.pipeline.combine(0.2, 50, "Female", "torso")
        for age in (float("nan"), -5, 400):
            with self.subTest(age), self.assertRaisesRegex(ValueError, "Age must be"):
                self.pipeline.combine(0.2, age, "female", "torso")

    def test_result_is_repeatable_and_flags_exactly_at_the_threshold(self):
        first, second = (self.pipeline.predict(to_file(make_photo()), 50, "female", "torso") for _ in range(2))
        self.assertEqual(first.combined_score, second.combined_score)
        self.assertEqual(first.heatmap.shape, (224, 224, 3))
        self.assertTrue(first.lesion_found)
        for score, flagged in ((0.013777, True), (0.0137769, False)):
            with patch.object(self.pipeline, "combine", return_value=score):
                self.assertEqual(self.pipeline.predict(to_file(make_photo())).flagged, flagged)

    def test_command_line_saves_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "photo.png")
            with open(path, "wb") as f:
                f.write(to_file(make_photo()))
            before = files_in(ROOT), files_in(folder)
            predict.main(["--image_path", path, "--age", "50"])
            self.assertEqual((files_in(ROOT), files_in(folder)), before)


class SampleFileTests(unittest.TestCase):
    def test_only_the_two_approved_photos_are_included_with_credit(self):
        folder = os.path.join(ROOT, "samples")
        self.assertEqual(sorted(os.listdir(folder)), ["ISIC_0084395.jpg", "ISIC_2221217.jpg", "LICENSE.md"])
        self.assertEqual(sorted(app.SAMPLES), ["ISIC_0084395", "ISIC_2221217"])
        with open(os.path.join(folder, "LICENSE.md"), encoding="utf-8") as f:
            licence = f.read()
        for name, sample in app.SAMPLES.items():
            self.assertIn(sample.credit, licence)
            with predict.Image.open(os.path.join(folder, f"{name}.jpg")) as photo:
                self.assertEqual(len(photo.getexif()), 0)  # no hidden camera or location details


class AppPageTests(unittest.TestCase):
    def open_page(self) -> AppTest:
        page = AppTest.from_file(os.path.join(ROOT, "app.py"), default_timeout=120).run()
        self.assertFalse(page.exception)
        return page

    def submit(self, page: AppTest, choices=("Unknown", "Unknown", "Unknown"), photo=None) -> AppTest:
        page.file_uploader[0].set_value(("mole.png", photo or to_file(make_photo()), "image/png"))
        for box, choice in zip(page.selectbox, choices):
            box.set_value(choice)
        page.button[0].click().run()
        self.assertFalse(page.exception)
        return page

    def text(self, page: AppTest) -> str:
        parts = [*page.markdown, *page.error, *page.warning, *page.info, *page.caption]
        return " ".join(part.value for part in parts)

    def test_page_says_it_is_not_a_diagnosis_and_credits_the_data(self):
        text = self.text(self.open_page())
        for wanted in ("not a diagnosis", "10.34970/2020-ds01", "CC BY-NC 4.0", "non-commercial"):
            self.assertIn(wanted, text)

    def test_old_modes_are_gone(self):
        labels = [box.label for box in self.open_page().selectbox]
        self.assertEqual(labels, ["Age (nearest 5)", "Sex", "Body site"])

    def test_upload_is_the_default(self):
        self.assertEqual(self.open_page().radio[0].value, "Upload my own photo")

    def test_result_wording_and_nothing_saved(self):
        page = self.open_page()
        before = files_in(ROOT)
        for score, wanted, unwanted in (
            (0.5, "Flagged for review", "Not flagged"), (0.001, "Not flagged", "Flagged for review"),
        ):
            with self.subTest(wanted), patch.object(predict.FrozenPipeline, "combine", return_value=score):
                text = self.text(self.submit(page))
                self.assertIn(wanted, text)
                self.assertNotIn(unwanted, text)
                self.assertNotIn("onfidence", text)
                self.assertIn("age is treated as 50", text)
        self.assertEqual(files_in(ROOT), before)

    def test_sample_fills_in_its_details_and_matches_the_published_result(self):
        for name, wanted, details in (
            ("ISIC_2221217", "Flagged for review", [75, "male", "torso"]),
            ("ISIC_0084395", "Not flagged", [45, "female", "torso"]),
        ):
            with self.subTest(name):
                page = self.open_page()
                page.radio[0].set_value("Try a sample photo").run()
                page.selectbox(key="sample").set_value(name).run()
                self.assertEqual([page.selectbox(key=k).value for k in ("age", "sex", "site")], details)
                self.assertEqual(len(page.file_uploader), 0)
                before = files_in(ROOT)
                page.button[0].click().run()
                self.assertFalse(page.exception)
                text = self.text(page)
                self.assertIn(wanted, text)
                self.assertIn("not a measure of accuracy", text)
                self.assertIn("CC BY-NC 4.0", text)
                self.assertIn(app.SAMPLES[name].credit, text)
                self.assertEqual(files_in(ROOT), before)

    def test_going_back_to_upload_clears_the_sample_details(self):
        page = self.open_page()
        page.radio[0].set_value("Try a sample photo").run()
        page.radio[0].set_value("Upload my own photo").run()
        self.assertEqual([page.selectbox(key=k).value for k in ("age", "sex", "site")], [None] * 3)
        self.assertNotIn("not a measure of accuracy", self.text(page))

    def test_missing_answers_and_bad_photos_get_a_message(self):
        page = self.open_page()
        page.button[0].click().run()
        self.assertIn("add a photo", self.text(page))
        self.assertIn("pick Unknown", self.text(self.submit(self.open_page(), choices=())))
        self.assertIn("could not be read", self.text(self.submit(self.open_page(), photo=b"x" * 50)))


    def test_unexpected_errors_are_not_shown_to_visitors(self):
        with patch.object(predict.FrozenPipeline, "combine", side_effect=ValueError("secret detail")):
            text = self.text(self.submit(self.open_page()))
        self.assertIn("Something went wrong", text)
        self.assertNotIn("secret detail", text)


if __name__ == "__main__":
    unittest.main()
