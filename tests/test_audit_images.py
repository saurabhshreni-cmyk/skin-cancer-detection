"""Checks the photo audit on made-up pictures in a temporary folder. No external drive needed.

Run from the project folder with:  python -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import audit_images as audit
import config


def make_photo(seed: int, ruler: bool = False) -> np.ndarray:
    """A made-up skin photo: random spots and hairs, with the same printed ruler if asked."""
    rng = np.random.default_rng(seed)
    photo = np.full((427, 640), 190, np.uint8)
    for x, y, r, shade in zip(
        rng.integers(0, 640, 60), rng.integers(0, 427, 60), rng.integers(3, 16, 60), rng.integers(70, 170, 60)
    ):
        cv2.circle(photo, (int(x), int(y)), int(r), int(shade), -1)
    for x1, y1, x2, y2 in rng.integers(0, 640, (15, 4)):
        cv2.line(photo, (int(x1), int(y1)), (int(x2), int(y2)), 60, 2)
    photo = cv2.GaussianBlur(photo, (0, 0), 1)
    if ruler:
        photo[:, :60] = 190
        for k in range(9):
            cv2.line(photo, (15, 30 + 40 * k), (45 if k % 4 == 0 else 32, 30 + 40 * k), 20, 2)
    return photo


def to_jpeg(photo: np.ndarray, quality: int = 95) -> bytes:
    return cv2.imencode(".jpg", photo, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()


def as_table(photo: np.ndarray) -> np.ndarray:
    described = audit.find_points(photo, audit.POINTS)[1]
    table = np.zeros((audit.POINTS, 128), np.uint8)
    table[: len(described)] = described
    return table


class DamageTests(unittest.TestCase):
    def test_good_photo_passes_and_damaged_ones_are_reported(self):
        good = to_jpeg(make_photo(0))
        self.assertEqual(audit.check_file(good), "")
        self.assertIn("unreadable", audit.check_file(good[: len(good) // 2]))
        self.assertIn("unreadable", audit.check_file(b"not a photo"))
        self.assertIn("unreadable", audit.check_file(good[:-2]))
        self.assertEqual(audit.check_file(to_jpeg(np.full((100, 100), 128, np.uint8))), "blank")


class MatchingTests(unittest.TestCase):
    def result(self, a: np.ndarray, b: np.ndarray) -> str:
        return audit.describe(audit.line_up(a, b), same_file=False)

    def test_edited_copies_still_match(self):
        photo = make_photo(1)
        edits = {
            "recompressed": cv2.imdecode(np.frombuffer(to_jpeg(photo, 60), np.uint8), 0),
            "darker": (photo * 0.8).astype(np.uint8),
            "turned": cv2.rotate(photo, cv2.ROTATE_90_CLOCKWISE),
            "mirrored": np.ascontiguousarray(photo[:, ::-1]),
            "cropped": np.ascontiguousarray(photo[40:380, 60:580]),
        }
        for name, edited in edits.items():
            with self.subTest(name):
                self.assertIn(self.result(photo, edited), ("same photo", "same skin, other photo"))
                self.assertGreaterEqual(audit.line_up(photo, edited).centre_points, audit.MIN_CENTRE_POINTS)

    def test_different_photos_do_not_match_even_with_the_same_ruler(self):
        for seed in range(2, 6):
            with self.subTest(seed):
                match = audit.line_up(make_photo(seed, True), make_photo(seed + 50, True))
                self.assertLess(match.centre_points, audit.MIN_CENTRE_POINTS)
                self.assertNotIn(audit.describe(match, False), ("same photo", "same skin, other photo"))

    def test_results_follow_the_fixed_limits(self):
        def name(points, likeness, same_file=False, centre=8):
            return audit.describe(audit.Match(points, centre, likeness, 1.0, False), same_file)

        self.assertEqual(name(0, 0.0, same_file=True), "identical file")
        self.assertEqual(name(25, 0.999), "same photo")
        self.assertEqual(name(25, 0.80), "same skin, other photo")
        self.assertEqual(name(24, 0.999), "check by eye")
        self.assertEqual(name(14, 0.999), "check by eye")  # few points, but in the centre
        self.assertEqual(name(14, 0.999, centre=7), "no match")
        self.assertEqual(name(40, 0.999, centre=7), "check by eye")  # the ruler alone can do this

    def test_search_finds_copies_and_never_pairs_a_photo_with_itself(self):
        photos = [make_photo(seed) for seed in range(10, 18)]
        photos.append(np.ascontiguousarray(photos[0][20:400, 40:600]))  # 8: a cropped copy of 0
        photos.append(np.ascontiguousarray(photos[3][:, ::-1]))  # 9: a mirrored copy of 3
        normal = np.stack([as_table(p) for p in photos])
        mirrored = np.stack([as_table(np.ascontiguousarray(p[:, ::-1])) for p in photos])
        found = audit.find_candidates(normal, mirrored, "cpu")
        self.assertTrue({(0, 8), (3, 9)} <= found)
        self.assertTrue(all(a < b for a, b in found))


class WholeAuditTest(unittest.TestCase):
    def test_audit_runs_end_to_end_and_never_writes_to_the_photo_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            drive, results = os.path.join(folder, "drive"), os.path.join(folder, "results")
            small_dir, archive = os.path.join(drive, "small"), os.path.join(drive, "originals.zip")
            os.makedirs(small_dir)
            photos = {f"P{i}": make_photo(20 + i) for i in range(5)}
            photos["P5"] = photos["P0"]  # identical copy, in another split and patient
            photos["P6"] = (photos["P1"] * 0.85).astype(np.uint8)  # darker copy, not listed
            with zipfile.ZipFile(archive, "w") as z:
                for name, photo in photos.items():
                    data = to_jpeg(photo)
                    z.writestr(f"jpeg/train/{name}.jpg", data[:500] if name == "P4" else data)
                    small = cv2.resize(audit.centre_crop(photo), (224, 224), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(os.path.join(small_dir, f"{name}.jpg"), small)
            ids = list(photos)
            csv = {n: os.path.join(folder, f"{n}.csv") for n in ("split", "metadata", "listed")}
            pd.DataFrame(
                {
                    "isic_id": ids,
                    "patient_id": ["A", "B", "C", "D", "E", "F", "B"],
                    "target": 0,
                    "split": ["train", "val", "train", "train", "train", "test", "val"],
                }
            ).to_csv(csv["split"], index=False)
            pd.DataFrame({"image_name": ids, "target": 0}).to_csv(csv["metadata"], index=False)
            pd.DataFrame({"image_name_1": ["P3"], "image_name_2": ["P2"]}).to_csv(csv["listed"], index=False)

            def snapshot():
                return {
                    os.path.join(d, f): os.stat(os.path.join(d, f)).st_mtime_ns
                    for d, _, files in os.walk(drive) for f in files
                }

            before = snapshot()

            class SameProcessPool:
                """Worker processes would not see the patched paths, so run in this process."""

                def __init__(self, _count, initializer):
                    initializer()

                def __enter__(self):
                    return self

                def __exit__(self, *_):
                    audit._originals.close()

                def imap(self, function, items, chunksize):
                    return map(function, items)

                def map(self, function, items, chunksize):
                    return [function(item) for item in items]

            with patch.multiple(
                config, ISIC2020_IMG_DIR=small_dir, ISIC2020_ORIGINALS_ZIP=archive,
                ISIC2020_SPLIT_CSV=csv["split"], ISIC2020_METADATA_CSV=csv["metadata"], DEVICE="cpu",
            ), patch.multiple(
                audit, AUDIT_DIR=results, DUPLICATES_CSV=csv["listed"], Pool=SameProcessPool
            ):
                audit.main(["--scan"])
                audit.main(["--match"])
                for mode in ("--scan", "--match"):
                    with self.assertRaises(FileExistsError):
                        audit.main([mode])
                with self.assertRaisesRegex(ValueError, "same images"):
                    audit.check_names(ids[:-1])

            files = pd.read_csv(os.path.join(results, "files.csv")).set_index("isic_id")
            self.assertEqual(files["original_problem"].dropna().index.tolist(), ["P4"])
            self.assertGreater(files["small_matches_centre"].min(), 0.98)
            pairs = pd.read_csv(os.path.join(results, "pairs.csv")).set_index(["image_1", "image_2"])
            copy = pairs.loc[("P0", "P5")]
            self.assertEqual(copy["result"], "identical file")
            self.assertTrue(copy["crosses_split"])
            self.assertFalse(copy["same_patient"])
            self.assertIn(pairs.loc[("P1", "P6"), "result"], ("same photo", "same skin, other photo"))
            self.assertEqual(pairs.loc[("P2", "P3"), "result"], "no match")
            self.assertTrue(pairs.loc[("P2", "P3"), "on_official_list"])
            self.assertTrue(pairs.loc[("P1", "P6"), "found_by_search"])
            self.assertEqual(snapshot(), before)


if __name__ == "__main__":
    unittest.main()
