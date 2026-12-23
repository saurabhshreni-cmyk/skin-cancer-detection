"""Check the app against the saved validation results, step by step. Validation photos only.

    python check_app_scores.py      60 validation photos, picked at random with a fixed seed

Needs the external drive, which is only read. Nothing is saved, trained or fitted.
It compares, for each photo:
  1. the app's 224x224 picture with the training copy
  2. the app's lesion crop with the saved training crop
  3. the app's image score with the saved v2 score
  4. the app's combined score with the saved score of the same frozen model
"""
import argparse
import logging
import os
import zipfile
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

import config
from combined_model import IMAGE_RUN
from compare_validation import PREDICTIONS_FILE, ROI
from dataset import load_isic2020_table
from predict import SITE, FrozenPipeline
from utils import setup_logging

LOGGER = logging.getLogger(__name__)
MAIN = "combined_logistic_regression"


def pick_validation_photos(malignant: int, benign: int) -> pd.DataFrame:
    """Random validation photos with their metadata and saved scores."""
    split = pd.read_csv(config.ISIC2020_SPLIT_CSV)
    val = split.loc[split["split"] == "val", ["isic_id", "target"]]
    picked = pd.concat(
        [
            val[val["target"] == label].sample(count, random_state=config.SEED)
            for label, count in ((1, malignant), (0, benign))
        ]
    )
    details = load_isic2020_table(config.ISIC2020_METADATA_CSV)[["isic_id", "age_approx", "sex", SITE]]
    image = pd.read_csv(
        os.path.join(config.OUTPUT_DIR, IMAGE_RUN, "validation_comparison", PREDICTIONS_FILE)
    )[["isic_id", ROI]]
    # The rehearsal scored validation photos with the same frozen models as the final test
    combined = pd.read_csv(
        os.path.join(config.OUTPUT_DIR, "final_test_rehearsal_val", "predictions.csv")
    )[["isic_id", MAIN]]
    for table in (details, image, combined):
        picked = picked.merge(table, on="isic_id", validate="one_to_one")
    return picked


def known(value) -> Optional[object]:
    return None if pd.isna(value) else value


def saved_picture(folder: str, image_id: str) -> np.ndarray:
    picture = cv2.imread(os.path.join(folder, f"{image_id}.jpg"), cv2.IMREAD_COLOR)
    if picture is None:
        raise FileNotFoundError(f"No saved picture for {image_id} in {folder}")
    return cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)


def compare_one(pipeline: FrozenPipeline, original: bytes, row: pd.Series) -> Dict[str, float]:
    result = pipeline.predict(original, known(row["age_approx"]), known(row["sex"]), known(row[SITE]))
    copy = saved_picture(config.ISIC2020_IMG_DIR, row["isic_id"])
    crop = saved_picture(config.ROI_OUTPUT_DIR, row["isic_id"])
    return {
        "isic_id": row["isic_id"],
        "photo_pixel_difference": float(np.abs(result.photo.astype(int) - copy).max()),
        "crop_pixel_difference": float(np.abs(result.crop.astype(int) - crop).max()),
        "image_score_app": result.image_score,
        "image_score_saved": row[ROI],
        "combined_app": result.combined_score,
        "combined_saved": row[MAIN],
        "same_decision": result.flagged == (row[MAIN] >= pipeline.threshold),
    }


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--malignant", type=int, default=20)
    parser.add_argument("--benign", type=int, default=40)
    options = parser.parse_args(argv)
    setup_logging()
    photos = pick_validation_photos(options.malignant, options.benign)
    pipeline = FrozenPipeline()
    with zipfile.ZipFile(config.ISIC2020_ORIGINALS_ZIP, mode="r") as originals:
        rows = [
            compare_one(pipeline, originals.read(f"jpeg/train/{row['isic_id']}.jpg"), row)
            for _, row in photos.iterrows()
        ]
    table = pd.DataFrame(rows)
    image_gap = (table["image_score_app"] - table["image_score_saved"]).abs()
    combined_gap = (table["combined_app"] - table["combined_saved"]).abs()
    LOGGER.info("%d validation photos", len(table))
    LOGGER.info("Same 224x224 picture: %d", (table["photo_pixel_difference"] == 0).sum())
    LOGGER.info("Same lesion crop: %d", (table["crop_pixel_difference"] == 0).sum())
    LOGGER.info("Image score, largest difference: %.6f", image_gap.max())
    LOGGER.info("Combined score, largest difference: %.6f", combined_gap.max())
    LOGGER.info("Same flag: %d", table["same_decision"].sum())
    LOGGER.info("Largest gaps\n%s", table.loc[combined_gap.nlargest(8).index].to_string(index=False))


if __name__ == "__main__":
    main()
