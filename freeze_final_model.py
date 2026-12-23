"""Fit the final models once on all validation patients and freeze them for the final test.

Saves two logistic regressions in one file:
  combined - age, sex, body site, missing-value flags and the v2 image score (main result)
  metadata - the same without the image score (for comparison)
The v2 image model is already trained, so it is only recorded, not changed.

It also writes final_test_setup.json with the thresholds and a fingerprint (SHA-256) of every
file the final test depends on. final_test.py refuses to run if any of them has changed.
The test rows are never used here.
"""
import hashlib
import json
import logging
import os
from typing import Dict

import joblib
import pandas as pd
import sklearn

import combined_model as combined
import config
from metadata_baseline import make_models
from utils import refuse_to_overwrite, setup_logging

LOGGER = logging.getLogger(__name__)

SETUP_PATH = os.path.join(config.PROJECT_ROOT, "final_test_setup.json")
MAIN_MODEL = "combined_logistic_regression"
IMAGE_MODEL = combined.ROI
METADATA_MODEL = "metadata_logistic_regression"
MAIN_THRESHOLD = 0.013777  # chosen on validation: highest cut-off with at least 80% recall
FEATURES = {
    MAIN_MODEL: combined.FEATURE_SETS["combined"],
    METADATA_MODEL: combined.FEATURE_SETS["metadata"],
}


def frozen_files() -> Dict[str, str]:
    """Every file that decides the final test's result."""
    return {
        "image_model": os.path.join(
            config.CHECKPOINT_DIR, f"efficientnet_b0_roi_{combined.IMAGE_RUN}.pth"
        ),
        "fitted_models": os.path.join(config.CHECKPOINT_DIR, "final_models_v1.joblib"),
        "patient_split": config.ISIC2020_SPLIT_CSV,
        "metadata": config.ISIC2020_METADATA_CSV,
    }


def sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_thresholds() -> Dict[str, float]:
    """The main threshold is fixed above. The other two were set earlier by the same rule."""
    saved = pd.read_csv(os.path.join(combined.OUTPUT_DIR, "thresholds.csv"))
    saved = saved.set_index("model")["threshold"]
    return {
        MAIN_MODEL: MAIN_THRESHOLD,
        IMAGE_MODEL: float(saved[IMAGE_MODEL]),
        METADATA_MODEL: float(saved[METADATA_MODEL]),
    }


def main() -> None:
    setup_logging()
    files = frozen_files()
    refuse_to_overwrite([files["fitted_models"], SETUP_PATH])
    thresholds = load_thresholds()
    table = combined.load_validation_table()

    models = {}
    for name, features in FEATURES.items():
        pipeline = combined.make_pipeline(features, make_models()["logistic_regression"])
        models[name] = pipeline.fit(table[features], table["target"])
    joblib.dump(models, files["fitted_models"])

    setup = {
        "main_model": MAIN_MODEL,
        "thresholds": thresholds,
        "image_run": combined.IMAGE_RUN,
        "fitted_on": {
            "split": "val",
            "images": len(table),
            "patients": int(table["patient_id"].nunique()),
            "malignant": int(table["target"].sum()),
        },
        "scikit_learn": sklearn.__version__,
        "sha256": {name: sha256(path) for name, path in files.items()},
    }
    with open(SETUP_PATH, "w", encoding="utf-8") as f:
        json.dump(setup, f, indent=2)
        f.write("\n")
    LOGGER.info("Frozen for the final test:\n%s", json.dumps(setup, indent=2))


if __name__ == "__main__":
    main()
