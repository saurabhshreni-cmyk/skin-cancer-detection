"""The one-time final test. This is the only script that scores the test patients.

    python final_test.py --rehearse      same steps on validation patients, to check the code
    python final_test.py --final-test    the real one, which works only once

It loads the models frozen by freeze_final_model.py and scores them. Nothing is fitted or
tuned here: the models and thresholds are fixed, and files that changed since are refused.
"""
import argparse
import json
import logging
import os
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, roc_auc_score

import combined_model as combined
import config
import freeze_final_model as freeze
from compare_validation import draw_patients, score_crops
from metadata_baseline import load_split_rows
from utils import (
    plot_confusion_matrix,
    plot_precision_recall_curve,
    plot_roc_curve,
    set_seed,
    setup_logging,
)

LOGGER = logging.getLogger(__name__)

N_RESAMPLES = 1000
MODELS = [freeze.MAIN_MODEL, freeze.IMAGE_MODEL, freeze.METADATA_MODEL]  # main result first
WITH_RANGES = ["roc_auc", "pr_auc", "recall", "precision"]


def output_folder(split: str) -> str:
    """Not tied to CLF_RUN_NAME, so a new run name does not allow a second final test."""
    name = "final_test" if split == "test" else "final_test_rehearsal_val"
    return os.path.join(config.OUTPUT_DIR, name)


def load_frozen_setup() -> Dict:
    """Read the frozen setup, and stop if anything it depends on has changed."""
    with open(freeze.SETUP_PATH, encoding="utf-8") as f:
        setup = json.load(f)
    for name, path in freeze.frozen_files().items():
        if freeze.sha256(path) != setup["sha256"][name]:
            raise ValueError(f"'{name}' has changed since it was frozen: {path}")
    if sklearn.__version__ != setup["scikit_learn"]:
        raise ValueError(f"The models were frozen with scikit-learn {setup['scikit_learn']}")
    return setup


def score_all_models(split: str) -> pd.DataFrame:
    """Score every image of the split with the three frozen models."""
    files = freeze.frozen_files()
    rows = load_split_rows([split])
    table = rows.merge(score_crops(split, files["image_model"]), on="isic_id", validate="one_to_one")
    if len(table) != len(rows):
        raise ValueError("Some images have no score")
    table = combined.add_image_score(table, table[freeze.IMAGE_MODEL].to_numpy())
    models = joblib.load(files["fitted_models"])
    return table.assign(
        **{
            name: models[name].predict_proba(table[features])[:, 1]
            for name, features in freeze.FEATURES.items()
        }
    )


def measure(target: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    return {
        "roc_auc": roc_auc_score(target, scores),
        "pr_auc": average_precision_score(target, scores),
        **combined.results_at_threshold(target, scores, threshold),
    }


def summarise(table: pd.DataFrame, thresholds: Dict[str, float]) -> pd.DataFrame:
    """One row per model, with 95% ranges from redrawing whole patients.

    All models use the same redraws, so 'main_minus_this' compares them fairly.
    """
    target = table["target"].to_numpy()
    redraws = list(draw_patients(table, N_RESAMPLES))
    actual, drawn = {}, {}
    for name in MODELS:
        scores = table[name].to_numpy()
        actual[name] = measure(target, scores, thresholds[name])
        drawn[name] = pd.DataFrame(
            [measure(target[r], scores[r], thresholds[name]) for r in redraws]
        )

    rows = []
    for name in MODELS:
        is_main = name == freeze.MAIN_MODEL
        row = {
            "model": name,
            "role": "main result" if is_main else "comparison",
            "threshold": thresholds[name],
            **actual[name],
        }
        for metric in WITH_RANGES:
            low, high = np.percentile(drawn[name][metric], [2.5, 97.5])
            row = {**row, f"{metric}_low": low, f"{metric}_high": high}
        for metric in WITH_RANGES:
            difference = drawn[freeze.MAIN_MODEL][metric] - drawn[name][metric]
            low, high = np.percentile(difference, [2.5, 97.5])
            row = {
                **row,
                f"main_minus_this_{metric}": actual[freeze.MAIN_MODEL][metric] - actual[name][metric],
                f"main_minus_this_{metric}_low": low,
                f"main_minus_this_{metric}_high": high,
            }
        rows.append(row)
    return pd.DataFrame(rows)


def save_plots(table: pd.DataFrame, threshold: float, folder: str, split: str) -> None:
    """Curves and confusion matrix for the main model."""
    target, scores = table["target"].to_numpy(), table[freeze.MAIN_MODEL].to_numpy()
    title = f"(combined model, {split})"
    plot_roc_curve(target, scores, os.path.join(folder, "roc_curve.png"), f"ROC Curve {title}")
    plot_precision_recall_curve(
        target, scores, os.path.join(folder, "pr_curve.png"), f"Precision-Recall Curve {title}"
    )
    plot_confusion_matrix(
        y_true=target,
        y_prob=scores,
        threshold=threshold,
        save_path=os.path.join(folder, "confusion_matrix.png"),
        title=f"Confusion Matrix {title}",
    )


def run(split: str) -> None:
    folder = output_folder(split)
    if os.path.exists(folder):
        raise FileExistsError(f"This has already been run, so it will not run again: {folder}")
    setup = load_frozen_setup()
    table = score_all_models(split)

    # A crash before this line shows and saves nothing, so it is safe to try again. From here
    # on the run counts as used. The scores are saved before any metric is worked out.
    os.makedirs(folder)
    table[["isic_id", "patient_id", "target", *MODELS]].to_csv(
        os.path.join(folder, "predictions.csv"), index=False
    )
    metrics = summarise(table, setup["thresholds"])
    metrics.to_csv(os.path.join(folder, "metrics.csv"), index=False)
    LOGGER.info(
        "%s: %d images, %d patients, %d malignant\n%s",
        split,
        len(table),
        table["patient_id"].nunique(),
        table["target"].sum(),
        metrics.set_index("model").T.to_string(),
    )
    save_plots(table, setup["thresholds"][freeze.MAIN_MODEL], folder, split)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--rehearse", action="store_true", help="score validation patients")
    mode.add_argument("--final-test", action="store_true", help="score test patients, once")
    options = parser.parse_args(argv)
    setup_logging()
    set_seed(config.SEED)
    run("test" if options.final_test else "val")


if __name__ == "__main__":
    main()
