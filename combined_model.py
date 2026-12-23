"""Does adding metadata to the image model help? Validation patients only.

Compares three kinds of model on the same patient-grouped folds:
  image    - the v2 ROI model's saved probability, used as it is
  metadata - age, sex, body site and missing-value flags
  combined - the metadata features plus the v2 probability

The metadata and combined models are cross-validated inside the validation set, so every row
is scored by a model that never saw that patient. They are not fitted on the training images,
because the image model has already learned those and its scores there would look too good.
The test set is never loaded. All settings and rules below were fixed before running.
"""
import logging
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
from compare_validation import ROI, compare_models, draw_patients, load_previous_scores
from metadata_baseline import BASE_FEATURES, load_train_val, make_models, make_preprocessor
from utils import ensure_dir, refuse_to_overwrite, setup_logging

LOGGER = logging.getLogger(__name__)

IMAGE_RUN = "patient_split_v2_lowlr"
OUTPUT_DIR = os.path.join(config.OUTPUT_DIR, "combined_model_v1")
IMAGE_LOG_ODDS = "image_log_odds"
FEATURE_SETS = {"metadata": BASE_FEATURES, "combined": BASE_FEATURES + [IMAGE_LOG_ODDS]}
N_FOLDS = 5
XGBOOST_MARGIN = 0.01  # XGBoost must beat logistic regression's PR-AUC by more than this
MIN_RECALL = 0.80
N_RESAMPLES = 1000

Folds = List[Tuple[np.ndarray, np.ndarray]]


def add_image_score(table: pd.DataFrame, probability: np.ndarray) -> pd.DataFrame:
    """Add the image probability, and its log-odds for the models to use.

    Log-odds keep the same order but spread out values squeezed near 0 and 1, which suits
    logistic regression.
    """
    safe = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return table.assign(**{ROI: probability, IMAGE_LOG_ODDS: np.log(safe / (1 - safe))})


def load_validation_table() -> pd.DataFrame:
    """Validation rows only, with metadata and the v2 image scores."""
    _, val = load_train_val()
    table = val.merge(load_previous_scores(IMAGE_RUN), on="isic_id", validate="one_to_one")
    if len(table) != len(val):
        raise ValueError("Some validation images have no saved image score")
    return add_image_score(table, table[IMAGE_RUN].to_numpy())


def make_folds(table: pd.DataFrame) -> Folds:
    """Split by patient, keeping the malignant share similar in each fold."""
    # shuffle stays off: in scikit-learn 1.7.2 it mixes up the patients' label counts
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=False)
    return list(splitter.split(table, table["target"], groups=table["patient_id"]))


def make_pipeline(features: List[str], model) -> Pipeline:
    """Filling, encoding and scaling sit inside the pipeline, so each fold learns its own."""
    steps = list(make_preprocessor(BASE_FEATURES).transformers)
    if IMAGE_LOG_ODDS in features:
        steps.append(("image", StandardScaler(), [IMAGE_LOG_ODDS]))
    return Pipeline([("prepare", ColumnTransformer(steps)), ("model", clone(model))])


def out_of_fold_scores(table: pd.DataFrame, folds: Folds) -> Dict[str, np.ndarray]:
    """Score every row with a model fitted on the other folds' patients."""
    results = {}
    for kind, features in FEATURE_SETS.items():
        for name, model in make_models().items():
            scores = np.full(len(table), np.nan)
            for fit_rows, score_rows in folds:
                fit_table = table.iloc[fit_rows]
                pipeline = make_pipeline(features, model)
                pipeline.fit(fit_table[features], fit_table["target"])
                scores[score_rows] = pipeline.predict_proba(table.iloc[score_rows][features])[:, 1]
            results[f"{kind}_{name}"] = scores
    return results


def pick_model_type(kind: str, pr_auc: Dict[str, float]) -> str:
    """Prefer logistic regression unless XGBoost is better by more than the margin."""
    simple, boosted = f"{kind}_logistic_regression", f"{kind}_xgboost"
    return boosted if pr_auc[boosted] > pr_auc[simple] + XGBOOST_MARGIN else simple


def choose_model(pr_auc: Dict[str, float]) -> str:
    """Use the combined model only if it beats the image model alone."""
    best_combined = pick_model_type("combined", pr_auc)
    return best_combined if pr_auc[best_combined] > pr_auc[ROI] else ROI


def highest_threshold_for_recall(target: np.ndarray, scores: np.ndarray) -> float:
    """The highest cut-off (score >= cut-off means malignant) that reaches MIN_RECALL."""
    malignant = np.sort(scores[target == 1])[::-1]
    needed = int(np.ceil(MIN_RECALL * len(malignant)))
    return float(malignant[needed - 1])


def results_at_threshold(target: np.ndarray, scores: np.ndarray, threshold: float) -> Dict:
    tn, fp, fn, tp = confusion_matrix(target, scores >= threshold, labels=[0, 1]).ravel().tolist()
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "recall": tp / (tp + fn), "precision": tp / max(tp + fp, 1),
    }


def threshold_ranges(table: pd.DataFrame, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    """95% ranges at a fixed threshold, from redrawing whole patients."""
    target = table["target"].to_numpy()
    drawn = [
        results_at_threshold(target[rows], scores[rows], threshold)
        for rows in draw_patients(table, N_RESAMPLES)
    ]
    return {
        f"{name}_{end}": float(np.percentile([d[name] for d in drawn], percent))
        for name in ("recall", "precision")
        for end, percent in (("low", 2.5), ("high", 97.5))
    }


def mean_fold_pr_auc(target: np.ndarray, scores: np.ndarray, folds: Folds) -> float:
    """Extra check: PR-AUC inside each fold, averaged. Not used to choose the model."""
    return float(np.mean([average_precision_score(target[r], scores[r]) for _, r in folds]))


def main() -> None:
    setup_logging()
    refuse_to_overwrite([OUTPUT_DIR])
    table = load_validation_table()
    folds = make_folds(table)
    table = table.assign(**out_of_fold_scores(table, folds))
    target = table["target"].to_numpy()
    names = [ROI] + [f"{kind}_{name}" for kind in FEATURE_SETS for name in make_models()]

    comparison = compare_models(table, names)
    comparison = comparison.assign(
        mean_fold_pr_auc=[mean_fold_pr_auc(target, table[n].to_numpy(), folds) for n in names]
    )
    pr_auc = dict(zip(comparison["model"], comparison["pr_auc"]))
    chosen = choose_model(pr_auc)

    rows = []
    for name in (ROI, pick_model_type("metadata", pr_auc), pick_model_type("combined", pr_auc)):
        scores = table[name].to_numpy()
        threshold = highest_threshold_for_recall(target, scores)
        rows.append(
            {
                "model": name,
                "chosen": name == chosen,
                "threshold": threshold,
                **results_at_threshold(target, scores, threshold),
                **threshold_ranges(table, scores, threshold),
            }
        )
    thresholds = pd.DataFrame(rows)

    ensure_dir(OUTPUT_DIR)
    comparison.to_csv(os.path.join(OUTPUT_DIR, "comparison.csv"), index=False)
    thresholds.to_csv(os.path.join(OUTPUT_DIR, "thresholds.csv"), index=False)
    fold_number = np.empty(len(table), dtype=int)
    for number, (_, score_rows) in enumerate(folds, start=1):
        fold_number[score_rows] = number
    table.assign(fold=fold_number)[["isic_id", "patient_id", "target", "fold", *names]].to_csv(
        os.path.join(OUTPUT_DIR, "out_of_fold_scores.csv"), index=False
    )
    LOGGER.info("Out-of-fold comparison\n%s", comparison.set_index("model").round(4).T.to_string())
    LOGGER.info("Chosen: %s\n%s", chosen, thresholds.set_index("model").T.to_string())


if __name__ == "__main__":
    main()
