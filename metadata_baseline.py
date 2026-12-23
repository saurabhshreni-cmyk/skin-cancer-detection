"""Metadata-only baseline: how well can we rank malignant images without any pixels?

Trains logistic regression and XGBoost on age, sex, body site and missing-value flags,
with and without the number of images per patient, and scores the validation patients.
Test rows are dropped as soon as the CSV is read and are never scored.

Settings are fixed in advance, not tuned. 'diagnosis' and 'benign_malignant' are not
used because they reveal the answer.
"""
import logging
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import config
from dataset import load_isic2020_table
from utils import ensure_dir, setup_logging

LOGGER = logging.getLogger(__name__)

OUTPUT_DIR = os.path.join(config.REPORT_DIR, "metadata_baseline")
AGE = "age_approx"
CATEGORIES = ["sex", "anatom_site_general_challenge"]
FLAGS = ["age_missing", "sex_missing", "site_missing"]
BASE_FEATURES = [AGE] + CATEGORIES + FLAGS
# Reported separately: it counts all of a patient's images, including any taken later, so it
# may describe how the data was collected and may not be known when a new image is scored.
COUNT_FEATURE = "images_per_patient"
N_RESAMPLES = 500


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with missing-value flags and the number of images per patient."""
    return df.assign(
        age_missing=df[AGE].isna().astype(int),
        sex_missing=df["sex"].isna().astype(int),
        site_missing=df["anatom_site_general_challenge"].isna().astype(int),
        images_per_patient=df.groupby("patient_id")["patient_id"].transform("size"),
    )


def load_split_rows(names: List[str]) -> pd.DataFrame:
    """Load the metadata of the named splits only. Each patient is in one split, so image
    counts are the same as in the full dataset."""
    split = pd.read_csv(config.ISIC2020_SPLIT_CSV)[["isic_id", "split"]]
    split = split[split["split"].isin(names)]
    metadata = load_isic2020_table(config.ISIC2020_METADATA_CSV)
    columns = ["isic_id", "patient_id", "target", AGE] + CATEGORIES
    return add_features(metadata[columns].merge(split, on="isic_id", validate="one_to_one"))


def load_train_val() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the train and validation rows."""
    table = load_split_rows(["train", "val"])
    return table[table["split"] == "train"], table[table["split"] == "val"]


def make_preprocessor(features: List[str]) -> ColumnTransformer:
    """Fill gaps and turn text into numbers. Everything here is learned by fit(), which is
    only given training data: median age, most common sex and body site, and the scaling."""
    steps = [
        ("age", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), [AGE]),
        (
            "category",
            Pipeline(
                [
                    ("fill", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            ),
            CATEGORIES,
        ),
        ("flags", "passthrough", FLAGS),
    ]
    if COUNT_FEATURE in features:
        steps.append(("count", StandardScaler(), [COUNT_FEATURE]))
    return ColumnTransformer(steps)


def make_models() -> Dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05, random_state=config.SEED
        ),
    }


def patient_ranges(val: pd.DataFrame, scores: np.ndarray) -> Dict[str, float]:
    """95% ranges for both metrics, from redrawing whole patients at random many times."""
    rng = np.random.default_rng(config.SEED)
    target = val["target"].to_numpy()
    rows_by_patient = list(val.groupby("patient_id").indices.values())
    roc, pr = [], []
    for _ in range(N_RESAMPLES):
        drawn = rng.integers(0, len(rows_by_patient), len(rows_by_patient))
        rows = np.concatenate([rows_by_patient[i] for i in drawn])
        roc.append(roc_auc_score(target[rows], scores[rows]))
        pr.append(average_precision_score(target[rows], scores[rows]))
    return {
        "roc_auc_low": np.percentile(roc, 2.5),
        "roc_auc_high": np.percentile(roc, 97.5),
        "pr_auc_low": np.percentile(pr, 2.5),
        "pr_auc_high": np.percentile(pr, 97.5),
    }


def evaluate(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Fit each model on train, with and without images per patient, and score validation."""
    rows = []
    for with_count in (False, True):
        features = BASE_FEATURES + ([COUNT_FEATURE] if with_count else [])
        for name, model in make_models().items():
            pipeline = Pipeline([("prepare", make_preprocessor(features)), ("model", model)])
            pipeline.fit(train[features], train["target"])
            scores = pipeline.predict_proba(val[features])[:, 1]
            rows.append(
                {
                    "model": name,
                    "images_per_patient_used": with_count,
                    "roc_auc": roc_auc_score(val["target"], scores),
                    "pr_auc": average_precision_score(val["target"], scores),
                    **patient_ranges(val, scores),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    setup_logging()
    if os.path.exists(OUTPUT_DIR):
        raise FileExistsError(f"Not overwriting existing results: {OUTPUT_DIR}")
    train, val = load_train_val()
    results = evaluate(train, val).assign(random_guess_pr_auc=val["target"].mean())
    ensure_dir(OUTPUT_DIR)
    path = os.path.join(OUTPUT_DIR, "validation_metrics.csv")
    results.to_csv(path, index=False)
    LOGGER.info("Validation results saved: %s\n%s", path, results.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
