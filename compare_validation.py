"""Compare the current run's ROI image model with the metadata baseline on validation patients.

Reports ROC-AUC and PR-AUC with 95% ranges from redrawing whole patients at random.
Only validation images are scored; the test set is never loaded.

    python compare_validation.py
    python compare_validation.py --previous-run patient_split_v1   (also compare with that run)
"""
import argparse
import logging
import os
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from sklearn.pipeline import Pipeline
from torch.utils.data import DataLoader

import config
from dataset import ISIC2020Dataset
from generate_evaluation_plots import build_classifier, collect_predictions, load_records
from metadata_baseline import (
    BASE_FEATURES,
    COUNT_FEATURE,
    load_train_val,
    make_models,
    make_preprocessor,
)
from utils import (
    ensure_dir,
    get_classification_transforms,
    get_device,
    load_state_dict,
    refuse_to_overwrite,
    setup_logging,
)

LOGGER = logging.getLogger(__name__)

OUTPUT_DIR = os.path.join(config.CLF_RUN_DIR, "validation_comparison")
PREDICTIONS_FILE = "validation_predictions.csv"
ROI = "roi_image_model"
METRICS = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score}
N_RESAMPLES = 1000


def check_exact_split(image_ids: List[str], split_name: str) -> None:
    """Stop unless these are exactly the images of that split in the saved split file."""
    split = pd.read_csv(config.ISIC2020_SPLIT_CSV)
    if sorted(image_ids) != sorted(split.loc[split["split"] == split_name, "isic_id"]):
        raise ValueError(f"The scored images are not exactly the '{split_name}' images")


def check_validation_only(image_ids: List[str]) -> None:
    check_exact_split(image_ids, "val")


def score_crops(split_name: str, checkpoint: str) -> pd.DataFrame:
    """Score every ROI crop of one split with a saved image model."""
    records = load_records(split_name, use_crops=True)
    image_ids = [record["isic_id"] for record in records]
    check_exact_split(image_ids, split_name)
    device = get_device(config.DEVICE)
    dataset = ISIC2020Dataset(
        config.ISIC2020_SPLIT_CSV,
        config.ISIC2020_IMG_DIR,
        records=records,
        transform=get_classification_transforms(config.IMAGE_SIZE, train=False),
        strict=True,
    )
    model = load_state_dict(build_classifier(device), checkpoint, device)
    _, scores = collect_predictions(model, DataLoader(dataset, batch_size=config.BATCH_SIZE), device)
    return pd.DataFrame({"isic_id": image_ids, ROI: scores})


def score_roi_model() -> pd.DataFrame:
    """Score every validation crop with the current run's saved ROI model."""
    return score_crops("val", config.CLF_ROI_RUN_CKPT)


def score_metadata_models(train: pd.DataFrame, val: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Fit the metadata baselines on train rows and score the validation rows."""
    scores = {}
    for suffix, features in (("", BASE_FEATURES), ("_with_count", BASE_FEATURES + [COUNT_FEATURE])):
        for name, model in make_models().items():
            pipeline = Pipeline([("prepare", make_preprocessor(features)), ("model", model)])
            pipeline.fit(train[features], train["target"])
            scores[name + suffix] = pipeline.predict_proba(val[features])[:, 1]
    return scores


def draw_patients(table: pd.DataFrame, times: int) -> Iterator[np.ndarray]:
    """Yield row numbers after redrawing whole patients at random, with repeats."""
    rng = np.random.default_rng(config.SEED)
    rows_by_patient = list(table.groupby("patient_id").indices.values())
    for _ in range(times):
        drawn = rng.integers(0, len(rows_by_patient), len(rows_by_patient))
        yield np.concatenate([rows_by_patient[i] for i in drawn])


def compare_models(table: pd.DataFrame, names: List[str]) -> pd.DataFrame:
    """One row per model: its scores, and how far the ROI model is ahead, with 95% ranges.

    All models are scored on the same redraws, so their differences are paired.
    """
    target = table["target"].to_numpy()
    scores = {name: table[name].to_numpy() for name in names}
    redraws = list(draw_patients(table, N_RESAMPLES))
    rows = {name: {"model": name} for name in names}
    for metric, function in METRICS.items():
        actual = {name: function(target, scores[name]) for name in names}
        drawn = {
            name: np.array([function(target[i], scores[name][i]) for i in redraws]) for name in names
        }
        for name in names:
            low, high = np.percentile(drawn[name], [2.5, 97.5])
            diff_low, diff_high = np.percentile(drawn[ROI] - drawn[name], [2.5, 97.5])
            rows[name] = {
                **rows[name],
                metric: actual[name],
                f"{metric}_low": low,
                f"{metric}_high": high,
                f"roi_minus_this_{metric}": actual[ROI] - actual[name],
                f"diff_{metric}_low": diff_low,
                f"diff_{metric}_high": diff_high,
            }
    return pd.DataFrame(rows.values())


def load_previous_scores(run_name: str) -> pd.DataFrame:
    """Read the ROI scores an earlier run saved for the same validation images."""
    path = os.path.join(config.OUTPUT_DIR, run_name, "validation_comparison", PREDICTIONS_FILE)
    previous = pd.read_csv(path)[["isic_id", ROI]].rename(columns={ROI: run_name})
    check_validation_only(previous["isic_id"].tolist())
    return previous


def main(arguments: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--previous-run", help="an earlier CLF_RUN_NAME to compare with")
    options = parser.parse_args(arguments)
    setup_logging()
    refuse_to_overwrite([OUTPUT_DIR])

    train, val = load_train_val()
    table = val.merge(score_roi_model(), on="isic_id", validate="one_to_one")
    metadata_scores = score_metadata_models(train, table)
    table = table.assign(**metadata_scores)
    names = [ROI, *metadata_scores]
    if options.previous_run:
        previous = load_previous_scores(options.previous_run)
        table = table.merge(previous, on="isic_id", validate="one_to_one")
        names = names + [options.previous_run]

    results = compare_models(table, names)
    ensure_dir(OUTPUT_DIR)
    results.to_csv(os.path.join(OUTPUT_DIR, "comparison_with_metadata.csv"), index=False)
    table[["isic_id", "patient_id", "target", *names]].to_csv(
        os.path.join(OUTPUT_DIR, PREDICTIONS_FILE), index=False
    )
    tn, fp, fn, tp = confusion_matrix(table["target"], table[ROI] >= config.CLF_THRESHOLD).ravel()
    LOGGER.info(
        "%s: %d validation images, %d patients, %d malignant\n%s",
        config.CLF_RUN_NAME,
        len(table),
        table["patient_id"].nunique(),
        table["target"].sum(),
        results.set_index("model").round(4).T.to_string(),
    )
    LOGGER.info("Confusion matrix at %s: TN=%d FP=%d FN=%d TP=%d", config.CLF_THRESHOLD, tn, fp, fn, tp)


if __name__ == "__main__":
    main()
