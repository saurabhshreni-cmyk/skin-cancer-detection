"""Make a roughly 70/15/15 train/validation/test split where no patient is in two splits.

How it works: cut the data into 20 similar parts (about 5% each), keeping every
patient whole and the malignant rate similar in each part. Then use 3 parts (15%)
for test, 3 parts (15%) for validation and 14 parts (70%) for training.

The result is the same every time, so no random seed is needed.
"""
import logging
import os
from typing import List

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config
from dataset import load_isic2020_table
from utils import ensure_dir, setup_logging

LOGGER = logging.getLogger(__name__)

N_PARTS = 20
TEST_PARTS = range(0, 3)
VAL_PARTS = range(3, 6)


def assign_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a 'split' column: train, val or test."""
    split = pd.Series("train", index=df.index)
    # Keep shuffle off: in scikit-learn 1.7.2, shuffle=True mixes up which label counts
    # belong to which patient, so the malignant rate is no longer balanced.
    splitter = StratifiedGroupKFold(n_splits=N_PARTS, shuffle=False)
    parts = splitter.split(df, y=df["target"], groups=df["patient_id"])
    for part_number, (_, rows) in enumerate(parts):
        if part_number in TEST_PARTS:
            split.iloc[rows] = "test"
        elif part_number in VAL_PARTS:
            split.iloc[rows] = "val"
    return df.assign(split=split)


def patients_in_multiple_splits(df: pd.DataFrame) -> List[str]:
    """Return every patient_id that appears in more than one split."""
    splits_per_patient = df.groupby("patient_id")["split"].nunique()
    return splits_per_patient[splits_per_patient > 1].index.tolist()


def main() -> None:
    setup_logging()
    if os.path.exists(config.ISIC2020_SPLIT_CSV):
        raise FileExistsError(f"Not overwriting existing split: {config.ISIC2020_SPLIT_CSV}")

    df = load_isic2020_table(config.ISIC2020_METADATA_CSV)
    result = assign_splits(df)
    leaked = patients_in_multiple_splits(result)
    if leaked:
        raise ValueError(f"{len(leaked)} patients are in more than one split")

    ensure_dir(config.REPORT_DIR)
    columns = ["isic_id", "patient_id", "target", "split"]
    result[columns].to_csv(config.ISIC2020_SPLIT_CSV, index=False)

    summary = result.groupby("split").agg(
        images=("isic_id", "size"),
        patients=("patient_id", "nunique"),
        malignant=("target", "sum"),
        malignant_rate=("target", "mean"),
    )
    LOGGER.info("Split saved: %s\n%s", config.ISIC2020_SPLIT_CSV, summary.to_string())


if __name__ == "__main__":
    main()
