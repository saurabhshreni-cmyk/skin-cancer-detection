"""Describe the ISIC 2020 metadata and measure patient overlap in the ORIGINAL split.

Uses only the metadata CSV (no images). Writes a new folder inside outputs/reports.
"""
import logging
import os
from typing import Dict

import matplotlib

matplotlib.use("Agg")  # save charts to files without opening a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from dataset import load_isic2020_table
from utils import setup_logging

LOGGER = logging.getLogger(__name__)
AUDIT_DIR = os.path.join(config.REPORT_DIR, "metadata_audit")

BLUE, INK, GREY, GRID = "#257de0", "#191919", "#666666", "#e7e7e7"


def summarize_metadata(df: pd.DataFrame) -> Dict[str, float]:
    images_per_patient = df.groupby("patient_id").size()
    summary = {
        "rows": len(df),
        "unique_images": df["isic_id"].nunique(),
        "unique_patients": df["patient_id"].nunique(),
        "malignant_images": int(df["target"].sum()),
        "malignant_percent": 100 * df["target"].mean(),
        "images_per_patient_min": images_per_patient.min(),
        "images_per_patient_median": images_per_patient.median(),
        "images_per_patient_mean": images_per_patient.mean(),
        "images_per_patient_max": images_per_patient.max(),
    }
    missing = {f"missing_{name}": count for name, count in df.isna().sum().items()}
    groups = {f"patients_{name}": count for name, count in count_patient_labels(df).items()}
    return {**summary, **missing, **groups}


def count_patient_labels(df: pd.DataFrame) -> Dict[str, int]:
    """Count patients with only benign images, both labels, or only malignant images."""
    malignant_share = df.groupby("patient_id")["target"].mean()
    return {
        "benign_only": int((malignant_share == 0).sum()),
        "both_labels": int(((malignant_share > 0) & (malignant_share < 1)).sum()),
        "malignant_only": int((malignant_share == 1).sum()),
    }


def measure_original_split(df: pd.DataFrame) -> Dict[str, float]:
    """Repeat the old image-level split from train_classification.py and count shared patients.

    APPROXIMATE: assumes every CSV row had an image, in the same order as the old CSV.
    """
    train, val = train_test_split(
        df,
        test_size=config.CLF_VAL_SPLIT,
        random_state=config.SEED,
        stratify=df["target"],
    )
    shared = set(train["patient_id"]) & set(val["patient_id"])
    val_seen = val["patient_id"].isin(shared)
    val_malignant = val["target"] == 1
    return {
        "train_images": len(train),
        "val_images": len(val),
        "train_patients": train["patient_id"].nunique(),
        "val_patients": val["patient_id"].nunique(),
        "patients_in_both": len(shared),
        "percent_of_val_patients_also_in_train": 100 * len(shared) / val["patient_id"].nunique(),
        "val_images_from_shared_patients": int(val_seen.sum()),
        "percent_of_val_images_from_shared_patients": 100 * val_seen.mean(),
        "val_malignant_images": int(val_malignant.sum()),
        "val_malignant_images_from_shared_patients": int((val_seen & val_malignant).sum()),
    }


def save_bar_chart(counts: Dict[str, int], title: str, xlabel: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(counts) + 1.5))
    bars = ax.barh(list(counts), list(counts.values()), color=BLUE, height=0.55)
    ax.bar_label(bars, fmt="{:,.0f}", padding=4, color=INK)
    ax.invert_yaxis()
    ax.margins(x=0.12)
    finish_chart(fig, ax, title, xlabel, "", filename, grid_axis="x")


def save_images_per_patient_chart(df: pd.DataFrame) -> None:
    sizes = df.groupby("patient_id").size()
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(sizes, bins=range(0, sizes.max() + 6, 5), color=BLUE, edgecolor="white", linewidth=1.5)
    ax.axvline(sizes.median(), color=INK, linewidth=1.5, linestyle="--")
    ax.text(sizes.median() + 1.5, ax.get_ylim()[1] * 0.95, f"Median: {sizes.median():.0f}", color=INK)
    finish_chart(
        fig, ax, "Images per patient", "Number of images (groups of 5)",
        "Number of patients", "images_per_patient.png", grid_axis="y",
    )


def finish_chart(fig, ax, title: str, xlabel: str, ylabel: str, filename: str, grid_axis: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, color=GREY)
    ax.set_ylabel(ylabel, color=GREY)
    ax.tick_params(colors=GREY, length=0)
    ax.grid(axis=grid_axis, color=GRID)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(AUDIT_DIR, filename), dpi=150)
    plt.close(fig)


def save_table(values: Dict[str, float], filename: str) -> None:
    text = [f"{value:.2f}".removesuffix(".00") for value in values.values()]
    table = pd.DataFrame({"measure": list(values), "value": text})
    table.to_csv(os.path.join(AUDIT_DIR, filename), index=False)
    LOGGER.info("%s\n%s", filename, table.to_string(index=False))


def main() -> None:
    setup_logging()
    df = load_isic2020_table(config.ISIC2020_METADATA_CSV)
    os.makedirs(AUDIT_DIR, exist_ok=False)  # stops here if an audit already exists

    save_table(summarize_metadata(df), "metadata_summary.csv")
    save_table(measure_original_split(df), "original_split_overlap_APPROXIMATE.csv")

    missing = df.isna().sum()
    save_bar_chart(
        missing[missing > 0].sort_values(ascending=False).to_dict(),
        "Missing values (columns not shown have none)", "Number of images", "missing_values.png",
    )
    labels = count_patient_labels(df)
    save_bar_chart(
        {
            "Only benign images": labels["benign_only"],
            "Both benign and malignant": labels["both_labels"],
            "Only malignant images": labels["malignant_only"],
        },
        "Patients by the labels of their images", "Number of patients", "patients_by_label.png",
    )
    save_images_per_patient_chart(df)


if __name__ == "__main__":
    main()
