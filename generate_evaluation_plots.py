"""Score the trained classifiers and draw their plots, without retraining.

Normal use scores the validation patients. Add --final-test once, at the very end,
to score the test patients. No other script in this project scores them.
"""
import argparse
import logging
import os
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0
from tqdm import tqdm

import config
from dataset import ISIC2020Dataset, build_isic2020_records
from utils import (
    GradCAM,
    compute_classification_metrics,
    ensure_dir,
    get_classification_transforms,
    get_device,
    load_state_dict,
    overlay_cam_on_image,
    plot_confusion_matrix,
    plot_precision_recall_curve,
    plot_roc_curve,
    refuse_to_overwrite,
    set_seed,
    setup_logging,
)


LOGGER = logging.getLogger(__name__)


def build_classifier(device: torch.device):
    weights = EfficientNet_B0_Weights.DEFAULT
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, 1)
    return model.to(device)


def choose_split(argv: Optional[List[str]] = None) -> str:
    """Use validation patients, unless --final-test is typed on the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Score the test patients. Do this once, after all tuning is finished.",
    )
    return "test" if parser.parse_args(argv).final_test else "val"


def load_records(split: str, use_crops: bool) -> List[Dict]:
    return build_isic2020_records(
        csv_path=config.ISIC2020_SPLIT_CSV,
        image_root=config.ISIC2020_IMG_DIR,
        use_crops=use_crops,
        crop_root=config.ROI_OUTPUT_DIR if use_crops else None,
        split=split,
    )[: config.LIMIT]


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    y_true_all = []
    y_prob_all = []
    for images, labels, _ in tqdm(loader, desc="Inference", leave=False):
        images = images.to(device)
        labels = labels.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy().reshape(-1)

        y_true_all.extend(labels.cpu().numpy().reshape(-1).astype(int).tolist())
        y_prob_all.extend(probs.tolist())
    return y_true_all, y_prob_all


def save_gradcam_grid(model, dataset, device, save_path: str, num_samples: int = 4):
    if len(dataset) == 0:
        LOGGER.warning("Dataset is empty, skipping Grad-CAM: %s", save_path)
        return

    target_layer = model.features[-1]
    gradcam = GradCAM(model, target_layer)
    n = min(num_samples, len(dataset))

    plt.figure(figsize=(10, 4 * n))
    for i in range(n):
        image_t, _, image_id = dataset[i]
        input_tensor = image_t.unsqueeze(0).to(device)
        cam = gradcam(input_tensor)

        image_np = image_t.permute(1, 2, 0).cpu().numpy()
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        image_np = image_np * std + mean
        image_np = np.clip(image_np, 0, 1)
        image_rgb = (image_np * 255).astype(np.uint8)
        overlay = overlay_cam_on_image(image_rgb, cam)

        plt.subplot(n, 2, 2 * i + 1)
        plt.imshow(image_rgb)
        plt.title(f"Input: {image_id}")
        plt.axis("off")

        plt.subplot(n, 2, 2 * i + 2)
        plt.imshow(overlay)
        plt.title("Grad-CAM")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def generate_for_experiment(
    suffix: str,
    ckpt_path: str,
    use_crops: bool,
    split: str,
    output_dir: str,
    device: torch.device,
) -> Dict[str, float]:
    if use_crops and not os.path.isdir(config.ROI_OUTPUT_DIR):
        raise FileNotFoundError(f"ROI directory not found: {config.ROI_OUTPUT_DIR}")

    records = load_records(split, use_crops)
    dataset = ISIC2020Dataset(
        csv_path=config.ISIC2020_SPLIT_CSV,
        image_root=config.ISIC2020_IMG_DIR,
        records=records,
        transform=get_classification_transforms(config.IMAGE_SIZE, train=False),
        strict=False,
        return_id=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
    )

    model = build_classifier(device)
    model = load_state_dict(model, ckpt_path, device)

    y_true, y_prob = collect_predictions(model, loader, device)
    ensure_dir(output_dir)

    roc_path = os.path.join(output_dir, f"roc_curve_{suffix}.png")
    pr_path = os.path.join(output_dir, f"pr_curve_{suffix}.png")
    cm_path = os.path.join(output_dir, f"confusion_matrix_{suffix}.png")
    gc_path = os.path.join(output_dir, f"gradcam_{suffix}.png")

    plot_roc_curve(y_true, y_prob, roc_path, f"ROC Curve ({suffix}, {split})")
    plot_precision_recall_curve(y_true, y_prob, pr_path, f"Precision-Recall Curve ({suffix}, {split})")
    plot_confusion_matrix(
        y_true=y_true,
        y_prob=y_prob,
        threshold=config.CLF_THRESHOLD,
        save_path=cm_path,
        title=f"Confusion Matrix ({suffix}, {split})",
    )
    save_gradcam_grid(model, dataset, device, gc_path, num_samples=4)

    LOGGER.info("Saved plots for %s -> %s, %s, %s, %s", suffix, roc_path, pr_path, cm_path, gc_path)
    return compute_classification_metrics(y_true, y_prob, threshold=config.CLF_THRESHOLD)


def main(argv: Optional[List[str]] = None) -> None:
    split = choose_split(argv)
    setup_logging()
    set_seed(config.SEED)
    device = get_device(config.DEVICE)

    folder_name = "final_test" if split == "test" else "evaluation_val"
    output_dir = os.path.join(config.CLF_RUN_DIR, folder_name)
    if split == "test":
        if config.LIMIT is not None:
            raise ValueError("Set LIMIT = None in config.py: the final test must use every test image.")
        if os.path.exists(output_dir):
            raise FileExistsError(f"The final test has already been run. Results: {output_dir}")
    refuse_to_overwrite([output_dir])

    # (name, checkpoint, uses ROI crops), only for the experiments switched on in config
    experiments = []
    if config.RUN_ROI_EXPERIMENT:
        experiments.append(("roi", config.CLF_ROI_RUN_CKPT, True))
    if config.RUN_FULL_IMAGE_BASELINE:
        experiments.append(("full", config.CLF_FULL_RUN_CKPT, False))
    for _, ckpt_path, _ in experiments:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}. Train it first.")

    LOGGER.info("Scoring the %s patients on %s (no retraining).", split, device)
    rows = []
    for suffix, ckpt_path, use_crops in experiments:
        metrics = generate_for_experiment(suffix, ckpt_path, use_crops, split, output_dir, device)
        rows.append({"experiment": suffix, "split": split, **metrics})
        # Save after each model, so a crash in the second one does not lose the first result
        pd.DataFrame(rows).to_csv(os.path.join(output_dir, "metrics.csv"), index=False)


if __name__ == "__main__":
    main()
