import os
import torch

# -------------------------
# Project folder: always the folder this file is in
# -------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# -------------------------
# Dataset paths
# If the drive letter or data folder changes, edit DATA_ROOT only.
# -------------------------
DATA_ROOT = r"F:\SkinCancerProject\data"

ISIC2018_IMG_DIR = os.path.join(DATA_ROOT, "isic2018", "images")
ISIC2018_MASK_DIR = os.path.join(DATA_ROOT, "isic2018", "masks")

ISIC2020_IMG_DIR = os.path.join(DATA_ROOT, "isic2020", "images")
ISIC2020_CSV = os.path.join(DATA_ROOT, "isic2020", "train.csv")
# Full-size photos. ISIC2020_IMG_DIR holds small 224x224 copies of these.
ISIC2020_ORIGINALS_ZIP = os.path.join(os.path.dirname(DATA_ROOT), "raw", "ISIC2020.zip")

# Official ISIC 2020 metadata (patient_id, age, sex, body site, target).
# Kept in the project (data/ is git-ignored) so it works without the external drive.
ISIC2020_METADATA_CSV = os.path.join(
    PROJECT_ROOT, "data", "isic2020", "ISIC_2020_Training_GroundTruth_v2.csv"
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, "checkpoints")

# -------------------------
# Runtime / hardware settings
# -------------------------
IMAGE_SIZE = 224
BATCH_SIZE = 8
LR = 3e-4
EPOCHS = 15
PATIENCE = 3
NUM_WORKERS = 0  # Windows-friendly
SEED = 42
LIMIT = None  # Example: set to 1000 for low-RAM quick runs

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------------
# Segmentation settings
# -------------------------
SEG_VAL_SPLIT = 0.2
MASK_THRESHOLD = 0.5
ROI_MARGIN_RATIO = 0.08
UNET_INIT_FEATURES = 32

# -------------------------
# Classification settings
# -------------------------
CLF_VAL_SPLIT = 0.2  # Old image-level split; only audit_metadata.py still uses it
CLF_THRESHOLD = 0.5
CLF_LR = 3e-5  # One tenth of LR, to reduce overfitting. The U-Net still uses LR

# How to handle having far more benign than malignant images. Pick one:
#   "sampler"    - show malignant images more often, so batches are about half malignant
#   "pos_weight" - show images as they are, but make malignant mistakes cost more
#   "none"       - no correction
# Using the first two together would correct the same imbalance twice.
# Change CLF_RUN_NAME too when you try another method.
IMBALANCE_METHOD = "sampler"

# Comparison track
RUN_ROI_EXPERIMENT = True
RUN_FULL_IMAGE_BASELINE = False  # Needs the external drive. Set to True to train on full images

# -------------------------
# Output structure
# -------------------------
ROI_OUTPUT_DIR = os.path.join(OUTPUT_DIR, "roi_crops")
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
REPORT_DIR = os.path.join(OUTPUT_DIR, "reports")
ISIC2020_SPLIT_CSV = os.path.join(REPORT_DIR, "isic2020_patient_split.csv")

# Name of the current classification run. Every new checkpoint, figure and report uses it.
# Change it before training again: the scripts refuse to overwrite an existing run.
CLF_RUN_NAME = "patient_split_v2_lowlr"
CLF_RUN_DIR = os.path.join(OUTPUT_DIR, CLF_RUN_NAME)

# -------------------------
# Checkpoint names (.pth)
# -------------------------
SEG_BEST_CKPT = os.path.join(CHECKPOINT_DIR, "unet_best.pth")
SEG_LAST_CKPT = os.path.join(CHECKPOINT_DIR, "unet_last.pth")

# Original classifiers (old image-level split). predict.py and app.py still use these.
CLF_ROI_BEST_CKPT = os.path.join(CHECKPOINT_DIR, "efficientnet_b0_roi_best.pth")
CLF_FULL_BEST_CKPT = os.path.join(CHECKPOINT_DIR, "efficientnet_b0_full_best.pth")

# New classifiers (patient-level split)
CLF_ROI_RUN_CKPT = os.path.join(CHECKPOINT_DIR, f"efficientnet_b0_roi_{CLF_RUN_NAME}.pth")
CLF_FULL_RUN_CKPT = os.path.join(CHECKPOINT_DIR, f"efficientnet_b0_full_{CLF_RUN_NAME}.pth")
