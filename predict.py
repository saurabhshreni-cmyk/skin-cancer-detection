"""Score one photo with the frozen setup from final_test_setup.json. Nothing is saved.

    photo -> centre square -> 384x384 -> 224x224 -> U-Net crop -> v2 image model -> image score
    image score + age, sex, body site -> frozen logistic regression -> compare with threshold

The photo is prepared the same way as the training images. This only loads the frozen files:
nothing is trained or fitted here. app.py uses the same code.

    python predict.py --image_path photo.jpg --age 50 --sex female --site torso

Research demo only. It is not a diagnosis.
"""
import argparse
import hashlib
import io
import json
import logging
import os
import threading
from typing import Dict, List, NamedTuple, Optional, Tuple

import cv2
import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import efficientnet_b0

import config
from model_unet import UNet
from utils import (
    GradCAM,
    create_roi_crop,
    get_classification_transforms,
    get_segmentation_transforms,
    overlay_cam_on_image,
    setup_logging,
)

LOGGER = logging.getLogger(__name__)

SETUP_PATH = os.path.join(config.PROJECT_ROOT, "final_test_setup.json")
FITTED_MODELS = os.path.join(config.CHECKPOINT_DIR, "final_models_v1.joblib")
# final_test_setup.json does not list the U-Net, because the final test used saved crops
UNET_SHA256 = "fb1a4a60de185be770b111570da1091ad6d5e4d07846ffea7e71aa6571e80a4d"

SITE = "anatom_site_general_challenge"
# How the 224x224 training copies were made. Worked out by comparing them with the original
# photos: this recipe gives the same pixels (see check_app_scores.py).
FIRST_SIZE = 384
JPEG_QUALITY = 95
MIN_SIDE = FIRST_SIZE  # smaller photos would have to be enlarged
MAX_PIXELS = 25_000_000  # the largest ISIC 2020 photo has 24 million; limits memory use
MAX_AGE = 120


class PhotoError(ValueError):
    """A problem with the uploaded photo, worded so it can be shown to the user."""


class Prediction(NamedTuple):
    flagged: bool
    combined_score: float  # a ranking score, not a probability of cancer
    image_score: float
    threshold: float
    lesion_found: bool  # False means the U-Net found nothing, so the centre was used
    photo: np.ndarray  # the 224x224 photo the models saw
    crop: np.ndarray
    heatmap: np.ndarray


# ---------- Preparing the photo ----------
def read_photo(data: bytes) -> np.ndarray:
    """Turn an uploaded file into an RGB picture, without writing it to disk."""
    unreadable = "This file could not be read as a JPG or PNG photo."
    try:
        opened = Image.open(io.BytesIO(data), formats=["JPEG", "PNG"])
        width, height = opened.size  # known before the pixels are read
    except Exception as error:
        raise PhotoError(unreadable) from error
    if min(width, height) < MIN_SIDE:
        raise PhotoError(f"The photo is too small. Each side needs at least {MIN_SIDE} pixels.")
    if width * height > MAX_PIXELS:
        raise PhotoError("The photo is too large. Please use one under 25 megapixels.")
    try:
        opened.load()  # fails on a cut-off file, which OpenCV might fill with grey
    except Exception as error:
        raise PhotoError(unreadable) from error
    del opened  # frees its copy of the pixels before OpenCV makes another
    # OpenCV's pixels are the ones used, as in training
    photo = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise PhotoError(unreadable)
    return cv2.cvtColor(photo, cv2.COLOR_BGR2RGB)


def through_jpeg(picture: np.ndarray) -> np.ndarray:
    """Compress and reopen in memory, because the training pictures were stored as JPEG."""
    bgr = cv2.cvtColor(picture, cv2.COLOR_RGB2BGR)
    data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1]
    return cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def prepare_photo(photo: np.ndarray) -> np.ndarray:
    """Cut out the centre square and shrink it to 224x224 exactly like the training copies.

    The same amount is trimmed from both sides, so an odd-sized photo keeps one extra column.
    """
    height, width = photo.shape[:2]
    trim = abs(width - height) // 2
    if width > height:
        square = photo[:, trim : width - trim]
    else:
        square = photo[trim : height - trim, :]
    middle = cv2.resize(square, (FIRST_SIZE, FIRST_SIZE), interpolation=cv2.INTER_AREA)
    small = Image.fromarray(through_jpeg(middle)).resize(
        (config.IMAGE_SIZE, config.IMAGE_SIZE), Image.Resampling.LANCZOS
    )
    return through_jpeg(np.asarray(small))


# ---------- Patient details ----------
def patient_row(
    age: Optional[float], sex: Optional[str], site: Optional[str], image_score: float
) -> pd.DataFrame:
    """One row with the columns the frozen model was fitted on. None means unknown."""
    safe = min(max(float(image_score), 1e-6), 1 - 1e-6)  # same limits as combined_model.py
    return pd.DataFrame(
        {
            "age_approx": [np.nan if age is None else float(age)],
            "sex": pd.Series([np.nan if sex is None else sex], dtype=object),
            SITE: pd.Series([np.nan if site is None else site], dtype=object),
            "age_missing": [int(age is None)],
            "sex_missing": [int(sex is None)],
            "site_missing": [int(site is None)],
            "image_log_odds": [np.log(safe / (1 - safe))],
        }
    )


# ---------- The frozen models ----------
def read_checked(path: str, expected_sha256: str) -> io.BytesIO:
    """Read a model file, and stop if it is not exactly the frozen one."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, "rb") as f:
        data = f.read()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"This is not the frozen model file: {path}")
    return io.BytesIO(data)


class FrozenPipeline:
    """Loads the frozen models once and scores photos with them."""

    def __init__(self, device: Optional[torch.device] = None) -> None:
        with open(SETUP_PATH, encoding="utf-8") as f:
            setup = json.load(f)
        if sklearn.__version__ != setup["scikit_learn"]:
            raise ValueError(f"The models need scikit-learn {setup['scikit_learn']}")
        # The CPU gives the same scores on a laptop and on the web server. The GPU's faster,
        # less exact mode changed image scores slightly.
        self.device = device or torch.device("cpu")
        self.main_model = setup["main_model"]
        self.threshold = setup["thresholds"][self.main_model]

        checkpoint = os.path.join(
            config.CHECKPOINT_DIR, f"efficientnet_b0_roi_{setup['image_run']}.pth"
        )
        self.unet = self._load(
            UNet(in_channels=3, out_channels=1, init_features=config.UNET_INIT_FEATURES),
            read_checked(config.SEG_BEST_CKPT, UNET_SHA256),
        )
        classifier = efficientnet_b0(weights=None)  # our own weights replace all of these
        classifier.classifier[1] = nn.Linear(classifier.classifier[1].in_features, 1)
        self.classifier = self._load(
            classifier, read_checked(checkpoint, setup["sha256"]["image_model"])
        )
        # Grad-CAM only needs gradients from the last block. Skipping the rest saves memory and
        # gives the same heatmap.
        for model in (self.unet, self.classifier):
            model.requires_grad_(False)
        self.classifier.features[-1].requires_grad_(True)
        # The fingerprint is checked first: opening an unknown joblib file could run code
        fitted = read_checked(FITTED_MODELS, setup["sha256"]["fitted_models"])
        self.combined = joblib.load(fitted)[self.main_model]
        self._gradcam = GradCAM(self.classifier, self.classifier.features[-1])
        # One photo at a time: Grad-CAM keeps its state in the model, and it limits memory use
        self._lock = threading.Lock()

    def _load(self, model: nn.Module, data: io.BytesIO) -> nn.Module:
        model.load_state_dict(torch.load(data, map_location="cpu", weights_only=True))
        return model.to(self.device).eval()

    def filled_in(self) -> Dict[str, object]:
        """The values the frozen model uses when age, sex or body site is unknown."""
        parts = self.combined["prepare"].named_transformers_
        sex, site = parts["category"]["fill"].statistics_
        return {"age": float(parts["age"]["fill"].statistics_[0]), "sex": sex, "site": site}

    def choices(self) -> Tuple[List[str], List[str]]:
        """The sexes and body sites the frozen model knows."""
        encoder = self.combined["prepare"].named_transformers_["category"]["encode"]
        return tuple(list(names) for names in encoder.categories_)

    def find_lesion(self, photo: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Crop the lesion the same way as train_segmentation.py made the training crops."""
        batch = get_segmentation_transforms(config.IMAGE_SIZE, train=False)(image=photo)["image"]
        with torch.no_grad():
            mask = torch.sigmoid(self.unet(batch.unsqueeze(0).to(self.device)))
        crop, details = create_roi_crop(
            image_rgb=photo,
            mask_prob=mask.squeeze().cpu().numpy(),
            threshold=config.MASK_THRESHOLD,
            margin_ratio=config.ROI_MARGIN_RATIO,
            output_size=config.IMAGE_SIZE,
        )
        return through_jpeg(crop), details["status"] == "roi_bbox"

    def score_crop(self, crop: np.ndarray) -> float:
        with torch.no_grad():
            return float(torch.sigmoid(self.classifier(self._to_batch(crop))).item())

    def _to_batch(self, crop: np.ndarray) -> torch.Tensor:
        transform = get_classification_transforms(config.IMAGE_SIZE, train=False)
        return transform(image=crop)["image"].unsqueeze(0).to(self.device)

    def combine(
        self, image_score: float, age: Optional[float], sex: Optional[str], site: Optional[str]
    ) -> float:
        if age is not None and not 0 <= age <= MAX_AGE:  # also refuses "not a number"
            raise ValueError(f"Age must be between 0 and {MAX_AGE}")
        sexes, sites = self.choices()
        if (sex is not None and sex not in sexes) or (site is not None and site not in sites):
            raise ValueError(f"Sex must be one of {sexes} and body site one of {sites}")
        return float(self.combined.predict_proba(patient_row(age, sex, site, image_score))[0, 1])

    def _predict_prepared(
        self, photo: np.ndarray, age: Optional[float], sex: Optional[str], site: Optional[str]
    ) -> Prediction:
        """Score a photo that is already a 224x224 centre square."""
        crop, found = self.find_lesion(photo)
        image_score = self.score_crop(crop)
        heatmap = overlay_cam_on_image(crop, self._gradcam(self._to_batch(crop)))
        combined = self.combine(image_score, age, sex, site)
        return Prediction(
            combined >= self.threshold, combined, image_score, self.threshold,
            found, photo, crop, heatmap,
        )

    def predict(
        self,
        data: bytes,
        age: Optional[float] = None,
        sex: Optional[str] = None,
        site: Optional[str] = None,
    ) -> Prediction:
        """Score an uploaded photo from its raw bytes."""
        with self._lock:
            return self._predict_prepared(prepare_photo(read_photo(data)), age, sex, site)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Score one photo with the frozen setup.")
    parser.add_argument("--image_path", required=True, help="a dermoscopic photo")
    parser.add_argument("--age", type=float, help="leave out if unknown")
    parser.add_argument("--sex", help="female or male; leave out if unknown")
    parser.add_argument("--site", help="body site, for example torso; leave out if unknown")
    options = parser.parse_args(argv)
    setup_logging()
    with open(options.image_path, "rb") as f:
        data = f.read()
    result = FrozenPipeline().predict(data, options.age, options.sex, options.site)
    LOGGER.info(
        "%s | combined score %.6f, threshold %.6f | image score %.6f | research demo, not a diagnosis",
        "FLAGGED FOR REVIEW" if result.flagged else "NOT FLAGGED",
        result.combined_score,
        result.threshold,
        result.image_score,
    )


if __name__ == "__main__":
    main()
