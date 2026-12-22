# Skin Cancer Detection using Segmentation + Classification

## Live Demo
👉 [https://skin-cancer-detection-saurabh.streamlit.app](https://skin-cancer-detection-saurabh.streamlit.app)

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red)
![Dataset](https://img.shields.io/badge/Dataset-ISIC-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-success)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Overview

This project presents an end-to-end deep learning pipeline for skin lesion analysis, combining:

- **Segmentation (U-Net)** to isolate lesion regions
- **ROI Extraction** to focus on lesion area
- **Classification (EfficientNet-B0)** to predict malignancy
- **Grad-CAM** to explain model decisions

### Pipeline
`Image -> Segmentation -> ROI Extraction -> Classification -> Prediction + Explainability`

---

## Demo Features

- Upload dermoscopic image (JPG/PNG)
- ROI-based and full-image prediction modes
- Grad-CAM visualization
- Real-time inference via Streamlit UI

### Which model the app uses

**The app does not use the models tested below.** `app.py` calls `predict.py`, which loads the
original April 2026 classifiers:

- `efficientnet_b0_roi_best.pth` (ROI mode, the default)
- `efficientnet_b0_full_best.pth` (full-image mode)

They were trained on an older split that mixed the same patients into training and validation,
so there is no trustworthy score for them. The app uses a threshold of 0.5 and does not ask for
age, sex or body site. The test results below do not describe its predictions.

---

## Dataset

### ISIC 2018 (Segmentation)
- Input: dermoscopic images
- Target: binary lesion masks (`*_segmentation.png`)
- Used for training U-Net segmentation

### ISIC 2020 (Classification)
- Input: dermoscopic images
- Target: binary label (`0 = benign`, `1 = malignant`)
- Used for classification models
- 33,126 images from 2,056 patients, 584 of them malignant (1.76%)
- Split by patient, so nobody appears in two sets:

| Split | Images | Patients | Malignant |
|---|---|---|---|
| Train | 23,193 | 1,443 | 411 |
| Validation | 4,963 | 304 | 87 |
| Test | 4,970 | 309 | 86 |

---

## Test Results

The test patients were scored **once**, after the models and thresholds were frozen
(`final_test_setup.json`). Brackets are 95% intervals from redrawing whole patients 1,000 times.

| Model | ROC-AUC | PR-AUC | Recall | Precision |
|---|---|---|---|---|
| **Combined (main result):** image score + age, sex, body site | **0.838** (0.791–0.884) | **0.158** (0.099–0.242) | **80.2%** (71.4–88.5%) | **4.6%** (3.5–6.0%) |
| Image model only | 0.840 (0.800–0.882) | 0.165 (0.103–0.251) | 83.7% (75.6–90.7%) | 4.4% (3.4–5.7%) |
| Metadata only | 0.655 (0.583–0.728) | 0.046 (0.027–0.093) | 70.9% (60.6–81.5%) | 2.4% (1.7–3.3%) |

At the frozen threshold of 0.013777:

| Combined model | Predicted benign | Predicted malignant |
|---|---|---|
| **Actually benign** | 3,461 | 1,423 |
| **Actually malignant** | 17 | 69 |

**What this shows**

- **Adding metadata did not help on test patients.** The combined model was chosen on validation,
  so it stays the main result, but the image model alone did just as well. The PR-AUC difference
  is −0.007 (−0.049 to 0.039), which is effectively a tie.
- **The image carries most of the signal.** Both models that use it clearly beat metadata alone.
- **It is not ready for clinical use.** It missed 17 of 86 malignant images, and only about 1 in 22
  flagged images was malignant.
- PR-AUC looks low because only 1.7% of images are malignant. Random guessing would score about 0.017.

---

## Validation Results

Used to choose the models and threshold, so these are **not** the final scores and are slightly
optimistic.

| Model | Validation ROC-AUC | Validation PR-AUC |
|---|---|---|
| Image model v1 (learning rate 0.0003) | 0.858 | 0.114 |
| Image model v2 (learning rate 0.00003), chosen | 0.818 | 0.137 |
| Metadata only, logistic regression (cross-validated) | 0.745 | 0.066 |
| Combined, logistic regression (cross-validated), chosen | 0.846 | 0.139 |

The U-Net reached a Dice score of about 0.85 on its ISIC 2018 validation images. That figure comes
from the original training run, has no saved log, and was not re-measured.

---

## How the Evaluation Was Fixed

The first version split the data by image. Rebuilding that split showed that about 99.8% of
validation patients also had images in training, so its scores were unreliable and have been removed.
The current version:

- splits by patient, with a test that fails if a patient is in two sets
- corrects class imbalance once (weighted sampler), not twice
- picks the best epoch by validation PR-AUC
- fits nothing on test patients and refuses to run the final test twice

ROI crops and full images have not been compared on the patient-level split, so this project makes no
claim about which is better.

---

### Future Improvements

- Retrain the full-image model on the patient-level split and compare it with ROI crops
- Switch the app to a model trained on the patient-level split
- Reduce overfitting in the image model
- Attention U-Net / DeepLabV3+ for stronger segmentation
- Test-time augmentation and model ensembling
- External dataset validation

---

## Run Locally

```bash
git clone https://github.com/saurabhshreni-cmyk/skin-cancer-detection.git
cd skin-cancer-detection
pip install -r requirements.txt
streamlit run app.py
```

Model weights are not stored in this repository. The app needs `unet_best.pth` and the two
classifier files named above in `checkpoints/`.

---

## Inference (CLI)

```bash
python predict.py --image_path "path/to/image.jpg" --mode both
```

Modes: `roi` | `full` | `both`

---

## Project Structure

```text
skin-cancer-detection/
├── app.py                                # Streamlit web app
├── predict.py                            # Inference script
├── config.py                             # Configuration settings
├── dataset.py                            # Dataset loader
├── model_unet.py                         # U-Net model (segmentation)
├── train_segmentation.py                 # Train segmentation model
├── train_classification.py               # Train classification model
├── audit_metadata.py                     # Metadata report and patient-overlap check
├── make_patient_split.py                 # 70/15/15 split by patient
├── metadata_baseline.py                  # Age, sex and body site only
├── compare_validation.py                 # Image model vs metadata, validation only
├── combined_model.py                     # Image score + metadata, validation only
├── freeze_final_model.py                 # Fit once on validation and freeze
├── final_test.py                         # The one-time final test
├── final_test_setup.json                 # Frozen thresholds and file fingerprints
├── tests/                                # Automated tests
├── generate_evaluation_plots.py          # Validation ROC/PR/CM/Grad-CAM plots
├── requirements.txt                      # Dependencies
├── checkpoints/                          # Saved model weights (.pth)
├── assets/                               # Figures from the first version (old image-level split)
└── outputs/                              # Generated results (usually ignored in Git)
```

---

## Technologies Used

- Python 3.10
- PyTorch 2.2, Torchvision
- OpenCV, Albumentations
- NumPy, Pandas, Scikit-learn, XGBoost
- Matplotlib, Seaborn
- Streamlit

---

## Disclaimer

This project is for educational purposes only and is not intended for medical diagnosis.

---

## Author

**Saurabh Dwadash Shreni**  
B.Tech CSE (AI), Manipal Institute of Technology, Bengaluru  
[GitHub](https://github.com/saurabhshreni-cmyk)
