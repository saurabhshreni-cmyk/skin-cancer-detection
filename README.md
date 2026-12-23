# Skin Cancer Detection using Segmentation + Classification

## Live Demo
👉 [https://skin-cancer-detection-saurabh.streamlit.app](https://skin-cancer-detection-saurabh.streamlit.app)

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-red)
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

- Upload a dermoscopic photo (JPG or PNG) and choose age, sex and body site, or "Unknown"
- Or choose **Try a sample photo**: two ISIC validation photos with their details filled in. They are
  chosen examples, not a measure of accuracy
- Shows **flagged for review** or **not flagged**, with a Grad-CAM heatmap
- Photos and results are handled in memory and are not saved by the app

**This is a research demo, not a diagnosis.**

### Which model the app uses

The app uses the frozen setup from the final test (`final_test_setup.json`): U-Net crop, image model
v2, then the combined logistic regression with a threshold of 0.013777. It checks the fingerprint of
each model file before loading it.

Photos are prepared exactly like the training images: centre square, 384x384, JPEG, 224x224, JPEG.
On 60 validation photos (`check_app_scores.py`), the prepared picture and the lesion crop matched the
training files pixel for pixel, and all 60 got the same flag. Combined scores differed by at most
0.0011, because the app uses the CPU and the saved scores came from the GPU's faster, less exact mode.

Limits to know about:

- **Unknown age or sex:** the model fills in 50 years and male. It never saw missing ages or sexes when
  it was fitted, so this is a guess. Missing body sites were in its data.
- **Ages 15 to 90** are offered, because those are the ages it was fitted on.
- It has only learned dermoscopic photos, not ordinary phone photos.
- The final test scored saved crops from ISIC 2020. Other cameras and clinics may give worse results.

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
- Split by patient ID, so no ID appears in two sets (see [Image Audit](#image-audit) for one limit):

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

## Image Audit

`audit_images.py` checked all 33,126 original ISIC 2020 photos. It changed no model, split or score.

**Files**

- The metadata, the split file, the originals and the 224x224 copies used by this project all name
  the same 33,126 images. No photo is damaged.
- The 224x224 copies are centre crops, so the outer edges of most photos were cut off before
  training (about a third of the width in a typical photo). The ROI crops were made from these copies.

**Duplicates**

| Finding | Pairs | Cross train/validation/test |
|---|---|---|
| Identical files on ISIC's official list | 425 | 0 |
| Identical files **not** on the list | 8 | 0 |
| Practically identical, not on the list | 1 | 0 |
| Same patient, overlapping or repeat photos of the same skin (automatic match) | 92 | 0 |
| Same lesion under **two different patient IDs** (confirmed by eye) | 10 | 0 |

- **Five people seem to have two patient IDs each.** Their photos show the same lesions, and age and
  sex agree. All ten IDs are in the training set, so they do not affect the validation or test scores.
- **No duplicate was found across train, validation and test.** The strongest matches between
  different patients were checked by eye. The ones that crossed sets shared only the printed ruler,
  hairs or a similar-looking mole.

**Limits**

- This does not prove that no duplicates remain. On 240 photos edited on purpose (cropped, turned,
  mirrored or darkened), the search recognised 66-95% automatically, depending on the edit, and
  78-97% when pairs marked "check by eye" are included.
- It is weaker at finding a *new* photo of the same lesion taken at another time, so other people
  with two IDs could remain, including across sets.
- Only the strongest matches were checked by eye, by an AI assistant and not by a dermatologist.
- The duplicates were left in the data, so those images count twice within their own set.

---

### Future Improvements

- Retrain the full-image model on the patient-level split and compare it with ROI crops
- Reduce overfitting in the image model
- Merge the patient IDs that belong to one person before making any new split
- Keep the whole photo instead of a centre crop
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

Use Python 3.10, 3.11 or 3.12. The three model files the app needs are in `checkpoints/`.
`requirements.txt` is for the app only. For training and the other scripts, install
`requirements-train.txt`.

**Streamlit Community Cloud:** choose Python 3.10, 3.11 or 3.12 in the advanced settings. The pinned
PyTorch version is not available for newer ones. In a clean install on Windows, the app used about
550 MB of memory and peaked at about 700 MB on a 24-megapixel photo. Linux servers may differ.

---

## Inference (CLI)

```bash
python predict.py --image_path "path/to/image.jpg" --age 50 --sex female --site torso
```

Leave out `--age`, `--sex` or `--site` if unknown. Nothing is saved.

---

## Project Structure

```text
skin-cancer-detection/
├── app.py                                # Streamlit web app
├── predict.py                            # Scores one photo with the frozen setup
├── check_app_scores.py                   # Compares the app with saved validation scores
├── config.py                             # Configuration settings
├── dataset.py                            # Dataset loader
├── model_unet.py                         # U-Net model (segmentation)
├── train_segmentation.py                 # Train segmentation model
├── train_classification.py               # Train classification model
├── audit_metadata.py                     # Metadata report and patient-overlap check
├── audit_images.py                       # Damaged-photo and duplicate check
├── make_patient_split.py                 # 70/15/15 split by patient
├── metadata_baseline.py                  # Age, sex and body site only
├── compare_validation.py                 # Image model vs metadata, validation only
├── combined_model.py                     # Image score + metadata, validation only
├── freeze_final_model.py                 # Fit once on validation and freeze
├── final_test.py                         # The one-time final test
├── final_test_setup.json                 # Frozen thresholds and file fingerprints
├── samples/                              # Two ISIC photos for the demo, with credits
├── tests/                                # Automated tests
├── generate_evaluation_plots.py          # Validation ROC/PR/CM/Grad-CAM plots
├── requirements.txt                      # Pinned versions for the app
├── requirements-train.txt                # Dependencies for training and the other scripts
├── checkpoints/                          # The three model files the app needs, and their licence
├── assets/                               # Figures from the first version (old image-level split)
└── outputs/                              # Generated results (usually ignored in Git)
```

---

## Technologies Used

- Python 3.10
- PyTorch 2.5, Torchvision
- OpenCV, Albumentations
- NumPy, Pandas, Scikit-learn, XGBoost
- Matplotlib, Seaborn
- Streamlit

---

## Data Credits and Licence

- **Code:** MIT licence.
- **Model files in `checkpoints/`:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/),
  **non-commercial use only**, because they were trained on ISIC 2020 data under that licence. Full
  credits are in [checkpoints/LICENSE.md](checkpoints/LICENSE.md).
- **ISIC 2020:** International Skin Imaging Collaboration. SIIM-ISIC 2020 Challenge Dataset.
  https://doi.org/10.34970/2020-ds01 (2020). CC BY-NC 4.0.
- **ISIC 2018:** Codella et al., https://arxiv.org/abs/1902.03368, and Tschandl et al.,
  https://doi.org/10.1038/sdata.2018.161.

- **Sample photos in `samples/`:** two unchanged ISIC 2020 photos, CC BY-NC 4.0. Credits are in
  [samples/LICENSE.md](samples/LICENSE.md).

Apart from those two photos and the older figures in `assets/`, no dataset images are in this
repository, and neither is the patient table. ISIC and the image providers do not
endorse this project.

---

## Disclaimer

This project is for educational purposes only and is not intended for medical diagnosis.

---

## Author

**Saurabh Dwadash Shreni**  
B.Tech CSE (AI), Manipal Institute of Technology, Bengaluru  
[GitHub](https://github.com/saurabhshreni-cmyk)
