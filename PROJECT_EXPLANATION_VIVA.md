# Skin Cancer Detection Project (Professor Viva Guide)

## 1. Pipeline Diagram

**Flow (one-line):**  
`Image -> Segmentation (U-Net) -> ROI Crop -> EfficientNet-B0 score -> + age, sex, body site -> Logistic regression -> Prediction`

```mermaid
flowchart LR
    A["Dermoscopic Image"] --> B["U-Net Segmentation (ISIC 2018)"]
    B --> C["Predicted Lesion Mask"]
    C --> D["ROI Crop (Largest Contour + Margin)"]
    D --> E["EfficientNet-B0 Classification (ISIC 2020)"]
    E --> F["Image score"]
    M["Age, sex, body site"] --> H["Logistic regression"]
    F --> H
    H --> I["Benign / Malignant at threshold 0.013777"]
    E --> G["Grad-CAM Heatmap (Explainability)"]
```

---

## 2. Final Results Summary

### Test results (the main scores)
309 patients the models had never seen, scored **once** after everything was frozen.
4,970 images, 86 malignant. Brackets are 95% intervals, resampled by patient.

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

**Say this honestly:**
- The combined model was chosen on validation, so it is the main result. On test it **did not beat**
  the image model alone (PR-AUC difference −0.007, interval −0.049 to 0.039). It is a tie.
- The image model clearly beats metadata alone.
- It caught 69 of 86 malignant images and missed 17. About 1 in 22 flagged images was malignant.
- Random guessing would give a PR-AUC of about 0.017.

### Validation results (used for choosing, not the final scores)

| Model | Validation ROC-AUC | Validation PR-AUC |
|---|---|---|
| Image model v1 (learning rate 0.0003) | 0.858 | 0.114 |
| Image model v2 (learning rate 0.00003), chosen | 0.818 | 0.137 |
| Metadata only, logistic regression (cross-validated) | 0.745 | 0.066 |
| Combined, logistic regression (cross-validated), chosen | 0.846 | 0.139 |

- **U-Net Dice:** about 0.85 on ISIC 2018 validation images, from the original training run. There is
  no saved log and it was not re-measured.

### Which model the Streamlit app uses
**The tested one.** The app loads the frozen setup: U-Net crop, image model v2, then the combined logistic
regression with a threshold of 0.013777. On 60 validation photos its picture and crop matched the training
files exactly, and all 60 got the same flag. It says "flagged for review" or "not flagged", never a diagnosis.

---

## 3. Part A: Cheat Sheet (2-Minute Viva Version)

## Project in 6 lines
1. We first train a **U-Net** model on ISIC 2018 to segment lesion regions.
2. We use that segmentation model to generate lesion masks for ISIC 2020 images.
3. From each mask, we crop a focused **ROI lesion patch**.
4. We train **EfficientNet-B0** classifier on these ROI crops for benign vs malignant prediction.
5. A **logistic regression** combines the image score with age, sex and body site.
6. We split by **patient**, choose everything on validation, and score the test patients **once**.

## File-by-file roles
- `config.py`: All dataset paths, hyperparameters, output folders, and toggles.
- `dataset.py`: Dataset classes for ISIC 2018 and ISIC 2020, with missing-file-safe logic.
- `model_unet.py`: U-Net architecture and Dice loss implementation.
- `utils.py`: Seed setup, transforms, metrics, ROI crop logic, confusion matrix, Grad-CAM helpers.
- `train_segmentation.py`: Train U-Net, early stopping, save `.pth`, generate ROI crops + manifest.
- `train_classification.py`: Train EfficientNet-B0 on train patients, pick the best epoch on validation patients.
- `make_patient_split.py`: Make the 70/15/15 split by patient.
- `metadata_baseline.py`: Age, sex and body site only, without images.
- `combined_model.py`: Compare image, metadata and combined models on validation patients.
- `freeze_final_model.py`: Fit the final models once on validation and freeze them.
- `final_test.py`: Score the test patients once.
- `app.py` / `predict.py`: The demo. It uses the frozen setup from the final test and saves nothing.
- `check_app_scores.py`: Checks the app against saved validation scores.

## Key features used (say this clearly in viva)
- **BCE + Dice combined loss** for segmentation.
- **Patient-level train/validation/test split** for classification; train/validation split for segmentation.
- **Early stopping** to prevent overfitting.
- **PR-AUC** to choose models, because malignant images are rare. ROC-AUC is reported too.
- **Class imbalance handling** via `WeightedRandomSampler` only. Adding `pos_weight` as well would correct it twice.
- **Explainability** via Grad-CAM.
- **Reproducibility** via fixed seed.
- **Portable model saving** via `.pth` state_dict files.

## 45-second opening script
“This project looks for malignant skin lesions by combining segmentation, classification and patient data.  
First, a U-Net finds the lesion. We crop around it and score the crop with EfficientNet-B0. A logistic regression then adds age, sex and body site.  
I found that my first split had the same patients in training and validation, so I rebuilt it by patient and kept a separate test set.  
On 309 unseen patients the final model scored 0.838 ROC-AUC and caught 80% of malignant images, but with many false alarms. Adding metadata did not improve on the image model.”

---

## 4. Part B: Technical Report (Detailed)

## 4.1 Problem Statement
Skin lesion classification is difficult because lesions occupy only part of the image and background artifacts can distract the model.  
So instead of directly classifying full images, this project first segments lesion regions and then classifies cropped lesion ROIs.

## 4.2 Why This Project Matters
Skin cancer detection is critical because early diagnosis significantly improves survival rates.  
This project tests how well lesion crops and simple patient data can rank malignant images, using patients the model has never seen.

## 4.3 Datasets and Targets
- **ISIC 2018 (Segmentation)**
  - Input: dermoscopic images
  - Target: binary lesion mask
- **ISIC 2020 (Classification)**
  - Input: dermoscopic image
  - Target: `target` column (0 = benign, 1 = malignant)
  - Filename key: `isic_id` (called `image_name` in the official file)
  - 33,126 images from 2,056 patients, 584 malignant (1.76%)
  - Split by patient: 1,443 train, 304 validation, 309 test

## 4.4 Configuration and Reproducibility
From `config.py`:
- Centralized paths for ISIC 2018 and ISIC 2020.
- Runtime hyperparameters:
  - `IMAGE_SIZE = 224`
  - `BATCH_SIZE = 8`
  - `LR = 3e-4` for the U-Net, `CLF_LR = 3e-5` for the classifier
  - `EPOCHS`, `PATIENCE`, `NUM_WORKERS = 0`
  - `LIMIT` for low-RAM subset mode.
- Device selection (`cuda` if available).

Reproducibility:
- `set_seed(SEED)` sets Python, NumPy, and PyTorch seeds.
- CUDA deterministic settings are enabled for consistent runs.

## 4.5 Data Pipeline and Preprocessing
Transforms use Albumentations:
- Resize to `224 x 224`.
- Augmentations:
  - horizontal/vertical flips
  - rotation
  - brightness/contrast
- Normalize using ImageNet stats:
  - mean `(0.485, 0.456, 0.406)`
  - std `(0.229, 0.224, 0.225)`

Why normalize?
- EfficientNet-B0 pretrained weights expect ImageNet-like normalized input.
- Improves convergence stability and final performance.

## 4.6 Segmentation Model: U-Net
Implemented from scratch in `model_unet.py`:
- `DoubleConv` block (Conv + BN + ReLU repeated).
- Encoder path to capture context.
- Bottleneck to learn compact semantic features.
- Decoder path with transpose convolution + skip connections.
- Final 1-channel logits output.

Skip connections preserve spatial detail, which is very important for accurate mask boundaries.

## 4.7 Segmentation Loss (Default = BCE + Dice)
In `train_segmentation.py`:
- `BCEWithLogitsLoss` for pixel-wise classification.
- `DiceLoss` for overlap quality.
- Total loss:

\[
\mathcal{L}_{total} = \mathcal{L}_{BCE} + \mathcal{L}_{Dice}
\]

Dice intuition:

\[
Dice = \frac{2|P \cap G| + \epsilon}{|P| + |G| + \epsilon}
\]

where \(P\) is predicted mask and \(G\) is ground truth mask.

Why combine?
- BCE improves pixel accuracy.
- Dice improves region overlap and is robust to class imbalance in masks.

## 4.8 Segmentation Training Strategy
- Explicit train/validation split using `train_test_split`.
- Per-epoch logging:
  - total train loss
  - BCE component
  - Dice component
  - validation Dice score
- Early stopping based on validation loss.
- Checkpoints:
  - `unet_last.pth`
  - `unet_best.pth`

State_dict usage statement for report:
“Model weights were saved using PyTorch’s state_dict format (`.pth`) for portability and reproducibility.”

## 4.9 ROI Crop Generation from Masks
After training U-Net:
1. Predict mask for each ISIC 2020 image.
2. Threshold mask probabilities.
3. Find largest contour.
4. Build bounding box + margin.
5. Crop lesion ROI and save.

Failure handling:
- If mask is empty or no contour is found, fallback to center crop.

Artifacts:
- ROI images saved in output crop folder.
- `roi_manifest.csv` logs status per image.

## 4.10 Classification Model: EfficientNet-B0
In `train_classification.py`:
- Load pretrained EfficientNet-B0.
- Replace final classification head with binary output (1 logit).
- Loss: `BCEWithLogitsLoss`.

Class imbalance handling:
- `WeightedRandomSampler` shows malignant images more often, so batches are about half malignant.
- `pos_weight` is the alternative setting. Only one can be on, because using both corrects the same problem twice.

Best epoch and early stopping: chosen by validation PR-AUC.

## 4.11 Classification Metrics (Medical Focus)
Computed per validation run:
- Accuracy
- Precision
- Recall
- F1 Score
- **PR-AUC** (used to choose models)
- **ROC-AUC**

Why PR-AUC as well as ROC-AUC:
- Only about 1.7% of images are malignant, so ROC-AUC can look good while most alarms are false.
- PR-AUC shows that problem. Random guessing scores about 0.017 on the test set.

## 4.12 Confusion Matrix Interpretation
Confusion matrix plots are generated and saved.  
What to discuss:
- True positives: correctly detected malignant cases.
- False negatives: dangerous misses (most critical error clinically).
- False positives: extra alarms (less severe than missed cancer).

On the test set: 69 true positives, 17 false negatives, 1,423 false positives, 3,461 true negatives.

## 4.13 Explainability with Grad-CAM
Grad-CAM is generated for classifier outputs:
- Captures feature maps and gradients from the last conv stage.
- Produces a heatmap showing which regions most influenced prediction.

Viva point:
“Grad-CAM lets us look at which regions influenced a prediction. It is a visual check, not proof that the model is right.”

## 4.14 What Was Compared
Three models were scored on the same test patients: image only, metadata only, and combined.

**ROI against full image has not been fairly compared.** Only the ROI model was retrained on the
patient-level split. Do not claim that either one is better.

## 4.15 Engineering Design for Laptop Constraints
- Small batch sizes.
- `num_workers = 0` for Windows compatibility.
- `LIMIT` mode to train on subset (for low RAM / quick debug).
- Missing file checks and safe fallback logic in datasets and crop stage.
- Logging instead of noisy prints for clean debugging traces.

## 4.16 Runbook (Exact Order)
1. Set `DATA_ROOT` in `config.py`, and put the official metadata CSV in `data/isic2020/`.
2. `python train_segmentation.py` (U-Net and ROI crops)
3. `python make_patient_split.py`
4. `python train_classification.py` (use a new `CLF_RUN_NAME` each time)
5. `python compare_validation.py`, then `python combined_model.py`
6. `python freeze_final_model.py`
7. `python final_test.py --final-test`

Step 7 **has already been run** and will refuse to run again. Results are in `outputs/final_test/`.

---

## 5. Viva Q&A (Likely Questions + Strong Answers)

1. **Why did you use segmentation before classification?**  
The idea is to reduce background for the classifier. I have not yet proved that it helps, because the full-image model has not been retrained on the patient-level split.

2. **Why U-Net for segmentation?**  
U-Net is a standard medical segmentation architecture with skip connections that preserve boundary details.

3. **Why combine BCE and Dice loss?**  
BCE improves pixel-wise learning; Dice optimizes overlap. It is a common choice when the lesion covers a small area.

4. **Why EfficientNet-B0?**  
Good accuracy-efficiency tradeoff for laptop hardware and transfer learning.

5. **Why is ROC-AUC important here?**  
It measures ranking at every threshold, while accuracy is misleading here: calling every image benign would be about 98% accurate. I use PR-AUC too, because malignant images are rare.

6. **How did you handle class imbalance?**  
With a weighted sampler only. I first used `pos_weight` as well, which corrected the same imbalance twice, so I made it one setting.

7. **How did you avoid overfitting?**  
Data augmentation, a lower learning rate and early stopping on validation PR-AUC. The image model still overfits, so this is not fully solved.

8. **How do you ensure reproducibility?**  
Fixed random seed across Python/NumPy/PyTorch and deterministic CUDA settings.

9. **How are models saved?**  
With `.pth` state_dict files, which are portable and standard in PyTorch.

10. **What if segmentation fails for an image?**  
Fallback center crop is applied so pipeline remains robust.

11. **How do you verify model is not cheating on background?**  
Grad-CAM heatmaps let me inspect the regions it used. That is a visual check, not proof.

12. **What is the biggest clinical risk in your classifier?**  
False negatives (missing malignant lesions). On the test set it missed 17 of 86.

13. **What does `roi_manifest.csv` provide?**  
Traceability of ROI generation status for each image (success/fallback/skip).

14. **Why use ImageNet normalization?**  
EfficientNet pretrained backbone expects it; improves optimization.

15. **How would you improve this project further?**  
Retrain the full-image model for a fair comparison, reduce overfitting, and test on data from another source.

16. **What was wrong with your first evaluation?**  
I split by image, so about 99.8% of validation patients also had images in training (approximate, from rebuilding the split). I rebuilt it by patient and added a test that fails if a patient leaks.

17. **Did adding metadata help?**  
Not on the test set. It was slightly ahead on validation, so I chose it by a rule set in advance, but on test it tied with the image model.

18. **Why not report the image model as your main result, since it scored slightly higher?**  
Because I would be choosing after seeing the test results. The difference is also well within the uncertainty.

19. **Why is the threshold as low as 0.013777?**  
Only about 1.75% of validation images are malignant, so predicted probabilities are low. It was the highest value that caught at least 80% of malignant validation images. On test it caught 80.2%.

20. **How do you know you did not tune on the test set?**  
The models and thresholds were frozen in a Git commit first. The test script checks file fingerprints, fits nothing and refuses to run twice.

---

## 6. Limitations + Future Work

## Current limitations
- Many false alarms: only 4.6% of flagged test images were malignant.
- 17 of 86 malignant test images were missed.
- All patients come from ISIC 2020, so results elsewhere may differ.
- One training run per setting, so another random seed could give different scores.
- The image model still overfits.
- In the app, an unknown age is treated as 50 and an unknown sex as male, which is a guess.
- Single backbone choice (EfficientNet-B0) may not be optimal for all settings.
- Center-crop fallback may miss lesion in rare edge cases.
- No hospital deployment calibration or prospective clinical testing.

## Future improvements
- Compare ROI crops with full images on the patient-level split.
- Test additional backbones and ensemble methods.
- Use uncertainty estimation for safer decision support.
- Validate on external cohorts and different acquisition devices.

---

## Final one-line conclusion for viva
On 309 unseen patients, the combined model scored **0.838 ROC-AUC and 0.158 PR-AUC** and caught 80% of malignant images. Adding metadata did not improve on the image model, and there are too many false alarms for clinical use.
