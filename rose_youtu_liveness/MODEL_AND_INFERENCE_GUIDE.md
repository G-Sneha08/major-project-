# ROSE-Youtu Face Liveness Detection — Model, Pipeline & Module 3 Integration Guide

This guide documents the exact trained RBF-SVM models, preprocessing pipeline, evaluation records, and standalone inference interface recovered from the local ROSE-Youtu experiment.

---

## 1. Trained Model Checkpoints

All 15 outer-fold checkpoints from the 18-subject, 3,137-video RBF-SVM experiment are stored under `results/svm_rbf/models/folds/` and indexed in `results/svm_rbf/models/model_manifest.json`.

Each `.pkl` file is a `joblib`-compressed `sklearn.pipeline.Pipeline` containing two fitted steps:
1. `("scaler", StandardScaler())` — fitted **only** on the training subjects of that fold.
2. `("svm", SVC(kernel="rbf", C=..., gamma=..., class_weight="balanced", probability=True, random_state=42))`

### Model Families (5-fold Subject-Disjoint Means across 3,137 videos)

| Feature Set | Dims | Val Acc | Test Acc | Precision | Recall | F1 | APCER (FAR) | BPCER (FRR) | EER | ROC-AUC | ACER | Mean Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `combined` (`LBP + HOG`) | 1,774 | 0.9146 | 0.8939 | 0.9716 | 0.8840 | 0.9252 | 0.1160 | 0.0963 | 0.1007 | **0.9634** | **0.1062** | 0.8960 |
| `hog` | 1,764 | 0.9190 | 0.8953 | 0.9631 | 0.8945 | 0.9270 | 0.1055 | 0.1211 | 0.1072 | 0.9592 | 0.1133 | 0.8625 |
| `lbp` | 10 | 0.7678 | 0.7811 | 0.9100 | 0.7863 | 0.8421 | 0.2137 | 0.2441 | 0.2233 | 0.8486 | 0.2289 | 0.7354 |

- **Recommended primary model family:** `SVM RBF + COMBINED` (lowest mean ACER `0.1062`, highest mean ROC-AUC `0.9634`, lowest mean EER `0.1007`).
- **Best single fold checkpoint:** `combined:test_fold_4` (`results/svm_rbf/models/folds/svm_rbf_face_combined_test_fold_4.pkl`)
  - `best_parameters`: `C = 1.0`, `gamma = "scale"`
  - `decision_threshold`: `0.8365110069154429`
  - Held-out test fold (`subjects 6, 9, 13, 22`, 722 videos: 200 genuine, 522 spoof): Accuracy `0.9197`, ACER `0.0787`, APCER `0.0824`, BPCER `0.0750`, EER `0.0805`, ROC-AUC `0.9747`.

---

## 2. Exact Inference Pipeline & Preprocessing Parity

1. **Frame sampling (videos):** Uniformly sample up to 5 frames via `np.linspace(0, frame_count - 1, min(5, frame_count), dtype=int)` and deduplicate with `np.unique(indices)`.
2. **Grayscale & resizing (CRITICAL):**
   - Convert BGR frame to grayscale (`cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)`).
   - **Training parity note:** During training/evaluation of all 3,137 videos, the workspace environment used `opencv-python==5.0.0` where `cv2.CascadeClassifier` was unavailable. As recorded in `results/csv/frame_extraction_summary.csv`, all 3,137 videos had `face_detection_status = detector_unavailable_full_frame_fallback` (`frames_face_detected = 0`).
   - Therefore, every frame was resized directly from the full grayscale frame to **`128 x 128`** using `cv2.INTER_AREA` without Haar face cropping.
   - `infer.py` defaults to `crop_face=False` to preserve exact training parity. Passing `--crop-face` enables Haar cropping if running on OpenCV 4.x, which differs from the training distribution.
3. **Feature extraction per frame:**
   - **Uniform LBP (`10` dims):** `skimage.feature.local_binary_pattern(image, P=8, R=1, method="uniform")`, histogram over `bins=np.arange(11), range=(0, 10)`, `float32`, L1-normalized (`values / values.sum()`).
   - **HOG (`1,764` dims):** `skimage.feature.hog(image, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)`, `float32`.
   - **Combined (`1,774` dims):** `np.concatenate([lbp, hog]).astype(np.float32)`.
4. **Video-level aggregation:** Mean across sampled frames (`frame_matrix.mean(axis=0, dtype=np.float64).astype(np.float32)`).
5. **Scaling, classification & label mapping:**
   - The `StandardScaler` is embedded inside each `.pkl` `Pipeline` (`model.named_steps["scaler"]`), so **do not** apply an external scaler.
   - `model.named_steps["svm"].classes_` is `[0, 1]`.
   - **Class mapping:**
     - `0`: `genuine/live`
     - `1`: `spoof/attack`
   - **Spoof score:** `spoof_probability = model.predict_proba(X)[:, list(classes).index(1)]`
   - **Prediction:** `1` (`spoof/attack`) if `spoof_probability >= threshold` else `0` (`genuine/live`).
   - **Liveness score for fusion:** `liveness_score = genuine_probability = 1.0 - spoof_probability`.

---

## 3. Dataset, Splits & Limitations

- **Local dataset snapshot:** 3,137 MP4 videos from 18 subjects (`2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 18, 20, 21, 22, 23`; 797 genuine, 2,340 attacks).
- **Split protocol:** 5 outer subject-disjoint `StratifiedGroupKFold` folds (`results/svm_rbf/csv/split_manifest.csv`). Within each outer training partition, a grouped validation split selects the ACER-minimizing threshold, and 3-fold `StratifiedGroupKFold` tunes `C` in `[0.1, 1, 10, 100]` and `gamma` in `["scale", 0.001, 0.01, 0.1]` by balanced accuracy.
- **Raw videos excluded from Git:** The 5.01 GB raw ROSE-Youtu video dataset (`datasets/original/`) is governed by the NTU ROSE Lab academic release agreement (<https://rose1.ntu.edu.sg/dataset/faceLivenessDetection/>) and is not redistributed in this repository.

---

## 4. Environment & Dependency Compatibility

The checkpoints were serialized using:
- Python `3.10`
- `numpy==2.2.6`
- `scikit-learn==1.7.2`
- `scikit-image==0.25.2`
- `joblib==1.6.0`
- `opencv-python==5.0.0`

**Important:** Because the `.pkl` files were saved under NumPy 2.x (`numpy==2.2.6`) and scikit-learn `1.7.2`, loading them with NumPy 1.x or much older scikit-learn versions can fail on `numpy._core` unpickling or trigger version incompatibility errors. Use `requirements_inference.txt` when installing the inference environment.

---

## 5. Independent Usage & Module 3 Integration

### CLI Usage (from `rose_youtu_liveness/`)

```powershell
# List all 15 checkpoints and their calibrated thresholds
python infer.py --list-models

# Predict on a single video using the default best checkpoint (combined:test_fold_4)
python infer.py path/to/video.mp4

# Predict using a 5-fold ensemble of the combined RBF-SVM models
python infer.py path/to/video.mp4 --ensemble --feature-set combined

# Predict on a single image or a folder of videos/images
python infer.py path/to/frame.jpg
```

### Python API for Module 3 Backend Integration

```python
from pathlib import Path
import sys

sys.path.insert(0, str(Path("rose_youtu_liveness")))
from infer import RoseLivenessPredictor

predictor = RoseLivenessPredictor(model_key="combined:test_fold_4")
result = predictor.predict_video("path/to/probe.mp4")
# Or for an in-memory OpenCV BGR frame (e.g., from webcam / FastAPI upload):
# result = predictor.predict_bgr_frames([bgr_frame])

# result keys:
#   result["is_live"]            -> bool (True when predicted_label == 0)
#   result["predicted_class"]    -> "genuine/live" or "spoof/attack"
#   result["liveness_score"]     -> float in [0, 1] (1 - spoof_probability)
#   result["spoof_probability"]  -> float in [0, 1]
#   result["threshold"]          -> calibrated spoof threshold (0.836511 for fold 4)
```
