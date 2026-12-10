# Module 3: PAD Evaluation & Attack-Coverage Report

**Date:** 2026-12-09
**Scope:** Side-by-side inspection of ROSE-Youtu vs. MiniFASNetV2 (Face PAD) and `voice_antispoofing` (Voice PAD) based strictly on verified repository artifacts and observed local execution. No unavailable dataset metrics were fabricated or assumed.

---

## 1. Face PAD Model Comparison

### A. Baseline Model: ROSE-Youtu RBF-SVM (Retained)
- **Implementation:** `rose_youtu_liveness/infer.py` + `backend/app/core/rose_liveness_runner.py`
- **Model Key:** `combined:test_fold_4` (`rose_youtu_liveness/results/svm_rbf/models/folds/svm_rbf_face_combined_test_fold_4.pkl`)
- **Features & Preprocessing:** 5 sampled frames converted to grayscale full-frame `128x128` (`crop_face=False` for training parity), 10-dim uniform LBP + 1,764-dim HOG averaged across frames (`1,774` dims), `StandardScaler` + `SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)`.
- **Decision Rule:** `spoof_probability >= 0.8365110069154429` â†’ `spoof/attack` (`422 LIVENESS_REJECTED`); `< threshold` â†’ `genuine/live`.
- **Offline Dataset Metrics (from `rose_youtu_liveness/MODEL_AND_INFERENCE_GUIDE.md`):**
  - Held-out `test_fold_4` (ROSE-Youtu subjects `6, 9, 13, 22`; 722 videos: 200 genuine, 522 spoof):
    - **APCER:** `0.0824` (8.24%)
    - **BPCER:** `0.0750` (7.50%)
    - **ACER:** `0.0787` (7.87%)
    - **EER:** `0.0805` (8.05%)
    - **ROC-AUC:** `0.9747`
    - **5-fold mean (`combined` across 3,137 videos):** APCER `0.1160`, BPCER `0.0963`, ACER `0.1062`, ROC-AUC `0.9634`.

### B. Comparison Candidate: Official MiniFASNetV2 (Isolated Adapter Only)
- **Official Repository:** `https://github.com/minivision-ai/Silent-Face-Anti-Spoofing`
- **Model Variant:** `2.7_80x80_MiniFASNetV2.pth` (1,849,453 bytes)
- **Exact Source URL:** `https://raw.githubusercontent.com/minivision-ai/Silent-Face-Anti-Spoofing/master/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth`
- **Verified License:** **Apache License 2.0** (`backend/pretrained_models/silent_face_anti_spoofing/LICENSE`) â€” permits academic and commercial use/modification with copyright and license notice retention.
- **Verified SHA-256 Checksum:** `A5EB02E1843F19B5386B953CC4C9F011C3F985D0EE2BB9819EEA9A142099BEC0`
- **Adapter:** `backend/app/core/minifasnet_adapter.py` (`MiniFASNetV2Adapter`, `crop_patch_for_minifasnet`, `verify_weights_checksum`)
- **Preprocessing & Output:** Extracts `scale=2.7` `80x80` BGR `[0, 255]` CHW float32 patch around the validated face bbox (`[x1, y1, x2, y2]`); 3-class softmax averaged across 5 frames where class index `1` = `genuine/live`.
- **Published Upstream Note:** Upstream README reports `84M FLOPs`, `0.435M params`, and notes Silent-Face-Anti-Spoofing models must be tested on real camera captures (not synthetic drawings) and normally pair `2.7_80x80_MiniFASNetV2.pth` with `4_0_0_80x80_MiniFASNetV1SE.pth`.

### C. Side-by-Side Local Execution Results
- **Raw dataset check:** `DATASET_PATH` (`C:\Users\sahit\Downloads\MSU_AVIS\MSU_AVIS`) does not exist on disk (`exists: False`), and raw ROSE-Youtu / printed-photo / screen-replay / mask / deepfake files are not present in the workspace.
- **Controlled execution verification (`backend/tests/test_minifasnet_comparison.py`, unmocked inference):**
  - `synthetic_portrait` (drawn oval + facial features, 5 frames):
    - **ROSE-Youtu (`combined:test_fold_4`):** `is_live=True`, `spoof_probability=0.0508` (threshold `0.8365`)
    - **MiniFASNetV2 (`2.7_80x80`):** `is_live=False`, `live_prob=0.0000` (`probs=[1.0, 0.0, 0.0]`)
  - `synthetic_moire` (drawn portrait with horizontal periodic grid, 5 frames):
    - **ROSE-Youtu (`combined:test_fold_4`):** `is_live=False`, `spoof_probability=0.8602` (threshold `0.8365`)
    - **MiniFASNetV2 (`2.7_80x80`):** `is_live=False`, `live_prob=0.0087` (`probs=[0.9753, 0.0087, 0.016]`)
- **Selection Decision:** **Keep ROSE-Youtu (`combined:test_fold_4`) as the active Face PAD model.** No local real-camera genuine or spoof dataset is available to measure empirical APCER/BPCER for `MiniFASNetV2` on this project's target camera/attack distribution. Replacing ROSE-Youtu without measured real-sample evidence is not justified.

---

## 2. Voice PAD Evaluation (`voice_antispoofing`)

- **Model Preserved:** `voice_antispoofing/models/voice_antispoof_svm_tuned_model.joblib` (`StandardScaler` + RBF `SVC`, `C=1`, `gamma=1`, `class_weight='balanced'`).
- **Features & Decision Rule:** 16 kHz mono `float32` PCM (`1â€“30 s`) â†’ 13 time-averaged MFCCs (`librosa.feature.mfcc`) â†’ `decision_function` normalized spoof-positive; `score >= 0.077554` â†’ `"spoof"` (`422 VOICE_SPOOF_REJECTED`).
- **Offline Dataset Metrics (from `voice_antispoofing/results/svm_dev_metrics.json`):**
  - **Dataset:** ASVspoof 2017 V2 development split (1,710 WAV recordings: 760 genuine, 950 physical-replay spoof):
    - **APCER (spoof accepted as genuine / FAR):** `0.1263` (`120 / 950` = **12.63%**)
    - **BPCER (genuine rejected as spoof / FRR):** `0.1263` (`96 / 760` = **12.63%**)
    - **Accuracy:** `87.37%` | **ROC-AUC:** `0.9361` | **EER:** `12.63%`
  - **Limitation documented in `voice_antispoofing/README.md`:** Operating threshold `0.077554` was calibrated on the development split itself, not on an untouched test split or browser WebM/Opus audio.
- **Preprocessing & Runtime Findings Observed in This Session:**
  1. **Resampling fix implemented:** `VoiceEngine._resample_audio` previously used linear `np.interp` without anti-aliasing; upgraded to `scipy.signal.resample_poly` (`48 kHz` and `44.1 kHz` WAVs verified via FFT peak preservation at 180 Hz).
  2. **Browser Opus/PyAV parity verified:** Memory-encoded `48 kHz` OGG/Opus decoded via PyAV to `16 kHz` mono produced identical `voice_antispoofing` inference output (`score = 0.0998`) to the matching `16 kHz` WAV signal.
  3. **Runtime findings:**
     - `voice_antispoofing/infer.py` imports `librosa`/`numba`, which timed out inside the network/filesystem-isolated sandbox (`>60s`), and outside the sandbox took ~`5.2s` model load + `4.3s` cold MFCC compilation on the first call.
     - `voice_antispoof_runner.py` defaults to `sys.base_prefix` Python (`librosa` is installed in global Python, not `.venv`) unless `VOICE_PAD_PYTHON` is set.
     - Passing a `(1, 13)` NumPy array to `StandardScaler` emits a benign `sklearn` `UserWarning` because `train_svm_tuned.py` fitted the scaler on DataFrame column names `mfcc_1..mfcc_13`.

---

## 3. Attack-Coverage Report

| Modality | Attack / Evaluation Category | Status | Measured APCER / BPCER | Evidence / Notes |
|---|---|---|---|---|
| **Face** | Circular positioning (no face, multiple faces, off-center, partial outside, too small/large, low quality) | **Implemented & Tested successfully** | N/A (geometry/quality gate) | Enforced in `face_engine.py` + `/face/check-position` + `/face/enroll` + `/face/verify`; verified with unit & ASGI tests (synthetic detections). |
| **Face** | ROSE-Youtu held-out offline benchmark (print + screen/video replay attacks in ROSE-Youtu dataset) | **Implemented; Offline benchmark recorded** | APCER `8.24%`, BPCER `7.50%` (fold 4) | Recorded in `model_manifest.json` / `MODEL_AND_INFERENCE_GUIDE.md`; raw ROSE-Youtu videos not present locally for re-run. |
| **Face** | MiniFASNetV2 side-by-side adapter | **Implemented & Tested successfully** (execution) | **Not yet tested** on real photos/videos | Official Apache-2.0 weights verified by SHA-256; executed on synthetic portrait/moire frames only. |
| **Face** | Printed photos (live webcam capture) | **Not yet tested** | Not measured | No real printed-photo webcam trials on disk. |
| **Face** | Phone / tablet / monitor screen replay (live webcam capture) | **Not yet tested** | Not measured | No real screen-replay webcam trials on disk; only synthetic horizontal-grid moire frame executed. |
| **Face** | Paper masks / 3D masks | **Not yet tested** | Not measured | No mask samples present in workspace; 3D mask resilience is not established for 2D RGB HOG/LBP or single-frame MiniFASNetV2. |
| **Face** | Deepfake / face-swap / manipulated video | **Not yet tested** | Not measured | No deepfake dataset present; neither ROSE-Youtu HOG/LBP nor `2.7_80x80_MiniFASNetV2` is evaluated against generative video attacks. |
| **Face** | Active randomized blink / head-turn challenge | **Not implemented** (design only) | N/A | Covered in `docs/ACTIVE_FACE_CHALLENGE_DESIGN.md`; no DB changes made. |
| **Voice** | ASVspoof 2017 V2 physical replay benchmark | **Implemented; Offline dev benchmark recorded** | APCER `12.63%`, BPCER `12.63%` | Recorded in `voice_antispoofing/results/svm_dev_metrics.json`; raw ASVspoof WAVs not present locally for re-run. |
| **Voice** | Browser WebM/Opus & PyAV 48â†’16 kHz decoding + `resample_poly` | **Implemented & Tested successfully** | N/A (preprocessing) | Verified via OGG/Opus PyAV test + 48/44.1 kHz WAV FFT tests + real `infer.py` execution. |
| **Voice** | Live browser genuine microphone recordings | **Not yet tested** | Not measured | Live user microphone recordings have not been collected/calibrated against threshold `0.077554`. |
| **Voice** | Loudspeaker replay attacks (live mic) | **Not yet tested** | Not measured | No live replay audio samples available locally. |
| **Voice** | Synthetic TTS & voice-conversion (VC) attacks | **Not yet tested** | Not measured | Model was trained only on ASVspoof 2017 V2 (replay); static 13-MFCC mean is not benchmarked against modern neural TTS/VC. |
| **Security** | Auth, CSRF, user binding, challenge binding/expiry/replay, PAD-before-identity gating | **Implemented & Tested successfully** | N/A (security controls) | Verified in `test_auth_phase1.py`, `test_phase2_authz.py`, `test_module3_positioning_and_stages.py` (in-memory SQLite). |
| **Multimodal** | Unified face + voice fusion decision | **Not supported / Not implemented** | N/A | Face and voice endpoints operate independently. |
