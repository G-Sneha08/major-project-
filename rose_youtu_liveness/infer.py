"""Standalone ROSE-Youtu face presentation attack detection (PAD) inference.

Loads the pretrained StandardScaler + RBF-SVM Pipeline checkpoints saved under
``results/svm_rbf/models/`` and reproduces the exact frame sampling, grayscale
resizing, LBP/HOG feature extraction, mean video pooling, spoof probability
scoring, and validation-calibrated thresholding used during evaluation.

Class mapping (verified against experiment_metadata.json):
    0 -> genuine/live
    1 -> spoof/attack
Model scores represent P(spoof/attack). A sample is classified as spoof (1)
when spoof_probability >= threshold, and genuine/live (0) otherwise.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import cv2
import joblib
import numpy as np
from skimage.feature import hog, local_binary_pattern

MODULE_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST_PATH = MODULE_ROOT / "results" / "svm_rbf" / "models" / "model_manifest.json"
DEFAULT_MODEL_KEY = "combined:test_fold_4"
CLASS_MAPPING = {0: "genuine/live", 1: "spoof/attack"}
SUPPORTED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LIVENESS_FRAME_COUNT = 5
MAX_FRAME_BYTES = 2 * 1024 * 1024
MAX_FRAME_INPUT_BYTES = 16 * 1024 * 1024


def _load_haar_detector():
    cascade_root = getattr(getattr(cv2, "data", None), "haarcascades", None)
    cascade_path = Path(cascade_root) / "haarcascade_frontalface_default.xml" if cascade_root else None
    if cascade_path and cascade_path.is_file() and hasattr(cv2, "CascadeClassifier"):
        candidate = cv2.CascadeClassifier(str(cascade_path))
        if not candidate.empty():
            return candidate
    return None


def preprocess_bgr_frame(
    frame: np.ndarray,
    image_size: int = 128,
    crop_face: bool = False,
    detector: Any = None,
) -> tuple[np.ndarray, bool]:
    """Convert a BGR frame to a 128x128 grayscale image matching training.

    All 3,137 videos in the recorded ROSE-Youtu SVM experiment were processed
    without Haar cropping (``detector_unavailable_full_frame_fallback`` under
    OpenCV 5.0.0), so ``crop_face=False`` is the default for exact parity.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Input frame is empty.")
    if frame.ndim == 2:
        gray = frame
    else:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    face_found = False
    crop = gray
    if crop_face and detector is not None:
        resize_factor = max(1.0, gray.shape[1] / 640.0)
        if resize_factor > 1.0:
            detection_image = cv2.resize(
                gray,
                (int(gray.shape[1] / resize_factor), int(gray.shape[0] / resize_factor)),
                interpolation=cv2.INTER_AREA,
            )
        else:
            detection_image = gray
        detections = detector.detectMultiScale(
            detection_image, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40)
        )
        if len(detections):
            x, y, width, height = max(detections, key=lambda box: int(box[2]) * int(box[3]))
            x, y = int(x * resize_factor), int(y * resize_factor)
            width, height = int(width * resize_factor), int(height * resize_factor)
            margin_x, margin_y = int(width * 0.12), int(height * 0.12)
            left, top = max(0, x - margin_x), max(0, y - margin_y)
            right = min(gray.shape[1], x + width + margin_x)
            bottom = min(gray.shape[0], y + height + margin_y)
            candidate = gray[top:bottom, left:right]
            if candidate.size:
                crop = candidate
                face_found = True

    resized = cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return resized, face_found


def sample_video_frames(
    video_path: str | Path,
    frames_per_video: int = 5,
    image_size: int = 128,
    crop_face: bool = False,
) -> tuple[list[np.ndarray], str, int]:
    """Uniformly sample frames from a video and preprocess each to 128x128 grayscale."""
    if frames_per_video < 1:
        raise ValueError("frames_per_video must be positive")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return [], "open_failed", 0
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count < 1:
        capture.release()
        return [], "empty_video", 0

    indices = np.linspace(0, frame_count - 1, min(frames_per_video, frame_count), dtype=int)
    detector = _load_haar_detector() if crop_face else None
    output: list[np.ndarray] = []
    face_count = 0
    for index in np.unique(indices):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok or frame is None:
            continue
        processed, found = preprocess_bgr_frame(
            frame, image_size=image_size, crop_face=crop_face, detector=detector
        )
        if found:
            face_count += 1
        output.append(processed)
    capture.release()

    if not output:
        return [], "decode_failed", 0
    if not crop_face:
        status = "full_frame_resize_128x128"
    elif detector is None:
        status = "detector_unavailable_full_frame_fallback"
    elif face_count == len(output):
        status = "face_crop"
    else:
        status = "mixed_or_full_frame_fallback"
    return output, status, face_count


def extract_lbp(image: np.ndarray, points: int = 8, radius: int = 1) -> np.ndarray:
    """Extract normalized 10-bin uniform LBP histogram."""
    lbp = local_binary_pattern(image, points, radius, method="uniform")
    histogram, _ = np.histogram(lbp.ravel(), bins=np.arange(points + 3), range=(0, points + 2))
    values = histogram.astype(np.float32)
    total = values.sum()
    return values / total if total else values


def extract_hog(image: np.ndarray) -> np.ndarray:
    """Extract 1,764-dim HOG descriptor matching training configuration."""
    values = hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return values.astype(np.float32)


def extract_frame_feature(image: np.ndarray, feature_set: str) -> np.ndarray:
    """Extract per-frame descriptor for 'lbp', 'hog', or 'combined'."""
    if feature_set == "lbp":
        return extract_lbp(image, points=8, radius=1)
    if feature_set == "hog":
        return extract_hog(image)
    if feature_set == "combined":
        return np.concatenate([extract_lbp(image, points=8, radius=1), extract_hog(image)]).astype(np.float32)
    raise ValueError(f"Unsupported feature_set {feature_set!r}; expected 'lbp', 'hog', or 'combined'.")


def aggregate_video_feature(frames: Sequence[np.ndarray], feature_set: str) -> np.ndarray:
    """Average per-frame descriptors into one (1, D) float32 vector."""
    if not frames:
        raise ValueError("At least one preprocessed frame is required for feature extraction.")
    frame_matrix = np.vstack([extract_frame_feature(frame, feature_set) for frame in frames])
    video_vector = frame_matrix.mean(axis=0, dtype=np.float64).astype(np.float32).reshape(1, -1)
    if not np.isfinite(video_vector).all():
        raise ValueError("Extracted feature vector contains NaN or infinite values.")
    return video_vector


def _read_bgr_frames_from_stdin() -> list[np.ndarray]:
    raw_payload = sys.stdin.buffer.read(MAX_FRAME_INPUT_BYTES + 1)
    if len(raw_payload) > MAX_FRAME_INPUT_BYTES:
        raise ValueError("Liveness frame payload exceeds the configured limit.")

    payload = json.loads(raw_payload)
    encoded_frames = payload.get("frames") if isinstance(payload, dict) else None
    if not isinstance(encoded_frames, list) or len(encoded_frames) != LIVENESS_FRAME_COUNT:
        raise ValueError(f"Exactly {LIVENESS_FRAME_COUNT} liveness frames are required.")

    frames: list[np.ndarray] = []
    total_frame_bytes = 0
    for encoded_frame in encoded_frames:
        if not isinstance(encoded_frame, str):
            raise ValueError("Each liveness frame must be a base64-encoded image.")
        frame_bytes = base64.b64decode(encoded_frame, validate=True)
        total_frame_bytes += len(frame_bytes)
        if len(frame_bytes) > MAX_FRAME_BYTES or total_frame_bytes > MAX_FRAME_BYTES * LIVENESS_FRAME_COUNT:
            raise ValueError("Liveness frame payload exceeds the configured limit.")
        try:
            frame = cv2.imdecode(np.frombuffer(frame_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error as error:
            raise ValueError("A liveness frame could not be decoded.") from error
        if frame is None:
            raise ValueError("A liveness frame could not be decoded.")
        frames.append(frame)
    return frames



class RoseLivenessPredictor:
    """Independent inference wrapper around the trained ROSE-Youtu RBF-SVM models."""

    def __init__(
        self,
        model_key: str = DEFAULT_MODEL_KEY,
        ensemble: bool = False,
        feature_set: str | None = None,
        threshold: float | None = None,
        crop_face: bool = False,
        frames_per_video: int = 5,
        image_size: int = 128,
        manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Model manifest not found: {self.manifest_path}")
        self.manifest: dict[str, dict[str, Any]] = json.loads(
            self.manifest_path.read_text(encoding="utf-8")
        )
        self.models_dir = self.manifest_path.parent
        self.ensemble = bool(ensemble)
        self.crop_face = bool(crop_face)
        self.frames_per_video = int(frames_per_video)
        self.image_size = int(image_size)
        self._detector = _load_haar_detector() if self.crop_face else None

        if self.ensemble:
            chosen_feature_set = feature_set or model_key.split(":", 1)[0]
            entries = [
                (k, v)
                for k, v in self.manifest.items()
                if v["feature_set"] == chosen_feature_set and k.endswith(tuple(f"test_fold_{i}" for i in range(1, 6)))
            ]
            if not entries:
                raise KeyError(f"No fold models found for feature_set={chosen_feature_set!r}")
            self.model_key = f"{chosen_feature_set}:ensemble_5fold"
            self.feature_set = chosen_feature_set
            self.models = [(k, joblib.load(self.models_dir / v["model_file"])) for k, v in entries]
            default_threshold = float(np.mean([float(v["decision_threshold"]) for _, v in entries]))
        else:
            if model_key not in self.manifest:
                available = ", ".join(sorted(self.manifest.keys()))
                raise KeyError(f"Unknown model_key {model_key!r}. Available: {available}")
            entry = self.manifest[model_key]
            self.model_key = model_key
            self.feature_set = str(entry["feature_set"])
            model_path = self.models_dir / entry["model_file"]
            if not model_path.is_file():
                raise FileNotFoundError(f"Checkpoint file missing: {model_path}")
            self.models = [(model_key, joblib.load(model_path))]
            default_threshold = float(entry["decision_threshold"])

        self.threshold = float(default_threshold if threshold is None else threshold)

    def _score_vector(self, feature_vector: np.ndarray) -> float:
        scores: list[float] = []
        for _, model in self.models:
            classes = list(model.named_steps["svm"].classes_)
            spoof_index = classes.index(1)
            prob = float(model.predict_proba(feature_vector)[0, spoof_index])
            scores.append(prob)
        return float(np.mean(scores))

    def predict_preprocessed_frames(
        self,
        frames: Sequence[np.ndarray],
        input_path: str = "<memory>",
        input_type: str = "frames",
        preprocessing_status: str = "preprocessed",
        faces_detected: int = 0,
    ) -> dict[str, Any]:
        """Score already-preprocessed 128x128 grayscale frames."""
        feature_vector = aggregate_video_feature(frames, self.feature_set)
        spoof_prob = self._score_vector(feature_vector)
        genuine_prob = float(1.0 - spoof_prob)
        label = int(spoof_prob >= self.threshold)
        return {
            "input_path": input_path,
            "input_type": input_type,
            "model_key": self.model_key,
            "feature_set": self.feature_set,
            "threshold": self.threshold,
            "spoof_probability": spoof_prob,
            "genuine_probability": genuine_prob,
            "liveness_score": genuine_prob,
            "predicted_label": label,
            "predicted_class": CLASS_MAPPING[label],
            "is_live": label == 0,
            "frames_sampled": len(frames),
            "faces_detected": int(faces_detected),
            "preprocessing_mode": preprocessing_status,
        }

    def predict_bgr_frames(self, bgr_frames: Sequence[np.ndarray], input_name: str = "<memory>") -> dict[str, Any]:
        """Preprocess raw OpenCV BGR frames and predict face liveness."""
        processed: list[np.ndarray] = []
        face_count = 0
        for frame in bgr_frames:
            img, found = preprocess_bgr_frame(
                frame,
                image_size=self.image_size,
                crop_face=self.crop_face,
                detector=self._detector,
            )
            if found:
                face_count += 1
            processed.append(img)
        status = "face_crop" if (self.crop_face and face_count == len(processed)) else "full_frame_resize_128x128"
        return self.predict_preprocessed_frames(
            processed,
            input_path=input_name,
            input_type="bgr_frames",
            preprocessing_status=status,
            faces_detected=face_count,
        )

    def predict_video(self, video_path: str | Path) -> dict[str, Any]:
        """Run end-to-end liveness inference on a video file."""
        path = Path(video_path)
        if not path.is_file():
            raise FileNotFoundError(f"Video file not found: {path}")
        frames, status, face_count = sample_video_frames(
            path,
            frames_per_video=self.frames_per_video,
            image_size=self.image_size,
            crop_face=self.crop_face,
        )
        if not frames:
            raise RuntimeError(f"Could not decode frames from {path} (status={status}).")
        return self.predict_preprocessed_frames(
            frames,
            input_path=str(path),
            input_type="video",
            preprocessing_status=status,
            faces_detected=face_count,
        )

    def predict_image(self, image_path: str | Path) -> dict[str, Any]:
        """Run liveness inference on a single image file."""
        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError(f"Could not decode image: {path}")
        processed, found = preprocess_bgr_frame(
            frame,
            image_size=self.image_size,
            crop_face=self.crop_face,
            detector=self._detector,
        )
        status = "face_crop" if (self.crop_face and found) else "full_frame_resize_128x128"
        return self.predict_preprocessed_frames(
            [processed],
            input_path=str(path),
            input_type="image",
            preprocessing_status=status,
            faces_detected=int(found),
        )

    def predict_path(self, target_path: str | Path) -> list[dict[str, Any]]:
        """Predict on a single video/image or recursively on a directory."""
        path = Path(target_path)
        if path.is_file():
            suffix = path.suffix.lower()
            if suffix in SUPPORTED_IMAGE_EXTS:
                return [self.predict_image(path)]
            return [self.predict_video(path)]
        if path.is_dir():
            results: list[dict[str, Any]] = []
            for item in sorted(path.rglob("*")):
                if not item.is_file():
                    continue
                suffix = item.suffix.lower()
                if suffix in SUPPORTED_VIDEO_EXTS:
                    results.append(self.predict_video(item))
                elif suffix in SUPPORTED_IMAGE_EXTS:
                    results.append(self.predict_image(item))
            if not results:
                raise FileNotFoundError(f"No supported video/image files found under {path}")
            return results
        raise FileNotFoundError(f"Input path does not exist: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ROSE-Youtu RBF-SVM face liveness inference on a video, image, or directory."
    )
    parser.add_argument("input", nargs="?", help="Path to a video, image, or directory of media files")
    parser.add_argument(
        "--model-key",
        default=DEFAULT_MODEL_KEY,
        help=f"Checkpoint key in model_manifest.json (default: {DEFAULT_MODEL_KEY})",
    )
    parser.add_argument(
        "--ensemble",
        action="store_true",
        help="Average spoof probabilities across all 5 outer-fold models of the selected feature set",
    )
    parser.add_argument(
        "--feature-set",
        choices=("lbp", "hog", "combined"),
        default=None,
        help="Feature set to use with --ensemble (defaults to feature set of --model-key)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override the validation-calibrated decision threshold from model_manifest.json",
    )
    parser.add_argument(
        "--crop-face",
        action="store_true",
        help="Enable Haar face cropping (default is disabled to match training preprocessing)",
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all available checkpoints from model_manifest.json and exit",
    )
    parser.add_argument(
        "--check-model",
        action="store_true",
        help="Load the selected checkpoint and report model readiness",
    )
    parser.add_argument(
        "--frames-stdin",
        action="store_true",
        help="Read exactly five base64-encoded JPEG frames from stdin and predict once",
    )
    args = parser.parse_args()

    if args.list_models:
        if args.input or args.frames_stdin or args.check_model:
            parser.error("--list-models cannot be combined with an input, --frames-stdin, or --check-model.")
        manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
        for key, entry in manifest.items():
            print(
                f"{key:24s} file={entry['model_file']}  dims={entry['feature_dimensions']}  "
                f"threshold={entry['decision_threshold']:.6f}"
            )
        return

    if args.check_model:
        if args.input or args.frames_stdin:
            parser.error("--check-model cannot be combined with an input or --frames-stdin.")
        predictor = RoseLivenessPredictor(model_key=args.model_key)
        print(json.dumps({"ready": True, "model_key": predictor.model_key}))
        return

    if args.frames_stdin:
        if args.input:
            parser.error("Do not provide a path together with --frames-stdin.")
        try:
            frames = _read_bgr_frames_from_stdin()
        except (binascii.Error, json.JSONDecodeError, TypeError, ValueError) as error:
            print(json.dumps({
                "error_code": "INVALID_LIVENESS_INPUT",
                "message": str(error),
            }))
            raise SystemExit(2) from error
        predictor = RoseLivenessPredictor(
            model_key=args.model_key,
            ensemble=args.ensemble,
            feature_set=args.feature_set,
            threshold=args.threshold,
            crop_face=args.crop_face,
        )
        print(json.dumps(predictor.predict_bgr_frames(frames), allow_nan=False))
        return

    if not args.input:
        parser.error("Provide an input video/image/directory path, --frames-stdin, or --list-models.")

    predictor = RoseLivenessPredictor(
        model_key=args.model_key,
        ensemble=args.ensemble,
        feature_set=args.feature_set,
        threshold=args.threshold,
        crop_face=args.crop_face,
    )
    try:
        outputs = predictor.predict_path(args.input)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(json.dumps({
            "error_code": "INVALID_MEDIA",
            "message": "The input media could not be decoded for liveness inference.",
        }))
        raise SystemExit(2) from error
    print(json.dumps(outputs[0] if len(outputs) == 1 else outputs, indent=2))


if __name__ == "__main__":
    main()
