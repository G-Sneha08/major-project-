"""Bounded stdin/stdout inference for the trained voice anti-spoof SVM."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import sys

import joblib
import librosa
import numpy as np


MODULE_ROOT = Path(__file__).resolve().parent
MODEL_PATH = MODULE_ROOT / "models" / "voice_antispoof_svm_tuned_model.joblib"
MODEL_KEY = "voice_antispoof_svm_tuned_model"
THRESHOLD = 0.077554
SAMPLE_RATE = 16000
MIN_AUDIO_SAMPLES = SAMPLE_RATE
MAX_AUDIO_SAMPLES = SAMPLE_RATE * 30
HEADER_SIZE = 8
MAX_PAYLOAD_SIZE = HEADER_SIZE + MAX_AUDIO_SAMPLES * np.dtype("<f4").itemsize


def _load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("The configured voice anti-spoof model is missing.")
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "named_steps") or "svm" not in model.named_steps:
        raise ValueError("The configured voice anti-spoof model has an unsupported format.")
    classes = list(model.named_steps["svm"].classes_)
    if len(classes) != 2 or "spoof" not in classes:
        raise ValueError("The configured voice anti-spoof model has an unsupported class mapping.")
    return model, classes


def _read_audio() -> np.ndarray:
    payload = sys.stdin.buffer.read(MAX_PAYLOAD_SIZE + 1)
    if len(payload) > MAX_PAYLOAD_SIZE or len(payload) < HEADER_SIZE:
        raise ValueError("Audio payload is invalid or exceeds the size limit.")

    sample_rate, sample_count = struct.unpack("<II", payload[:HEADER_SIZE])
    expected_size = HEADER_SIZE + sample_count * np.dtype("<f4").itemsize
    if (
        sample_rate != SAMPLE_RATE
        or sample_count < MIN_AUDIO_SAMPLES
        or sample_count > MAX_AUDIO_SAMPLES
        or len(payload) != expected_size
    ):
        raise ValueError("Audio payload has an invalid sample rate, duration, or length.")

    audio = np.frombuffer(payload[HEADER_SIZE:], dtype="<f4")
    if audio.size != sample_count or not np.isfinite(audio).all():
        raise ValueError("Audio payload contains invalid samples.")
    return audio


def _result(audio: np.ndarray) -> dict:
    model, classes = _load_model()
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=13)
    features = np.mean(mfcc, axis=1, dtype=np.float64).astype(np.float64).reshape(1, 13)
    if not np.isfinite(features).all():
        raise ValueError("Voice anti-spoof feature extraction returned invalid values.")

    score = float(np.asarray(model.decision_function(features)).reshape(-1)[0])
    if classes[1] != "spoof":
        score = -score
    if not np.isfinite(score):
        raise ValueError("Voice anti-spoof inference returned an invalid score.")

    is_spoof = score >= THRESHOLD
    return {
        "model_key": MODEL_KEY,
        "score": score,
        "threshold": THRESHOLD,
        "prediction": "spoof" if is_spoof else "genuine",
        "is_genuine": not is_spoof,
    }


def main() -> int:
    if sys.argv[1:] == ["--health"]:
        _load_model()
        print(json.dumps({"ready": True, "model_key": MODEL_KEY}))
        return 0

    try:
        output = _result(_read_audio())
    except Exception:
        print(json.dumps({"error": "Voice anti-spoof inference failed."}))
        return 1
    print(json.dumps(output, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
