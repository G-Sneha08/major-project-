from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MODEL_KEY = "voice_antispoof_svm_tuned_model"
THRESHOLD = 0.077554
SAMPLE_RATE = 16000
MIN_AUDIO_SAMPLES = SAMPLE_RATE
MAX_AUDIO_SAMPLES = SAMPLE_RATE * 30
SUBPROCESS_TIMEOUT_SECONDS = 60
MAX_CONCURRENT_PROCESSES = 2

PROJECT_ROOT = Path(__file__).resolve().parents[3]
INFERENCE_SCRIPT = PROJECT_ROOT / "voice_antispoofing" / "infer.py"
MODEL_PATH = (
    PROJECT_ROOT
    / "voice_antispoofing"
    / "models"
    / "voice_antispoof_svm_tuned_model.joblib"
)

_PROCESS_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_PROCESSES)
_READY_STATE: bool | None = None
_READY_LOCK = threading.Lock()


class VoicePADInferenceError(Exception):
    """The voice anti-spoof model could not produce a valid prediction."""


class VoicePADInputError(Exception):
    """The audio cannot be processed by the voice anti-spoof model."""


def _inference_python() -> str:
    configured = os.getenv("VOICE_PAD_PYTHON")
    if configured:
        interpreter = Path(configured)
        if not interpreter.is_file():
            raise VoicePADInferenceError("The configured voice anti-spoof interpreter is unavailable.")
        return str(interpreter)

    base_python = Path(sys.base_prefix) / ("python.exe" if os.name == "nt" else "bin/python")
    if sys.prefix != sys.base_prefix and base_python.is_file():
        return str(base_python)
    return sys.executable


def _payload(audio: np.ndarray, sample_rate: int) -> bytes:
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if (
        sample_rate != SAMPLE_RATE
        or samples.size < MIN_AUDIO_SAMPLES
        or samples.size > MAX_AUDIO_SAMPLES
        or not np.isfinite(samples).all()
    ):
        raise VoicePADInputError("Audio has an invalid sample rate, duration, or sample values.")

    normalized = np.ascontiguousarray(samples, dtype="<f4")
    return struct.pack("<II", sample_rate, normalized.size) + normalized.tobytes()


def _validate_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise VoicePADInferenceError("Voice anti-spoof inference returned an invalid response.")
    score = result.get("score")
    threshold = result.get("threshold")
    is_genuine = result.get("is_genuine")
    prediction = result.get("prediction")
    if (
        result.get("model_key") != MODEL_KEY
        or isinstance(score, bool)
        or not isinstance(score, (int, float))
        or not math.isfinite(float(score))
        or isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not math.isclose(float(threshold), THRESHOLD, rel_tol=0.0, abs_tol=1e-12)
        or type(is_genuine) is not bool
    ):
        raise VoicePADInferenceError("Voice anti-spoof inference returned invalid model metadata.")

    expected_genuine = float(score) < THRESHOLD
    expected_prediction = "genuine" if expected_genuine else "spoof"
    if is_genuine is not expected_genuine or prediction != expected_prediction:
        raise VoicePADInferenceError("Voice anti-spoof inference returned inconsistent prediction fields.")
    return result


def _run(arguments: list[str], input_bytes: bytes | None = None) -> dict[str, Any]:
    if not INFERENCE_SCRIPT.is_file() or not MODEL_PATH.is_file():
        raise VoicePADInferenceError("The voice anti-spoof model is unavailable.")

    acquired = _PROCESS_SLOTS.acquire(timeout=SUBPROCESS_TIMEOUT_SECONDS)
    if not acquired:
        raise VoicePADInferenceError("Voice anti-spoof inference is busy.")

    try:
        options: dict[str, Any] = {
            "capture_output": True,
            "check": False,
            "cwd": str(INFERENCE_SCRIPT.parent),
            "timeout": SUBPROCESS_TIMEOUT_SECONDS,
        }
        if input_bytes is None:
            options["stdin"] = subprocess.DEVNULL
        else:
            options["input"] = input_bytes
        try:
            process = subprocess.run(
                [_inference_python(), "-I", "-B", str(INFERENCE_SCRIPT), *arguments],
                **options,
            )
        except subprocess.TimeoutExpired as error:
            raise VoicePADInferenceError("Voice anti-spoof inference timed out.") from error
        except OSError as error:
            raise VoicePADInferenceError("Voice anti-spoof inference could not be started.") from error

        try:
            response = json.loads(process.stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise VoicePADInferenceError("Voice anti-spoof inference returned an invalid response.") from error
        if process.returncode != 0:
            raise VoicePADInferenceError("Voice anti-spoof inference failed.")
        return response
    finally:
        _PROCESS_SLOTS.release()


def run_voice_antispoof(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> dict[str, Any]:
    result = _run([], _payload(audio, sample_rate))
    return _validate_result(result)


async def run_voice_antispoof_async(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
) -> dict[str, Any]:
    return await asyncio.to_thread(run_voice_antispoof, audio, sample_rate)


def check_voice_antispoof_ready(*, refresh: bool = False) -> bool:
    global _READY_STATE
    with _READY_LOCK:
        if _READY_STATE is not None and not refresh:
            return _READY_STATE
        try:
            result = _run(["--health"])
            _READY_STATE = (
                isinstance(result, dict)
                and result.get("ready") is True
                and result.get("model_key") == MODEL_KEY
            )
            if not _READY_STATE:
                logger.error("Voice anti-spoof readiness check returned invalid model metadata.")
        except VoicePADInferenceError:
            logger.warning("Voice anti-spoof model readiness check failed.")
            _READY_STATE = False
        return _READY_STATE
