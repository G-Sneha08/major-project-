from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import os
from pathlib import Path
import subprocess
import threading
from typing import Any, Sequence


MODEL_KEY = "combined:test_fold_4"
FRAME_COUNT = 5
MAX_FRAME_BYTES = 2 * 1024 * 1024
MAX_FRAME_TOTAL_BYTES = MAX_FRAME_BYTES * FRAME_COUNT
MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_VIDEO_BYTES = 24 * 1024 * 1024
SUBPROCESS_TIMEOUT_SECONDS = 60
MAX_CONCURRENT_PROCESSES = 2

PROJECT_ROOT = Path(__file__).resolve().parents[3]
LIVENESS_ROOT = PROJECT_ROOT / "rose_youtu_liveness"
INFERENCE_SCRIPT = LIVENESS_ROOT / "infer.py"
LIVENESS_PYTHON = (
    PROJECT_ROOT / ".venv-liveness" / "Scripts" / "python.exe"
    if os.name == "nt"
    else PROJECT_ROOT / ".venv-liveness" / "bin" / "python"
)

_PROCESS_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT_PROCESSES)
_READY_STATE: bool | None = None
_READY_LOCK = threading.Lock()
logger = logging.getLogger(__name__)


class InvalidLivenessInput(Exception):
    """The supplied media cannot provide the required liveness frames."""


class LivenessInferenceError(Exception):
    """The isolated liveness inference process is unavailable or failed."""


def _validate_result(result: Any) -> dict[str, Any]:
    if not isinstance(result, dict):
        raise LivenessInferenceError("Liveness inference returned an invalid response.")
    if result.get("error_code") == "INVALID_LIVENESS_INPUT":
        raise InvalidLivenessInput("Liveness frames are invalid or incomplete.")
    if result.get("error_code") == "INVALID_MEDIA":
        raise InvalidLivenessInput("Video media could not be decoded.")

    required = ("is_live", "liveness_score", "spoof_probability", "threshold", "model_key", "predicted_class")
    if any(key not in result for key in required):
        raise LivenessInferenceError("Liveness inference response is incomplete.")
    if result["model_key"] != MODEL_KEY:
        raise LivenessInferenceError("Liveness inference used an unexpected model.")
    if result.get("frames_sampled") != FRAME_COUNT:
        raise InvalidLivenessInput(f"Exactly {FRAME_COUNT} decodable frames are required.")
    if type(result["is_live"]) is not bool:
        raise LivenessInferenceError("Liveness prediction has an invalid type.")
    for key in ("liveness_score", "spoof_probability", "threshold"):
        value = result[key]
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= float(value) <= 1:
            raise LivenessInferenceError("Liveness inference returned an invalid score.")
    expected_live = float(result["spoof_probability"]) < float(result["threshold"])
    expected_class = "genuine/live" if expected_live else "spoof/attack"
    if result["is_live"] is not expected_live or result["predicted_class"] != expected_class:
        raise LivenessInferenceError("Liveness inference returned inconsistent prediction fields.")
    if not math.isclose(
        float(result["liveness_score"]),
        1.0 - float(result["spoof_probability"]),
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        raise LivenessInferenceError("Liveness inference returned inconsistent probability fields.")
    return result


def _run_inference(arguments: Sequence[str], stdin_payload: bytes | None = None) -> dict[str, Any]:
    if not LIVENESS_PYTHON.is_file() or not INFERENCE_SCRIPT.is_file():
        raise LivenessInferenceError("The isolated liveness interpreter or inference script is missing.")

    command = [str(LIVENESS_PYTHON), "-I", "-B", str(INFERENCE_SCRIPT), *arguments]
    acquired = _PROCESS_SLOTS.acquire(timeout=SUBPROCESS_TIMEOUT_SECONDS)
    if not acquired:
        raise LivenessInferenceError("Liveness inference is busy; no enrollment was performed.")

    try:
        try:
            process_options = {
                "capture_output": True,
                "check": False,
                "cwd": str(LIVENESS_ROOT),
                "timeout": SUBPROCESS_TIMEOUT_SECONDS,
            }
            if stdin_payload is None:
                process_options["stdin"] = subprocess.DEVNULL
            else:
                process_options["input"] = stdin_payload
            process = subprocess.run(command, **process_options)
        except subprocess.TimeoutExpired as error:
            raise LivenessInferenceError("Liveness inference timed out; no enrollment was performed.") from error
        except OSError as error:
            raise LivenessInferenceError("Liveness inference could not be started.") from error

        try:
            response = json.loads(process.stdout.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise LivenessInferenceError("Liveness inference returned an invalid response.") from error

        if process.returncode != 0:
            try:
                _validate_result(response)
            except InvalidLivenessInput:
                raise
            except LivenessInferenceError:
                pass
            raise LivenessInferenceError("Liveness inference failed; no enrollment was performed.")
        return _validate_result(response)
    finally:
        _PROCESS_SLOTS.release()


def run_liveness_frames(frame_bytes: Sequence[bytes]) -> dict[str, Any]:
    if len(frame_bytes) != FRAME_COUNT:
        raise InvalidLivenessInput(f"Exactly {FRAME_COUNT} liveness frames are required.")
    if any(not isinstance(frame, bytes) or not frame or len(frame) > MAX_FRAME_BYTES for frame in frame_bytes):
        raise InvalidLivenessInput("A liveness frame is empty or exceeds the size limit.")
    if sum(map(len, frame_bytes)) > MAX_FRAME_TOTAL_BYTES:
        raise InvalidLivenessInput("Combined liveness frames exceed the size limit.")

    payload = json.dumps({
        "frames": [base64.b64encode(frame).decode("ascii") for frame in frame_bytes],
    }, separators=(",", ":")).encode("utf-8")
    if len(payload) > 16 * 1024 * 1024:
        raise InvalidLivenessInput("Encoded liveness frames exceed the size limit.")
    return _run_inference(["--frames-stdin", "--model-key", MODEL_KEY], payload)


def run_liveness_video(video_path: str | Path) -> dict[str, Any]:
    path = Path(video_path).resolve()
    if not path.is_file() or path.stat().st_size > MAX_VIDEO_BYTES:
        raise InvalidLivenessInput("Video is missing or exceeds the size limit.")
    return _run_inference([str(path), "--model-key", MODEL_KEY])


async def run_liveness_frames_async(frame_bytes: Sequence[bytes]) -> dict[str, Any]:
    return await asyncio.to_thread(run_liveness_frames, frame_bytes)


async def run_liveness_video_async(video_path: str | Path) -> dict[str, Any]:
    return await asyncio.to_thread(run_liveness_video, video_path)


def check_liveness_model_ready(*, refresh: bool = False) -> bool:
    global _READY_STATE
    with _READY_LOCK:
        if _READY_STATE is not None and not refresh:
            return _READY_STATE
        if not LIVENESS_PYTHON.is_file() or not INFERENCE_SCRIPT.is_file():
            _READY_STATE = False
            return False

        acquired = _PROCESS_SLOTS.acquire(timeout=SUBPROCESS_TIMEOUT_SECONDS)
        if not acquired:
            _READY_STATE = False
            return False
        try:
            process = subprocess.run(
                [
                    str(LIVENESS_PYTHON),
                    "-I",
                    "-B",
                    str(INFERENCE_SCRIPT),
                    "--check-model",
                    "--model-key",
                    MODEL_KEY,
                ],
                capture_output=True,
                check=False,
                cwd=str(LIVENESS_ROOT),
                timeout=SUBPROCESS_TIMEOUT_SECONDS,
                stdin=subprocess.DEVNULL,
            )
            response = json.loads(process.stdout.decode("utf-8"))
            _READY_STATE = (
                process.returncode == 0
                and isinstance(response, dict)
                and response.get("ready") is True
                and response.get("model_key") == MODEL_KEY
            )
            if not _READY_STATE:
                logger.warning("ROSE-Youtu model readiness check failed.")
        except (OSError, subprocess.TimeoutExpired, UnicodeDecodeError, json.JSONDecodeError):
            logger.warning("ROSE-Youtu model readiness check failed.")
            _READY_STATE = False
        finally:
            _PROCESS_SLOTS.release()
        return _READY_STATE
