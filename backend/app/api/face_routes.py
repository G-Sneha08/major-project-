import base64
import binascii
import os
import json
import secrets
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, List, Optional
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import inspect as sa_inspect, update
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.user import User, BiometricTemplate, AuthLog, FaceChallenge
from app.schemas.user import (
    UserCreate,
    UserResponse,
    EnrollmentResponse,
    VerificationResponse,
    AuthLogResponse,
    StageStatus,
    FaceChallengeResponse,
)
from app.core.face_engine import (
    ActiveChallengeError,
    FacePositioningError,
    MIN_CHALLENGE_FRAMES,
    face_engine,
)
from app.core.minifasnet_adapter import (
    MiniFASNetInferenceError,
    MODEL_KEY as MINIFASNET_MODEL_KEY,
    run_minifasnet_frames_async,
)
from app.core.rose_liveness_runner import (
    FRAME_COUNT,
    MAX_FRAME_BYTES,
    MAX_FRAME_TOTAL_BYTES,
    MAX_REQUEST_BYTES,
    MAX_VIDEO_BYTES,
    InvalidLivenessInput,
    LivenessInferenceError,
    run_liveness_frames_async,
    run_liveness_video_async,
)
from app.core.request_limits import read_bounded_request_body, request_with_body
from app.core.similarity import evaluate_face_verification
from app.security.encryption import encrypt_embedding, decrypt_embedding
from app.config import settings
from app.core.auth import get_current_user, require_csrf, resolve_target_user_id
from app.core.passwords import hash_password

router = APIRouter(prefix="", tags=["Face Biometrics"])

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
FACE_CHALLENGE_TTL_SECONDS = 60
FACE_CHALLENGE_REQUIRED_FRAMES = 12
MAX_CHALLENGE_FRAMES = 20
MAX_CHALLENGE_FRAME_TOTAL_BYTES = MAX_FRAME_BYTES * MAX_CHALLENGE_FRAMES
HEAD_CHALLENGE_ACTIONS = ("turn_left", "turn_right", "nod")
ACTION_LABELS = {
    "blink": "blink naturally once",
    "turn_left": "turn your head slightly left",
    "turn_right": "turn your head slightly right",
    "nod": "nod your head gently",
}


def _utc_now_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _format_face_challenge_instructions(actions: list[str]) -> str:
    readable = [ACTION_LABELS.get(action, action) for action in actions]
    if len(readable) == 1:
        return f"Keep your face inside the circle and {readable[0]}."
    return f"Keep your face inside the circle: first {readable[0]}, then {readable[1]}."


def _generate_face_challenge_actions() -> list[str]:
    head_action = secrets.choice(HEAD_CHALLENGE_ACTIONS)
    if secrets.randbelow(2) == 0:
        return ["blink", head_action]
    return [head_action, "blink"]


def _require_face_challenge_table(db: Session) -> None:
    """Fail closed if the additive `face_challenges` migration has not been applied."""
    if not sa_inspect(db.get_bind()).has_table("face_challenges"):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "FACE_CHALLENGE_MIGRATION_REQUIRED",
                "message": (
                    "Active face challenge table ('face_challenges') is not present in this database. "
                    "Apply the additive migration or use an isolated development database."
                ),
                "stages": _face_stages(
                    positioning=_stage("NOT_STARTED", "Pending active challenge storage."),
                    active_challenge=_stage("ERROR", "Face challenge migration has not been applied."),
                    anti_spoofing=_stage("NOT_STARTED", "Blocked until active challenge storage is ready."),
                    identity_matching=_stage("NOT_STARTED", "Blocked before ArcFace identity processing."),
                    final_result=_stage("ERROR", "Database migration required for active face challenges."),
                ),
            },
        )


def _get_valid_face_challenge(
    db: Session,
    challenge_id: Optional[str],
    purpose: str,
    user_id: str,
) -> FaceChallenge:
    _require_face_challenge_table(db)
    if not challenge_id:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "FACE_CHALLENGE_REQUIRED",
                "message": "A fresh server-issued active face challenge is required.",
                "stages": _face_stages(
                    positioning=_stage("NOT_STARTED", "Pending active challenge."),
                    active_challenge=_stage("FAILED", "Missing active challenge ID."),
                    anti_spoofing=_stage("NOT_STARTED", "Blocked until active challenge passes."),
                    identity_matching=_stage("NOT_STARTED", "Blocked until active challenge passes."),
                    final_result=_stage("FAILED", "Active face challenge required."),
                ),
            },
        )
    challenge = db.query(FaceChallenge).filter(FaceChallenge.challenge_id == challenge_id).first()
    if not challenge or challenge.purpose != purpose:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "FACE_CHALLENGE_INVALID",
                "message": "Face challenge was not found or has the wrong purpose.",
                "stages": _face_stages(
                    positioning=_stage("NOT_STARTED", "Pending valid challenge."),
                    active_challenge=_stage("FAILED", "Invalid active face challenge."),
                    anti_spoofing=_stage("NOT_STARTED", "Blocked until active challenge passes."),
                    identity_matching=_stage("NOT_STARTED", "Blocked until active challenge passes."),
                    final_result=_stage("FAILED", "Invalid active face challenge."),
                ),
            },
        )
    if challenge.user_id != user_id:
        raise HTTPException(
            status_code=403,
            detail={
                "code": "FACE_CHALLENGE_FORBIDDEN",
                "message": "Face challenge belongs to a different authenticated account.",
                "stages": _face_stages(
                    positioning=_stage("NOT_STARTED", "Unauthorized challenge."),
                    active_challenge=_stage("FAILED", "Face challenge belongs to another account."),
                    anti_spoofing=_stage("NOT_STARTED", "Blocked."),
                    identity_matching=_stage("NOT_STARTED", "Blocked."),
                    final_result=_stage("FAILED", "Challenge ownership check failed."),
                ),
            },
        )
    if challenge.consumed_at is not None or challenge.expires_at <= _utc_now_naive():
        raise HTTPException(
            status_code=409,
            detail={
                "code": "FACE_CHALLENGE_EXPIRED_OR_USED",
                "message": "Face challenge expired or has already been used. Request a new challenge.",
                "stages": _face_stages(
                    positioning=_stage("NOT_STARTED", "Challenge expired or replayed."),
                    active_challenge=_stage("FAILED", "Face challenge expired or already used."),
                    anti_spoofing=_stage("NOT_STARTED", "Blocked until a fresh challenge is used."),
                    identity_matching=_stage("NOT_STARTED", "Blocked until a fresh challenge is used."),
                    final_result=_stage("FAILED", "Face challenge expired or already used."),
                ),
            },
        )
    return challenge


def _consume_face_challenge(db: Session, challenge_id: str, purpose: str, user_id: str) -> bool:
    now = _utc_now_naive()
    result = db.execute(
        update(FaceChallenge)
        .where(
            FaceChallenge.challenge_id == challenge_id,
            FaceChallenge.purpose == purpose,
            FaceChallenge.user_id == user_id,
            FaceChallenge.consumed_at.is_(None),
            FaceChallenge.expires_at > now,
        )
        .values(consumed_at=now)
    )
    return result.rowcount == 1


async def _read_bounded_request_body(request: Request) -> bytes:
    try:
        return await read_bounded_request_body(request, MAX_REQUEST_BYTES)
    except HTTPException as error:
        if error.status_code == 413:
            raise HTTPException(
                status_code=413,
                detail={"code": "ENROLLMENT_TOO_LARGE", "message": "Enrollment media exceeds the request size limit."},
            ) from error
        raise


def _request_with_body(request: Request, body: bytes) -> Request:
    return request_with_body(request, body)


def _decode_liveness_frames(encoded_frames: object) -> list[bytes]:
    if not isinstance(encoded_frames, list) or not (MIN_CHALLENGE_FRAMES <= len(encoded_frames) <= MAX_CHALLENGE_FRAMES):
        raise HTTPException(
            status_code=422,
            detail={
                "code": "LIVENESS_INPUT_REQUIRED",
                "message": f"Between {MIN_CHALLENGE_FRAMES} and {MAX_CHALLENGE_FRAMES} live frames are required for active liveness verification.",
            },
        )

    frames: list[bytes] = []
    total_bytes = 0
    for encoded_frame in encoded_frames:
        if not isinstance(encoded_frame, str):
            raise HTTPException(status_code=422, detail="Each liveness frame must be a base64 image.")
        if encoded_frame.startswith("data:"):
            header, separator, encoded_frame = encoded_frame.partition(",")
            if not separator or ";base64" not in header.lower():
                raise HTTPException(status_code=422, detail="Liveness frames must be base64-encoded images.")
        try:
            frame = base64.b64decode(encoded_frame, validate=True)
        except (binascii.Error, ValueError) as error:
            raise HTTPException(status_code=422, detail="A liveness frame is not valid base64.") from error
        if not frame or len(frame) > MAX_FRAME_BYTES:
            raise HTTPException(status_code=413, detail="A liveness frame is empty or exceeds the size limit.")
        total_bytes += len(frame)
        if total_bytes > MAX_CHALLENGE_FRAME_TOTAL_BYTES:
            raise HTTPException(status_code=413, detail="Combined liveness frames exceed the size limit.")
        frames.append(frame)
    return frames


def _liveness_fields(result: dict) -> dict:
    payload = {
        "liveness_score": float(result["liveness_score"]),
        "spoof_probability": float(result["spoof_probability"]),
        "liveness_threshold": float(result["threshold"]),
        "liveness_model_key": str(result["model_key"]),
        "liveness_prediction": str(result["predicted_class"]),
    }
    if "pad_comparison" in result:
        payload["pad_comparison"] = result["pad_comparison"]
    return payload


def _stage(state: str, message: str) -> dict[str, str]:
    return {"state": state, "message": message}


def _face_stages(
    *,
    positioning: dict[str, str],
    active_challenge: dict[str, str],
    anti_spoofing: dict[str, str],
    identity_matching: dict[str, str],
    final_result: dict[str, str],
) -> dict[str, dict[str, str]]:
    return {
        "positioning": positioning,
        "active_challenge": active_challenge,
        "anti_spoofing": anti_spoofing,
        "identity_matching": identity_matching,
        "final_result": final_result,
    }


def _decode_and_validate_frame_sequence(
    frame_bytes: list[bytes],
    required_actions: list[str],
    *,
    enforce_circle: bool = True,
) -> tuple[list[Any], list[dict[str, Any]], dict[str, Any], Any]:
    decoded_frames = []
    for index, raw in enumerate(frame_bytes):
        try:
            decoded_frames.append(face_engine.read_image_bytes(raw))
        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "INVALID_LIVENESS_INPUT",
                    "message": f"Liveness frame {index + 1} is invalid.",
                    "stages": _face_stages(
                        positioning=_stage("FAILED", f"Frame {index + 1} could not be decoded."),
                        active_challenge=_stage("NOT_STARTED", "Active challenge did not run."),
                        anti_spoofing=_stage("NOT_STARTED", "Passive anti-spoofing did not run."),
                        identity_matching=_stage("NOT_STARTED", "Face identity matching did not run."),
                        final_result=_stage("FAILED", "Invalid face capture frames."),
                    ),
                },
            ) from error

    validations = _validate_bgr_frames(decoded_frames, enforce_circle=enforce_circle)
    challenge_result = _validate_active_challenge_frames(decoded_frames, required_actions, validations)
    best_idx = int(challenge_result.get("best_frame_idx", len(decoded_frames) - 1))
    return decoded_frames, validations, challenge_result, decoded_frames[best_idx]


def _validate_bgr_frames(frames_bgr: list[Any], *, enforce_circle: bool = True) -> list[dict[str, Any]]:
    validations: list[dict[str, Any]] = []
    for idx, frame_img in enumerate(frames_bgr):
        try:
            validation = face_engine.validate_face_in_guide(
                frame_img,
                enforce_circle=(enforce_circle and idx == 0),
            )
            validations.append(validation)
        except FacePositioningError as error:
            stages = _face_stages(
                positioning=_stage("FAILED", error.message),
                active_challenge=_stage("NOT_STARTED", "Resolve face positioning and quality first."),
                anti_spoofing=_stage("NOT_STARTED", "Blocked before passive anti-spoofing."),
                identity_matching=_stage("NOT_STARTED", "Blocked before ArcFace identity processing."),
                final_result=_stage("FAILED", error.message),
            )
            raise HTTPException(
                status_code=422,
                detail={
                    "code": error.code,
                    "message": error.message,
                    "stages": stages,
                    **error.details,
                },
            ) from error
        except RuntimeError as error:
            stages = _face_stages(
                positioning=_stage("ERROR", str(error)),
                active_challenge=_stage("NOT_STARTED", "Active challenge did not run."),
                anti_spoofing=_stage("NOT_STARTED", "Passive anti-spoofing did not run."),
                identity_matching=_stage("NOT_STARTED", "Blocked before ArcFace identity processing."),
                final_result=_stage("ERROR", str(error)),
            )
            raise HTTPException(
                status_code=503,
                detail={"code": "FACE_DETECTOR_UNAVAILABLE", "message": str(error), "stages": stages},
            ) from error
    return validations


def _validate_active_challenge_frames(
    frames_bgr: list[Any],
    required_actions: list[str],
    validations: list[dict[str, Any]],
) -> dict[str, Any]:
    try:
        return face_engine.validate_active_face_challenge(
            frames_bgr,
            required_actions,
            frame_validations=validations,
        )
    except ActiveChallengeError as error:
        raise HTTPException(
            status_code=422,
            detail={
                "code": error.code,
                "message": error.message,
                "stages": _face_stages(
                    positioning=_stage("PASSED", "Face positioning validated."),
                    active_challenge=_stage("FAILED", error.message),
                    anti_spoofing=_stage("NOT_STARTED", "Blocked because active challenge failed."),
                    identity_matching=_stage("NOT_STARTED", "Blocked before ArcFace identity processing."),
                    final_result=_stage("FAILED", error.message),
                ),
                **error.details,
            },
        ) from error
    except FacePositioningError as error:
        raise HTTPException(
            status_code=422,
            detail={
                "code": error.code,
                "message": error.message,
                "stages": _face_stages(
                    positioning=_stage("FAILED", error.message),
                    active_challenge=_stage("NOT_STARTED", "Face positioning lost during capture."),
                    anti_spoofing=_stage("NOT_STARTED", "Blocked before passive anti-spoofing."),
                    identity_matching=_stage("NOT_STARTED", "Blocked before ArcFace identity processing."),
                    final_result=_stage("FAILED", error.message),
                ),
            },
        ) from error
    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "ACTIVE_CHALLENGE_UNAVAILABLE",
                "message": str(error),
                "stages": _face_stages(
                    positioning=_stage("PASSED", "Face positioning validated."),
                    active_challenge=_stage("ERROR", str(error)),
                    anti_spoofing=_stage("NOT_STARTED", "Blocked because active challenge failed."),
                    identity_matching=_stage("NOT_STARTED", "Blocked before ArcFace identity processing."),
                    final_result=_stage("ERROR", str(error)),
                ),
            },
        ) from error


def _reject_liveness(result: dict, *, include_metrics: bool = True) -> None:
    if result["is_live"]:
        return
    fields = _liveness_fields(result) if include_metrics else (
        {"pad_comparison": result["pad_comparison"]} if "pad_comparison" in result else {}
    )
    reason = str(result.get("rejection_reason") or "Passive face presentation attack detection rejected this input.")
    raise HTTPException(
        status_code=422,
        detail={
            "code": "LIVENESS_REJECTED",
            "message": reason,
            "stages": _face_stages(
                positioning=_stage("PASSED", "Face positioning validated."),
                active_challenge=_stage("PASSED", "Active liveness challenge verified."),
                anti_spoofing=_stage("FAILED", reason),
                identity_matching=_stage("NOT_STARTED", "Blocked because passive anti-spoofing failed."),
                final_result=_stage("FAILED", reason),
            ),
            **fields,
        },
    )


def _sample_five_indices(length: int) -> list[int]:
    if length <= FRAME_COUNT:
        return list(range(length))
    return [int(idx) for idx in np.linspace(0, length - 1, FRAME_COUNT, dtype=int)]


def _combine_passive_pad_results(rose_result: dict, mini_result: dict) -> dict[str, Any]:
    rose_live = bool(rose_result["is_live"])
    mini_live = bool(mini_result["is_live"])
    combined_live = rose_live and mini_live
    combined_spoof_prob = max(float(rose_result["spoof_probability"]), float(mini_result["spoof_probability"]))
    combined_live_score = min(float(rose_result["liveness_score"]), float(mini_result["liveness_score"]))

    reasons = []
    if not rose_live:
        reasons.append("ROSE-Youtu flagged spoof")
    if not mini_live:
        reasons.append("MiniFASNetV2 flagged presentation attack")
    rejection_reason = (
        f"Passive face anti-spoofing rejected this input ({'; '.join(reasons)})."
        if reasons
        else ""
    )

    return {
        "is_live": combined_live,
        "liveness_score": combined_live_score,
        "spoof_probability": combined_spoof_prob,
        "threshold": float(rose_result["threshold"]),
        "model_key": f"{rose_result['model_key']}+{MINIFASNET_MODEL_KEY}",
        "predicted_class": "genuine/live" if combined_live else "spoof/attack",
        "rejection_reason": rejection_reason,
        "pad_comparison": {
            "decision_rule": "consensus_both_live",
            "rose_youtu": {
                "model_key": str(rose_result["model_key"]),
                "is_live": rose_live,
                "liveness_score": round(float(rose_result["liveness_score"]), 4),
                "spoof_probability": round(float(rose_result["spoof_probability"]), 4),
                "threshold": float(rose_result["threshold"]),
                "predicted_class": str(rose_result["predicted_class"]),
            },
            "minifasnet_v2": {
                "model_key": str(mini_result["model_key"]),
                "is_live": mini_live,
                "liveness_score": round(float(mini_result["liveness_score"]), 4),
                "spoof_probability": round(float(mini_result["spoof_probability"]), 4),
                "threshold": float(mini_result["threshold"]),
                "predicted_class": str(mini_result["predicted_class"]),
                "predicted_class_index": int(mini_result.get("predicted_class_index", -1)),
            },
        },
    }


async def _run_frame_liveness(
    frame_bytes: list[bytes],
    frames_bgr: list[Any],
    validations: list[dict[str, Any]],
    *,
    include_metrics: bool = True,
) -> dict:
    sample_idx = _sample_five_indices(len(frame_bytes))
    sampled_bytes = [frame_bytes[i] for i in sample_idx]
    sampled_bgr = [frames_bgr[i] for i in sample_idx]
    sampled_boxes = [validations[i].get("bbox") for i in sample_idx]
    if any(box is None for box in sampled_boxes):
        raise HTTPException(
            status_code=503,
            detail={
                "code": "LIVENESS_UNAVAILABLE",
                "message": "Face bounding boxes are unavailable for MiniFASNetV2 passive PAD.",
                "stages": _face_stages(
                    positioning=_stage("PASSED", "Face positioning validated."),
                    active_challenge=_stage("PASSED", "Active liveness challenge verified."),
                    anti_spoofing=_stage("ERROR", "Face bounding box missing for MiniFASNetV2 PAD."),
                    identity_matching=_stage("NOT_STARTED", "Blocked because passive anti-spoofing is unavailable."),
                    final_result=_stage("ERROR", "Face passive anti-spoofing unavailable."),
                ),
            },
        )

    try:
        rose_result = await run_liveness_frames_async(sampled_bytes)
        mini_result = await run_minifasnet_frames_async(sampled_bgr, sampled_boxes)
    except InvalidLivenessInput as error:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "INVALID_LIVENESS_INPUT",
                "message": str(error),
                "stages": _face_stages(
                    positioning=_stage("PASSED", "Face positioning validated."),
                    active_challenge=_stage("PASSED", "Active liveness challenge verified."),
                    anti_spoofing=_stage("FAILED", str(error)),
                    identity_matching=_stage("NOT_STARTED", "Blocked because liveness input was invalid."),
                    final_result=_stage("FAILED", str(error)),
                ),
            },
        ) from error
    except (LivenessInferenceError, MiniFASNetInferenceError) as error:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "LIVENESS_UNAVAILABLE",
                "message": str(error),
                "stages": _face_stages(
                    positioning=_stage("PASSED", "Face positioning validated."),
                    active_challenge=_stage("PASSED", "Active liveness challenge verified."),
                    anti_spoofing=_stage("ERROR", str(error)),
                    identity_matching=_stage("NOT_STARTED", "Blocked because passive anti-spoofing is unavailable."),
                    final_result=_stage("ERROR", str(error)),
                ),
            },
        ) from error

    combined = _combine_passive_pad_results(rose_result, mini_result)
    _reject_liveness(combined, include_metrics=include_metrics)
    return combined


def _extract_video_challenge_frames(video_path: Path, count: int = FACE_CHALLENGE_REQUIRED_FRAMES) -> list[Any]:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < MIN_CHALLENGE_FRAMES:
        cap.release()
        return []
    indices = np.linspace(0, total - 1, min(count, total), dtype=int)
    frames = []
    for index in np.unique(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    return frames


async def _run_video_liveness(
    content: bytes,
    suffix: str,
    required_actions: list[str],
    *,
    include_metrics: bool = True,
) -> tuple[dict, Any, dict[str, Any]]:
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="rose-liveness-",
            suffix=suffix,
            dir=settings.UPLOAD_DIR,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(content)

        video_frames = _extract_video_challenge_frames(temp_path)
        if len(video_frames) < MIN_CHALLENGE_FRAMES:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "INVALID_LIVENESS_INPUT",
                    "message": f"Uploaded video must contain at least {MIN_CHALLENGE_FRAMES} decodable frames for active challenge verification.",
                    "stages": _face_stages(
                        positioning=_stage("FAILED", "Insufficient decodable video frames."),
                        active_challenge=_stage("NOT_STARTED", "Active challenge did not run."),
                        anti_spoofing=_stage("NOT_STARTED", "Passive anti-spoofing did not run."),
                        identity_matching=_stage("NOT_STARTED", "Face identity matching did not run."),
                        final_result=_stage("FAILED", "Insufficient decodable video frames."),
                    ),
                },
            )
        validations = _validate_bgr_frames(video_frames, enforce_circle=False)
        challenge_res = _validate_active_challenge_frames(video_frames, required_actions, validations)
        best_img = video_frames[int(challenge_res.get("best_frame_idx", len(video_frames) - 1))]

        sample_idx = _sample_five_indices(len(video_frames))
        sampled_bgr = [video_frames[i] for i in sample_idx]
        sampled_boxes = [validations[i].get("bbox") for i in sample_idx]
        if any(box is None for box in sampled_boxes):
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "LIVENESS_UNAVAILABLE",
                    "message": "Face bounding boxes are unavailable for MiniFASNetV2 passive PAD.",
                    "stages": _face_stages(
                        positioning=_stage("PASSED", "Single face detected in uploaded video."),
                        active_challenge=_stage("PASSED", "Active liveness challenge verified."),
                        anti_spoofing=_stage("ERROR", "Face bounding box missing for MiniFASNetV2 PAD."),
                        identity_matching=_stage("NOT_STARTED", "Blocked because passive anti-spoofing is unavailable."),
                        final_result=_stage("ERROR", "Passive anti-spoofing unavailable."),
                    ),
                },
            )

        try:
            rose_result = await run_liveness_video_async(temp_path)
            mini_result = await run_minifasnet_frames_async(sampled_bgr, sampled_boxes)
        except InvalidLivenessInput as error:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "INVALID_LIVENESS_INPUT",
                    "message": str(error),
                    "stages": _face_stages(
                        positioning=_stage("PASSED", "Single face detected in uploaded video."),
                        active_challenge=_stage("PASSED", "Active liveness challenge verified."),
                        anti_spoofing=_stage("FAILED", str(error)),
                        identity_matching=_stage("NOT_STARTED", "Blocked because video liveness input was invalid."),
                        final_result=_stage("FAILED", str(error)),
                    ),
                },
            ) from error
        except (LivenessInferenceError, MiniFASNetInferenceError) as error:
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "LIVENESS_UNAVAILABLE",
                    "message": str(error),
                    "stages": _face_stages(
                        positioning=_stage("PASSED", "Single face detected in uploaded video."),
                        active_challenge=_stage("PASSED", "Active liveness challenge verified."),
                        anti_spoofing=_stage("ERROR", str(error)),
                        identity_matching=_stage("NOT_STARTED", "Blocked because passive anti-spoofing is unavailable."),
                        final_result=_stage("ERROR", str(error)),
                    ),
                },
            ) from error
        combined = _combine_passive_pad_results(rose_result, mini_result)
        _reject_liveness(combined, include_metrics=include_metrics)
        return combined, best_img, challenge_res
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

@router.post("/users/register", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def register_user(user_in: UserCreate, db: Session = Depends(get_db)):
    """Register a new user identity in the system."""
    existing = db.query(User).filter(User.user_id == user_in.user_id).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"User with ID '{user_in.user_id}' already exists."
        )
    
    normalized_email = user_in.email.strip() if user_in.email else None
    if normalized_email == "":
        normalized_email = None

    if normalized_email:
        email_exists = db.query(User).filter(User.email == normalized_email).first()
        if email_exists:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Email '{normalized_email}' is already registered."
            )

    try:
            password_hash = hash_password(user_in.password)
    except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    user = User(
        user_id=user_in.user_id,
        full_name=user_in.full_name,
        email=normalized_email,
        password_hash=password_hash,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    
    return UserResponse(
        id=user.id,
        user_id=user.user_id,
        full_name=user.full_name,
        email=user.email,
        created_at=user.created_at,
        is_face_enrolled=False,
        is_voice_enrolled=False
    )

@router.get("/users", response_model=List[UserResponse])
def list_users(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return the authenticated user's profile and biometric enrollment status."""
    has_face = db.query(BiometricTemplate).filter(
        BiometricTemplate.user_id == current_user.user_id,
        BiometricTemplate.modality == "face"
    ).first() is not None

    has_voice = db.query(BiometricTemplate).filter(
        BiometricTemplate.user_id == current_user.user_id,
        BiometricTemplate.modality == "voice"
    ).first() is not None

    return [
        UserResponse(
            id=current_user.id,
            user_id=current_user.user_id,
            full_name=current_user.full_name,
            email=current_user.email,
            created_at=current_user.created_at,
            is_face_enrolled=has_face,
            is_voice_enrolled=has_voice
        )
    ]

@router.get("/face/challenge", response_model=FaceChallengeResponse)
def get_face_challenge(
    purpose: str = "verification",
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Generate a fresh, randomized active face liveness challenge (blink + head turn/nod)
    bound to the authenticated user with a short validity window.
    """
    if purpose not in {"verification", "enrollment"}:
        raise HTTPException(status_code=400, detail="Challenge purpose must be verification or enrollment.")

    _require_face_challenge_table(db)
    now = _utc_now_naive()
    db.query(FaceChallenge).filter(FaceChallenge.expires_at <= now).delete(synchronize_session=False)
    challenge_id = str(uuid.uuid4())
    actions = _generate_face_challenge_actions()
    expires_at = now + timedelta(seconds=FACE_CHALLENGE_TTL_SECONDS)
    db.add(
        FaceChallenge(
            challenge_id=challenge_id,
            user_id=current_user.user_id,
            purpose=purpose,
            actions_json=json.dumps(actions),
            expires_at=expires_at,
        )
    )
    db.commit()
    return FaceChallengeResponse(
        challenge_id=challenge_id,
        actions=actions,
        instructions=_format_face_challenge_instructions(actions),
        purpose=purpose,
        expires_in_seconds=FACE_CHALLENGE_TTL_SECONDS,
        required_frames=FACE_CHALLENGE_REQUIRED_FRAMES,
    )


@router.post("/face/check-position")
async def check_face_position(
    request: Request,
    current_user: User = Depends(require_csrf),
):
    """
    Validate live circular face positioning and image quality without running ArcFace matching
    or writing biometric templates/audit logs.
    """
    content_type = request.headers.get("content-type", "")
    raw_body = await read_bounded_request_body(request, MAX_FRAME_BYTES * 2)
    frame_bytes: bytes | None = None
    form = None
    try:
        if "application/json" in content_type:
            try:
                body = json.loads(raw_body)
            except json.JSONDecodeError as error:
                raise HTTPException(status_code=400, detail="Invalid JSON positioning request.") from error
            if not isinstance(body, dict) or not isinstance(body.get("image_base64"), str):
                raise HTTPException(status_code=422, detail="An image_base64 frame is required.")
            encoded = body["image_base64"]
            if encoded.startswith("data:"):
                header, sep, encoded = encoded.partition(",")
                if not sep or ";base64" not in header.lower():
                    raise HTTPException(status_code=422, detail="Image frame must be base64-encoded.")
            try:
                frame_bytes = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as error:
                raise HTTPException(status_code=422, detail="Image frame is not valid base64.") from error
        else:
            form = await _request_with_body(request, raw_body).form()
            upload = form.get("file")
            if upload is None or not callable(getattr(upload, "read", None)):
                raise HTTPException(status_code=422, detail="An uploaded image frame is required.")
            frame_bytes = await upload.read(MAX_FRAME_BYTES + 1)
    finally:
        if form is not None:
            await form.close()

    if not frame_bytes or len(frame_bytes) > MAX_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="Preview frame is empty or exceeds size limit.")

    try:
        img = face_engine.read_image_bytes(frame_bytes)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    try:
        result = face_engine.validate_face_in_guide(img, enforce_circle=True)
        return {
            **{k: v for k, v in result.items() if k != "kps"},
            "user_id": current_user.user_id,
            "stages": {
                "positioning": _stage(
                    "PASSED",
                    f"{result['message']} (Quality {result['quality_score'] * 100:.0f}%)",
                ),
            },
        }
    except FacePositioningError as error:
        return {
            "valid": False,
            "code": error.code,
            "message": error.message,
            "user_id": current_user.user_id,
            **error.details,
            "stages": {
                "positioning": _stage("FAILED", error.message),
            },
        }
    except RuntimeError as error:
        raise HTTPException(
            status_code=503,
            detail={"code": "FACE_DETECTOR_UNAVAILABLE", "message": str(error)},
        ) from error


@router.post("/face/enroll", response_model=EnrollmentResponse)
async def enroll_face(
    request: Request,
    current_user: User = Depends(require_csrf),
    db: Session = Depends(get_db)
):
    """
    Verify active randomized face challenge and dual passive PAD (ROSE-Youtu + MiniFASNetV2)
    before extracting and encrypting a face template.
    """
    content_type = request.headers.get("content-type", "")
    target_user_id = None
    source_filename = None
    img = None
    liveness_result = None
    challenge_result = None
    challenge_actions: list[str] = []
    form = None

    raw_body = await _read_bounded_request_body(request)
    try:
        if "application/json" in content_type:
            try:
                body = json.loads(raw_body)
            except json.JSONDecodeError as error:
                raise HTTPException(status_code=400, detail="Invalid JSON enrollment request.") from error
            if not isinstance(body, dict):
                raise HTTPException(status_code=400, detail="Invalid JSON enrollment request.")
            target_user_id = resolve_target_user_id(body.get("user_id"), current_user)
            challenge_id = body.get("challenge_id")
            challenge = _get_valid_face_challenge(db, challenge_id, "enrollment", target_user_id)
            challenge_actions = json.loads(challenge.actions_json)
            if not _consume_face_challenge(db, challenge.challenge_id, "enrollment", target_user_id):
                db.rollback()
                raise HTTPException(status_code=409, detail="Face challenge expired or has already been used.")
            db.commit()

            if "image_base64" in body and "liveness_frames" not in body:
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "LIVENESS_INPUT_REQUIRED",
                        "message": f"At least {MIN_CHALLENGE_FRAMES} sequential live frames are required for face enrollment.",
                    },
                )
            frame_bytes = _decode_liveness_frames(body.get("liveness_frames"))
            frames_bgr, validations, challenge_result, img = _decode_and_validate_frame_sequence(
                frame_bytes, challenge_actions, enforce_circle=True
            )
            liveness_result = await _run_frame_liveness(frame_bytes, frames_bgr, validations)
            source_filename = "webcam_capture.jpg"
        else:
            form = await _request_with_body(request, raw_body).form()
            target_user_id = resolve_target_user_id(form.get("user_id"), current_user)
            challenge_id = form.get("challenge_id")
            challenge = _get_valid_face_challenge(db, challenge_id, "enrollment", target_user_id)
            challenge_actions = json.loads(challenge.actions_json)
            if not _consume_face_challenge(db, challenge.challenge_id, "enrollment", target_user_id):
                db.rollback()
                raise HTTPException(status_code=409, detail="Face challenge expired or has already been used.")
            db.commit()

            uploaded_file = form.get("file")
            frame_uploads = form.getlist("liveness_frames")

            if uploaded_file is not None and frame_uploads:
                raise HTTPException(
                    status_code=422,
                    detail={"code": "AMBIGUOUS_LIVENESS_INPUT", "message": "Send either a video file or live challenge frames."},
                )
            if uploaded_file is not None:
                original_name = str(getattr(uploaded_file, "filename", "") or "")
                suffix = Path(original_name.replace("\\", "/")).suffix.lower()
                if suffix not in VIDEO_EXTENSIONS:
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "code": "LIVENESS_INPUT_REQUIRED",
                            "message": f"A video with at least {MIN_CHALLENGE_FRAMES} decodable frames or live webcam frames is required.",
                        },
                    )
                content = await uploaded_file.read(MAX_VIDEO_BYTES + 1)
                if not content or len(content) > MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail="Video is empty or exceeds the size limit.")
                liveness_result, img, challenge_result = await _run_video_liveness(content, suffix, challenge_actions)
                source_filename = Path(original_name.replace("\\", "/")).name[:255] or f"enrollment{suffix}"
            else:
                if not (MIN_CHALLENGE_FRAMES <= len(frame_uploads) <= MAX_CHALLENGE_FRAMES):
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "code": "LIVENESS_INPUT_REQUIRED",
                            "message": f"Between {MIN_CHALLENGE_FRAMES} and {MAX_CHALLENGE_FRAMES} live frames are required for face enrollment.",
                        },
                    )
                frame_bytes = []
                total_bytes = 0
                for upload in frame_uploads:
                    if not callable(getattr(upload, "read", None)):
                        raise HTTPException(
                            status_code=422,
                            detail={"code": "INVALID_LIVENESS_INPUT", "message": "Each liveness frame must be an uploaded image file."},
                        )
                    frame = await upload.read(MAX_FRAME_BYTES + 1)
                    if not frame or len(frame) > MAX_FRAME_BYTES:
                        raise HTTPException(status_code=413, detail="A liveness frame is empty or exceeds the size limit.")
                    total_bytes += len(frame)
                    if total_bytes > MAX_CHALLENGE_FRAME_TOTAL_BYTES:
                        raise HTTPException(status_code=413, detail="Combined liveness frames exceed the size limit.")
                    frame_bytes.append(frame)
                frames_bgr, validations, challenge_result, img = _decode_and_validate_frame_sequence(
                    frame_bytes, challenge_actions, enforce_circle=True
                )
                liveness_result = await _run_frame_liveness(frame_bytes, frames_bgr, validations)
                source_filename = "webcam_capture.jpg"

        user = db.query(User).filter(User.user_id == target_user_id).first()
        if not user:
            raise HTTPException(status_code=401, detail="Authenticated account no longer exists.")

        if img is None:
            raise HTTPException(status_code=422, detail="Could not read a valid enrollment frame.")

        try:
            embedding, quality_score, _ = face_engine.extract_face_embedding(img)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

        ciphertext, nonce_hex, tag_hex = encrypt_embedding(
            embedding,
            associated_data=target_user_id.encode("utf-8")
        )

        existing_template = db.query(BiometricTemplate).filter(
            BiometricTemplate.user_id == target_user_id,
            BiometricTemplate.modality == "face"
        ).first()

        now = datetime.now(timezone.utc).replace(tzinfo=None)
        if existing_template:
            existing_template.encrypted_embedding = ciphertext
            existing_template.iv_nonce = nonce_hex
            existing_template.auth_tag = tag_hex
            existing_template.quality_score = quality_score
            existing_template.source_filename = source_filename
            existing_template.updated_at = now
        else:
            new_template = BiometricTemplate(
                user_id=target_user_id,
                modality="face",
                encrypted_embedding=ciphertext,
                iv_nonce=nonce_hex,
                auth_tag=tag_hex,
                embedding_dim=len(embedding),
                quality_score=quality_score,
                source_filename=source_filename,
                created_at=now,
                updated_at=now
            )
            db.add(new_template)

        db.commit()

        return EnrollmentResponse(
            user_id=target_user_id,
            modality="face",
            status="ENROLLED",
            message="Face enrolled successfully after active challenge, passive PAD, and AES-256-GCM protection.",
            quality_score=quality_score,
            embedding_dim=len(embedding),
            created_at=now,
            **_liveness_fields(liveness_result),
            active_challenge={"actions": challenge_actions, "result": challenge_result},
            stages={
                key: StageStatus(**val)
                for key, val in _face_stages(
                    positioning=_stage("PASSED", f"Single face verified inside guide (quality {quality_score * 100:.1f}%)."),
                    active_challenge=_stage("PASSED", f"Active challenge passed ({', '.join(challenge_actions)})."),
                    anti_spoofing=_stage("PASSED", "ROSE-Youtu and MiniFASNetV2 passive PAD passed."),
                    identity_matching=_stage("PASSED", "ArcFace 512-d embedding extracted."),
                    final_result=_stage("PASSED", "Encrypted face template stored."),
                ).items()
            },
        )
    finally:
        if form is not None:
            await form.close()

@router.post("/face/verify", response_model=VerificationResponse)
async def verify_face(
    request: Request,
    current_user: User = Depends(require_csrf),
    db: Session = Depends(get_db)
):
    """
    Verify a face query against the user's enrolled template:
    1. Validate and atomically consume server-issued active challenge.
    2. Validate circular positioning and quality.
    3. Verify active randomized facial movements (blink / head-turn / nod).
    4. Verify passive dual-model PAD (ROSE-Youtu + MiniFASNetV2) failing closed.
    5. Extract ArcFace embedding and evaluate cosine similarity + risk decision.
    """
    content_type = request.headers.get("content-type", "")
    raw_body = await read_bounded_request_body(request, MAX_REQUEST_BYTES)
    target_user_id = None
    img = None
    liveness_result = None
    challenge_result = None
    challenge_actions: list[str] = []
    frame_bytes: list[bytes] | None = None
    form = None

    if "application/json" in content_type:
        try:
            body = json.loads(raw_body)
        except json.JSONDecodeError as error:
            raise HTTPException(status_code=400, detail="Invalid JSON verification request.") from error
        if not isinstance(body, dict):
            raise HTTPException(status_code=400, detail="Invalid JSON verification request.")
        target_user_id = resolve_target_user_id(body.get("user_id"), current_user)
        challenge_id = body.get("challenge_id")
        challenge = _get_valid_face_challenge(db, challenge_id, "verification", target_user_id)
        challenge_actions = json.loads(challenge.actions_json)
        if not _consume_face_challenge(db, challenge.challenge_id, "verification", target_user_id):
            db.rollback()
            raise HTTPException(status_code=409, detail="Face challenge expired or has already been used.")
        db.commit()

        if "image_base64" in body and "liveness_frames" not in body:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "LIVENESS_INPUT_REQUIRED",
                    "message": f"At least {MIN_CHALLENGE_FRAMES} sequential live frames are required for face verification.",
                },
            )
        frame_bytes = _decode_liveness_frames(body.get("liveness_frames"))
    else:
        form = await _request_with_body(request, raw_body).form()
        try:
            supplied_user_id = form.get("user_id")
            target_user_id = resolve_target_user_id(supplied_user_id, current_user)
            challenge_id = form.get("challenge_id")
            challenge = _get_valid_face_challenge(db, challenge_id, "verification", target_user_id)
            challenge_actions = json.loads(challenge.actions_json)
            if not _consume_face_challenge(db, challenge.challenge_id, "verification", target_user_id):
                db.rollback()
                raise HTTPException(status_code=409, detail="Face challenge expired or has already been used.")
            db.commit()

            uploaded_file = form.get("file")
            frame_uploads = form.getlist("liveness_frames")

            if uploaded_file is not None and frame_uploads:
                raise HTTPException(
                    status_code=422,
                    detail={"code": "AMBIGUOUS_LIVENESS_INPUT", "message": "Send either a video file or live challenge frames."},
                )
            if uploaded_file is not None:
                original_name = str(getattr(uploaded_file, "filename", "") or "")
                suffix = Path(original_name.replace("\\", "/")).suffix.lower()
                if suffix not in VIDEO_EXTENSIONS:
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "code": "LIVENESS_INPUT_REQUIRED",
                            "message": f"A video with at least {MIN_CHALLENGE_FRAMES} decodable frames or live webcam frames is required.",
                        },
                    )
                video_content = await uploaded_file.read(MAX_VIDEO_BYTES + 1)
                if not video_content or len(video_content) > MAX_VIDEO_BYTES:
                    raise HTTPException(status_code=413, detail="Video is empty or exceeds the size limit.")
                liveness_result, img, challenge_result = await _run_video_liveness(
                    video_content,
                    suffix,
                    challenge_actions,
                    include_metrics=True,
                )
                frame_bytes = None
            else:
                if not (MIN_CHALLENGE_FRAMES <= len(frame_uploads) <= MAX_CHALLENGE_FRAMES):
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "code": "LIVENESS_INPUT_REQUIRED",
                            "message": f"Between {MIN_CHALLENGE_FRAMES} and {MAX_CHALLENGE_FRAMES} live frames are required for face verification.",
                        },
                    )
                frame_bytes = []
                total_bytes = 0
                for upload in frame_uploads:
                    if not callable(getattr(upload, "read", None)):
                        raise HTTPException(
                            status_code=422,
                            detail={"code": "INVALID_LIVENESS_INPUT", "message": "Each liveness frame must be an uploaded image file."},
                        )
                    frame = await upload.read(MAX_FRAME_BYTES + 1)
                    if not frame or len(frame) > MAX_FRAME_BYTES:
                        raise HTTPException(status_code=413, detail="A liveness frame is empty or exceeds the size limit.")
                    total_bytes += len(frame)
                    if total_bytes > MAX_CHALLENGE_FRAME_TOTAL_BYTES:
                        raise HTTPException(status_code=413, detail="Combined liveness frames exceed the size limit.")
                    frame_bytes.append(frame)
        finally:
            await form.close()

    if frame_bytes is not None:
        frames_bgr, validations, challenge_result, img = _decode_and_validate_frame_sequence(
            frame_bytes, challenge_actions, enforce_circle=True
        )
        liveness_result = await _run_frame_liveness(
            frame_bytes, frames_bgr, validations, include_metrics=True
        )

    template = db.query(BiometricTemplate).filter(
        BiometricTemplate.user_id == target_user_id,
        BiometricTemplate.modality == "face"
    ).first()

    if not template:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No enrolled face template found for user '{target_user_id}'."
        )

    try:
        registered_emb = decrypt_embedding(
            template.encrypted_embedding,
            template.iv_nonce,
            template.auth_tag,
            associated_data=target_user_id.encode("utf-8")
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Template decryption / authentication failed: {e}"
        )

    if img is None:
        raise HTTPException(status_code=422, detail="Could not read valid liveness frame.")

    try:
        query_emb, query_quality, metadata = face_engine.extract_face_embedding(img)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # Evaluate cosine similarity and decision
    eval_result = evaluate_face_verification(
        query_emb=query_emb,
        template_emb=registered_emb,
        quality_score=query_quality,
        threshold=settings.FACE_SIMILARITY_THRESHOLD
    )

    log_details = {
        **metadata,
        "pad_comparison": liveness_result.get("pad_comparison") if liveness_result else None,
        "active_challenge": {"actions": challenge_actions, "result": challenge_result},
    }

    # Create audit record
    attempt_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    auth_log = AuthLog(
        attempt_id=attempt_id,
        user_id=target_user_id,
        modality="face",
        similarity_score=eval_result["similarity_score"],
        threshold=eval_result["threshold"],
        decision=eval_result["decision"],
        risk_level=eval_result["risk_level"],
        is_match=1 if eval_result["is_match"] else 0,
        quality_score=eval_result["quality_score"],
        details_json=json.dumps(log_details),
        created_at=now
    )
    db.add(auth_log)
    db.commit()

    identity_state = "PASSED" if eval_result["is_match"] else "FAILED"
    final_state = "PASSED" if eval_result["decision"] == "ACCEPT" else "FAILED"
    return VerificationResponse(
        attempt_id=attempt_id,
        user_id=target_user_id,
        modality="face",
        similarity_score=eval_result["similarity_score"],
        threshold=eval_result["threshold"],
        is_match=eval_result["is_match"],
        decision=eval_result["decision"],
        risk_level=eval_result["risk_level"],
        quality_score=eval_result["quality_score"],
        message=eval_result["message"],
        timestamp=now,
        liveness_status="PASS",
        pad_comparison=liveness_result.get("pad_comparison") if liveness_result else None,
        active_challenge={"actions": challenge_actions, "result": challenge_result},
        stages={
            key: StageStatus(**val)
            for key, val in _face_stages(
                positioning=_stage("PASSED", f"Single face verified inside guide (quality {eval_result['quality_score'] * 100:.1f}%)."),
                active_challenge=_stage("PASSED", f"Active challenge passed ({', '.join(challenge_actions)})."),
                anti_spoofing=_stage("PASSED", "ROSE-Youtu and MiniFASNetV2 passive PAD passed."),
                identity_matching=_stage(identity_state, eval_result["message"]),
                final_result=_stage(final_state, f"Final decision: {eval_result['decision']}."),
            ).items()
        },
    )

@router.get("/auth/logs", response_model=List[AuthLogResponse])
def get_auth_logs(
    limit: int = Query(default=50, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Retrieve recent authentication attempt logs for the authenticated user."""
    logs = (
        db.query(AuthLog)
        .filter(AuthLog.user_id == current_user.user_id)
        .order_by(AuthLog.created_at.desc())
        .limit(limit)
        .all()
    )
    return logs
