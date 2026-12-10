import base64
import binascii
import uuid
import json
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import update
import numpy as np

from app.database import get_db
from app.models.user import User, BiometricTemplate, AuthLog, VoiceChallenge
from app.schemas.user import StageStatus
from app.schemas.voice import (
    AudioQualityInfo,
    VoiceEnrollmentResponse,
    VoiceVerificationResponse,
    ChallengePhraseResponse
)
from app.core.voice_engine import AudioQualityError, voice_engine
from app.core.request_limits import read_bounded_request_body, request_with_body
from app.core.voice_antispoof_runner import (
    VoicePADInferenceError,
    VoicePADInputError,
    run_voice_antispoof_async,
)
from app.core.similarity import evaluate_voice_verification
from app.security.encryption import encrypt_embedding, decrypt_embedding
from app.config import settings
from app.core.auth import get_current_user, require_csrf, resolve_target_user_id

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/voice", tags=["Voice Biometrics"])
MAX_AUDIO_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_AUDIO_BASE64_CHARS = ((MAX_AUDIO_UPLOAD_BYTES + 2) // 3) * 4 + 256


def _utc_now_naive() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _get_valid_challenge(
    db: Session,
    challenge_id: Optional[str],
    purpose: str,
    user_id: Optional[str] = None,
) -> VoiceChallenge:
    if not challenge_id:
        raise HTTPException(status_code=400, detail="A fresh server-issued challenge is required.")
    challenge = db.query(VoiceChallenge).filter(VoiceChallenge.challenge_id == challenge_id).first()
    if not challenge or challenge.purpose != purpose:
        raise HTTPException(status_code=400, detail="Challenge was not found or has the wrong purpose.")
    if user_id is not None and challenge.user_id is not None and challenge.user_id != user_id:
        raise HTTPException(status_code=403, detail="Challenge belongs to a different authenticated account.")
    if user_id is not None and challenge.user_id is None:
        raise HTTPException(status_code=409, detail="Challenge predates account binding. Request a new phrase.")
    if challenge.consumed_at is not None or challenge.expires_at <= _utc_now_naive():
        raise HTTPException(status_code=409, detail="Challenge expired or has already been used. Request a new phrase.")
    return challenge


def _consume_challenge(db: Session, challenge_id: str, purpose: str, user_id: Optional[str] = None) -> bool:
    now = _utc_now_naive()
    result = db.execute(
        update(VoiceChallenge)
        .where(
            VoiceChallenge.challenge_id == challenge_id,
            VoiceChallenge.purpose == purpose,
            VoiceChallenge.consumed_at.is_(None),
            VoiceChallenge.expires_at > now,
        )
        .where(VoiceChallenge.user_id == user_id if user_id is not None else True)
        .values(consumed_at=now)
    )
    return result.rowcount == 1


async def _bounded_request(request: Request) -> Request:
    if not callable(getattr(request, "stream", None)):
        return request
    body = await read_bounded_request_body(request)
    return request_with_body(request, body)


async def _read_voice_form(request: Request):
    form = await request.form()
    file = form.get("file")
    content = None
    if file and callable(getattr(file, "read", None)):
        content = await file.read(MAX_AUDIO_UPLOAD_BYTES + 1)
    await form.close()
    if content is not None and len(content) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio upload exceeds the size limit.")
    return form, content


def _decode_bounded_base64_audio(audio_base64: str):
    if not isinstance(audio_base64, str):
        raise ValueError("Audio payload must be a base64 string.")
    encoded = audio_base64
    if "," in encoded:
        header, encoded = encoded.split(",", 1)
        if ";base64" not in header.lower():
            raise ValueError("Audio data URL must contain base64-encoded audio.")
    if len(encoded) > MAX_AUDIO_BASE64_CHARS:
        raise HTTPException(status_code=413, detail="Audio upload exceeds the size limit.")
    try:
        content = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError("Audio payload is not valid base64.") from error
    if len(content) > MAX_AUDIO_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio upload exceeds the size limit.")
    return voice_engine.decode_audio_payload(content)


def _vstage(state: str, message: str) -> dict[str, str]:
    return {"state": state, "message": message}


def _voice_stages(
    *,
    challenge_capture: dict[str, str],
    audio_quality: dict[str, str],
    anti_spoofing: dict[str, str],
    identity_matching: dict[str, str],
    challenge_verification: dict[str, str],
    final_result: dict[str, str],
) -> dict[str, dict[str, str]]:
    return {
        "challenge_capture": challenge_capture,
        "audio_quality": audio_quality,
        "anti_spoofing": anti_spoofing,
        "identity_matching": identity_matching,
        "challenge_verification": challenge_verification,
        "final_result": final_result,
    }


async def _run_voice_pad(audio_data: np.ndarray, sample_rate: int) -> dict:
    try:
        result = await run_voice_antispoof_async(audio_data, sample_rate)
    except VoicePADInputError as error:
        raise HTTPException(
            status_code=422,
            detail={"code": "INVALID_VOICE_PAD_INPUT", "message": str(error)},
        ) from error
    except VoicePADInferenceError as error:
        raise HTTPException(
            status_code=503,
            detail={"code": "VOICE_PAD_UNAVAILABLE", "message": str(error)},
        ) from error
    return result


@router.get("/challenge", response_model=ChallengePhraseResponse)
def get_challenge_phrase(
    purpose: str = "verification",
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Generate a fresh, unpredictable spoken challenge phrase for ATMCG challenge-response.
    Single-use challenge nonce bound to the authenticated account with short validity window.
    """
    if purpose not in {"verification", "enrollment"}:
        raise HTTPException(status_code=400, detail="Challenge purpose must be verification or enrollment.")
    db.query(VoiceChallenge).filter(VoiceChallenge.expires_at <= _utc_now_naive()).delete(synchronize_session=False)
    challenge = voice_engine.generate_random_challenge()
    expires_at = _utc_now_naive() + timedelta(seconds=60)
    db.add(VoiceChallenge(
        challenge_id=challenge["challenge_id"],
        phrase=challenge["challenge_phrase"],
        purpose=purpose,
        user_id=current_user.user_id,
        expires_at=expires_at
    ))
    db.commit()
    return ChallengePhraseResponse(**challenge, purpose=purpose)

@router.post("/enroll", response_model=VoiceEnrollmentResponse)
async def enroll_voice(
    request: Request,
    current_user: User = Depends(require_csrf),
    db: Session = Depends(get_db)
):
    """
    Enroll a user's voice template.
    Accepts either an uploaded audio/video file (multipart/form-data) or a base64 microphone audio (JSON).
    Preprocesses audio into 16 kHz mono, extracts a 192-d SpeechBrain ECAPA-TDNN speaker embedding,
    and encrypts it using AES-256-GCM prior to storage.
    """
    content_type = request.headers.get("content-type", "")
    request = await _bounded_request(request)
    supplied_user_id = None
    file = None
    file_content = None
    audio_base64 = None
    challenge_id = None

    if "application/json" in content_type:
        body = await request.json()
        supplied_user_id = body.get("user_id")
        audio_base64 = body.get("audio_base64")
        challenge_id = body.get("challenge_id")
    else:
        form, file_content = await _read_voice_form(request)
        supplied_user_id = form.get("user_id")
        file = form.get("file")
        challenge_id = form.get("challenge_id")
        if not file and "audio_base64" in form:
            audio_base64 = form.get("audio_base64")

    target_user_id = resolve_target_user_id(supplied_user_id, current_user)

    challenge = _get_valid_challenge(db, challenge_id, "enrollment", user_id=target_user_id)

    source_filename = "microphone_recording.wav"
    try:
        if file and hasattr(file, "read"):
            source_filename = getattr(file, "filename", "uploaded_voice.wav")
            audio_data, sr = voice_engine.decode_audio_payload(file_content or b"", source_filename)
        elif audio_base64:
            audio_data, sr = _decode_bounded_base64_audio(audio_base64)
            source_filename = "recorded_audio.webm"
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No voice sample provided. Please upload an audio file or record via microphone."
            )
    except ValueError as e:
        raise HTTPException(status_code=422, detail={
            "processing_status": "FAILURE",
            "audio_quality_status": "UNACCEPTABLE",
            "model_processing_status": "NOT_RUN",
            "message": str(e),
            "stages": _voice_stages(
                challenge_capture=_vstage("FAILED", str(e)),
                audio_quality=_vstage("NOT_STARTED", "Audio decoding failed."),
                anti_spoofing=_vstage("NOT_STARTED", "Stopped before voice anti-spoofing."),
                identity_matching=_vstage("NOT_STARTED", "Stopped before ECAPA-TDNN."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped before Whisper verification."),
                final_result=_vstage("FAILED", str(e)),
            ),
        })

    try:
        voice_engine.validate_audio_quality(audio_data, sr)
    except AudioQualityError as e:
        raise HTTPException(status_code=422, detail={
            "processing_status": "FAILURE",
            "audio_quality_status": "UNACCEPTABLE",
            "audio_quality": e.quality_details,
            "message": str(e),
            "stages": _voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("FAILED", str(e)),
                anti_spoofing=_vstage("NOT_STARTED", "Stopped before voice anti-spoofing."),
                identity_matching=_vstage("NOT_STARTED", "Stopped before ECAPA-TDNN."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped before Whisper verification."),
                final_result=_vstage("FAILED", str(e)),
            ),
        })
    except ValueError as e:
        _, quality_details = voice_engine.compute_audio_quality(audio_data, sr)
        quality_details["quality_status"] = "UNACCEPTABLE"
        quality_details["quality_message"] = str(e)
        raise HTTPException(status_code=422, detail={
            "processing_status": "FAILURE",
            "audio_quality_status": "UNACCEPTABLE",
            "audio_quality": quality_details,
            "message": str(e),
            "stages": _voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("FAILED", str(e)),
                anti_spoofing=_vstage("NOT_STARTED", "Stopped before voice anti-spoofing."),
                identity_matching=_vstage("NOT_STARTED", "Stopped before ECAPA-TDNN."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped before Whisper verification."),
                final_result=_vstage("FAILED", str(e)),
            ),
        })

    try:
        voice_pad_result = await _run_voice_pad(audio_data, sr)
    except HTTPException as error:
        is_err = error.status_code >= 500
        detail_msg = error.detail["message"] if isinstance(error.detail, dict) else str(error.detail)
        stages = _voice_stages(
            challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
            audio_quality=_vstage("PASSED", "Audio duration and acoustic quality validated."),
            anti_spoofing=_vstage("ERROR" if is_err else "FAILED", detail_msg),
            identity_matching=_vstage("NOT_STARTED", "Blocked because voice anti-spoofing did not pass."),
            challenge_verification=_vstage("NOT_STARTED", "Blocked because voice anti-spoofing did not pass."),
            final_result=_vstage("ERROR" if is_err else "FAILED", detail_msg),
        )
        detail = dict(error.detail) if isinstance(error.detail, dict) else {"message": detail_msg}
        detail["stages"] = stages
        raise HTTPException(status_code=error.status_code, detail=detail) from error
    if not voice_pad_result["is_genuine"]:
        msg = "Voice anti-spoof verification rejected this recording; no voice template was stored."
        raise HTTPException(status_code=422, detail={
            "code": "VOICE_SPOOF_REJECTED",
            "message": msg,
            "stages": _voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("PASSED", "Audio duration and acoustic quality validated."),
                anti_spoofing=_vstage("FAILED", msg),
                identity_matching=_vstage("NOT_STARTED", "Blocked before ECAPA-TDNN extraction."),
                challenge_verification=_vstage("NOT_STARTED", "Blocked before spoken challenge verification."),
                final_result=_vstage("FAILED", msg),
            ),
        })

    # Mark templates created by this genuine ECAPA path. Older rows may contain
    # development fallback vectors and must be re-enrolled rather than compared.
    source_filename = f"ecapa-tdnn-v1:{source_filename}"[:255]

    try:
        embedding, quality_score, quality_details = voice_engine.extract_voice_embedding(audio_data, sr)
    except AudioQualityError as e:
        raise HTTPException(status_code=422, detail={
            "processing_status": "FAILURE",
            "audio_quality_status": "UNACCEPTABLE",
            "audio_quality": e.quality_details,
            "message": str(e),
            "stages": _voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("FAILED", str(e)),
                anti_spoofing=_vstage("NOT_STARTED", "Stopped before voice anti-spoofing."),
                identity_matching=_vstage("NOT_STARTED", "Stopped before ECAPA-TDNN."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped before Whisper verification."),
                final_result=_vstage("FAILED", str(e)),
            ),
        })
    except ValueError as e:
        quality_score, quality_details = voice_engine.compute_audio_quality(audio_data, sr)
        quality_details["quality_status"] = "UNACCEPTABLE"
        quality_details["quality_message"] = str(e)
        raise HTTPException(status_code=422, detail={
            "processing_status": "FAILURE",
            "audio_quality_status": "UNACCEPTABLE",
            "audio_quality": quality_details,
            "message": str(e),
            "stages": _voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("FAILED", str(e)),
                anti_spoofing=_vstage("NOT_STARTED", "Stopped before voice anti-spoofing."),
                identity_matching=_vstage("NOT_STARTED", "Stopped before ECAPA-TDNN."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped before Whisper verification."),
                final_result=_vstage("FAILED", str(e)),
            ),
        })
    except Exception as e:
        msg = f"Voice feature extraction failed: {e}"
        raise HTTPException(status_code=503, detail={
            "processing_status": "FAILURE",
            "model_processing_status": "FAILURE",
            "message": msg,
            "stages": _voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("PASSED", "Audio duration and acoustic quality validated."),
                anti_spoofing=_vstage("PASSED", "Voice anti-spoofing passed."),
                identity_matching=_vstage("ERROR", msg),
                challenge_verification=_vstage("NOT_STARTED", "Stopped because ECAPA-TDNN extraction failed."),
                final_result=_vstage("ERROR", msg),
            ),
        })

    try:
        enrollment_transcription = voice_engine.transcribe_audio(audio_data, sr)
        enrollment_phrase_score, enrollment_phrase_match = voice_engine.verify_challenge_phrase(
            enrollment_transcription, challenge.phrase
        )
    except Exception as e:
        msg = f"Whisper enrollment phrase processing failed: {e}"
        raise HTTPException(status_code=503, detail={
            "processing_status": "FAILURE",
            "model_processing_status": "FAILURE",
            "audio_quality_status": "ACCEPTABLE",
            "message": msg,
            "stages": _voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("PASSED", "Audio quality passed."),
                anti_spoofing=_vstage("PASSED", "Voice anti-spoofing passed."),
                identity_matching=_vstage("PASSED", "ECAPA-TDNN 192-d embedding extracted."),
                challenge_verification=_vstage("ERROR", msg),
                final_result=_vstage("ERROR", msg),
            ),
        })

    if not enrollment_phrase_match:
        msg = "The recording did not match the displayed enrollment phrase. Please record it again."
        raise HTTPException(status_code=422, detail={
            "processing_status": "FAILURE",
            "model_processing_status": "SUCCESS",
            "audio_quality_status": "ACCEPTABLE",
            "phrase_result": "FAIL",
            "message": msg,
            "stages": _voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("PASSED", "Audio quality passed."),
                anti_spoofing=_vstage("PASSED", "Voice anti-spoofing passed."),
                identity_matching=_vstage("PASSED", "ECAPA-TDNN 192-d embedding extracted."),
                challenge_verification=_vstage("FAILED", msg),
                final_result=_vstage("FAILED", msg),
            ),
        })

    # Encrypt 192-d embedding with AES-256-GCM using target_user_id as authenticated associated data
    ciphertext, nonce_hex, tag_hex = encrypt_embedding(
        embedding,
        associated_data=target_user_id.encode("utf-8")
    )

    user = db.query(User).filter(User.user_id == target_user_id).first()
    if not user:
        raise HTTPException(status_code=401, detail="Authenticated account no longer exists.")

    existing_template = db.query(BiometricTemplate).filter(
        BiometricTemplate.user_id == target_user_id,
        BiometricTemplate.modality == "voice"
    ).first()

    now = _utc_now_naive()
    if existing_template:
        existing_template.encrypted_embedding = ciphertext
        existing_template.iv_nonce = nonce_hex
        existing_template.auth_tag = tag_hex
        existing_template.embedding_dim = len(embedding)
        existing_template.quality_score = quality_score
        existing_template.source_filename = source_filename
        existing_template.updated_at = now
    else:
        new_template = BiometricTemplate(
            user_id=target_user_id,
            modality="voice",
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

    if not _consume_challenge(db, challenge.challenge_id, "enrollment", user_id=target_user_id):
        db.rollback()
        raise HTTPException(status_code=409, detail="Enrollment challenge expired or has already been used. Request a new phrase.")
    db.commit()

    return VoiceEnrollmentResponse(
        user_id=target_user_id,
        modality="voice",
        status="ENROLLED",
        message="Voice enrolled successfully with AES-256-GCM privacy protection.",
        quality_score=quality_score,
        embedding_dim=len(embedding),
        audio_quality=AudioQualityInfo(**quality_details),
        audio_quality_status="ACCEPTABLE",
        processing_status="SUCCESS",
        model_processing_status="SUCCESS",
        phrase_result="PASS",
        voice_pad_status="PASS",
        created_at=now,
        stages={
            key: StageStatus(**val)
            for key, val in _voice_stages(
                challenge_capture=_vstage("PASSED", "User-bound enrollment challenge captured."),
                audio_quality=_vstage("PASSED", f"Audio quality {quality_score * 100:.1f}% passed."),
                anti_spoofing=_vstage("PASSED", "Voice anti-spoofing passed."),
                identity_matching=_vstage("PASSED", "ECAPA-TDNN 192-d embedding extracted."),
                challenge_verification=_vstage("PASSED", "Spoken enrollment phrase matched."),
                final_result=_vstage("PASSED", "Encrypted voice template stored."),
            ).items()
        },
    )

@router.post("/verify", response_model=VoiceVerificationResponse)
async def verify_voice(
    request: Request,
    current_user: User = Depends(require_csrf),
    db: Session = Depends(get_db)
):
    """Return separate speaker identity, phrase compliance, quality, and processing evidence."""
    content_type = request.headers.get("content-type", "")
    request = await _bounded_request(request)
    supplied_user_id = None
    file = None
    file_content = None
    audio_base64 = None
    challenge_id = None

    if "application/json" in content_type:
        body = await request.json()
        supplied_user_id = body.get("user_id")
        audio_base64 = body.get("audio_base64")
        challenge_id = body.get("challenge_id")
    else:
        form, file_content = await _read_voice_form(request)
        supplied_user_id = form.get("user_id")
        file = form.get("file")
        if not file and "audio_base64" in form:
            audio_base64 = form.get("audio_base64")
        challenge_id = form.get("challenge_id")

    target_user_id = resolve_target_user_id(supplied_user_id, current_user)

    try:
        challenge = _get_valid_challenge(db, challenge_id, "verification", user_id=target_user_id)
    except HTTPException:
        raise
    challenge_phrase = challenge.phrase

    if not _consume_challenge(db, challenge.challenge_id, "verification", user_id=target_user_id):
        db.rollback()
        raise HTTPException(status_code=409, detail="Challenge expired or has already been used. Request a new phrase.")
    db.commit()

    # 1. Retrieve registered voice template
    template = db.query(BiometricTemplate).filter(
        BiometricTemplate.user_id == target_user_id,
        BiometricTemplate.modality == "voice"
    ).first()

    if not template:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No enrolled voice template found for user '{target_user_id}'."
        )

    if not (template.source_filename or "").startswith("ecapa-tdnn-v1:"):
        raise HTTPException(
            status_code=409,
            detail="This voice template predates verified ECAPA-TDNN enrollment. Re-enroll this user's voice before verification."
        )

    # Decrypt and authenticate the enrolled template.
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
            detail=f"Voice template decryption / authentication failed: {e}"
        )
    if registered_emb.size != 192 or not np.all(np.isfinite(registered_emb)):
        raise HTTPException(status_code=500, detail="Stored voice template has an invalid embedding. Re-enroll this user.")

    # Decode and normalize query audio.
    try:
        if file and hasattr(file, "read"):
            source_filename = getattr(file, "filename", "query_voice.wav")
            audio_data, sr = voice_engine.decode_audio_payload(file_content or b"", source_filename)
        elif audio_base64:
            audio_data, sr = _decode_bounded_base64_audio(audio_base64)
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No query voice sample provided."
            )
    except ValueError as e:
        return _verification_failure(
            target_user_id,
            challenge_phrase,
            str(e),
            status_code=422,
            stages=_voice_stages(
                challenge_capture=_vstage("FAILED", str(e)),
                audio_quality=_vstage("NOT_STARTED", "Audio decoding failed."),
                anti_spoofing=_vstage("NOT_STARTED", "Stopped before voice anti-spoofing."),
                identity_matching=_vstage("NOT_STARTED", "Stopped before ECAPA-TDNN."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped before Whisper verification."),
                final_result=_vstage("FAILED", str(e)),
            ),
        )

    try:
        voice_engine.validate_audio_quality(audio_data, sr)
    except AudioQualityError as e:
        return _verification_failure(
            target_user_id,
            challenge_phrase,
            str(e),
            quality_details=e.quality_details,
            status_code=422,
            stages=_voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("FAILED", str(e)),
                anti_spoofing=_vstage("NOT_STARTED", "Stopped before voice anti-spoofing."),
                identity_matching=_vstage("NOT_STARTED", "Stopped before ECAPA-TDNN."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped before Whisper verification."),
                final_result=_vstage("FAILED", str(e)),
            ),
        )
    except ValueError as e:
        _, quality_details = voice_engine.compute_audio_quality(audio_data, sr)
        quality_details["quality_status"] = "UNACCEPTABLE"
        quality_details["quality_message"] = str(e)
        return _verification_failure(
            target_user_id,
            challenge_phrase,
            str(e),
            quality_details=quality_details,
            status_code=422,
            stages=_voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("FAILED", str(e)),
                anti_spoofing=_vstage("NOT_STARTED", "Stopped before voice anti-spoofing."),
                identity_matching=_vstage("NOT_STARTED", "Stopped before ECAPA-TDNN."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped before Whisper verification."),
                final_result=_vstage("FAILED", str(e)),
            ),
        )

    try:
        voice_pad_result = await _run_voice_pad(audio_data, sr)
    except HTTPException as error:
        is_err = error.status_code >= 500
        detail_msg = error.detail["message"] if isinstance(error.detail, dict) else str(error.detail)
        return _verification_failure(
            target_user_id,
            challenge_phrase,
            detail_msg,
            status_code=error.status_code,
            audio_quality_status="ACCEPTABLE",
            model_processing_status="FAILURE" if is_err else "NOT_RUN",
            voice_pad_status="UNAVAILABLE" if is_err else "INVALID_INPUT",
            stages=_voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("PASSED", "Audio duration and acoustic quality validated."),
                anti_spoofing=_vstage("ERROR" if is_err else "FAILED", detail_msg),
                identity_matching=_vstage("NOT_STARTED", "Blocked before ECAPA-TDNN matching."),
                challenge_verification=_vstage("NOT_STARTED", "Blocked before spoken challenge verification."),
                final_result=_vstage("ERROR" if is_err else "FAILED", detail_msg),
            ),
        )
    if not voice_pad_result["is_genuine"]:
        msg = "Voice anti-spoof verification rejected this recording."
        return _verification_failure(
            target_user_id,
            challenge_phrase,
            msg,
            status_code=422,
            audio_quality_status="ACCEPTABLE",
            model_processing_status="SUCCESS",
            voice_pad_status="REJECTED",
            stages=_voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("PASSED", "Audio duration and acoustic quality validated."),
                anti_spoofing=_vstage("FAILED", msg),
                identity_matching=_vstage("NOT_STARTED", "Blocked because voice anti-spoofing failed."),
                challenge_verification=_vstage("NOT_STARTED", "Blocked because voice anti-spoofing failed."),
                final_result=_vstage("FAILED", msg),
            ),
        )

    # Reject unusable audio before any speaker comparison. Never synthesize scores.
    try:
        query_emb, query_quality, quality_details = voice_engine.extract_voice_embedding(audio_data, sr)
    except AudioQualityError as e:
        return _verification_failure(
            target_user_id, challenge_phrase, str(e),
            quality_details=e.quality_details, status_code=422,
            voice_pad_status="PASS",
            stages=_voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("FAILED", str(e)),
                anti_spoofing=_vstage("PASSED", "Voice anti-spoofing passed."),
                identity_matching=_vstage("NOT_STARTED", "Stopped because audio quality check failed."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped because audio quality check failed."),
                final_result=_vstage("FAILED", str(e)),
            ),
        )
    except ValueError as e:
        _, quality_details = voice_engine.compute_audio_quality(audio_data, sr)
        quality_details["quality_status"] = "UNACCEPTABLE"
        quality_details["quality_message"] = str(e)
        return _verification_failure(
            target_user_id, challenge_phrase, str(e),
            quality_details=quality_details, status_code=422,
            voice_pad_status="PASS",
            stages=_voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("FAILED", str(e)),
                anti_spoofing=_vstage("PASSED", "Voice anti-spoofing passed."),
                identity_matching=_vstage("NOT_STARTED", "Stopped because audio quality check failed."),
                challenge_verification=_vstage("NOT_STARTED", "Stopped because audio quality check failed."),
                final_result=_vstage("FAILED", str(e)),
            ),
        )
    except Exception as e:
        msg = f"ECAPA-TDNN processing failed: {e}"
        return _verification_failure(
            target_user_id, challenge_phrase,
            msg, status_code=503,
            audio_quality_status="ACCEPTABLE",
            model_processing_status="FAILURE",
            voice_pad_status="PASS",
            stages=_voice_stages(
                challenge_capture=_vstage("PASSED", "Voice challenge and audio capture received."),
                audio_quality=_vstage("PASSED", "Audio quality passed."),
                anti_spoofing=_vstage("PASSED", "Voice anti-spoofing passed."),
                identity_matching=_vstage("ERROR", msg),
                challenge_verification=_vstage("NOT_STARTED", "Stopped because ECAPA-TDNN failed."),
                final_result=_vstage("ERROR", msg),
            ),
        )

    # Keep speaker identity evidence separate, but require both checks to pass.
    eval_result = evaluate_voice_verification(
        query_emb=query_emb,
        template_emb=registered_emb,
        quality_score=query_quality,
        threshold=settings.VOICE_SIMILARITY_THRESHOLD
    )

    transcription = None
    phrase_similarity = 0.0
    phrase_matched = False
    processing_status = "SUCCESS"
    processing_message = "ECAPA-TDNN and Whisper processing completed."
    try:
        transcription = voice_engine.transcribe_audio(audio_data, sr)
        phrase_similarity, phrase_matched = voice_engine.verify_challenge_phrase(
            transcription=transcription,
            expected_phrase=challenge_phrase
        )
    except Exception as e:
        logger.exception("Whisper challenge transcription failed")
        processing_status = "FAILURE"
        processing_message = f"Speaker identity was evaluated, but Whisper processing failed: {e}"

    speaker_match = bool(eval_result["is_match"])
    challenge_match = processing_status == "SUCCESS" and phrase_matched
    is_match = speaker_match and challenge_match
    decision = "MATCH" if is_match else "MISMATCH"
    if not speaker_match:
        message = eval_result["message"]
    elif processing_status != "SUCCESS":
        message = "Voice identity matched, but the challenge phrase could not be verified."
    elif not phrase_matched:
        message = "Voice identity matched, but the spoken challenge phrase did not match."
    else:
        message = eval_result["message"]

    # 7. Create audit log
    attempt_id = str(uuid.uuid4())
    now = _utc_now_naive()
    details_payload = {
        "audio_quality": quality_details,
        "phrase_similarity": phrase_similarity,
        "phrase_matched": phrase_matched,
        "speaker_identity": "MATCH" if speaker_match else "MISMATCH",
        "voice_pad_status": "PASS",
        "audio_quality_status": "ACCEPTABLE",
        "processing_status": processing_status,
    }

    auth_log = AuthLog(
        attempt_id=attempt_id,
        user_id=target_user_id,
        modality="voice",
        similarity_score=eval_result["similarity_score"],
        threshold=eval_result["threshold"],
        decision=decision,
        risk_level="LOW" if is_match else "HIGH",
        is_match=1 if is_match else 0,
        quality_score=eval_result["quality_score"],
        details_json=json.dumps(details_payload),
        created_at=now
    )
    db.add(auth_log)
    db.commit()

    return VoiceVerificationResponse(
        attempt_id=attempt_id,
        user_id=target_user_id,
        modality="voice",
        similarity_score=eval_result["similarity_score"],
        threshold=eval_result["threshold"],
        is_match=is_match,
        speaker_identity="MATCH" if speaker_match else "NO MATCH",
        quality_score=eval_result["quality_score"],
        audio_quality=AudioQualityInfo(**quality_details),
        audio_quality_status="ACCEPTABLE",
        phrase_result="PASS" if phrase_matched else "FAIL",
        voice_pad_status="PASS",
        processing_status=processing_status,
        processing_message=processing_message,
        model_processing_status="SUCCESS" if processing_status == "SUCCESS" else "FAILURE",
        phrase_similarity=phrase_similarity,
        phrase_matched=phrase_matched,
        decision=decision,
        message=message,
        timestamp=now,
        stages={
            key: StageStatus(**val)
            for key, val in _voice_stages(
                challenge_capture=_vstage("PASSED", "User-bound verification challenge captured."),
                audio_quality=_vstage("PASSED", f"Audio quality {eval_result['quality_score'] * 100:.1f}% passed."),
                anti_spoofing=_vstage("PASSED", "Voice anti-spoofing passed."),
                identity_matching=_vstage("PASSED" if speaker_match else "FAILED", eval_result["message"]),
                challenge_verification=_vstage(
                    "ERROR" if processing_status != "SUCCESS" else ("PASSED" if phrase_matched else "FAILED"),
                    processing_message if processing_status != "SUCCESS" else (
                        "Spoken challenge phrase matched." if phrase_matched else "Spoken challenge phrase did not match."
                    ),
                ),
                final_result=_vstage("PASSED" if is_match else "FAILED", message),
            ).items()
        },
    )


def _verification_failure(
    user_id: str,
    challenge_phrase: str,
    message: str,
    *,
    quality_details: Optional[dict] = None,
    status_code: int = 422,
    audio_quality_status: str = "UNACCEPTABLE",
    model_processing_status: str = "NOT_RUN",
    voice_pad_status: str = "NOT_EVALUATED",
    stages: Optional[dict] = None,
) -> JSONResponse:
    """Return structured failure evidence without inventing biometric scores."""
    timestamp = _utc_now_naive()
    details = quality_details
    return JSONResponse(
        status_code=status_code,
        content={
            "attempt_id": str(uuid.uuid4()),
            "user_id": user_id,
            "modality": "voice",
            "similarity_score": None,
            "threshold": settings.VOICE_SIMILARITY_THRESHOLD,
            "is_match": None,
            "speaker_identity": "NOT_EVALUATED",
            "quality_score": None,
            "audio_quality": details,
            "audio_quality_status": audio_quality_status,
            "phrase_result": "NOT_EVALUATED",
            "processing_status": "FAILURE",
            "processing_message": message,
            "model_processing_status": model_processing_status,
            "challenge_phrase": None,
            "transcription": None,
            "phrase_similarity": None,
            "phrase_matched": None,
            "voice_pad_status": voice_pad_status,
            "decision": "NOT_EVALUATED",
            "message": message,
            "timestamp": timestamp.isoformat(),
            "stages": stages,
        },
    )
