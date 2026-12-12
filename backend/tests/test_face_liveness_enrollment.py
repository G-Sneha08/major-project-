import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import cv2
import httpx
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from datetime import timedelta

from app.core.auth import create_raw_tokens, hash_secret, utc_now
from app.core.face_engine import face_engine
from app.core.minifasnet_adapter import MiniFASNetInferenceError
from app.core.passwords import hash_password
from app.core.rose_liveness_runner import LivenessInferenceError
from app.database import Base, get_db
from app.main import app
from app.models.user import AccountSession, AuthLog, BiometricTemplate, FaceChallenge, User


class SyncASGIClient:
    def get(self, url, **kwargs):
        async def send_request():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.get(url, **kwargs)

        return asyncio.run(send_request())

    def post(self, url, **kwargs):
        async def send_request():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.post(url, **kwargs)

        return asyncio.run(send_request())


def _create_auth_context(session_factory, user_id):
    db = session_factory()
    try:
        user = db.query(User).filter_by(user_id=user_id).first()
        if user is None:
            user = User(
                user_id=user_id,
                full_name=f"Test {user_id}",
                password_hash=hash_password("StrongPassword123"),
            )
            db.add(user)
            db.flush()
        raw_session, raw_csrf = create_raw_tokens()
        db.add(AccountSession(
            session_token_hash=hash_secret(raw_session),
            csrf_token_hash=hash_secret(raw_csrf),
            user_id=user_id,
            expires_at=utc_now() + timedelta(minutes=30),
        ))
        db.commit()
        return {
            "cookies": {
                "biometric_session": raw_session,
                "biometric_csrf": raw_csrf,
            },
            "headers": {"X-CSRF-Token": raw_csrf},
        }
    finally:
        db.close()


def _jpeg_bytes():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", image)
    return encoded.tobytes()


def _liveness_result(is_live=True):
    spoof_probability = 0.12 if is_live else 0.88
    return {
        "is_live": is_live,
        "liveness_score": 1.0 - spoof_probability,
        "spoof_probability": spoof_probability,
        "threshold": 0.836511,
        "model_key": "combined:test_fold_4",
        "predicted_class": "genuine/live" if is_live else "spoof/attack",
        "frames_sampled": 5,
    }


def _minifasnet_result(is_live=True):
    live_prob = 0.88 if is_live else 0.02
    return {
        "model_key": "minifasnet_v2:2.7_80x80",
        "sha256": "TEST",
        "frames_sampled": 5,
        "class_probs": [0.10, live_prob, 1.0 - 0.10 - live_prob] if is_live else [0.02, live_prob, 0.96],
        "predicted_class_index": 1 if is_live else 2,
        "liveness_score": live_prob,
        "spoof_probability": 1.0 - live_prob,
        "threshold": 0.5,
        "predicted_class": "genuine/live" if is_live else "spoof/attack",
        "is_live": is_live,
    }


def _issue_face_challenge(client, auth, purpose="enrollment"):
    res = client.get("/api/v1/face/challenge", params={"purpose": purpose}, cookies=auth["cookies"])
    assert res.status_code == 200, res.text
    return res.json()["challenge_id"]


@pytest.fixture
def isolated_client():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    client = SyncASGIClient()
    with patch.object(
        face_engine,
        "validate_face_in_guide",
        return_value={
            "valid": True,
            "code": "POSITION_OK",
            "message": "Face is centered inside the circle with acceptable quality.",
            "face_count": 1,
            "quality_score": 0.91,
            "det_score": 0.95,
            "bbox": [20.0, 20.0, 140.0, 140.0],
        },
    ), patch.object(
        face_engine,
        "validate_active_face_challenge",
        return_value={
            "passed": True,
            "best_frame_idx": 0,
            "actions_verified": {"blink": {"passed": True}, "turn_left": {"passed": True}},
        },
    ):
        try:
            yield client, TestingSessionLocal
        finally:
            app.dependency_overrides.pop(get_db, None)
            test_engine.dispose()


def _five_frame_uploads(count=12):
    jpeg = _jpeg_bytes()
    return [
        ("liveness_frames", (f"frame-{index}.jpg", jpeg, "image/jpeg"))
        for index in range(count)
    ]


def _embedding_result():
    embedding = np.ones(512, dtype=np.float32)
    embedding /= np.linalg.norm(embedding)
    return embedding, 0.91, {"bbox": [0, 0, 100, 100], "det_score": 0.95}


def test_five_webcam_frames_pass_liveness_before_enrollment(isolated_client):
    client, session_factory = isolated_client
    auth = _create_auth_context(session_factory, "liveness_pass_user")
    challenge_id = _issue_face_challenge(client, auth, "enrollment")
    live_result = _liveness_result()

    async def verify_rose(frames):
        assert len(frames) == 5
        events.append("rose")
        return live_result

    async def verify_mini(frames, boxes):
        assert len(frames) == 5 and len(boxes) == 5
        events.append("minifasnet")
        return _minifasnet_result(is_live=True)

    def extract_embedding(image):
        assert image is not None
        events.append("arcface")
        return _embedding_result()

    events = []
    with patch(
        "app.api.face_routes.run_liveness_frames_async",
        new=AsyncMock(side_effect=verify_rose),
    ) as liveness, patch(
        "app.api.face_routes.run_minifasnet_frames_async",
        new=AsyncMock(side_effect=verify_mini),
    ) as mini_mock, patch.object(
        face_engine, "extract_face_embedding", side_effect=extract_embedding
    ) as extract:
        response = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": challenge_id},
            files=_five_frame_uploads(),
            **auth,
        )

    assert response.status_code == 200, response.text
    assert response.json()["user_id"] == "liveness_pass_user"
    assert "combined:test_fold_4" in response.json()["liveness_model_key"]
    assert "minifasnet_v2:2.7_80x80" in response.json()["liveness_model_key"]
    assert response.json()["liveness_prediction"] == "genuine/live"
    liveness.assert_awaited_once()
    mini_mock.assert_awaited_once()
    extract.assert_called_once()
    assert events == ["rose", "minifasnet", "arcface"]

    db = session_factory()
    try:
        assert db.query(User).filter_by(user_id="liveness_pass_user").one()
        assert db.query(BiometricTemplate).filter_by(user_id="liveness_pass_user", modality="face").one()
    finally:
        db.close()


def test_spoof_rejection_does_not_create_template(isolated_client):
    client, session_factory = isolated_client
    auth = _create_auth_context(session_factory, "liveness_spoof_user")
    challenge_id = _issue_face_challenge(client, auth, "enrollment")
    with patch(
        "app.api.face_routes.run_liveness_frames_async",
        new=AsyncMock(return_value=_liveness_result(is_live=False)),
    ), patch(
        "app.api.face_routes.run_minifasnet_frames_async",
        new=AsyncMock(return_value=_minifasnet_result(is_live=True)),
    ), patch.object(face_engine, "extract_face_embedding") as extract:
        response = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": challenge_id},
            files=_five_frame_uploads(),
            **auth,
        )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "LIVENESS_REJECTED"
    assert response.json()["detail"]["liveness_prediction"] == "spoof/attack"
    extract.assert_not_called()

    db = session_factory()
    try:
        assert db.query(BiometricTemplate).filter_by(user_id="liveness_spoof_user", modality="face").first() is None
    finally:
        db.close()


def test_spoof_rejection_does_not_overwrite_existing_template(isolated_client):
    client, session_factory = isolated_client
    auth = _create_auth_context(session_factory, "existing_face_user")
    challenge_id = _issue_face_challenge(client, auth, "enrollment")
    db = session_factory()
    db.add(BiometricTemplate(
        user_id="existing_face_user",
        modality="face",
        encrypted_embedding=b"existing-ciphertext",
        iv_nonce="existing-nonce",
        auth_tag="existing-tag",
        embedding_dim=512,
        quality_score=0.7,
        source_filename="existing.jpg",
    ))
    db.commit()
    db.close()

    with patch(
        "app.api.face_routes.run_liveness_frames_async",
        new=AsyncMock(return_value=_liveness_result(is_live=True)),
    ), patch(
        "app.api.face_routes.run_minifasnet_frames_async",
        new=AsyncMock(return_value=_minifasnet_result(is_live=False)),
    ):
        response = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": challenge_id},
            files=_five_frame_uploads(),
            **auth,
        )

    assert response.status_code == 422
    db = session_factory()
    try:
        template = db.query(BiometricTemplate).filter_by(
            user_id="existing_face_user", modality="face"
        ).one()
        assert template.encrypted_embedding == b"existing-ciphertext"
        assert template.iv_nonce == "existing-nonce"
        assert template.auth_tag == "existing-tag"
        assert template.source_filename == "existing.jpg"
    finally:
        db.close()


def test_missing_liveness_frames_reject_legacy_still_image(isolated_client):
    client, session_factory = isolated_client
    auth = _create_auth_context(session_factory, "legacy_still_user")
    challenge_id = _issue_face_challenge(client, auth, "enrollment")
    response = client.post(
        "/api/v1/face/enroll",
        data={"challenge_id": challenge_id},
        files={"file": ("face.jpg", _jpeg_bytes(), "image/jpeg")},
        **auth,
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "LIVENESS_INPUT_REQUIRED"
    db = session_factory()
    try:
        assert db.query(BiometricTemplate).filter_by(user_id="legacy_still_user", modality="face").first() is None
    finally:
        db.close()


def test_invalid_frame_count_rejects_without_inference_or_persistence(isolated_client):
    client, session_factory = isolated_client
    auth = _create_auth_context(session_factory, "invalid_liveness_user")
    challenge_id = _issue_face_challenge(client, auth, "enrollment")
    uploads = _five_frame_uploads(count=4)
    with patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock()) as liveness:
        response = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": challenge_id},
            files=uploads,
            **auth,
        )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "LIVENESS_INPUT_REQUIRED"
    liveness.assert_not_awaited()
    db = session_factory()
    try:
        assert db.query(BiometricTemplate).filter_by(user_id="invalid_liveness_user", modality="face").first() is None
    finally:
        db.close()


def test_undecodable_liveness_frame_rejects_without_persistence(isolated_client):
    client, session_factory = isolated_client
    auth = _create_auth_context(session_factory, "undecodable_frame_user")
    challenge_id = _issue_face_challenge(client, auth, "enrollment")
    with patch(
        "app.api.face_routes.run_liveness_frames_async",
        new=AsyncMock(return_value=_liveness_result()),
    ), patch.object(face_engine, "extract_face_embedding") as extract:
        response = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": challenge_id},
            files=[
                ("liveness_frames", (f"frame-{index}.jpg", b"not an image", "image/jpeg"))
                for index in range(12)
            ],
            **auth,
        )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "INVALID_LIVENESS_INPUT"
    extract.assert_not_called()
    db = session_factory()
    try:
        assert db.query(BiometricTemplate).filter_by(user_id="undecodable_frame_user", modality="face").first() is None
    finally:
        db.close()


def test_inference_failure_fails_closed_without_persistence(isolated_client):
    client, session_factory = isolated_client
    auth = _create_auth_context(session_factory, "inference_failure_user")
    challenge_id = _issue_face_challenge(client, auth, "enrollment")
    with patch(
        "app.api.face_routes.run_liveness_frames_async",
        new=AsyncMock(side_effect=LivenessInferenceError("model unavailable")),
    ), patch.object(face_engine, "extract_face_embedding") as extract:
        response = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": challenge_id},
            files=_five_frame_uploads(),
            **auth,
        )

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "LIVENESS_UNAVAILABLE"
    extract.assert_not_called()
    db = session_factory()
    try:
        assert db.query(BiometricTemplate).filter_by(user_id="inference_failure_user", modality="face").first() is None
    finally:
        db.close()


def test_video_upload_pass_cleans_temporary_media(isolated_client, tmp_path, monkeypatch):
    client, session_factory = isolated_client
    auth = _create_auth_context(session_factory, "video_liveness_user")
    challenge_id = _issue_face_challenge(client, auth, "enrollment")
    from app.config import settings

    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path))
    dummy_frames = [np.zeros((160, 160, 3), dtype=np.uint8) for _ in range(12)]
    with patch(
        "app.api.face_routes.run_liveness_video_async",
        new=AsyncMock(return_value=_liveness_result()),
    ) as liveness, patch(
        "app.api.face_routes.run_minifasnet_frames_async",
        new=AsyncMock(return_value=_minifasnet_result(is_live=True)),
    ) as mini_mock, patch(
        "app.api.face_routes._extract_video_challenge_frames",
        return_value=dummy_frames,
    ) as extract_frame, patch.object(
        face_engine, "extract_face_embedding", return_value=_embedding_result()
    ):
        response = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": challenge_id},
            files={"file": ("capture.mp4", b"bounded test video payload", "video/mp4")},
            **auth,
        )

    assert response.status_code == 200, response.text
    liveness.assert_awaited_once()
    mini_mock.assert_awaited_once()
    extract_frame.assert_called_once()
    assert list(tmp_path.iterdir()) == []
    db = session_factory()
    try:
        assert db.query(BiometricTemplate).filter_by(user_id="video_liveness_user", modality="face").one()
    finally:
        db.close()


def _add_existing_face_template(session_factory, user_id):
    auth = _create_auth_context(session_factory, user_id)
    db = session_factory()
    db.add(BiometricTemplate(
        user_id=user_id,
        modality="face",
        encrypted_embedding=b"existing-ciphertext",
        iv_nonce="existing-nonce",
        auth_tag="existing-tag",
        embedding_dim=512,
        quality_score=0.7,
        source_filename="existing.jpg",
    ))
    db.commit()
    db.close()
    return auth


def test_face_verification_requires_live_frames_before_arcface(isolated_client):
    client, session_factory = isolated_client
    auth = _add_existing_face_template(session_factory, "face_verify_user")
    challenge_id = _issue_face_challenge(client, auth, "verification")
    events = []

    async def verify_rose(frames):
        assert len(frames) == 5
        events.append("rose")
        return _liveness_result()

    async def verify_mini(frames, boxes):
        assert len(frames) == 5
        events.append("minifasnet")
        return _minifasnet_result(is_live=True)

    def extract_embedding(image):
        assert image is not None
        events.append("arcface")
        return _embedding_result()

    with patch(
        "app.api.face_routes.run_liveness_frames_async",
        new=AsyncMock(side_effect=verify_rose),
    ), patch(
        "app.api.face_routes.run_minifasnet_frames_async",
        new=AsyncMock(side_effect=verify_mini),
    ), patch(
        "app.api.face_routes.decrypt_embedding",
        return_value=_embedding_result()[0],
    ), patch.object(
        face_engine,
        "extract_face_embedding",
        side_effect=extract_embedding,
    ):
        response = client.post(
            "/api/v1/face/verify",
            data={"challenge_id": challenge_id},
            files=_five_frame_uploads(),
            **auth,
        )

    assert response.status_code == 200, response.text
    assert response.json()["liveness_status"] == "PASS"
    assert response.json()["decision"] == "ACCEPT"
    assert events == ["rose", "minifasnet", "arcface"]


def test_face_spoof_verification_rejects_before_arcface_and_preserves_template(isolated_client):
    client, session_factory = isolated_client
    auth = _add_existing_face_template(session_factory, "face_spoof_user")
    challenge_id = _issue_face_challenge(client, auth, "verification")
    # Simulate phone-photo scenario: ROSE-Youtu predicts LIVE (is_live=True),
    # while MiniFASNetV2 detects screen spoof (is_live=False).
    with patch(
        "app.api.face_routes.run_liveness_frames_async",
        new=AsyncMock(return_value=_liveness_result(is_live=True)),
    ), patch(
        "app.api.face_routes.run_minifasnet_frames_async",
        new=AsyncMock(return_value=_minifasnet_result(is_live=False)),
    ), patch.object(face_engine, "extract_face_embedding") as extract:
        response = client.post(
            "/api/v1/face/verify",
            data={"challenge_id": challenge_id},
            files=_five_frame_uploads(),
            **auth,
        )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "LIVENESS_REJECTED"
    assert response.json()["detail"]["pad_comparison"]["rose_youtu"]["is_live"] is True
    assert response.json()["detail"]["pad_comparison"]["minifasnet_v2"]["is_live"] is False
    extract.assert_not_called()
    db = session_factory()
    try:
        template = db.query(BiometricTemplate).filter_by(
            user_id="face_spoof_user",
            modality="face",
        ).one()
        assert template.encrypted_embedding == b"existing-ciphertext"
        assert db.query(AuthLog).filter_by(user_id="face_spoof_user").count() == 0
    finally:
        db.close()


def test_face_verification_rejects_still_image_and_missing_liveness_frames(isolated_client):
    client, session_factory = isolated_client
    auth = _create_auth_context(session_factory, "legacy_face_user")
    challenge_id = _issue_face_challenge(client, auth, "verification")
    response = client.post(
        "/api/v1/face/verify",
        data={"challenge_id": challenge_id},
        files={"file": ("face.jpg", _jpeg_bytes(), "image/jpeg")},
        **auth,
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "LIVENESS_INPUT_REQUIRED"


def test_face_verification_inference_failure_fails_closed(isolated_client):
    client, session_factory = isolated_client
    auth = _add_existing_face_template(session_factory, "face_pad_failure_user")
    challenge_id = _issue_face_challenge(client, auth, "verification")
    with patch(
        "app.api.face_routes.run_liveness_frames_async",
        new=AsyncMock(return_value=_liveness_result(is_live=True)),
    ), patch(
        "app.api.face_routes.run_minifasnet_frames_async",
        new=AsyncMock(side_effect=MiniFASNetInferenceError("weights unavailable")),
    ), patch.object(face_engine, "extract_face_embedding") as extract:
        response = client.post(
            "/api/v1/face/verify",
            data={"challenge_id": challenge_id},
            files=_five_frame_uploads(),
            **auth,
        )

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "LIVENESS_UNAVAILABLE"
    extract.assert_not_called()
