import asyncio
import base64
from datetime import timedelta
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

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.config import settings
from app.core.auth import utc_now
from app.core.face_engine import ActiveChallengeError, face_engine
from app.database import Base, get_db
from app.main import app
from app.models.user import AuthLog, BiometricTemplate, FaceChallenge
from app.security.encryption import decrypt_embedding


class SyncASGIClient:
    """In-process ASGI client that avoids triggering lifespan against the configured DB."""

    def request(self, method, url, **kwargs):
        async def send():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.request(method, url, **kwargs)

        return asyncio.run(send())

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)


@pytest.fixture(scope="module")
def isolated_env():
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
    try:
        yield client, TestingSessionLocal
    finally:
        app.dependency_overrides.pop(get_db, None)
        test_engine.dispose()


def _register_and_login(client, user_id: str, email: str | None = None, password: str = "StrongPassword123") -> dict:
    payload = {
        "user_id": user_id,
        "full_name": f"Subject {user_id}",
        "password": password,
    }
    if email:
        payload["email"] = email
    reg = client.post("/api/v1/users/register", json=payload)
    assert reg.status_code in (201, 400), reg.text
    login = client.post("/api/v1/auth/login", json={"user_id": user_id, "password": password})
    assert login.status_code == 200, login.text
    return {
        "cookies": {
            "biometric_session": login.cookies["biometric_session"],
            "biometric_csrf": login.cookies["biometric_csrf"],
        },
        "headers": {"X-CSRF-Token": login.json()["csrf_token"]},
    }


def _issue_face_challenge(client, auth: dict, purpose: str = "verification") -> dict:
    res = client.get("/api/v1/face/challenge", params={"purpose": purpose}, cookies=auth["cookies"])
    assert res.status_code == 200, res.text
    return res.json()


def _get_mock_face_embedding(seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    emb = rng.randn(512).astype(np.float32)
    return emb / np.linalg.norm(emb)


def _get_valid_test_jpeg() -> bytes:
    dummy = np.zeros((160, 160, 3), dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", dummy)
    return encoded.tobytes()


def _challenge_frame_uploads(count: int = 12):
    jpeg = _get_valid_test_jpeg()
    return [("liveness_frames", (f"frame-{idx}.jpg", jpeg, "image/jpeg")) for idx in range(count)]


def _centered_guide_result(quality: float = 0.92):
    return {
        "valid": True,
        "code": "POSITION_OK",
        "message": "Face is centered inside the circle with acceptable quality.",
        "face_count": 1,
        "quality_score": quality,
        "det_score": 0.95,
        "bbox": [20.0, 20.0, 140.0, 140.0],
    }


def _mock_rose_result(is_live: bool = True):
    spoof_p = 0.12 if is_live else 0.89
    return {
        "is_live": is_live,
        "liveness_score": 1.0 - spoof_p,
        "spoof_probability": spoof_p,
        "threshold": 0.836511,
        "model_key": "combined:test_fold_4",
        "predicted_class": "genuine/live" if is_live else "spoof/attack",
        "frames_sampled": 5,
    }


def _mock_minifasnet_result(is_live: bool = True):
    live_p = 0.91 if is_live else 0.01
    return {
        "model_key": "minifasnet_v2:2.7_80x80",
        "sha256": "VERIFIED",
        "frames_sampled": 5,
        "class_probs": [0.04, live_p, 0.05] if is_live else [0.01, live_p, 0.98],
        "predicted_class_index": 1 if is_live else 2,
        "liveness_score": live_p,
        "spoof_probability": 1.0 - live_p,
        "threshold": 0.5,
        "predicted_class": "genuine/live" if is_live else "spoof/attack",
        "is_live": is_live,
    }


def test_auth_and_csrf_enforced_on_face_endpoints(isolated_env):
    """Unauthenticated and missing/invalid-CSRF requests must be rejected."""
    client, _ = isolated_env
    assert client.get("/api/v1/face/challenge").status_code == 401
    assert client.post("/api/v1/face/check-position", json={"image_base64": "abc"}).status_code == 401
    assert client.post("/api/v1/face/enroll", files=_challenge_frame_uploads()).status_code == 401
    assert client.post("/api/v1/face/verify", files=_challenge_frame_uploads()).status_code == 401

    auth = _register_and_login(client, "test_subject_01", email="subj01@example.com")
    assert client.post(
        "/api/v1/face/enroll",
        data={"challenge_id": "ch-missing"},
        files=_challenge_frame_uploads(),
        cookies=auth["cookies"],
    ).status_code == 403
    assert client.post(
        "/api/v1/face/verify",
        data={"challenge_id": "ch-missing"},
        files=_challenge_frame_uploads(),
        cookies=auth["cookies"],
        headers={"X-CSRF-Token": "wrong-csrf"},
    ).status_code == 403


def test_face_positioning_endpoint_validates_guide(isolated_env):
    """Verify /face/check-position enforces circular guide and never invokes ArcFace."""
    client, _ = isolated_env
    auth = _register_and_login(client, "test_subject_01")
    b64 = "data:image/jpeg;base64," + base64.b64encode(_get_valid_test_jpeg()).decode("ascii")

    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=[]), \
            patch.object(face_engine, "extract_face_embedding") as extract_mock:
        bad = client.post("/api/v1/face/check-position", json={"image_base64": b64}, **auth)
    assert bad.status_code == 200
    assert bad.json()["valid"] is False
    assert bad.json()["code"] == "NO_FACE_DETECTED"
    assert bad.json()["stages"]["positioning"]["state"] == "FAILED"
    extract_mock.assert_not_called()

    with patch.object(face_engine, "validate_face_in_guide", return_value=_centered_guide_result()), \
            patch.object(face_engine, "extract_face_embedding") as extract_mock:
        good = client.post("/api/v1/face/check-position", json={"image_base64": b64}, **auth)
    assert good.status_code == 200
    assert good.json()["valid"] is True
    assert good.json()["stages"]["positioning"]["state"] == "PASSED"
    extract_mock.assert_not_called()


def test_face_enrollment_with_active_challenge_and_dual_pad(isolated_env):
    """Enroll Subject 01 via server-issued active challenge + dual passive PAD + AES-256-GCM."""
    client, SessionFactory = isolated_env
    auth = _register_and_login(client, "test_subject_01")
    challenge = _issue_face_challenge(client, auth, purpose="enrollment")
    assert len(challenge["actions"]) == 2
    assert challenge["required_frames"] == 12

    synthetic_emb = _get_mock_face_embedding(seed=101)
    with patch.object(face_engine, "validate_face_in_guide", return_value=_centered_guide_result(0.92)), \
            patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock(return_value=_mock_rose_result(True))), \
            patch("app.api.face_routes.run_minifasnet_frames_async", new=AsyncMock(return_value=_mock_minifasnet_result(True))), \
            patch.object(face_engine, "extract_face_embedding", return_value=(synthetic_emb, 0.92, {"bbox": [20, 20, 140, 140], "det_score": 0.95})):
        response = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": challenge["challenge_id"]},
            files=_challenge_frame_uploads(12),
            **auth,
        )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["status"] == "ENROLLED"
    assert data["user_id"] == "test_subject_01"
    assert data["embedding_dim"] == 512
    assert data["pad_comparison"]["rose_youtu"]["is_live"] is True
    assert data["pad_comparison"]["minifasnet_v2"]["is_live"] is True
    assert all(stage["state"] == "PASSED" for stage in data["stages"].values())

    db = SessionFactory()
    try:
        tmpl = db.query(BiometricTemplate).filter_by(user_id="test_subject_01", modality="face").one()
        assert len(tmpl.iv_nonce) == 24
        assert len(tmpl.auth_tag) == 32
        decrypted = decrypt_embedding(tmpl.encrypted_embedding, tmpl.iv_nonce, tmpl.auth_tag, associated_data=b"test_subject_01")
        assert len(decrypted) == 512
        assert abs(np.linalg.norm(decrypted) - 1.0) < 1e-4
        np.testing.assert_allclose(decrypted, synthetic_emb, atol=1e-5)
    finally:
        db.close()


def test_genuine_and_impostor_face_verification(isolated_env):
    """Verify genuine probe passes (ACCEPT) and impostor probe rejects (REJECT/STEP_UP)."""
    client, SessionFactory = isolated_env
    auth = _register_and_login(client, "test_subject_01")

    db = SessionFactory()
    try:
        tmpl = db.query(BiometricTemplate).filter_by(user_id="test_subject_01", modality="face").one()
        enrolled = decrypt_embedding(tmpl.encrypted_embedding, tmpl.iv_nonce, tmpl.auth_tag, associated_data=b"test_subject_01")
    finally:
        db.close()

    genuine_probe = enrolled + 0.05 * np.random.RandomState(1).randn(512).astype(np.float32)
    genuine_probe /= np.linalg.norm(genuine_probe)
    ch_gen = _issue_face_challenge(client, auth, purpose="verification")

    with patch.object(face_engine, "validate_face_in_guide", return_value=_centered_guide_result(0.91)), \
            patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock(return_value=_mock_rose_result(True))), \
            patch("app.api.face_routes.run_minifasnet_frames_async", new=AsyncMock(return_value=_mock_minifasnet_result(True))), \
            patch.object(face_engine, "extract_face_embedding", return_value=(genuine_probe, 0.91, {"bbox": [20, 20, 140, 140], "det_score": 0.94})):
        gen_res = client.post(
            "/api/v1/face/verify",
            data={"challenge_id": ch_gen["challenge_id"]},
            files=_challenge_frame_uploads(12),
            **auth,
        )

    assert gen_res.status_code == 200, gen_res.text
    g = gen_res.json()
    assert g["is_match"] is True
    assert g["decision"] == "ACCEPT"
    assert g["risk_level"] == "LOW"
    assert g["liveness_status"] == "PASS"
    assert g["similarity_score"] >= settings.FACE_SIMILARITY_THRESHOLD
    assert all(stage["state"] == "PASSED" for stage in g["stages"].values())

    impostor_emb = _get_mock_face_embedding(seed=999)
    ch_imp = _issue_face_challenge(client, auth, purpose="verification")
    with patch.object(face_engine, "validate_face_in_guide", return_value=_centered_guide_result(0.88)), \
            patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock(return_value=_mock_rose_result(True))), \
            patch("app.api.face_routes.run_minifasnet_frames_async", new=AsyncMock(return_value=_mock_minifasnet_result(True))), \
            patch.object(face_engine, "extract_face_embedding", return_value=(impostor_emb, 0.88, {"bbox": [20, 20, 140, 140], "det_score": 0.91})):
        imp_res = client.post(
            "/api/v1/face/verify",
            data={"challenge_id": ch_imp["challenge_id"]},
            files=_challenge_frame_uploads(12),
            **auth,
        )

    assert imp_res.status_code == 200, imp_res.text
    d = imp_res.json()
    assert d["is_match"] is False
    assert d["decision"] in ["REJECT", "STEP_UP"]
    assert d["similarity_score"] < settings.FACE_SIMILARITY_THRESHOLD
    assert d["stages"]["anti_spoofing"]["state"] == "PASSED"
    assert d["stages"]["identity_matching"]["state"] == "FAILED"
    assert d["stages"]["final_result"]["state"] == "FAILED"


def test_face_challenge_failures_and_spoof_blocking(isolated_env):
    """Verify missing/wrong-purpose/cross-user/expired/replayed challenges, static active check, and passive spoof reject before ArcFace."""
    client, SessionFactory = isolated_env
    alice = _register_and_login(client, "test_subject_01")
    bob = _register_and_login(client, "test_subject_02", email="subj02@example.com")

    # 1. Missing challenge_id -> 400
    missing = client.post("/api/v1/face/verify", files=_challenge_frame_uploads(12), **alice)
    assert missing.status_code == 400
    assert missing.json()["detail"]["code"] == "FACE_CHALLENGE_REQUIRED"

    # 2. Enrollment challenge used for verification -> 400 wrong purpose
    enroll_ch = _issue_face_challenge(client, alice, purpose="enrollment")
    wrong_purpose = client.post(
        "/api/v1/face/verify",
        data={"challenge_id": enroll_ch["challenge_id"]},
        files=_challenge_frame_uploads(12),
        **alice,
    )
    assert wrong_purpose.status_code == 400

    # 3. Cross-user hijack -> 403 and owner's challenge stays unconsumed
    verify_ch = _issue_face_challenge(client, alice, purpose="verification")
    hijack = client.post(
        "/api/v1/face/verify",
        data={"challenge_id": verify_ch["challenge_id"]},
        files=_challenge_frame_uploads(12),
        **bob,
    )
    assert hijack.status_code == 403

    # 4. Passive PAD spoof by MiniFASNetV2 rejects before ArcFace & consumes single-use challenge
    with patch.object(face_engine, "validate_face_in_guide", return_value=_centered_guide_result()), \
            patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock(return_value=_mock_rose_result(True))), \
            patch("app.api.face_routes.run_minifasnet_frames_async", new=AsyncMock(return_value=_mock_minifasnet_result(False))), \
            patch.object(face_engine, "extract_face_embedding") as arcface_mock:
        spoof = client.post(
            "/api/v1/face/verify",
            data={"challenge_id": verify_ch["challenge_id"]},
            files=_challenge_frame_uploads(12),
            **alice,
        )
    assert spoof.status_code == 422
    assert spoof.json()["detail"]["code"] == "LIVENESS_REJECTED"
    assert spoof.json()["detail"]["stages"]["anti_spoofing"]["state"] == "FAILED"
    assert spoof.json()["detail"]["stages"]["identity_matching"]["state"] == "NOT_STARTED"
    arcface_mock.assert_not_called()

    # 5. Replay of same challenge -> 409
    replay = client.post(
        "/api/v1/face/verify",
        data={"challenge_id": verify_ch["challenge_id"]},
        files=_challenge_frame_uploads(12),
        **alice,
    )
    assert replay.status_code == 409

    # 6. Static frame active-challenge rejection stops before passive PAD and ArcFace
    static_ch = _issue_face_challenge(client, alice, purpose="verification")
    with patch.object(face_engine, "validate_face_in_guide", return_value=_centered_guide_result()), \
            patch.object(face_engine, "validate_active_face_challenge", side_effect=ActiveChallengeError("CHALLENGE_STATIC_FRAMES", "Static frames rejected")), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock()) as pad_mock, \
            patch.object(face_engine, "extract_face_embedding") as arcface_mock:
        static_res = client.post(
            "/api/v1/face/verify",
            data={"challenge_id": static_ch["challenge_id"]},
            files=_challenge_frame_uploads(12),
            **alice,
        )
    assert static_res.status_code == 422
    assert static_res.json()["detail"]["code"] == "CHALLENGE_STATIC_FRAMES"
    assert static_res.json()["detail"]["stages"]["active_challenge"]["state"] == "FAILED"
    assert static_res.json()["detail"]["stages"]["anti_spoofing"]["state"] == "NOT_STARTED"
    pad_mock.assert_not_awaited()
    arcface_mock.assert_not_called()

    # 7. Expired challenge -> 409
    exp_ch = _issue_face_challenge(client, alice, purpose="verification")
    db = SessionFactory()
    try:
        row = db.query(FaceChallenge).filter_by(challenge_id=exp_ch["challenge_id"]).one()
        row.expires_at = utc_now() - timedelta(seconds=5)
        db.commit()
    finally:
        db.close()

    expired = client.post(
        "/api/v1/face/verify",
        data={"challenge_id": exp_ch["challenge_id"]},
        files=_challenge_frame_uploads(12),
        **alice,
    )
    assert expired.status_code == 409


def test_auth_audit_logs_and_json_base64_roundtrip(isolated_env):
    """Verify scoped /auth/logs and JSON base64 enrollment + verification with active challenge."""
    client, _ = isolated_env
    subj01 = _register_and_login(client, "test_subject_01")
    logs_res = client.get("/api/v1/auth/logs", cookies=subj01["cookies"])
    assert logs_res.status_code == 200
    logs = logs_res.json()
    assert len(logs) >= 2
    assert all(entry["user_id"] == "test_subject_01" for entry in logs)
    decisions = {entry["decision"] for entry in logs}
    assert "ACCEPT" in decisions
    assert "REJECT" in decisions or "STEP_UP" in decisions

    json_auth = _register_and_login(client, "test_json_user", email="json_user@example.com")
    synthetic_emb = _get_mock_face_embedding(seed=303)
    b64_str = "data:image/jpeg;base64," + base64.b64encode(_get_valid_test_jpeg()).decode()

    ch_enroll = _issue_face_challenge(client, json_auth, purpose="enrollment")
    with patch.object(face_engine, "validate_face_in_guide", return_value=_centered_guide_result(0.89)), \
            patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock(return_value=_mock_rose_result(True))), \
            patch("app.api.face_routes.run_minifasnet_frames_async", new=AsyncMock(return_value=_mock_minifasnet_result(True))), \
            patch.object(face_engine, "extract_face_embedding", return_value=(synthetic_emb, 0.89, {"bbox": [20, 20, 140, 140], "det_score": 0.93})):
        r_enroll = client.post(
            "/api/v1/face/enroll",
            json={"challenge_id": ch_enroll["challenge_id"], "liveness_frames": [b64_str] * 12},
            **json_auth,
        )
        assert r_enroll.status_code == 200, r_enroll.text
        assert r_enroll.json()["status"] == "ENROLLED"

        ch_verify = _issue_face_challenge(client, json_auth, purpose="verification")
        r_verify = client.post(
            "/api/v1/face/verify",
            json={"challenge_id": ch_verify["challenge_id"], "liveness_frames": [b64_str] * 12},
            **json_auth,
        )
        assert r_verify.status_code == 200, r_verify.text
        assert r_verify.json()["is_match"] is True
        assert r_verify.json()["decision"] == "ACCEPT"


if __name__ == "__main__":
    pytest.main(["-v", "-s", __file__])
