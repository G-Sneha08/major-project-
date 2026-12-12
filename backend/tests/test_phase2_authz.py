import asyncio
import base64
import io
import sys
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import cv2
import httpx
import numpy as np
import pytest
import soundfile as sf
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.auth import utc_now
from app.core.face_engine import face_engine
from app.core.voice_engine import voice_engine
from app.database import Base, get_db
from app.main import app
from app.models.user import AuthLog, BiometricTemplate, VoiceChallenge


class SyncASGIClient:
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


def _jpeg_bytes():
    image = np.zeros((160, 160, 3), dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", image)
    return encoded.tobytes()


def _five_frame_uploads():
    jpeg = _jpeg_bytes()
    return [
        ("liveness_frames", (f"frame-{index}.jpg", jpeg, "image/jpeg"))
        for index in range(12)
    ]


def _wav_bytes(duration_sec=2.0, sr=16000):
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
    bio = io.BytesIO()
    sf.write(bio, audio, sr, format="WAV", subtype="PCM_16")
    return bio.getvalue()


def _unit_emb(dim, seed=7):
    rng = np.random.RandomState(seed)
    vec = rng.randn(dim).astype(np.float32)
    return vec / np.linalg.norm(vec)


def _live_face_result():
    return {
        "is_live": True,
        "liveness_score": 0.91,
        "spoof_probability": 0.09,
        "threshold": 0.836511,
        "model_key": "combined:test_fold_4",
        "predicted_class": "genuine/live",
        "frames_sampled": 5,
    }


def _minifasnet_live_result():
    return {
        "model_key": "minifasnet_v2:2.7_80x80",
        "sha256": "TEST",
        "frames_sampled": 5,
        "class_probs": [0.05, 0.90, 0.05],
        "predicted_class_index": 1,
        "liveness_score": 0.90,
        "spoof_probability": 0.10,
        "threshold": 0.5,
        "predicted_class": "genuine/live",
        "is_live": True,
    }


def _voice_quality():
    return {
        "duration_sec": 2.0,
        "sample_rate": 16000,
        "snr_db": 24.0,
        "clipping_ratio": 0.0,
        "rms_energy": 0.08,
        "active_frame_ratio": 1.0,
        "quality_status": "ACCEPTABLE",
        "quality_message": "Audio quality is acceptable.",
    }


@pytest.fixture
def isolated_client():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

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
        engine.dispose()


def _register_and_login(client, user_id, password="StrongPassword123"):
    reg = client.post(
        "/api/v1/users/register",
        json={
            "user_id": user_id,
            "full_name": f"User {user_id}",
            "email": f"{user_id}@example.com",
            "password": password,
        },
    )
    assert reg.status_code == 201, reg.text
    login = client.post(
        "/api/v1/auth/login",
        json={"user_id": user_id, "password": password},
    )
    assert login.status_code == 200, login.text
    csrf_token = login.json()["csrf_token"]
    session_cookie = login.cookies["biometric_session"]
    csrf_cookie = login.cookies["biometric_csrf"]
    return {
        "cookies": {
            "biometric_session": session_cookie,
            "biometric_csrf": csrf_cookie,
        },
        "headers": {"X-CSRF-Token": csrf_token},
    }


def test_unauthenticated_biometric_and_data_routes_return_401(isolated_client):
    client, _ = isolated_client

    assert client.get("/api/v1/users").status_code == 401
    assert client.get("/api/v1/auth/logs").status_code == 401
    assert client.get("/api/v1/face/challenge").status_code == 401
    assert client.get("/api/v1/voice/challenge").status_code == 401
    assert client.post("/api/v1/face/enroll", files=_five_frame_uploads()).status_code == 401
    assert client.post("/api/v1/face/verify", files=_five_frame_uploads()).status_code == 401
    assert client.post(
        "/api/v1/voice/enroll",
        data={"challenge_id": "ch-1"},
        files={"file": ("enroll.wav", _wav_bytes(), "audio/wav")},
    ).status_code == 401
    assert client.post(
        "/api/v1/voice/verify",
        data={"challenge_id": "ch-1"},
        files={"file": ("verify.wav", _wav_bytes(), "audio/wav")},
    ).status_code == 401


def test_cookie_authenticated_biometric_posts_enforce_csrf_and_origin(isolated_client):
    client, _ = isolated_client
    auth = _register_and_login(client, "csrf_user")

    # Missing X-CSRF-Token header
    assert client.post(
        "/api/v1/face/enroll",
        files=_five_frame_uploads(),
        cookies=auth["cookies"],
    ).status_code == 403
    assert client.post(
        "/api/v1/face/verify",
        files=_five_frame_uploads(),
        cookies=auth["cookies"],
    ).status_code == 403
    assert client.post(
        "/api/v1/voice/enroll",
        data={"challenge_id": "ch-1"},
        files={"file": ("enroll.wav", _wav_bytes(), "audio/wav")},
        cookies=auth["cookies"],
    ).status_code == 403
    assert client.post(
        "/api/v1/voice/verify",
        data={"challenge_id": "ch-1"},
        files={"file": ("verify.wav", _wav_bytes(), "audio/wav")},
        cookies=auth["cookies"],
    ).status_code == 403

    # Mismatched CSRF token
    assert client.post(
        "/api/v1/face/enroll",
        files=_five_frame_uploads(),
        cookies=auth["cookies"],
        headers={"X-CSRF-Token": "wrong-token"},
    ).status_code == 403

    # Disallowed Origin header
    assert client.post(
        "/api/v1/face/enroll",
        files=_five_frame_uploads(),
        cookies=auth["cookies"],
        headers={**auth["headers"], "Origin": "https://evil.example"},
    ).status_code == 403


def test_face_routes_derive_user_id_and_reject_cross_user_impersonation(isolated_client):
    client, session_factory = isolated_client
    alice = _register_and_login(client, "alice")
    bob = _register_and_login(client, "bob")

    face_emb = _unit_emb(512, seed=11)
    alice_enroll_ch = client.get("/api/v1/face/challenge", params={"purpose": "enrollment"}, cookies=alice["cookies"])
    assert alice_enroll_ch.status_code == 200
    enroll_ch_id = alice_enroll_ch.json()["challenge_id"]

    with patch(
        "app.api.face_routes.run_liveness_frames_async",
        new=AsyncMock(return_value=_live_face_result()),
    ) as liveness_mock, patch(
        "app.api.face_routes.run_minifasnet_frames_async",
        new=AsyncMock(return_value=_minifasnet_live_result()),
    ), patch.object(
        face_engine,
        "validate_face_in_guide",
        return_value={
            "valid": True,
            "code": "POSITION_OK",
            "message": "Face is centered inside the circle with acceptable quality.",
            "face_count": 1,
            "quality_score": 0.92,
            "det_score": 0.95,
            "bbox": [20.0, 20.0, 140.0, 140.0],
        },
    ), patch.object(
        face_engine,
        "validate_active_face_challenge",
        return_value={"passed": True, "best_frame_idx": 0, "actions_verified": {}},
    ), patch.object(
        face_engine,
        "extract_face_embedding",
        return_value=(face_emb, 0.92, {"bbox": [0, 0, 100, 100]}),
    ):
        # Supplying another user's ID fails fast with 403 before running liveness
        spoofed_enroll = client.post(
            "/api/v1/face/enroll",
            data={"user_id": "bob", "challenge_id": enroll_ch_id},
            files=_five_frame_uploads(),
            **alice,
        )
        assert spoofed_enroll.status_code == 403
        liveness_mock.assert_not_awaited()

        # Bob cannot hijack Alice's face challenge -> 403 without consuming it
        bob_hijack = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": enroll_ch_id},
            files=_five_frame_uploads(),
            **bob,
        )
        assert bob_hijack.status_code == 403

        # Wrong purpose (verification with enrollment challenge) -> 400
        wrong_purpose = client.post(
            "/api/v1/face/verify",
            data={"challenge_id": enroll_ch_id},
            files=_five_frame_uploads(),
            **alice,
        )
        assert wrong_purpose.status_code == 400

        # Omitting user_id derives alice from the authenticated session
        alice_enroll = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": enroll_ch_id},
            files=_five_frame_uploads(),
            **alice,
        )
        assert alice_enroll.status_code == 200, alice_enroll.text
        assert alice_enroll.json()["user_id"] == "alice"

        # Single-use replay of face challenge fails with 409
        replay_enroll = client.post(
            "/api/v1/face/enroll",
            data={"challenge_id": enroll_ch_id},
            files=_five_frame_uploads(),
            **alice,
        )
        assert replay_enroll.status_code == 409

        # Verification challenge bound to Alice
        alice_verify_ch = client.get("/api/v1/face/challenge", params={"purpose": "verification"}, cookies=alice["cookies"])
        assert alice_verify_ch.status_code == 200
        verify_ch_id = alice_verify_ch.json()["challenge_id"]

        # JSON enrollment also rejects cross-user user_id
        b64_frame = "data:image/jpeg;base64," + base64.b64encode(_jpeg_bytes()).decode("ascii")
        bob_spoof_json = client.post(
            "/api/v1/face/verify",
            json={"user_id": "alice", "challenge_id": verify_ch_id, "liveness_frames": [b64_frame] * 12},
            **bob,
        )
        assert bob_spoof_json.status_code == 403

        # Bob cannot verify against Alice's template via multipart user_id either
        bob_spoof_form = client.post(
            "/api/v1/face/verify",
            data={"user_id": "alice", "challenge_id": verify_ch_id},
            files=_five_frame_uploads(),
            **bob,
        )
        assert bob_spoof_form.status_code == 403

        # Alice verifies without passing user_id
        alice_verify = client.post(
            "/api/v1/face/verify",
            data={"challenge_id": verify_ch_id},
            files=_five_frame_uploads(),
            **alice,
        )
        assert alice_verify.status_code == 200, alice_verify.text
        assert alice_verify.json()["user_id"] == "alice"
        assert alice_verify.json()["decision"] == "ACCEPT"

    db = session_factory()
    try:
        assert db.query(BiometricTemplate).filter_by(user_id="bob", modality="face").first() is None
        assert db.query(BiometricTemplate).filter_by(user_id="alice", modality="face").one()
    finally:
        db.close()


def test_voice_challenge_binding_and_cross_user_consumption_protection(isolated_client):
    client, session_factory = isolated_client
    alice = _register_and_login(client, "voice_alice")
    bob = _register_and_login(client, "voice_bob")

    alice_enroll_ch = client.get(
        "/api/v1/voice/challenge",
        params={"purpose": "enrollment"},
        cookies=alice["cookies"],
    )
    assert alice_enroll_ch.status_code == 200, alice_enroll_ch.text
    ch_id = alice_enroll_ch.json()["challenge_id"]
    ch_phrase = alice_enroll_ch.json()["challenge_phrase"]

    db = session_factory()
    try:
        stored_ch = db.query(VoiceChallenge).filter_by(challenge_id=ch_id).one()
        assert stored_ch.user_id == "voice_alice"
        assert stored_ch.purpose == "enrollment"
    finally:
        db.close()

    voice_emb = _unit_emb(192, seed=21)
    wav = _wav_bytes()

    with patch.object(voice_engine, "extract_voice_embedding", return_value=(voice_emb, 0.9, _voice_quality())), \
            patch.object(voice_engine, "transcribe_audio", return_value=ch_phrase), \
            patch("app.api.voice_routes.run_voice_antispoof_async", new=AsyncMock(return_value={"is_genuine": True})):
        # Bob tries to hijack Alice's enrollment challenge: rejected 403, NOT consumed
        bob_hijack = client.post(
            "/api/v1/voice/enroll",
            data={"challenge_id": ch_id},
            files={"file": ("bob.wav", wav, "audio/wav")},
            **bob,
        )
        assert bob_hijack.status_code == 403

        # Bob also cannot supply user_id=voice_alice with Alice's challenge
        bob_impersonate = client.post(
            "/api/v1/voice/enroll",
            data={"user_id": "voice_alice", "challenge_id": ch_id},
            files={"file": ("bob.wav", wav, "audio/wav")},
            **bob,
        )
        assert bob_impersonate.status_code == 403

        # Alice's challenge is still valid and unconsumed for Alice
        alice_enroll = client.post(
            "/api/v1/voice/enroll",
            data={"challenge_id": ch_id},
            files={"file": ("alice.wav", wav, "audio/wav")},
            **alice,
        )
        assert alice_enroll.status_code == 200, alice_enroll.text
        assert alice_enroll.json()["user_id"] == "voice_alice"

        # Single-use replay by Alice fails with 409
        alice_replay = client.post(
            "/api/v1/voice/enroll",
            data={"challenge_id": ch_id},
            files={"file": ("alice.wav", wav, "audio/wav")},
            **alice,
        )
        assert alice_replay.status_code == 409

        # Verification challenge ownership & purpose check
        alice_verify_ch = client.get(
            "/api/v1/voice/challenge",
            params={"purpose": "verification"},
            cookies=alice["cookies"],
        )
        assert alice_verify_ch.status_code == 200
        v_id = alice_verify_ch.json()["challenge_id"]
        v_phrase = alice_verify_ch.json()["challenge_phrase"]

        with patch.object(voice_engine, "transcribe_audio", return_value=v_phrase):
            # Bob tries to use Alice's verification challenge -> 403, not consumed
            bob_verify_hijack = client.post(
                "/api/v1/voice/verify",
                data={"challenge_id": v_id},
                files={"file": ("bob.wav", wav, "audio/wav")},
                **bob,
            )
            assert bob_verify_hijack.status_code == 403

            # Alice verifies with her own challenge -> 200 MATCH
            alice_verify = client.post(
                "/api/v1/voice/verify",
                data={"challenge_id": v_id},
                files={"file": ("alice.wav", wav, "audio/wav")},
                **alice,
            )
            assert alice_verify.status_code == 200, alice_verify.text
            assert alice_verify.json()["user_id"] == "voice_alice"
            assert alice_verify.json()["is_match"] is True

            # Replay fails with 409
            alice_verify_replay = client.post(
                "/api/v1/voice/verify",
                data={"challenge_id": v_id},
                files={"file": ("alice.wav", wav, "audio/wav")},
                **alice,
            )
            assert alice_verify_replay.status_code == 409


def test_legacy_unbound_and_expired_voice_challenges_fail_closed(isolated_client):
    client, session_factory = isolated_client
    alice = _register_and_login(client, "legacy_ch_alice")

    db = session_factory()
    try:
        db.add(VoiceChallenge(
            challenge_id="unbound-legacy-ch",
            phrase="Legacy unbound phrase",
            purpose="enrollment",
            user_id=None,
            expires_at=utc_now() + timedelta(seconds=60),
        ))
        db.add(VoiceChallenge(
            challenge_id="expired-bound-ch",
            phrase="Expired bound phrase",
            purpose="enrollment",
            user_id="legacy_ch_alice",
            expires_at=utc_now() - timedelta(seconds=1),
        ))
        db.commit()
    finally:
        db.close()

    wav = _wav_bytes()
    unbound_res = client.post(
        "/api/v1/voice/enroll",
        data={"challenge_id": "unbound-legacy-ch"},
        files={"file": ("a.wav", wav, "audio/wav")},
        **alice,
    )
    assert unbound_res.status_code == 409

    expired_res = client.post(
        "/api/v1/voice/enroll",
        data={"challenge_id": "expired-bound-ch"},
        files={"file": ("a.wav", wav, "audio/wav")},
        **alice,
    )
    assert expired_res.status_code == 409


def test_users_and_auth_logs_prevent_cross_user_exposure(isolated_client):
    client, session_factory = isolated_client
    alice = _register_and_login(client, "scoped_alice")
    bob = _register_and_login(client, "scoped_bob")

    db = session_factory()
    try:
        db.add_all([
            BiometricTemplate(
                user_id="scoped_alice",
                modality="face",
                encrypted_embedding=b"alice-face",
                iv_nonce="00" * 12,
                auth_tag="00" * 16,
                embedding_dim=512,
            ),
            BiometricTemplate(
                user_id="scoped_bob",
                modality="voice",
                encrypted_embedding=b"bob-voice",
                iv_nonce="11" * 12,
                auth_tag="11" * 16,
                embedding_dim=192,
            ),
            AuthLog(
                attempt_id="alice-attempt-1",
                user_id="scoped_alice",
                modality="face",
                similarity_score=0.91,
                threshold=0.45,
                decision="ACCEPT",
                risk_level="LOW",
                is_match=1,
            ),
            AuthLog(
                attempt_id="bob-attempt-1",
                user_id="scoped_bob",
                modality="voice",
                similarity_score=0.88,
                threshold=0.55,
                decision="MATCH",
                risk_level="LOW",
                is_match=1,
            ),
        ])
        db.commit()
    finally:
        db.close()

    alice_users = client.get("/api/v1/users", cookies=alice["cookies"])
    assert alice_users.status_code == 200
    assert [u["user_id"] for u in alice_users.json()] == ["scoped_alice"]
    assert alice_users.json()[0]["is_face_enrolled"] is True
    assert alice_users.json()[0]["is_voice_enrolled"] is False

    bob_users = client.get("/api/v1/users", cookies=bob["cookies"])
    assert bob_users.status_code == 200
    assert [u["user_id"] for u in bob_users.json()] == ["scoped_bob"]
    assert bob_users.json()[0]["is_face_enrolled"] is False
    assert bob_users.json()[0]["is_voice_enrolled"] is True

    alice_logs = client.get("/api/v1/auth/logs", cookies=alice["cookies"])
    assert alice_logs.status_code == 200
    assert [log["attempt_id"] for log in alice_logs.json()] == ["alice-attempt-1"]

    bob_logs = client.get("/api/v1/auth/logs", cookies=bob["cookies"])
    assert bob_logs.status_code == 200
    assert [log["attempt_id"] for log in bob_logs.json()] == ["bob-attempt-1"]


def test_vite_port_3000_register_login_session_logout_and_blank_email(isolated_client):
    client, _ = isolated_client

    for origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
        user_id = f"user_{'local' if 'localhost' in origin else 'ip'}"
        reg = client.post(
            "/api/v1/users/register",
            json={
                "user_id": user_id,
                "full_name": "Origin User",
                "email": "   ",
                "password": "StrongPassword123",
            },
            headers={"Origin": origin},
        )
        assert reg.status_code == 201
        assert reg.json()["email"] is None

        bad_login = client.post(
            "/api/v1/auth/login",
            json={"user_id": user_id, "password": "WrongPassword123"},
            headers={"Origin": origin},
        )
        assert bad_login.status_code == 401

        login_resp = client.post(
            "/api/v1/auth/login",
            json={"user_id": user_id, "password": "StrongPassword123"},
            headers={"Origin": origin},
        )
        assert login_resp.status_code == 200
        cookies = dict(login_resp.cookies)
        csrf_token = login_resp.json()["csrf_token"]
        assert "biometric_session" in cookies
        assert "biometric_csrf" in cookies

        me_resp = client.get("/api/v1/auth/me", cookies=cookies)
        assert me_resp.status_code == 200
        assert me_resp.json()["user_id"] == user_id

        users_resp = client.get("/api/v1/users", cookies=cookies)
        assert users_resp.status_code == 200
        assert [u["user_id"] for u in users_resp.json()] == [user_id]

        logout_resp = client.post(
            "/api/v1/auth/logout",
            cookies=cookies,
            headers={"Origin": origin, "X-CSRF-Token": csrf_token},
        )
        assert logout_resp.status_code == 200
        assert client.get("/api/v1/auth/me", cookies=cookies).status_code == 401

    disallowed = client.post(
        "/api/v1/auth/login",
        json={"user_id": "user_local", "password": "StrongPassword123"},
        headers={"Origin": "https://evil.example"},
    )
    assert disallowed.status_code == 403
