"""
Module 2 & 3: Voice Identity & PAD Verification — Isolated Test Suite
=====================================================================
Tests are grouped into two categories:
  - [MOCKED] Tests that mock model inference against an isolated in-memory SQLite DB.
  - [REAL]   Tests that use actual SpeechBrain ECAPA-TDNN inference on synthetic audio.

All API database operations use in-memory SQLite (`sqlite://` + `StaticPool`) and
never touch the configured MySQL database or `backend/fallback.db`.
"""
import asyncio
import base64
from datetime import timedelta
import io
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
import soundfile as sf
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.config import settings
from app.core.auth import utc_now
from app.database import Base, get_db
from app.main import app
from app.models.user import BiometricTemplate, VoiceChallenge
from app.security.encryption import decrypt_embedding, encrypt_embedding


class SyncASGIClient:
    """In-process ASGI client that isolates tests from startup lifespan and global DB."""

    def __init__(self):
        self.cookies = {}

    def request(self, method, url, **kwargs):
        merged_cookies = dict(self.cookies)
        if "cookies" in kwargs and kwargs["cookies"]:
            merged_cookies.update(kwargs["cookies"])
        kwargs["cookies"] = merged_cookies

        async def send():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                return await client.request(method, url, **kwargs)

        response = asyncio.run(send())
        if response.cookies:
            for k, v in response.cookies.items():
                self.cookies[k] = v
        return response

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_wav_bytes(duration_sec: float = 2.5, sr: int = 16000, f0: float = 180.0) -> bytes:
    """Generate synthetic harmonic voiced audio and return as WAV bytes."""
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    audio = (
        0.50 * np.sin(2 * np.pi * f0 * t)
        + 0.25 * np.sin(2 * np.pi * 2 * f0 * t)
        + 0.12 * np.sin(2 * np.pi * 3 * f0 * t)
    )
    env = np.sin(np.pi * t / duration_sec) ** 2
    audio = (audio * env).astype(np.float32)
    audio /= np.max(np.abs(audio)) + 1e-6
    audio *= 0.7
    bio = io.BytesIO()
    sf.write(bio, audio, sr, format="WAV", subtype="PCM_16")
    return bio.getvalue()


def unit_emb(seed: int = 42, dim: int = 192) -> np.ndarray:
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    return v / np.linalg.norm(v)


QUALITY_STUB = {
    "duration_sec": 2.5,
    "sample_rate": 16000,
    "snr_db": 24.0,
    "clipping_ratio": 0.0,
    "rms_energy": 0.08,
    "active_frame_ratio": 1.0,
    "quality_status": "ACCEPTABLE",
    "quality_message": "Audio quality is acceptable.",
}


def ensure_authenticated(client, user_id: str = "v_user_01", password: str = "StrongPassword123"):
    reg = client.post(
        "/api/v1/users/register",
        json={
            "user_id": user_id,
            "full_name": f"Voice {user_id}",
            "password": password,
        },
    )
    assert reg.status_code in (201, 400), reg.text
    login = client.post(
        "/api/v1/auth/login",
        json={"user_id": user_id, "password": password},
    )
    assert login.status_code == 200, login.text
    return {
        "cookies": {
            "biometric_session": login.cookies["biometric_session"],
            "biometric_csrf": login.cookies["biometric_csrf"],
        },
        "headers": {"X-CSRF-Token": login.json()["csrf_token"]},
    }


def get_challenge(client, purpose: str = "verification", user_id: str = "v_user_01"):
    auth = ensure_authenticated(client, user_id)
    response = client.get("/api/v1/voice/challenge", params={"purpose": purpose}, cookies=auth["cookies"])
    assert response.status_code == 200, response.text
    return response.json(), auth


def enroll_request(client, **kwargs):
    from app.core.voice_engine import voice_engine
    payload_key = "json" if "json" in kwargs else "data"
    payload = dict(kwargs.get(payload_key) or {})
    user_id = payload.get("user_id") or "v_user_01"
    challenge, auth = get_challenge(client, "enrollment", user_id=user_id)
    payload["challenge_id"] = challenge["challenge_id"]
    kwargs[payload_key] = payload
    kwargs["headers"] = {**(kwargs.get("headers") or {}), **auth["headers"]}
    kwargs["cookies"] = {**(kwargs.get("cookies") or {}), **auth["cookies"]}
    with patch.object(voice_engine, "transcribe_audio", return_value=challenge["challenge_phrase"]):
        return client.post("/api/v1/voice/enroll", **kwargs)


def verify_request(client, **kwargs):
    from app.core.voice_engine import voice_engine
    payload_key = "json" if "json" in kwargs else "data"
    payload = dict(kwargs.get(payload_key) or {})
    user_id = payload.get("user_id") or "v_user_01"
    challenge, auth = get_challenge(client, "verification", user_id=user_id)
    payload["challenge_id"] = challenge["challenge_id"]
    kwargs[payload_key] = payload
    kwargs["headers"] = {**(kwargs.get("headers") or {}), **auth["headers"]}
    kwargs["cookies"] = {**(kwargs.get("cookies") or {}), **auth["cookies"]}
    with patch.object(voice_engine, "transcribe_audio", return_value=challenge["challenge_phrase"]):
        response = client.post("/api/v1/voice/verify", **kwargs)
    return response, challenge["challenge_phrase"]


# ---------------------------------------------------------------------------
# Fixtures (Isolated In-Memory SQLite DB)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def mock_voice_anti_spoofing():
    result = {
        "model_key": "voice_antispoof_svm_tuned_model",
        "score": 0.0,
        "threshold": 0.077554,
        "prediction": "genuine",
        "is_genuine": True,
    }
    with patch(
        "app.api.voice_routes.run_voice_antispoof_async",
        new=AsyncMock(return_value=result),
    ):
        yield


@pytest.fixture(scope="module")
def isolated_db():
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=test_engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    yield TestingSessionLocal
    test_engine.dispose()


@pytest.fixture
def client(isolated_db):
    """Yield SyncASGIClient wired to isolated in-memory SQLite while preserving model singletons."""
    from app.core.voice_engine import voice_engine
    original_classifier = voice_engine.classifier
    original_whisper = voice_engine.whisper_model
    voice_engine.classifier = MagicMock()
    voice_engine.whisper_model = MagicMock()

    def override_get_db():
        db = isolated_db()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    try:
        yield SyncASGIClient()
    finally:
        app.dependency_overrides.pop(get_db, None)
        voice_engine.classifier = original_classifier
        voice_engine.whisper_model = original_whisper


# ---------------------------------------------------------------------------
# [UNIT] AES-256-GCM Encryption / Decryption of Voice Embeddings
# ---------------------------------------------------------------------------

def test_voice_embedding_encrypt_decrypt_roundtrip():
    """[UNIT] AES-256-GCM: encrypt then decrypt a 192-d voice embedding exactly."""
    original = unit_emb(seed=7, dim=192)
    aad = b"v_user_01"
    ct, nonce_hex, tag_hex = encrypt_embedding(original, associated_data=aad)
    assert len(ct) == 192 * 4
    assert len(nonce_hex) == 24
    assert len(tag_hex) == 32
    recovered = decrypt_embedding(ct, nonce_hex, tag_hex, associated_data=aad)
    assert len(recovered) == 192
    assert np.allclose(original, recovered, atol=1e-5)


def test_wrong_aad_decryption_fails():
    """[UNIT] Decryption with wrong AAD must raise (GCM authentication failure)."""
    emb = unit_emb(seed=8, dim=192)
    ct, nh, th = encrypt_embedding(emb, associated_data=b"correct_user")
    with pytest.raises(Exception):
        decrypt_embedding(ct, nh, th, associated_data=b"wrong_user")


# ---------------------------------------------------------------------------
# [UNIT] Audio Quality & Audio Parsing
# ---------------------------------------------------------------------------

def test_audio_quality_silent():
    """[UNIT] Near-silent audio produces very low quality score."""
    from app.core.voice_engine import VoiceEngine
    silent = np.zeros(16000 * 2, dtype=np.float32)
    q, details = VoiceEngine.compute_audio_quality(silent, sr=16000)
    assert q < 0.5
    assert details["duration_sec"] == pytest.approx(2.0, abs=0.1)
    assert details["quality_status"] == "UNACCEPTABLE"


def test_audio_quality_clipping():
    """[UNIT] Heavily clipped audio (saturated to +-1) degrades quality score."""
    from app.core.voice_engine import VoiceEngine
    clipped = np.ones(16000 * 2, dtype=np.float32)
    q, details = VoiceEngine.compute_audio_quality(clipped, sr=16000)
    assert details["clipping_ratio"] > 0.9
    assert q < 0.6
    assert details["quality_status"] == "UNACCEPTABLE"


def test_missing_ecapa_model_never_creates_fallback_embedding():
    from app.core.voice_engine import voice_engine
    wav_bytes = make_wav_bytes(duration_sec=2.0)
    audio, sr = voice_engine.decode_audio_payload(wav_bytes)
    with patch.object(voice_engine, "classifier", None):
        with pytest.raises(RuntimeError, match="unavailable"):
            voice_engine.extract_voice_embedding(audio, sr)


def test_decode_valid_wav():
    """[UNIT] WAV bytes decode into correct shape and sample rate."""
    from app.core.voice_engine import VoiceEngine
    wav_bytes = make_wav_bytes(duration_sec=2.0, sr=16000)
    audio, sr = VoiceEngine.decode_audio_payload(wav_bytes)
    assert sr == 16000
    assert len(audio) == pytest.approx(2.0 * 16000, abs=100)
    assert audio.dtype == np.float32


def test_decode_empty_audio_raises():
    """[UNIT] Empty bytes raise ValueError immediately."""
    from app.core.voice_engine import VoiceEngine
    with pytest.raises(ValueError, match="empty"):
        VoiceEngine.decode_audio_payload(b"")


def test_decode_corrupted_audio_raises():
    """[UNIT] Garbage bytes raise ValueError."""
    from app.core.voice_engine import VoiceEngine
    with pytest.raises(ValueError, match="[Uu]nsupported|[Cc]orrupted"):
        VoiceEngine.decode_audio_payload(b"ThisIsNotAudio###!!!")


# ---------------------------------------------------------------------------
# [UNIT] Challenge Phrase Verification (text similarity)
# ---------------------------------------------------------------------------

def test_phrase_match_exact():
    from app.core.voice_engine import VoiceEngine
    phrase = "The blue sky was clear this morning"
    sim, matched = VoiceEngine.verify_challenge_phrase(phrase, phrase)
    assert sim > 0.95
    assert matched is True


def test_phrase_match_case_insensitive():
    from app.core.voice_engine import VoiceEngine
    _, matched = VoiceEngine.verify_challenge_phrase(
        "THE BLUE SKY WAS CLEAR THIS MORNING",
        "the blue sky was clear this morning",
    )
    assert matched is True


def test_phrase_mismatch_completely_different():
    from app.core.voice_engine import VoiceEngine
    sim, matched = VoiceEngine.verify_challenge_phrase(
        "absolutely unrelated random words here",
        "The blue sky was clear this morning",
    )
    assert matched is False
    assert sim < settings.CHALLENGE_MATCH_THRESHOLD


def test_phrase_empty_transcription():
    from app.core.voice_engine import VoiceEngine
    _, matched = VoiceEngine.verify_challenge_phrase("", "The blue sky was clear")
    assert matched is False


# ---------------------------------------------------------------------------
# [MOCKED] API: Auth, CSRF, Challenges, Ownership, Expiry & Replay
# ---------------------------------------------------------------------------

def test_voice_routes_enforce_auth_and_csrf(client):
    assert client.get("/api/v1/voice/challenge").status_code == 401
    assert client.post("/api/v1/voice/enroll", data={"challenge_id": "x"}).status_code == 401
    assert client.post("/api/v1/voice/verify", data={"challenge_id": "x"}).status_code == 401

    auth = ensure_authenticated(client, "v_user_auth")
    assert client.post(
        "/api/v1/voice/enroll",
        data={"challenge_id": "x"},
        cookies=auth["cookies"],
    ).status_code == 403


def test_challenge_generation_endpoint(client):
    auth = ensure_authenticated(client, "v_user_01")
    r = client.get("/api/v1/voice/challenge", cookies=auth["cookies"])
    assert r.status_code == 200
    d = r.json()
    assert "challenge_id" in d
    assert len(d["challenge_phrase"]) > 10
    assert d["expires_in_seconds"] == 60
    assert d["purpose"] == "verification"


def test_challenge_is_single_use_ownership_and_expiry_enforced(client, isolated_db):
    from app.core.voice_engine import voice_engine
    wav = make_wav_bytes(2.0)
    with patch.object(voice_engine, "extract_voice_embedding", return_value=(unit_emb(seed=1), 0.9, QUALITY_STUB)):
        enrolled = enroll_request(
            client,
            data={"user_id": "v_challenge_once"},
            files={"file": ("enroll.wav", wav, "audio/wav")},
        )
    assert enrolled.status_code == 200, enrolled.text

    other_auth = ensure_authenticated(client, "v_other_attacker")
    challenge, owner_auth = get_challenge(client, user_id="v_challenge_once")

    # Cross-user hijack -> 403 without consuming owner's challenge
    hijack = client.post(
        "/api/v1/voice/verify",
        data={"challenge_id": challenge["challenge_id"]},
        files={"file": ("hijack.wav", wav, "audio/wav")},
        **other_auth,
    )
    assert hijack.status_code == 403

    with patch.object(voice_engine, "extract_voice_embedding", return_value=(unit_emb(seed=1), 0.9, QUALITY_STUB)), \
            patch.object(voice_engine, "transcribe_audio", return_value=challenge["challenge_phrase"]):
        first = client.post(
            "/api/v1/voice/verify",
            data={"challenge_id": challenge["challenge_id"]},
            files={"file": ("query.wav", wav, "audio/wav")},
            **owner_auth,
        )
        second = client.post(
            "/api/v1/voice/verify",
            data={"challenge_id": challenge["challenge_id"]},
            files={"file": ("query.wav", wav, "audio/wav")},
            **owner_auth,
        )
    assert first.status_code == 200, first.text
    assert second.status_code == 409

    # Expired challenge -> 409
    exp_ch, _ = get_challenge(client, user_id="v_challenge_once")
    db = isolated_db()
    try:
        row = db.query(VoiceChallenge).filter_by(challenge_id=exp_ch["challenge_id"]).one()
        row.expires_at = utc_now() - timedelta(seconds=5)
        db.commit()
    finally:
        db.close()

    expired = client.post(
        "/api/v1/voice/verify",
        data={"challenge_id": exp_ch["challenge_id"]},
        files={"file": ("query.wav", wav, "audio/wav")},
        **owner_auth,
    )
    assert expired.status_code == 409


# ---------------------------------------------------------------------------
# [MOCKED] API: Voice Enrollment & PAD Enforcement
# ---------------------------------------------------------------------------

def test_voice_enroll_valid(client):
    from app.core.voice_engine import voice_engine
    emb = unit_emb(seed=1)
    wav = make_wav_bytes(duration_sec=2.5)
    with patch.object(voice_engine, "extract_voice_embedding", return_value=(emb, 0.88, QUALITY_STUB)):
        r = enroll_request(
            client,
            data={"user_id": "v_user_01"},
            files={"file": ("sample.wav", wav, "audio/wav")},
        )
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["status"] == "ENROLLED"
    assert d["modality"] == "voice"
    assert d["embedding_dim"] == 192
    assert d["voice_pad_status"] == "PASS"
    assert d["quality_score"] == pytest.approx(0.88, abs=0.01)
    assert d["audio_quality"]["duration_sec"] == 2.5
    assert all(stage["state"] == "PASSED" for stage in d["stages"].values())


def test_voice_enroll_stores_encrypted_template(client, isolated_db):
    from app.core.voice_engine import voice_engine
    emb = unit_emb(seed=2)
    wav = make_wav_bytes(duration_sec=2.0)
    with patch.object(voice_engine, "extract_voice_embedding", return_value=(emb, 0.85, QUALITY_STUB)):
        r = enroll_request(
            client,
            data={"user_id": "v_user_02"},
            files={"file": ("sample.wav", wav, "audio/wav")},
        )
    assert r.status_code == 200, r.text
    db = isolated_db()
    try:
        tmpl = db.query(BiometricTemplate).filter_by(user_id="v_user_02", modality="voice").one()
        assert len(tmpl.iv_nonce) == 24
        assert len(tmpl.auth_tag) == 32
        recovered = decrypt_embedding(
            tmpl.encrypted_embedding, tmpl.iv_nonce, tmpl.auth_tag, associated_data=b"v_user_02"
        )
        assert np.allclose(emb, recovered, atol=1e-5)
    finally:
        db.close()


def test_voice_spoof_rejected_before_ecapa_and_whisper(client):
    """Voice PAD spoof must block ECAPA-TDNN and Whisper on both enroll and verify."""
    from app.core.voice_engine import voice_engine
    wav = make_wav_bytes(duration_sec=2.0)
    spoof_pad = {
        "model_key": "voice_antispoof_svm_tuned_model",
        "score": 0.25,
        "threshold": 0.077554,
        "prediction": "spoof",
        "is_genuine": False,
    }
    ch, auth = get_challenge(client, "verification", user_id="v_user_01")
    with patch("app.api.voice_routes.run_voice_antispoof_async", new=AsyncMock(return_value=spoof_pad)), \
            patch.object(voice_engine, "extract_voice_embedding") as ecapa_mock, \
            patch.object(voice_engine, "transcribe_audio") as whisper_mock:
        r = client.post(
            "/api/v1/voice/verify",
            data={"challenge_id": ch["challenge_id"]},
            files={"file": ("spoof.wav", wav, "audio/wav")},
            **auth,
        )
    assert r.status_code == 422
    body = r.json()
    assert body["voice_pad_status"] == "REJECTED"
    assert body["stages"]["anti_spoofing"]["state"] == "FAILED"
    assert body["stages"]["identity_matching"]["state"] == "NOT_STARTED"
    assert body["stages"]["challenge_verification"]["state"] == "NOT_STARTED"
    ecapa_mock.assert_not_called()
    whisper_mock.assert_not_called()


def test_voice_enroll_invalid_and_short_inputs(client):
    ch, auth = get_challenge(client, "enrollment", user_id="v_user_01")
    r_missing = client.post(
        "/api/v1/voice/enroll",
        json={"challenge_id": ch["challenge_id"]},
        **auth,
    )
    assert r_missing.status_code == 400

    r_empty = enroll_request(
        client,
        data={"user_id": "v_user_01"},
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert r_empty.status_code == 422

    r_bad = enroll_request(
        client,
        data={"user_id": "v_user_01"},
        files={"file": ("bad.wav", b"not_audio_data", "audio/wav")},
    )
    assert r_bad.status_code == 422

    r_short = enroll_request(
        client,
        data={"user_id": "v_user_01"},
        files={"file": ("short.wav", make_wav_bytes(duration_sec=0.4), "audio/wav")},
    )
    assert r_short.status_code == 422
    assert "too short" in r_short.json()["detail"]["message"].lower()


# ---------------------------------------------------------------------------
# [MOCKED] API: Voice Verification
# ---------------------------------------------------------------------------

def test_voice_verify_genuine_match(client):
    from app.core.voice_engine import voice_engine
    emb = unit_emb(seed=1)
    wav = make_wav_bytes(duration_sec=2.5)
    with patch.object(voice_engine, "extract_voice_embedding", return_value=(emb, 0.90, QUALITY_STUB)):
        r, _ = verify_request(
            client,
            data={"user_id": "v_user_01"},
            files={"file": ("query.wav", wav, "audio/wav")},
        )
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["is_match"] is True
    assert d["speaker_identity"] == "MATCH"
    assert d["phrase_result"] == "PASS"
    assert d["voice_pad_status"] == "PASS"
    assert d["similarity_score"] > 0.99


def test_voice_verify_impostor_mismatch(client):
    from app.core.voice_engine import voice_engine
    impostor_emb = np.zeros(192, dtype=np.float32)
    impostor_emb[0] = -1.0
    wav = make_wav_bytes(duration_sec=2.5, f0=350.0)
    with patch.object(voice_engine, "extract_voice_embedding", return_value=(impostor_emb, 0.82, QUALITY_STUB)):
        r, _ = verify_request(
            client,
            data={"user_id": "v_user_01"},
            files={"file": ("impostor.wav", wav, "audio/wav")},
        )
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["is_match"] is False
    assert d["speaker_identity"] == "NO MATCH"
    assert d["phrase_result"] == "PASS"
    assert d["similarity_score"] < settings.VOICE_SIMILARITY_THRESHOLD


def test_voice_verify_missing_template_and_no_audio(client):
    wav = make_wav_bytes(duration_sec=2.0)
    r_missing_tmpl, _ = verify_request(
        client,
        data={"user_id": "user_never_enrolled_xyz999"},
        files={"file": ("q.wav", wav, "audio/wav")},
    )
    assert r_missing_tmpl.status_code == 404

    # Enroll user first, then call verify without audio
    from app.core.voice_engine import voice_engine
    with patch.object(voice_engine, "extract_voice_embedding", return_value=(unit_emb(seed=11), 0.9, QUALITY_STUB)):
        enroll_request(client, data={"user_id": "v_no_audio_user"}, files={"file": ("e.wav", wav, "audio/wav")})
    ch, auth = get_challenge(client, "verification", user_id="v_no_audio_user")
    r_no_audio = client.post("/api/v1/voice/verify", json={"challenge_id": ch["challenge_id"]}, **auth)
    assert r_no_audio.status_code == 400


def test_voice_verify_silence_returns_no_score(client):
    challenge, auth = get_challenge(client, user_id="v_user_01")
    silent = io.BytesIO()
    sf.write(silent, np.zeros(16000 * 2, dtype=np.float32), 16000, format="WAV")
    r = client.post(
        "/api/v1/voice/verify",
        data={"challenge_id": challenge["challenge_id"]},
        files={"file": ("silent.wav", silent.getvalue(), "audio/wav")},
        **auth,
    )
    assert r.status_code == 422
    result = r.json()
    assert result["audio_quality_status"] == "UNACCEPTABLE"
    assert result["similarity_score"] is None
    assert result["speaker_identity"] == "NOT_EVALUATED"


def test_voice_verify_challenge_phrase_correct_and_incorrect(client):
    from app.core.voice_engine import voice_engine
    emb = unit_emb(seed=5)
    wav = make_wav_bytes(2.5)
    with patch.object(voice_engine, "extract_voice_embedding", return_value=(emb, 0.88, QUALITY_STUB)):
        enroll_request(client, data={"user_id": "v_phrase_ok"}, files={"file": ("e.wav", wav, "audio/wav")})
        ch_ok, auth_ok = get_challenge(client, user_id="v_phrase_ok")
        with patch.object(voice_engine, "transcribe_audio", return_value=ch_ok["challenge_phrase"]):
            r_ok = client.post(
                "/api/v1/voice/verify",
                data={"challenge_id": ch_ok["challenge_id"]},
                files={"file": ("q.wav", wav, "audio/wav")},
                **auth_ok,
            )
    assert r_ok.status_code == 200, r_ok.text
    assert r_ok.json()["phrase_matched"] is True
    assert r_ok.json()["is_match"] is True

    with patch.object(voice_engine, "extract_voice_embedding", return_value=(emb, 0.88, QUALITY_STUB)):
        enroll_request(client, data={"user_id": "v_phrase_fail"}, files={"file": ("e.wav", wav, "audio/wav")})
        ch_fail, auth_fail = get_challenge(client, user_id="v_phrase_fail")
        with patch.object(voice_engine, "transcribe_audio", return_value="completely wrong words said instead"):
            r_fail = client.post(
                "/api/v1/voice/verify",
                data={"challenge_id": ch_fail["challenge_id"]},
                files={"file": ("q.wav", wav, "audio/wav")},
                **auth_fail,
            )
    assert r_fail.status_code == 200, r_fail.text
    d = r_fail.json()
    assert d["is_match"] is False
    assert d["phrase_matched"] is False
    assert d["speaker_identity"] == "MATCH"
    assert d["phrase_result"] == "FAIL"
    assert d["decision"] == "MISMATCH"


def test_voice_verify_base64_json_roundtrip(client):
    from app.core.voice_engine import voice_engine
    emb = unit_emb(seed=99)
    wav_bytes = make_wav_bytes(duration_sec=2.0)
    b64 = "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode()

    with patch.object(voice_engine, "extract_voice_embedding", return_value=(emb, 0.86, QUALITY_STUB)):
        r_enroll = enroll_request(client, json={"user_id": "v_json_user", "audio_base64": b64})
        assert r_enroll.status_code == 200, r_enroll.text
        assert r_enroll.json()["status"] == "ENROLLED"

        r_verify, _ = verify_request(client, json={"user_id": "v_json_user", "audio_base64": b64})
        assert r_verify.status_code == 200, r_verify.text
        assert r_verify.json()["is_match"] is True


def test_auth_logs_contain_voice_entries(client):
    auth1 = ensure_authenticated(client, "v_user_01")
    r = client.get("/api/v1/auth/logs?limit=100", cookies=auth1["cookies"])
    assert r.status_code == 200
    voice_logs = [entry for entry in r.json() if entry["modality"] == "voice"]
    assert len(voice_logs) >= 2
    assert "MATCH" in {entry["decision"] for entry in voice_logs}

    auth2 = ensure_authenticated(client, "v_phrase_fail")
    r_fail = client.get("/api/v1/auth/logs?limit=100", cookies=auth2["cookies"])
    assert r_fail.status_code == 200
    assert "MISMATCH" in {entry["decision"] for entry in r_fail.json() if entry["modality"] == "voice"}


# ---------------------------------------------------------------------------
# [REAL] Actual ECAPA-TDNN inference on synthetic audio (no mocking)
# ---------------------------------------------------------------------------

def test_real_ecapa_embedding_shape_and_norm():
    from app.core.voice_engine import voice_engine
    if voice_engine.classifier is None:
        pytest.skip("SpeechBrain ECAPA-TDNN model is unavailable in this environment.")
    wav_bytes = make_wav_bytes(duration_sec=1.5, f0=200.0)
    audio, sr = voice_engine.decode_audio_payload(wav_bytes)
    assert sr == 16000
    emb, quality, details = voice_engine.extract_voice_embedding(audio, sr)
    assert len(emb) == 192
    assert abs(np.linalg.norm(emb) - 1.0) < 1e-4
    assert quality > 0.0
    assert details["duration_sec"] == pytest.approx(1.5, abs=0.05)


def test_real_same_audio_same_speaker_high_similarity():
    from app.core.voice_engine import voice_engine
    if voice_engine.classifier is None:
        pytest.skip("SpeechBrain ECAPA-TDNN model is unavailable in this environment.")
    from app.core.similarity import compute_cosine_similarity
    wav_bytes = make_wav_bytes(duration_sec=2.0, f0=180.0)
    audio, sr = voice_engine.decode_audio_payload(wav_bytes)
    emb1, _, _ = voice_engine.extract_voice_embedding(audio, sr)
    emb2, _, _ = voice_engine.extract_voice_embedding(audio, sr)
    assert compute_cosine_similarity(emb1, emb2) > 0.99


def test_real_different_frequency_lower_similarity():
    from app.core.voice_engine import voice_engine
    if voice_engine.classifier is None:
        pytest.skip("SpeechBrain ECAPA-TDNN model is unavailable in this environment.")
    from app.core.similarity import compute_cosine_similarity
    wav1 = make_wav_bytes(duration_sec=2.0, f0=100.0)
    wav2 = make_wav_bytes(duration_sec=2.0, f0=400.0)
    audio1, sr = voice_engine.decode_audio_payload(wav1)
    audio2, _ = voice_engine.decode_audio_payload(wav2)
    emb1, _, _ = voice_engine.extract_voice_embedding(audio1, sr)
    emb2, _, _ = voice_engine.extract_voice_embedding(audio2, sr)
    assert compute_cosine_similarity(emb1, emb2) < 1.0


if __name__ == "__main__":
    pytest.main(["-v", "-s", __file__])
