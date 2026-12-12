import asyncio
import base64
import io
import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import av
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

from app.core.face_engine import ActiveChallengeError, FacePositioningError, face_engine
from app.core.minifasnet_adapter import MiniFASNetInferenceError
from app.core.rose_liveness_runner import LivenessInferenceError
from app.core.voice_antispoof_runner import VoicePADInferenceError
from app.core.voice_engine import voice_engine
from app.database import Base, get_db
from app.main import app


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
        json={"user_id": user_id, "full_name": f"User {user_id}", "password": password},
    )
    assert reg.status_code == 201, reg.text
    login = client.post("/api/v1/auth/login", json={"user_id": user_id, "password": password})
    assert login.status_code == 200, login.text
    return {
        "cookies": {
            "biometric_session": login.cookies["biometric_session"],
            "biometric_csrf": login.cookies["biometric_csrf"],
        },
        "headers": {"X-CSRF-Token": login.json()["csrf_token"]},
    }


def _textured_image(width=640, height=480, brightness=130):
    rng = np.random.RandomState(42)
    img = np.full((height, width, 3), brightness, dtype=np.uint8)
    noise = rng.randint(-35, 36, size=(height, width, 3), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _jpeg_bytes(img=None):
    if img is None:
        img = _textured_image()
    _, encoded = cv2.imencode(".jpg", img)
    return encoded.tobytes()


def _five_uploads(img=None, count=12):
    jpeg = _jpeg_bytes(img)
    return [("liveness_frames", (f"f-{i}.jpg", jpeg, "image/jpeg")) for i in range(count)]


def _centered_detection(width=640, height=480):
    # Circle center=(320,240), radius=0.36*480=172.8
    bbox = np.array([220.0, 120.0, 420.0, 360.0], dtype=np.float32)
    kps = np.array(
        [
            [280.0, 200.0],
            [360.0, 200.0],
            [320.0, 240.0],
            [290.0, 290.0],
            [350.0, 290.0],
        ],
        dtype=np.float32,
    )
    return [{"bbox": bbox, "det_score": 0.96, "kps": kps}]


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


def _spoof_face_result():
    return {
        "is_live": False,
        "liveness_score": 0.10,
        "spoof_probability": 0.90,
        "threshold": 0.836511,
        "model_key": "combined:test_fold_4",
        "predicted_class": "spoof/attack",
        "frames_sampled": 5,
    }


def _minifasnet_result(is_live=True):
    live_prob = 0.90 if is_live else 0.01
    return {
        "model_key": "minifasnet_v2:2.7_80x80",
        "sha256": "TEST",
        "frames_sampled": 5,
        "class_probs": [0.05, live_prob, 0.05] if is_live else [0.01, live_prob, 0.98],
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


def _unit_emb(dim, seed=7):
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def _wav_bytes(duration_sec=2.0, sr=16000, f0=180.0):
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * f0 * t)).astype(np.float32)
    bio = io.BytesIO()
    sf.write(bio, audio, sr, format="WAV", subtype="PCM_16")
    return bio.getvalue()


# ---------------------------------------------------------------------------
# 1. Circular Face Positioning & Quality Geometry Tests
# ---------------------------------------------------------------------------

def test_circular_face_positioning_rejects_invalid_and_accepts_centered():
    good_img = _textured_image()

    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=[]):
        with pytest.raises(FacePositioningError) as err:
            face_engine.validate_face_in_guide(good_img)
        assert err.value.code == "NO_FACE_DETECTED"

    two_faces = _centered_detection() + _centered_detection()
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=two_faces):
        with pytest.raises(FacePositioningError) as err:
            face_engine.validate_face_in_guide(good_img)
        assert err.value.code == "MULTIPLE_FACES_DETECTED"

    off_center = [{"bbox": np.array([30.0, 120.0, 210.0, 340.0]), "det_score": 0.95, "kps": None}]
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=off_center):
        with pytest.raises(FacePositioningError) as err:
            face_engine.validate_face_in_guide(good_img)
        assert err.value.code == "FACE_OUTSIDE_GUIDE"

    landmark_outside = [{
        "bbox": np.array([220.0, 120.0, 420.0, 360.0]),
        "det_score": 0.95,
        "kps": np.array([[110.0, 200.0], [360.0, 200.0], [320.0, 240.0], [290.0, 290.0], [350.0, 290.0]]),
    }]
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=landmark_outside):
        with pytest.raises(FacePositioningError) as err:
            face_engine.validate_face_in_guide(good_img)
        assert err.value.code == "FACE_PARTIALLY_OUTSIDE_GUIDE"

    too_small = [{"bbox": np.array([295.0, 215.0, 345.0, 265.0]), "det_score": 0.95, "kps": None}]
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=too_small):
        with pytest.raises(FacePositioningError) as err:
            face_engine.validate_face_in_guide(good_img)
        assert err.value.code == "FACE_TOO_SMALL"

    too_large = [{"bbox": np.array([120.0, 20.0, 520.0, 440.0]), "det_score": 0.95, "kps": None}]
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=too_large):
        with pytest.raises(FacePositioningError) as err:
            face_engine.validate_face_in_guide(good_img)
        assert err.value.code == "FACE_TOO_LARGE"

    dark_flat_img = np.full((480, 640, 3), 5, dtype=np.uint8)
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=_centered_detection()):
        with pytest.raises(FacePositioningError) as err:
            face_engine.validate_face_in_guide(dark_flat_img)
        assert err.value.code == "FACE_QUALITY_TOO_LOW"

    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=_centered_detection()):
        ok = face_engine.validate_face_in_guide(good_img)
        assert ok["valid"] is True
        assert ok["code"] == "POSITION_OK"
        assert ok["face_count"] == 1


# ---------------------------------------------------------------------------
# 2. Check-Position Endpoint & Face Stage Transitions
# ---------------------------------------------------------------------------

def test_check_position_endpoint_requires_auth_and_reports_positioning_state(isolated_client):
    client, _ = isolated_client
    b64 = "data:image/jpeg;base64," + base64.b64encode(_jpeg_bytes()).decode("ascii")

    assert client.post("/api/v1/face/check-position", json={"image_base64": b64}).status_code == 401

    auth = _register_and_login(client, "pos_user")
    assert client.post(
        "/api/v1/face/check-position",
        json={"image_base64": b64},
        cookies=auth["cookies"],
    ).status_code == 403

    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=[]), \
            patch.object(face_engine, "extract_face_embedding") as extract_mock:
        bad = client.post("/api/v1/face/check-position", json={"image_base64": b64}, **auth)
    assert bad.status_code == 200
    assert bad.json()["valid"] is False
    assert bad.json()["code"] == "NO_FACE_DETECTED"
    assert bad.json()["stages"]["positioning"]["state"] == "FAILED"
    extract_mock.assert_not_called()

    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=_centered_detection()), \
            patch.object(face_engine, "extract_face_embedding") as extract_mock:
        good = client.post("/api/v1/face/check-position", json={"image_base64": b64}, **auth)
    assert good.status_code == 200
    assert good.json()["valid"] is True
    assert good.json()["stages"]["positioning"]["state"] == "PASSED"
    extract_mock.assert_not_called()


def test_face_positioning_and_pad_failures_stop_downstream_stages(isolated_client):
    client, _ = isolated_client
    auth = _register_and_login(client, "face_stage_user")

    # Positioning failure blocks active challenge, passive PAD, AND ArcFace
    ch_pos = _issue_face_challenge(client, auth, "enrollment")
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=[]), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock()) as pad_mock, \
            patch.object(face_engine, "extract_face_embedding") as arcface_mock:
        res_pos = client.post("/api/v1/face/enroll", data={"challenge_id": ch_pos}, files=_five_uploads(), **auth)
    assert res_pos.status_code == 422
    stages = res_pos.json()["detail"]["stages"]
    assert stages["positioning"]["state"] == "FAILED"
    assert stages["active_challenge"]["state"] == "NOT_STARTED"
    assert stages["anti_spoofing"]["state"] == "NOT_STARTED"
    assert stages["identity_matching"]["state"] == "NOT_STARTED"
    pad_mock.assert_not_awaited()
    arcface_mock.assert_not_called()

    # Active challenge failure stops passive PAD AND ArcFace
    ch_act = _issue_face_challenge(client, auth, "enrollment")
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=_centered_detection()), \
            patch.object(face_engine, "validate_active_face_challenge", side_effect=ActiveChallengeError("CHALLENGE_STATIC_FRAMES", "Static frames")), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock()) as pad_mock, \
            patch.object(face_engine, "extract_face_embedding") as arcface_mock:
        res_act = client.post("/api/v1/face/enroll", data={"challenge_id": ch_act}, files=_five_uploads(), **auth)
    assert res_act.status_code == 422
    stages = res_act.json()["detail"]["stages"]
    assert stages["positioning"]["state"] == "PASSED"
    assert stages["active_challenge"]["state"] == "FAILED"
    assert stages["anti_spoofing"]["state"] == "NOT_STARTED"
    assert stages["identity_matching"]["state"] == "NOT_STARTED"
    pad_mock.assert_not_awaited()
    arcface_mock.assert_not_called()

    # Face PAD spoof rejection stops ArcFace
    ch_spoof = _issue_face_challenge(client, auth, "enrollment")
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=_centered_detection()), \
            patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock(return_value=_spoof_face_result())), \
            patch("app.api.face_routes.run_minifasnet_frames_async", new=AsyncMock(return_value=_minifasnet_result(is_live=True))), \
            patch.object(face_engine, "extract_face_embedding") as arcface_mock:
        res_spoof = client.post("/api/v1/face/enroll", data={"challenge_id": ch_spoof}, files=_five_uploads(), **auth)
    assert res_spoof.status_code == 422
    stages = res_spoof.json()["detail"]["stages"]
    assert stages["positioning"]["state"] == "PASSED"
    assert stages["active_challenge"]["state"] == "PASSED"
    assert stages["anti_spoofing"]["state"] == "FAILED"
    assert stages["identity_matching"]["state"] == "NOT_STARTED"
    assert stages["final_result"]["state"] == "FAILED"
    arcface_mock.assert_not_called()

    # Face PAD unavailable fails closed (503) with ERROR state and stops ArcFace
    ch_err = _issue_face_challenge(client, auth, "enrollment")
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=_centered_detection()), \
            patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock(side_effect=LivenessInferenceError("down"))), \
            patch.object(face_engine, "extract_face_embedding") as arcface_mock:
        res_err = client.post("/api/v1/face/enroll", data={"challenge_id": ch_err}, files=_five_uploads(), **auth)
    assert res_err.status_code == 503
    stages = res_err.json()["detail"]["stages"]
    assert stages["anti_spoofing"]["state"] == "ERROR"
    assert stages["identity_matching"]["state"] == "NOT_STARTED"
    assert stages["final_result"]["state"] == "ERROR"
    arcface_mock.assert_not_called()

    # Successful enrollment then impostor verification: active+PAD PASSED vs identity FAILED
    ch_ok = _issue_face_challenge(client, auth, "enrollment")
    enrolled_emb = _unit_emb(512, seed=1)
    impostor_emb = _unit_emb(512, seed=99)
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=_centered_detection()), \
            patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock(return_value=_live_face_result())), \
            patch("app.api.face_routes.run_minifasnet_frames_async", new=AsyncMock(return_value=_minifasnet_result(is_live=True))), \
            patch.object(face_engine, "extract_face_embedding", return_value=(enrolled_emb, 0.91, {"det_score": 0.96})):
        ok_enroll = client.post("/api/v1/face/enroll", data={"challenge_id": ch_ok}, files=_five_uploads(), **auth)
    assert ok_enroll.status_code == 200
    assert all(s["state"] == "PASSED" for s in ok_enroll.json()["stages"].values())

    ch_verify = _issue_face_challenge(client, auth, "verification")
    with patch.object(face_engine, "_detect_faces_with_landmarks", return_value=_centered_detection()), \
            patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
            patch("app.api.face_routes.run_liveness_frames_async", new=AsyncMock(return_value=_live_face_result())), \
            patch("app.api.face_routes.run_minifasnet_frames_async", new=AsyncMock(return_value=_minifasnet_result(is_live=True))), \
            patch.object(face_engine, "extract_face_embedding", return_value=(impostor_emb, 0.91, {"det_score": 0.96})):
        impostor_verify = client.post("/api/v1/face/verify", data={"challenge_id": ch_verify}, files=_five_uploads(), **auth)
    assert impostor_verify.status_code == 200
    v_stages = impostor_verify.json()["stages"]
    assert v_stages["active_challenge"]["state"] == "PASSED"
    assert v_stages["anti_spoofing"]["state"] == "PASSED"
    assert v_stages["identity_matching"]["state"] == "FAILED"
    assert v_stages["final_result"]["state"] == "FAILED"


# ---------------------------------------------------------------------------
# 3. Voice Stage Transitions & Browser Audio Preprocessing Tests
# ---------------------------------------------------------------------------

def test_voice_stages_enforce_quality_and_pad_before_ecapa_and_whisper(isolated_client):
    client, _ = isolated_client
    auth = _register_and_login(client, "voice_stage_user")

    ch = client.get("/api/v1/voice/challenge", params={"purpose": "enrollment"}, cookies=auth["cookies"])
    assert ch.status_code == 200
    ch_id = ch.json()["challenge_id"]
    ch_phrase = ch.json()["challenge_phrase"]

    # Silent audio fails at audio_quality BEFORE Voice PAD, ECAPA, or Whisper
    silent = io.BytesIO()
    sf.write(silent, np.zeros(16000 * 2, dtype=np.float32), 16000, format="WAV")
    with patch("app.api.voice_routes.run_voice_antispoof_async", new=AsyncMock()) as pad_mock, \
            patch.object(voice_engine, "extract_voice_embedding") as ecapa_mock, \
            patch.object(voice_engine, "transcribe_audio") as whisper_mock:
        q_fail = client.post(
            "/api/v1/voice/enroll",
            data={"challenge_id": ch_id},
            files={"file": ("silent.wav", silent.getvalue(), "audio/wav")},
            **auth,
        )
    assert q_fail.status_code == 422
    q_stages = q_fail.json()["detail"]["stages"]
    assert q_stages["challenge_capture"]["state"] == "PASSED"
    assert q_stages["audio_quality"]["state"] == "FAILED"
    assert q_stages["anti_spoofing"]["state"] == "NOT_STARTED"
    pad_mock.assert_not_awaited()
    ecapa_mock.assert_not_called()
    whisper_mock.assert_not_called()

    # Voice PAD spoof rejection stops ECAPA & Whisper
    wav = _wav_bytes()
    with patch("app.api.voice_routes.run_voice_antispoof_async", new=AsyncMock(return_value={"is_genuine": False})), \
            patch.object(voice_engine, "extract_voice_embedding") as ecapa_mock, \
            patch.object(voice_engine, "transcribe_audio") as whisper_mock:
        pad_fail = client.post(
            "/api/v1/voice/enroll",
            data={"challenge_id": ch_id},
            files={"file": ("spoof.wav", wav, "audio/wav")},
            **auth,
        )
    assert pad_fail.status_code == 422
    p_stages = pad_fail.json()["detail"]["stages"]
    assert p_stages["audio_quality"]["state"] == "PASSED"
    assert p_stages["anti_spoofing"]["state"] == "FAILED"
    assert p_stages["identity_matching"]["state"] == "NOT_STARTED"
    assert p_stages["challenge_verification"]["state"] == "NOT_STARTED"
    ecapa_mock.assert_not_called()
    whisper_mock.assert_not_called()

    # Voice PAD unavailable fails closed (503) with ERROR state and stops ECAPA & Whisper
    with patch("app.api.voice_routes.run_voice_antispoof_async", new=AsyncMock(side_effect=VoicePADInferenceError("pad down"))), \
            patch.object(voice_engine, "extract_voice_embedding") as ecapa_mock, \
            patch.object(voice_engine, "transcribe_audio") as whisper_mock:
        pad_err = client.post(
            "/api/v1/voice/enroll",
            data={"challenge_id": ch_id},
            files={"file": ("err.wav", wav, "audio/wav")},
            **auth,
        )
    assert pad_err.status_code == 503
    e_stages = pad_err.json()["detail"]["stages"]
    assert e_stages["anti_spoofing"]["state"] == "ERROR"
    assert e_stages["identity_matching"]["state"] == "NOT_STARTED"
    ecapa_mock.assert_not_called()
    whisper_mock.assert_not_called()

    # Genuine enrollment succeeds with all 6 stages PASSED
    emb = _unit_emb(192, seed=5)
    with patch("app.api.voice_routes.run_voice_antispoof_async", new=AsyncMock(return_value={"is_genuine": True})), \
            patch.object(voice_engine, "extract_voice_embedding", return_value=(emb, 0.9, {"duration_sec": 2.0, "sample_rate": 16000, "snr_db": 24.0, "clipping_ratio": 0.0, "rms_energy": 0.2})), \
            patch.object(voice_engine, "transcribe_audio", return_value=ch_phrase):
        enrolled = client.post(
            "/api/v1/voice/enroll",
            data={"challenge_id": ch_id},
            files={"file": ("ok.wav", wav, "audio/wav")},
            **auth,
        )
    assert enrolled.status_code == 200
    assert all(s["state"] == "PASSED" for s in enrolled.json()["stages"].values())


def test_polyphase_resampling_and_opus_ogg_decoding():
    # 48 kHz & 44.1 kHz WAV resampling to 16 kHz preserves 180 Hz tone cleanly
    for orig_sr in (48000, 44100):
        wav = _wav_bytes(duration_sec=1.5, sr=orig_sr, f0=180.0)
        audio, out_sr = voice_engine.decode_audio_payload(wav, "browser.wav")
        assert out_sr == 16000
        assert audio.dtype == np.float32
        assert abs(len(audio) - 24000) <= 5
        spectrum = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(len(audio), 1.0 / 16000)
        peak_freq = freqs[int(np.argmax(spectrum))]
        assert abs(peak_freq - 180.0) < 3.0

    # Encode stereo 48 kHz OGG/Opus in memory via PyAV (simulating browser Opus codec)
    bio = io.BytesIO()
    with av.open(bio, mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=48000)
        stream.layout = "stereo"
        t = np.linspace(0, 1.5, 48000 * 3 // 2, endpoint=False)
        mono = (0.4 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
        stereo = np.vstack([mono, mono])
        frame = av.AudioFrame.from_ndarray(stereo, format="fltp", layout="stereo")
        frame.sample_rate = 48000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)

    decoded, decoded_sr = voice_engine.decode_audio_payload(bio.getvalue(), "mic.ogg")
    assert decoded_sr == 16000
    assert decoded.dtype == np.float32
    assert len(decoded) > 20000
