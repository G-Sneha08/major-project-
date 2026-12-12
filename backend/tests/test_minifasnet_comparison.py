import io
import math
import sys
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
import soundfile as sf

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.minifasnet_adapter import (
    DEFAULT_WEIGHTS_PATH,
    EXPECTED_SHA256,
    LICENSE_NAME,
    MiniFASNetV2Adapter,
    crop_patch_for_minifasnet,
    verify_weights_checksum,
)
from app.core.rose_liveness_runner import check_liveness_model_ready, run_liveness_frames
from app.core.voice_antispoof_runner import check_voice_antispoof_ready, run_voice_antispoof
from app.core.voice_engine import voice_engine


def _synthetic_portrait_frame(seed=7, width=640, height=480):
    rng = np.random.RandomState(seed)
    img = np.full((height, width, 3), 128, dtype=np.uint8)
    # Draw face-like oval + eyes + mouth structure inside circle
    cv2.ellipse(img, (320, 240), (90, 120), 0, 0, 360, (165, 185, 215), -1)
    cv2.circle(img, (285, 210), 12, (40, 40, 45), -1)
    cv2.circle(img, (355, 210), 12, (40, 40, 45), -1)
    cv2.ellipse(img, (320, 290), (30, 10), 0, 0, 180, (70, 70, 120), 3)
    noise = rng.randint(-6, 7, size=(height, width, 3), dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _moire_attack_frame(width=640, height=480):
    img = _synthetic_portrait_frame(seed=9, width=width, height=height)
    # Periodic horizontal screen-grid / moire pattern
    for y in range(0, height, 4):
        img[y:y + 1, :, :] = np.clip(img[y:y + 1, :, :].astype(np.int16) - 45, 0, 255).astype(np.uint8)
    return img


def test_official_minifasnetv2_license_and_checksum():
    license_path = DEFAULT_WEIGHTS_PATH.parent / "LICENSE"
    assert license_path.is_file()
    assert LICENSE_NAME.split()[0] in license_path.read_text(encoding="utf-8")
    digest = verify_weights_checksum(DEFAULT_WEIGHTS_PATH, EXPECTED_SHA256)
    assert digest == EXPECTED_SHA256


def test_minifasnetv2_crop_and_side_by_side_comparison_with_rose_youtu():
    if not check_liveness_model_ready(refresh=True):
        pytest.skip("ROSE-Youtu isolated environment (.venv-liveness) is unavailable.")

    adapter = MiniFASNetV2Adapter()
    bbox = [220.0, 120.0, 420.0, 360.0]

    for label, frame_fn in (("synthetic_portrait", _synthetic_portrait_frame), ("synthetic_moire", _moire_attack_frame)):
        frames_bgr = [frame_fn() for _ in range(5)]
        patch = crop_patch_for_minifasnet(frames_bgr[0], bbox)
        assert patch.shape == (80, 80, 3)

        encoded_frames = [cv2.imencode(".jpg", f)[1].tobytes() for f in frames_bgr]
        rose_res = run_liveness_frames(encoded_frames)
        mini_res = adapter.predict_frames(frames_bgr, [bbox] * 5)

        assert rose_res["model_key"] == "combined:test_fold_4"
        assert mini_res["model_key"] == "minifasnet_v2:2.7_80x80"
        assert math.isclose(sum(mini_res["class_probs"]), 1.0, abs_tol=1e-5)
        assert isinstance(rose_res["is_live"], bool)
        assert isinstance(mini_res["is_live"], bool)
        print(
            f"\n[PAD COMPARE:{label}] ROSE-Youtu live={rose_res['is_live']} "
            f"(spoof_p={rose_res['spoof_probability']:.4f}, thresh={rose_res['threshold']:.4f}) | "
            f"MiniFASNetV2 live={mini_res['is_live']} "
            f"(live_p={mini_res['liveness_score']:.4f}, probs={[round(p, 4) for p in mini_res['class_probs']]})"
        )


def test_voice_antispoof_real_inference_on_wav_and_opus():
    if not check_voice_antispoof_ready(refresh=True):
        pytest.skip("Voice anti-spoof runtime is unavailable.")

    # 1. Synthetic harmonic speech-like WAV (16 kHz)
    t = np.linspace(0, 2.0, 32000, endpoint=False)
    voiced = (0.45 * np.sin(2 * np.pi * 175.0 * t) + 0.2 * np.sin(2 * np.pi * 350.0 * t)).astype(np.float32)
    wav_bio = io.BytesIO()
    sf.write(wav_bio, voiced, 16000, format="WAV", subtype="PCM_16")
    wav_audio, wav_sr = voice_engine.decode_audio_payload(wav_bio.getvalue(), "synth.wav")
    wav_res = run_voice_antispoof(wav_audio, wav_sr)
    assert wav_res["model_key"] == "voice_antispoof_svm_tuned_model"
    assert wav_res["threshold"] == pytest.approx(0.077554, abs=1e-6)
    assert wav_res["prediction"] in {"genuine", "spoof"}

    # 2. Browser-like 48 kHz OGG/Opus decoded via PyAV -> 16 kHz
    ogg_bio = io.BytesIO()
    with av.open(ogg_bio, mode="w", format="ogg") as container:
        stream = container.add_stream("libopus", rate=48000)
        stream.layout = "mono"
        t48 = np.linspace(0, 2.0, 96000, endpoint=False)
        sig48 = (0.45 * np.sin(2 * np.pi * 175.0 * t48) + 0.2 * np.sin(2 * np.pi * 350.0 * t48)).astype(np.float32)
        frame = av.AudioFrame.from_ndarray(sig48.reshape(1, -1), format="fltp", layout="mono")
        frame.sample_rate = 48000
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode(None):
            container.mux(pkt)

    opus_audio, opus_sr = voice_engine.decode_audio_payload(ogg_bio.getvalue(), "browser.ogg")
    opus_res = run_voice_antispoof(opus_audio, opus_sr)
    assert opus_res["model_key"] == "voice_antispoof_svm_tuned_model"
    assert opus_res["prediction"] in {"genuine", "spoof"}
    print(
        f"\n[VOICE PAD] WAV score={wav_res['score']:.4f} ({wav_res['prediction']}) | "
        f"Opus->16kHz score={opus_res['score']:.4f} ({opus_res['prediction']})"
    )


def _render_phone_photo_attack(face_bgr):
    canvas = np.full((480, 640, 3), (95, 100, 110), dtype=np.uint8)
    cv2.rectangle(canvas, (175, 45), (465, 445), (20, 20, 24), -1)
    cv2.rectangle(canvas, (190, 75), (450, 415), (235, 240, 245), -1)
    h, w = face_bgr.shape[:2]
    scale = 240.0 / max(h, w)
    resized = cv2.resize(face_bgr, (int(w * scale), int(h * scale)))
    rh, rw = resized.shape[:2]
    y0, x0 = (480 - rh) // 2, (640 - rw) // 2
    screen_face = resized.astype(np.int16)
    screen_face[:, :, 0] += 18
    screen_face = np.clip(screen_face, 0, 255).astype(np.uint8)
    canvas[y0:y0 + rh, x0:x0 + rw] = screen_face
    for yy in range(75, 415, 3):
        canvas[yy:yy + 1, 190:450, :] = np.clip(canvas[yy:yy + 1, 190:450, :].astype(np.int16) - 12, 0, 255).astype(np.uint8)
    overlay = canvas.copy()
    cv2.line(overlay, (200, 100), (435, 390), (255, 255, 255), 20)
    return cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0)


def test_phone_photo_attack_reproduction_blocked_before_arcface():
    """
    Reproduce the phone-photo false acceptance on ROSE-Youtu alone using a real face image
    rendered inside a smartphone bezel with screen glare/scanlines, and prove that the
    remediated pipeline (active challenge + dual passive PAD) blocks it before ArcFace.
    """
    if not check_liveness_model_ready(refresh=True):
        pytest.skip("ROSE-Youtu isolated environment is unavailable.")

    import asyncio
    from unittest.mock import patch
    import httpx
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app.core.face_engine import face_engine
    from app.database import Base, get_db
    from app.main import app
    from app.models.user import BiometricTemplate

    if face_engine.app is None:
        pytest.skip("InsightFace buffalo_l models are unavailable in this environment.")

    sample_face = (
        Path(__file__).resolve().parents[2]
        / ".venv" / "Lib" / "site-packages" / "insightface" / "data" / "images" / "Tom_Hanks_54745.png"
    )
    if not sample_face.is_file():
        pytest.skip("InsightFace sample portrait is missing.")

    orig = cv2.imread(str(sample_face))
    phone_frame = _render_phone_photo_attack(orig)
    det = face_engine.validate_face_in_guide(phone_frame, enforce_circle=True)
    bbox = det["bbox"]

    # 1. Confirm baseline ROSE-Youtu alone falsely accepts this phone-photo attack
    phone_5 = [cv2.imencode(".jpg", phone_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tobytes() for _ in range(5)]
    rose_res = run_liveness_frames(phone_5)
    mini_res = MiniFASNetV2Adapter().predict_frames([phone_frame] * 5, [bbox] * 5)
    assert rose_res["is_live"] is True
    assert mini_res["is_live"] is False
    assert mini_res["predicted_class_index"] == 2  # Screen presentation attack

    # 2. Full ASGI verification test (in-memory SQLite) proves both active static check
    #    and unmocked dual passive PAD block the attack BEFORE ArcFace extract_face_embedding.
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    async def run_scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            reg = await client.post("/api/v1/users/register", json={"user_id": "phone_victim", "full_name": "Phone Victim", "password": "StrongPassword123"})
            assert reg.status_code == 201
            login = await client.post("/api/v1/auth/login", json={"user_id": "phone_victim", "password": "StrongPassword123"})
            assert login.status_code == 200
            cookies = {"biometric_session": login.cookies["biometric_session"], "biometric_csrf": login.cookies["biometric_csrf"]}
            headers = {"X-CSRF-Token": login.json()["csrf_token"]}

            db = TestingSessionLocal()
            db.add(BiometricTemplate(
                user_id="phone_victim", modality="face",
                encrypted_embedding=b"dummy", iv_nonce="00" * 12, auth_tag="00" * 16,
                embedding_dim=512, source_filename="enrolled.jpg",
            ))
            db.commit()
            db.close()

            # A. Static 12 phone-photo frames rejected at Active Challenge BEFORE passive PAD / ArcFace
            ch1 = await client.get("/api/v1/face/challenge", params={"purpose": "verification"}, cookies=cookies)
            ch1_id = ch1.json()["challenge_id"]
            jpg_12 = [("liveness_frames", (f"p-{i}.jpg", cv2.imencode(".jpg", phone_frame)[1].tobytes(), "image/jpeg")) for i in range(12)]
            with patch.object(face_engine, "extract_face_embedding") as arcface_mock:
                res1 = await client.post("/api/v1/face/verify", data={"challenge_id": ch1_id}, files=jpg_12, cookies=cookies, headers=headers)
            assert res1.status_code == 422
            assert res1.json()["detail"]["code"] == "CHALLENGE_STATIC_FRAMES"
            assert res1.json()["detail"]["stages"]["active_challenge"]["state"] == "FAILED"
            assert res1.json()["detail"]["stages"]["anti_spoofing"]["state"] == "NOT_STARTED"
            arcface_mock.assert_not_called()

            # B. Even if active challenge is bypassed (e.g. moving phone), unmocked Dual Passive PAD blocks it BEFORE ArcFace
            ch2 = await client.get("/api/v1/face/challenge", params={"purpose": "verification"}, cookies=cookies)
            ch2_id = ch2.json()["challenge_id"]
            with patch.object(face_engine, "validate_active_face_challenge", return_value={"passed": True, "best_frame_idx": 0}), \
                    patch.object(face_engine, "extract_face_embedding") as arcface_mock:
                res2 = await client.post("/api/v1/face/verify", data={"challenge_id": ch2_id}, files=jpg_12, cookies=cookies, headers=headers)
            assert res2.status_code == 422
            assert res2.json()["detail"]["code"] == "LIVENESS_REJECTED"
            assert res2.json()["detail"]["pad_comparison"]["rose_youtu"]["is_live"] is True
            assert res2.json()["detail"]["pad_comparison"]["minifasnet_v2"]["is_live"] is False
            assert res2.json()["detail"]["stages"]["anti_spoofing"]["state"] == "FAILED"
            assert res2.json()["detail"]["stages"]["identity_matching"]["state"] == "NOT_STARTED"
            arcface_mock.assert_not_called()

    try:
        asyncio.run(run_scenario())
    finally:
        app.dependency_overrides.pop(get_db, None)
        engine.dispose()


def test_active_face_challenge_landmark_blink_head_turn_and_static_rejection():
    from unittest.mock import patch
    from app.core.face_engine import ActiveChallengeError, face_engine

    frames = [np.full((120, 120, 3), 110 + 2 * i, dtype=np.uint8) for i in range(12)]
    # Differ in pixel intensity per frame (delta=2.0) while landmarks stay static (rigid photo shifted)
    static_lmks = [
        {"bbox": [20, 20, 100, 100], "det_score": 0.95, "ear": 0.34, "ear_left": 0.34, "ear_right": 0.34, "pitch": 0.0, "yaw": 1.0, "roll": 0.0, "nose_offset_norm": 0.0}
        for _ in range(12)
    ]
    with patch.object(face_engine, "analyze_frame_landmarks", side_effect=static_lmks):
        with pytest.raises(ActiveChallengeError) as err:
            face_engine.validate_active_face_challenge(frames, ["blink", "turn_left"])
        assert err.value.code == "CHALLENGE_STATIC_FRAMES"

    # Simulated live trajectory: blink around frames 3-4 (EAR dips 0.35 -> 0.14 -> 0.35) + turn_left + nod
    ear_seq = [0.35, 0.35, 0.34, 0.14, 0.16, 0.34, 0.35, 0.35, 0.34, 0.35, 0.35, 0.35]
    yaw_seq = [0.0, 0.5, 1.0, 1.2, 2.0, 6.0, 14.0, 19.0, 15.0, 7.0, 2.0, 0.5]
    pitch_seq = [0.0, 0.5, 1.0, 2.0, 1.0, 0.0, -5.0, -12.0, -7.0, -1.0, 0.0, 0.0]
    nose_seq = [0.0, 0.0, 0.01, 0.01, 0.02, 0.04, 0.08, 0.12, 0.09, 0.04, 0.01, 0.0]
    live_lmks = [
        {"bbox": [20, 20, 100, 100], "det_score": 0.95, "ear": ear_seq[i], "ear_left": ear_seq[i], "ear_right": ear_seq[i], "pitch": pitch_seq[i], "yaw": yaw_seq[i], "roll": 0.0, "nose_offset_norm": nose_seq[i]}
        for i in range(12)
    ]
    with patch.object(face_engine, "analyze_frame_landmarks", side_effect=live_lmks):
        ok = face_engine.validate_active_face_challenge(frames, ["blink", "turn_left", "nod"])
        assert ok["passed"] is True
        assert ok["best_frame_idx"] in {0, 1, 11}

    # Wrong turn direction (turn_right required when sequence turned left) must fail
    with patch.object(face_engine, "analyze_frame_landmarks", side_effect=live_lmks):
        with pytest.raises(ActiveChallengeError) as err2:
            face_engine.validate_active_face_challenge(frames, ["blink", "turn_right"])
        assert err2.value.code == "CHALLENGE_ACTION_FAILED"
