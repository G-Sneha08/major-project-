import asyncio
import base64
import json
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
import torch
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api import voice_routes
from app.api.face_routes import list_users
from app.core.voice_engine import VoiceEngine
from app.core.voice_antispoof_runner import VoicePADInferenceError
from app.database import Base
from app.models.user import AuthLog, BiometricTemplate, User, VoiceChallenge
from app.security.encryption import decrypt_embedding
from app.main import app


class JsonRequest:
    headers = {"content-type": "application/json"}

    def __init__(self, body):
        self.body = body

    async def json(self):
        return self.body


class FixedClassifier:
    def encode_batch(self, signal):
        return torch.ones((signal.shape[0], 1, 192), dtype=torch.float32)


class VoiceRouteTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=self.engine)
        self.session = sessionmaker(bind=self.engine)()
        self.user_id = "voice_test_user"
        self.user = User(user_id=self.user_id, full_name="Voice Test")
        self.other_user = User(user_id="other_voice_user", full_name="Other Voice")
        self.session.add_all([self.user, self.other_user])
        self.session.commit()
        self.audio = np.full(32000, 0.1, dtype=np.float32)
        self.embedding = np.ones(192, dtype=np.float32)
        self.embedding /= np.linalg.norm(self.embedding)
        self.quality_details = {
            "duration_sec": 2.0,
            "sample_rate": 16000,
            "snr_db": 20.0,
            "clipping_ratio": 0.0,
            "rms_energy": 0.1,
            "active_frame_ratio": 1.0,
            "quality_status": "ACCEPTABLE",
            "quality_message": "Audio quality is acceptable.",
        }

    def tearDown(self):
        self.session.close()
        self.engine.dispose()

    def _challenge(self, purpose, user=None):
        return voice_routes.get_challenge_phrase(
            purpose=purpose,
            current_user=user or self.user,
            db=self.session,
        )

    def _audio_mocks(self, transcription):
        return (
            patch.object(
                voice_routes.voice_engine,
                "decode_audio_payload",
                return_value=(self.audio, 16000),
            ),
            patch.object(
                voice_routes.voice_engine,
                "extract_voice_embedding",
                return_value=(self.embedding, 0.9, self.quality_details),
            ),
            patch.object(
                voice_routes.voice_engine,
                "transcribe_audio",
                return_value=transcription,
            ),
            patch(
                "app.api.voice_routes.run_voice_antispoof_async",
                new=AsyncMock(return_value={"is_genuine": True}),
            ),
        )

    def test_enrollment_encrypts_192d_embedding_and_consumes_challenge(self):
        challenge = self._challenge("enrollment")
        decode, extract, transcribe, pad = self._audio_mocks(challenge.challenge_phrase)

        with decode, extract, transcribe, pad:
            response = asyncio.run(voice_routes.enroll_voice(
                JsonRequest({
                    "user_id": self.user_id,
                    "challenge_id": challenge.challenge_id,
                    "audio_base64": base64.b64encode(b"mock audio").decode("ascii"),
                }),
                current_user=self.user,
                db=self.session,
            ))

        self.assertEqual(response.status, "ENROLLED")
        self.assertEqual(response.embedding_dim, 192)
        self.assertEqual(response.phrase_result, "PASS")
        template = self.session.query(BiometricTemplate).filter_by(
            user_id=self.user_id,
            modality="voice",
        ).one()
        self.assertNotEqual(template.encrypted_embedding, self.embedding.tobytes())
        decrypted = decrypt_embedding(
            template.encrypted_embedding,
            template.iv_nonce,
            template.auth_tag,
            associated_data=self.user_id.encode("utf-8"),
        )
        np.testing.assert_allclose(decrypted, self.embedding)
        consumed = self.session.query(VoiceChallenge).filter_by(
            challenge_id=challenge.challenge_id,
        ).one()
        self.assertEqual(consumed.user_id, self.user_id)
        self.assertIsNotNone(consumed.consumed_at)
        with self.assertRaises(HTTPException) as error:
            voice_routes._get_valid_challenge(
                self.session,
                challenge.challenge_id,
                "enrollment",
                user_id=self.user_id,
            )
        self.assertEqual(error.exception.status_code, 409)

    def test_verification_rejects_correct_speaker_when_phrase_fails(self):
        enrollment_challenge = self._challenge("enrollment")
        decode, extract, transcribe, pad = self._audio_mocks(enrollment_challenge.challenge_phrase)
        with decode, extract, transcribe, pad:
            asyncio.run(voice_routes.enroll_voice(
                JsonRequest({
                    "user_id": self.user_id,
                    "challenge_id": enrollment_challenge.challenge_id,
                    "audio_base64": base64.b64encode(b"mock audio").decode("ascii"),
                }),
                current_user=self.user,
                db=self.session,
            ))

        verification_challenge = self._challenge("verification")
        decode, extract, transcribe, pad = self._audio_mocks("")
        with decode, extract, transcribe, pad:
            response = asyncio.run(voice_routes.verify_voice(
                JsonRequest({
                    "user_id": self.user_id,
                    "challenge_id": verification_challenge.challenge_id,
                    "audio_base64": base64.b64encode(b"mock audio").decode("ascii"),
                }),
                current_user=self.user,
                db=self.session,
            ))

        self.assertEqual(response.speaker_identity, "MATCH")
        self.assertFalse(response.phrase_matched)
        self.assertFalse(response.is_match)
        self.assertEqual(response.decision, "MISMATCH")
        audit_log = self.session.query(AuthLog).filter_by(
            attempt_id=response.attempt_id,
        ).one()
        self.assertEqual(audit_log.is_match, 0)
        self.assertEqual(audit_log.decision, "MISMATCH")

        valid_challenge = self._challenge("verification")
        decode, extract, transcribe, pad = self._audio_mocks(valid_challenge.challenge_phrase)
        with decode, extract, transcribe, pad:
            accepted = asyncio.run(voice_routes.verify_voice(
                JsonRequest({
                    "user_id": self.user_id,
                    "challenge_id": valid_challenge.challenge_id,
                    "audio_base64": base64.b64encode(b"mock audio").decode("ascii"),
                }),
                current_user=self.user,
                db=self.session,
            ))
        self.assertTrue(accepted.is_match)
        self.assertTrue(accepted.phrase_matched)
        self.assertEqual(accepted.voice_pad_status, "PASS")
        self.assertEqual(accepted.decision, "MATCH")

    def test_spoofed_enrollment_does_not_create_or_replace_template(self):
        challenge = self._challenge("enrollment")
        existing = BiometricTemplate(
            user_id=self.user_id,
            modality="voice",
            encrypted_embedding=b"existing-ciphertext",
            iv_nonce="00" * 12,
            auth_tag="00" * 16,
            embedding_dim=192,
            source_filename="existing",
        )
        self.session.add(existing)
        self.session.commit()
        decode, extract, transcribe, _ = self._audio_mocks(challenge.challenge_phrase)
        pad = patch(
            "app.api.voice_routes.run_voice_antispoof_async",
            new=AsyncMock(return_value={"is_genuine": False}),
        )

        with decode, extract as extract_mock, transcribe, pad:
            with self.assertRaises(HTTPException) as error:
                asyncio.run(voice_routes.enroll_voice(
                    JsonRequest({
                        "user_id": self.user_id,
                        "challenge_id": challenge.challenge_id,
                        "audio_base64": base64.b64encode(b"mock audio").decode("ascii"),
                    }),
                    current_user=self.user,
                    db=self.session,
                ))

        self.assertEqual(error.exception.status_code, 422)
        self.assertEqual(error.exception.detail["code"], "VOICE_SPOOF_REJECTED")
        extract_mock.assert_not_called()
        stored = self.session.query(BiometricTemplate).filter_by(
            user_id=self.user_id,
            modality="voice",
        ).one()
        self.assertEqual(stored.encrypted_embedding, b"existing-ciphertext")

    def test_voice_pad_inference_failure_does_not_create_template(self):
        challenge = self._challenge("enrollment")
        decode, extract, transcribe, _ = self._audio_mocks(challenge.challenge_phrase)
        pad = patch(
            "app.api.voice_routes.run_voice_antispoof_async",
            new=AsyncMock(side_effect=VoicePADInferenceError("failed")),
        )

        with decode, extract as extract_mock, transcribe, pad:
            with self.assertRaises(HTTPException) as error:
                asyncio.run(voice_routes.enroll_voice(
                    JsonRequest({
                        "challenge_id": challenge.challenge_id,
                        "audio_base64": base64.b64encode(b"mock audio").decode("ascii"),
                    }),
                    current_user=self.user,
                    db=self.session,
                ))

        self.assertEqual(error.exception.status_code, 503)
        extract_mock.assert_not_called()
        self.assertIsNone(self.session.query(BiometricTemplate).filter_by(
            user_id=self.user_id,
            modality="voice",
        ).first())

    def test_spoofed_voice_verification_rejects_before_ecapa_and_whisper(self):
        enrollment_challenge = self._challenge("enrollment")
        decode, extract, transcribe, pad = self._audio_mocks(enrollment_challenge.challenge_phrase)
        with decode, extract, transcribe, pad:
            asyncio.run(voice_routes.enroll_voice(
                JsonRequest({
                    "user_id": self.user_id,
                    "challenge_id": enrollment_challenge.challenge_id,
                    "audio_base64": base64.b64encode(b"mock audio").decode("ascii"),
                }),
                current_user=self.user,
                db=self.session,
            ))

        verification_challenge = self._challenge("verification")
        decode, extract, transcribe, _ = self._audio_mocks(verification_challenge.challenge_phrase)
        spoof_pad = patch(
            "app.api.voice_routes.run_voice_antispoof_async",
            new=AsyncMock(return_value={"is_genuine": False}),
        )
        with decode, extract as extract_mock, transcribe as transcribe_mock, spoof_pad:
            response = asyncio.run(voice_routes.verify_voice(
                JsonRequest({
                    "user_id": self.user_id,
                    "challenge_id": verification_challenge.challenge_id,
                    "audio_base64": base64.b64encode(b"mock audio").decode("ascii"),
                }),
                current_user=self.user,
                db=self.session,
            ))

        self.assertEqual(response.status_code, 422)
        body = json.loads(response.body)
        self.assertEqual(body["voice_pad_status"], "REJECTED")
        extract_mock.assert_not_called()
        transcribe_mock.assert_not_called()

    def test_challenge_purpose_expiry_and_ownership_are_enforced(self):
        challenge = self._challenge("enrollment")
        with self.assertRaises(HTTPException) as wrong_purpose:
            voice_routes._get_valid_challenge(
                self.session,
                challenge.challenge_id,
                "verification",
                user_id=self.user_id,
            )
        self.assertEqual(wrong_purpose.exception.status_code, 400)

        with self.assertRaises(HTTPException) as wrong_owner:
            voice_routes._get_valid_challenge(
                self.session,
                challenge.challenge_id,
                "enrollment",
                user_id=self.other_user.user_id,
            )
        self.assertEqual(wrong_owner.exception.status_code, 403)

        challenge_record = self.session.query(VoiceChallenge).filter_by(
            challenge_id=challenge.challenge_id,
        ).one()
        challenge_record.expires_at = voice_routes._utc_now_naive()
        self.session.commit()
        with self.assertRaises(HTTPException) as expired:
            voice_routes._get_valid_challenge(
                self.session,
                challenge.challenge_id,
                "enrollment",
                user_id=self.user_id,
            )
        self.assertEqual(expired.exception.status_code, 409)

    def test_ecapa_embedding_is_normalized_to_192_dimensions(self):
        engine = object.__new__(VoiceEngine)
        engine.classifier = FixedClassifier()

        embedding, quality, _ = engine.extract_voice_embedding(self.audio, 16000)

        self.assertEqual(embedding.shape, (192,))
        self.assertAlmostEqual(float(np.linalg.norm(embedding)), 1.0, places=5)
        self.assertGreater(quality, 0.0)

    def test_user_listing_includes_face_and_voice_enrollment_for_current_user_only(self):
        self.session.add_all([
            BiometricTemplate(
                user_id=self.user_id,
                modality="face",
                encrypted_embedding=b"face",
                iv_nonce="00" * 12,
                auth_tag="00" * 16,
                embedding_dim=512,
            ),
            BiometricTemplate(
                user_id=self.user_id,
                modality="voice",
                encrypted_embedding=b"voice",
                iv_nonce="11" * 12,
                auth_tag="11" * 16,
                embedding_dim=192,
            ),
            BiometricTemplate(
                user_id=self.other_user.user_id,
                modality="face",
                encrypted_embedding=b"other-face",
                iv_nonce="22" * 12,
                auth_tag="22" * 16,
                embedding_dim=512,
            ),
        ])
        self.session.commit()

        users = list_users(current_user=self.user, db=self.session)

        self.assertEqual(len(users), 1)
        self.assertEqual(users[0].user_id, self.user_id)
        self.assertTrue(users[0].is_face_enrolled)
        self.assertTrue(users[0].is_voice_enrolled)

    def test_voice_and_face_routes_are_registered_once(self):
        paths = [route.path for route in app.routes]
        for path in (
            "/api/v1/voice/challenge",
            "/api/v1/voice/enroll",
            "/api/v1/voice/verify",
            "/api/v1/face/enroll",
            "/api/v1/face/verify",
        ):
            with self.subTest(path=path):
                self.assertEqual(paths.count(path), 1)


if __name__ == "__main__":
    unittest.main()
