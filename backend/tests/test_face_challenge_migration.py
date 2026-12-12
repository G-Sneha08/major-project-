import asyncio
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import sessionmaker

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.auth import create_raw_tokens, hash_secret, utc_now
from app.core.passwords import hash_password
from app.database import Base, get_db
from app.main import STARTUP_EXCLUDED_TABLES, app, initialize_startup_tables
from app.models.user import AccountSession, AuthLog, BiometricTemplate, FaceChallenge, User, VoiceChallenge
from scripts.init_dev_browser_db import init_dev_browser_db


SQLITE_MIGRATION = backend_dir / "migrations" / "module3_face_challenges_sqlite.sql"
MYSQL_MIGRATION = backend_dir / "migrations" / "module3_face_challenges_mysql.sql"
LEGACY_TABLES = ("users", "account_sessions", "biometric_templates", "auth_logs", "voice_challenges")


def _seed_legacy_isolated_db(db_path: Path):
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    legacy_table_objs = [Base.metadata.tables[name] for name in LEGACY_TABLES]
    Base.metadata.create_all(bind=engine, tables=legacy_table_objs)
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    db = SessionFactory()
    try:
        user = User(
            user_id="existing_alice",
            full_name="Existing Alice",
            email="alice@example.com",
            password_hash=hash_password("StrongPassword123"),
        )
        db.add(user)
        db.flush()
        raw_session, raw_csrf = create_raw_tokens()
        db.add(AccountSession(
            session_token_hash=hash_secret(raw_session),
            csrf_token_hash=hash_secret(raw_csrf),
            user_id="existing_alice",
            expires_at=utc_now() + timedelta(minutes=30),
        ))
        db.add(BiometricTemplate(
            user_id="existing_alice",
            modality="face",
            encrypted_embedding=b"preserved-ciphertext-bytes",
            iv_nonce="ab" * 12,
            auth_tag="cd" * 16,
            embedding_dim=512,
            quality_score=0.93,
            source_filename="legacy.jpg",
        ))
        db.add(AuthLog(
            attempt_id="legacy-attempt-1",
            user_id="existing_alice",
            modality="face",
            similarity_score=0.81,
            threshold=0.45,
            decision="ACCEPT",
            risk_level="LOW",
            is_match=1,
            quality_score=0.93,
        ))
        db.add(VoiceChallenge(
            challenge_id="legacy-voice-ch-1",
            phrase="preserved voice challenge phrase",
            purpose="verification",
            user_id="existing_alice",
            expires_at=utc_now() + timedelta(seconds=60),
        ))
        db.commit()
        cookies = {"biometric_session": raw_session, "biometric_csrf": raw_csrf}
    finally:
        db.close()
    return engine, SessionFactory, cookies


def test_startup_does_not_auto_create_face_challenges_and_fails_closed(tmp_path):
    db_path = tmp_path / "unmigrated_isolated.db"
    engine, SessionFactory, cookies = _seed_legacy_isolated_db(db_path)

    try:
        assert "face_challenges" in STARTUP_EXCLUDED_TABLES
        initialize_startup_tables(engine)
        inspector = inspect(engine)
        table_names = set(inspector.get_table_names())
        for legacy in LEGACY_TABLES:
            assert legacy in table_names
        assert "face_challenges" not in table_names

        def override_get_db():
            db = SessionFactory()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        try:
            async def call_challenge():
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    return await client.get(
                        "/api/v1/face/challenge",
                        params={"purpose": "verification"},
                        cookies=cookies,
                    )

            res = asyncio.run(call_challenge())
            assert res.status_code == 503
            assert res.json()["detail"]["code"] == "FACE_CHALLENGE_MIGRATION_REQUIRED"
        finally:
            app.dependency_overrides.pop(get_db, None)

        assert "face_challenges" not in set(inspect(engine).get_table_names())
    finally:
        engine.dispose()


def test_sqlite_additive_migration_validates_schema_and_preserves_existing_records(tmp_path):
    db_path = tmp_path / "migrated_isolated.db"
    engine, SessionFactory, cookies = _seed_legacy_isolated_db(db_path)

    try:
        migration_sql = SQLITE_MIGRATION.read_text(encoding="utf-8")
        with sqlite3.connect(str(db_path)) as conn:
            conn.executescript(migration_sql)
            # Verify idempotency on second run
            conn.executescript(migration_sql)
            conn.commit()

        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert set(LEGACY_TABLES).issubset(tables)
        assert "face_challenges" in tables

        cols = {col["name"]: col for col in inspector.get_columns("face_challenges")}
        assert set(cols.keys()) == {
            "challenge_id",
            "user_id",
            "purpose",
            "actions_json",
            "created_at",
            "expires_at",
            "consumed_at",
        }
        assert cols["user_id"]["nullable"] is False
        assert cols["consumed_at"]["nullable"] is True
        indexes = {idx["name"] for idx in inspector.get_indexes("face_challenges")}
        assert "ix_face_challenges_user_id" in indexes

        # Verify all pre-existing records and ciphertext remain completely intact
        db = SessionFactory()
        try:
            user = db.query(User).filter_by(user_id="existing_alice").one()
            assert user.full_name == "Existing Alice"
            tmpl = db.query(BiometricTemplate).filter_by(user_id="existing_alice", modality="face").one()
            assert tmpl.encrypted_embedding == b"preserved-ciphertext-bytes"
            assert tmpl.iv_nonce == "ab" * 12
            assert tmpl.auth_tag == "cd" * 16
            log = db.query(AuthLog).filter_by(attempt_id="legacy-attempt-1").one()
            assert log.decision == "ACCEPT"
            v_ch = db.query(VoiceChallenge).filter_by(challenge_id="legacy-voice-ch-1").one()
            assert v_ch.phrase == "preserved voice challenge phrase"
        finally:
            db.close()

        # Verify /face/challenge succeeds once migrated
        def override_get_db():
            db = SessionFactory()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        try:
            async def call_challenge():
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    return await client.get(
                        "/api/v1/face/challenge",
                        params={"purpose": "verification"},
                        cookies=cookies,
                    )

            res = asyncio.run(call_challenge())
            assert res.status_code == 200, res.text
            assert len(res.json()["actions"]) == 2
        finally:
            app.dependency_overrides.pop(get_db, None)

        db = SessionFactory()
        try:
            assert db.query(FaceChallenge).filter_by(user_id="existing_alice").count() == 1
        finally:
            db.close()
    finally:
        engine.dispose()


def test_mysql_additive_migration_structure_and_dev_db_initializer(tmp_path):
    mysql_sql = MYSQL_MIGRATION.read_text(encoding="utf-8")
    upper_sql = mysql_sql.upper()
    assert "CREATE TABLE IF NOT EXISTS FACE_CHALLENGES" in upper_sql
    assert "INDEX IX_FACE_CHALLENGES_USER_ID" in upper_sql
    assert "FOREIGN KEY (USER_ID) REFERENCES USERS(USER_ID)" in upper_sql
    assert "DROP TABLE" not in upper_sql
    assert "ALTER TABLE" not in upper_sql
    assert "TRUNCATE" not in upper_sql

    with pytest.raises(ValueError):
        init_dev_browser_db(tmp_path / "fallback.db")

    dev_db = init_dev_browser_db(tmp_path / "dev_browser_test.db")
    assert dev_db.is_file()
    eng = create_engine(f"sqlite:///{dev_db.as_posix()}")
    try:
        tables = set(inspect(eng).get_table_names())
        assert set(LEGACY_TABLES).issubset(tables)
        assert "face_challenges" in tables
    finally:
        eng.dispose()
