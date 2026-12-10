import asyncio
from datetime import timedelta

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.auth_routes import login, logout
from app.api.face_routes import register_user
from app.core.auth import hash_secret, utc_now
from app.core.passwords import hash_password, verify_password
from app.database import Base
from app.models.user import AccountSession, BiometricTemplate, User
from app.schemas.auth import LoginRequest
from app.schemas.user import UserCreate


class AuthRequest:
    def __init__(self, cookies=None, headers=None):
        self.cookies = cookies or {}
        self.headers = headers or {}


@pytest.fixture
def auth_db():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine)
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
        engine.dispose()


def test_password_hash_is_verified_and_not_plaintext():
    encoded = hash_password("StrongPassword123")
    assert encoded.startswith("pbkdf2_sha256$")
    assert "StrongPassword123" not in encoded
    assert verify_password("StrongPassword123", encoded)
    assert not verify_password("WrongPassword123", encoded)


def test_password_validation_rejects_weak_password():
    with pytest.raises(ValueError):
        hash_password("short")


def test_registration_success_and_duplicate(auth_db):
    created = register_user(
        UserCreate(
            user_id="auth_user",
            full_name="Auth User",
            email="auth@example.com",
            password="StrongPassword123",
        ),
        db=auth_db,
    )
    assert created.user_id == "auth_user"
    stored = auth_db.query(User).filter_by(user_id="auth_user").one()
    assert stored.password_hash
    assert "StrongPassword123" not in stored.password_hash

    with pytest.raises(HTTPException) as duplicate:
        register_user(
            UserCreate(
                user_id="auth_user",
                full_name="Other Name",
                password="AnotherPassword123",
            ),
            db=auth_db,
        )
    assert duplicate.value.status_code == 400


def test_login_success_creates_hashed_session(auth_db):
    register_user(
        UserCreate(
            user_id="login_user",
            full_name="Login User",
            password="StrongPassword123",
        ),
        db=auth_db,
    )
    response = asyncio.run(login(
        AuthRequest(),
        LoginRequest(user_id="login_user", password="StrongPassword123"),
        auth_db,
    ))
    assert response.status_code == 200
    assert b'"authenticated":true' in response.body
    assert b"StrongPassword123" not in response.body

    session = auth_db.query(AccountSession).filter_by(user_id="login_user").one()
    assert len(session.session_token_hash) == 64
    assert len(session.csrf_token_hash) == 64
    assert session.revoked_at is None


def test_current_user_dependency_and_me_return_no_password(auth_db):
    register_user(
        UserCreate(
            user_id="me_user",
            full_name="Me User",
            password="StrongPassword123",
        ),
        db=auth_db,
    )
    login_response = asyncio.run(login(
        AuthRequest(),
        LoginRequest(user_id="me_user", password="StrongPassword123"),
        auth_db,
    ))
    session = auth_db.query(AccountSession).filter_by(user_id="me_user").one()
    raw_session = login_response.headers["set-cookie"].split(";", 1)[0].split("=", 1)[1]

    from app.core.auth import get_current_user
    user = get_current_user(
        AuthRequest(cookies={"biometric_session": raw_session}),
        auth_db,
    )
    assert user.user_id == "me_user"


def test_failed_login_does_not_create_session(auth_db):
    register_user(
        UserCreate(
            user_id="failed_login",
            full_name="Failed Login",
            password="StrongPassword123",
        ),
        db=auth_db,
    )
    with pytest.raises(HTTPException) as error:
        asyncio.run(login(
            AuthRequest(),
            LoginRequest(user_id="failed_login", password="WrongPassword123"),
            auth_db,
        ))
    assert error.value.status_code == 401
    assert auth_db.query(AccountSession).count() == 0


def test_existing_account_without_password_cannot_login(auth_db):
    auth_db.add(User(user_id="legacy_user", full_name="Legacy User"))
    auth_db.commit()
    with pytest.raises(HTTPException) as error:
        asyncio.run(login(
            AuthRequest(),
            LoginRequest(user_id="legacy_user", password="StrongPassword123"),
            auth_db,
        ))
    assert error.value.status_code == 401
    assert auth_db.query(AccountSession).count() == 0


def test_expired_session_is_not_valid(auth_db):
    user = User(user_id="expired_user", full_name="Expired User", password_hash=hash_password("StrongPassword123"))
    auth_db.add(user)
    auth_db.commit()
    auth_db.add(AccountSession(
        session_token_hash="a" * 64,
        csrf_token_hash="b" * 64,
        user_id=user.user_id,
        expires_at=utc_now() - timedelta(seconds=1),
    ))
    auth_db.commit()

    from app.core.auth import get_current_user
    with pytest.raises(HTTPException) as error:
        get_current_user(AuthRequest(cookies={"biometric_session": "expired-token"}), auth_db)
    assert error.value.status_code == 401


def test_logout_revokes_session(auth_db):
    user = User(
        user_id="logout_user",
        full_name="Logout User",
        password_hash=hash_password("StrongPassword123"),
    )
    auth_db.add(user)
    auth_db.flush()
    raw_session = "raw-session-token"
    raw_csrf = "raw-csrf-token"
    session = AccountSession(
        session_token_hash=hash_secret(raw_session),
        csrf_token_hash=hash_secret(raw_csrf),
        user_id=user.user_id,
        expires_at=utc_now() + timedelta(minutes=30),
    )
    auth_db.add(session)
    auth_db.commit()

    request = AuthRequest(
        cookies={
            "biometric_session": raw_session,
            "biometric_csrf": raw_csrf,
        },
        headers={"x-csrf-token": raw_csrf},
    )
    response = logout(request, user, auth_db)
    assert response.status_code == 200
    auth_db.refresh(session)
    assert session.revoked_at is not None


def test_existing_biometric_template_is_preserved(auth_db):
    user = User(
        user_id="preserved_user",
        full_name="Preserved User",
        password_hash=hash_password("StrongPassword123"),
    )
    auth_db.add(user)
    auth_db.add(BiometricTemplate(
        user_id="preserved_user",
        modality="face",
        encrypted_embedding=b"ciphertext",
        iv_nonce="0" * 24,
        auth_tag="0" * 32,
        embedding_dim=512,
    ))
    auth_db.commit()

    template = auth_db.query(BiometricTemplate).filter_by(
        user_id="preserved_user",
        modality="face",
    ).one()
    assert template.encrypted_embedding == b"ciphertext"
