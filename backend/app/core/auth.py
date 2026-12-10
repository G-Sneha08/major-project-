from datetime import datetime, timedelta, timezone
import hashlib
import secrets

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.models.user import AccountSession, User


def utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def create_raw_tokens() -> tuple[str, str]:
    return secrets.token_urlsafe(32), secrets.token_urlsafe(32)


def is_secure_cookie() -> bool:
    return settings.SESSION_COOKIE_SECURE or settings.APP_ENVIRONMENT.lower() == "production"


def validate_request_origin(request: Request) -> None:
    origin = request.headers.get("origin")
    referer = request.headers.get("referer")
    source = origin
    if source is None and referer:
        from urllib.parse import urlsplit

        parsed = urlsplit(referer)
        source = f"{parsed.scheme}://{parsed.netloc}"
    if source is not None and source not in settings.cors_origins:
        raise HTTPException(status_code=403, detail="Request origin is not allowed.")


def set_auth_cookies(response, session_token: str, csrf_token: str) -> None:
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=session_token,
        httponly=True,
        secure=is_secure_cookie(),
        samesite="lax",
        max_age=settings.SESSION_TTL_SECONDS,
        path="/",
    )
    response.set_cookie(
        key=settings.CSRF_COOKIE_NAME,
        value=csrf_token,
        httponly=False,
        secure=is_secure_cookie(),
        samesite="lax",
        max_age=settings.SESSION_TTL_SECONDS,
        path="/",
    )


def clear_auth_cookies(response) -> None:
    response.delete_cookie(settings.SESSION_COOKIE_NAME, path="/")
    response.delete_cookie(settings.CSRF_COOKIE_NAME, path="/")


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User:
    raw_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not raw_token:
        raise HTTPException(status_code=401, detail="Authentication required.")

    session = db.query(AccountSession).filter(
        AccountSession.session_token_hash == hash_secret(raw_token),
        AccountSession.revoked_at.is_(None),
        AccountSession.expires_at > utc_now(),
    ).first()
    if session is None:
        raise HTTPException(status_code=401, detail="Session is missing, expired, or revoked.")

    user = db.query(User).filter(User.user_id == session.user_id).first()
    if user is None:
        raise HTTPException(status_code=401, detail="Authenticated account no longer exists.")
    return user


def require_csrf(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> User:
    validate_request_origin(request)
    cookie_token = request.cookies.get(settings.CSRF_COOKIE_NAME)
    header_token = request.headers.get("x-csrf-token")
    raw_session_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not cookie_token or not header_token or cookie_token != header_token or not raw_session_token:
        raise HTTPException(status_code=403, detail="CSRF validation failed.")

    session = db.query(AccountSession).filter(
        AccountSession.session_token_hash == hash_secret(raw_session_token),
        AccountSession.user_id == user.user_id,
        AccountSession.revoked_at.is_(None),
        AccountSession.expires_at > utc_now(),
    ).first()
    if session is None or not secrets.compare_digest(session.csrf_token_hash, hash_secret(header_token)):
        raise HTTPException(status_code=403, detail="CSRF validation failed.")
    return user


def resolve_target_user_id(supplied_user_id: str | None, current_user: User) -> str:
    if supplied_user_id not in (None, "") and supplied_user_id != current_user.user_id:
        raise HTTPException(
            status_code=403,
            detail="The supplied user ID does not belong to the authenticated account.",
        )
    return current_user.user_id
