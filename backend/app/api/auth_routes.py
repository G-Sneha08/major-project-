from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session

from app.config import settings
from app.core.auth import (
    clear_auth_cookies,
    create_raw_tokens,
    get_current_user,
    hash_secret,
    require_csrf,
    set_auth_cookies,
    utc_now,
    validate_request_origin,
)
from app.core.passwords import verify_password
from app.database import get_db
from app.models.user import AccountSession
from app.schemas.auth import CurrentUserResponse, LoginRequest


router = APIRouter(prefix="/auth", tags=["Account Authentication"])


def _create_session(db: Session, user_id: str, response: JSONResponse) -> str:
    session_token, csrf_token = create_raw_tokens()
    now = utc_now()
    session = AccountSession(
        session_token_hash=hash_secret(session_token),
        csrf_token_hash=hash_secret(csrf_token),
        user_id=user_id,
        created_at=now,
        expires_at=now + timedelta(seconds=settings.SESSION_TTL_SECONDS),
    )
    db.add(session)
    db.commit()
    set_auth_cookies(response, session_token, csrf_token)
    return csrf_token


@router.post("/login")
async def login(request: Request, credentials: LoginRequest, db: Session = Depends(get_db)):
    validate_request_origin(request)
    from app.models.user import User

    user = db.query(User).filter(User.user_id == credentials.user_id).first()
    if user is None or not user.password_hash or not verify_password(credentials.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid account credentials.")

    session_token, csrf_token = create_raw_tokens()
    now = utc_now()
    session = AccountSession(
        session_token_hash=hash_secret(session_token),
        csrf_token_hash=hash_secret(csrf_token),
        user_id=user.user_id,
        created_at=now,
        expires_at=now + timedelta(seconds=settings.SESSION_TTL_SECONDS),
    )
    db.add(session)
    db.commit()

    response = JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "authenticated": True,
            "csrf_token": csrf_token,
            "user": {
                "id": user.id,
                "user_id": user.user_id,
                "full_name": user.full_name,
                "email": user.email,
            },
        },
    )
    set_auth_cookies(response, session_token, csrf_token)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/me", response_model=CurrentUserResponse)
def current_user(request: Request, user=Depends(get_current_user), db: Session = Depends(get_db)):
    raw_session_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    session = db.query(AccountSession).filter(
        AccountSession.session_token_hash == hash_secret(raw_session_token),
        AccountSession.user_id == user.user_id,
        AccountSession.revoked_at.is_(None),
        AccountSession.expires_at > utc_now(),
    ).first()
    if session is None:
        raise HTTPException(status_code=401, detail="Session is missing or expired.")

    raw_csrf = request.cookies.get(settings.CSRF_COOKIE_NAME)
    if not raw_csrf:
        raise HTTPException(status_code=401, detail="Session security state is missing.")
    if hash_secret(raw_csrf) != session.csrf_token_hash:
        raise HTTPException(status_code=401, detail="Session security state is invalid.")

    return CurrentUserResponse(
        id=user.id,
        user_id=user.user_id,
        full_name=user.full_name,
        email=user.email,
        csrf_token=raw_csrf,
        created_at=user.created_at,
    )


@router.post("/logout")
def logout(request: Request, user=Depends(require_csrf), db: Session = Depends(get_db)):
    raw_session_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    session = db.query(AccountSession).filter(
        AccountSession.session_token_hash == hash_secret(raw_session_token),
        AccountSession.user_id == user.user_id,
        AccountSession.revoked_at.is_(None),
    ).first()
    if session is not None:
        session.revoked_at = utc_now()
        db.commit()

    response = JSONResponse(status_code=status.HTTP_200_OK, content={"logged_out": True})
    clear_auth_cookies(response)
    response.headers["Cache-Control"] = "no-store"
    return response
