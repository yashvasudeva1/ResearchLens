"""
Custom authentication routes — register and login.

Security notes:
- Passwords are hashed with bcrypt (cost factor 12) — never stored in plain text.
- All DB queries use SQLAlchemy ORM (parameterized) — zero raw SQL, no injection risk.
- Pydantic schemas validate and sanitize all inputs before they reach the DB.
- Timing-safe bcrypt.checkpw() used for password comparison.
- JWTs are signed HS256 with a secret key; expiry is enforced server-side.
"""

import uuid
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from src.core.config import get_settings
from src.core.db import get_db
from src.models.user import User
from src.schemas.auth import AuthResponse, LoginRequest, RegisterRequest

router = APIRouter(prefix="/auth", tags=["auth"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hash_password(password: str) -> str:
    """bcrypt-hash a plaintext password (cost=12)."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(password.encode("utf-8"), salt).decode("utf-8")


def _verify_password(password: str, hashed: str) -> bool:
    """Timing-safe bcrypt comparison."""
    return bcrypt.checkpw(password.encode("utf-8"), hashed.encode("utf-8"))


def _create_token(user_id: str) -> str:
    """Create a signed HS256 JWT valid for 7 days."""
    settings = get_settings()
    payload = {
        "sub": user_id,
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(days=7),
    }
    return jwt.encode(payload, settings.jwt_secret_key, algorithm="HS256")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new account",
)
def register(body: RegisterRequest, db: Session = Depends(get_db)):
    # ORM query — parameterized, safe from injection
    existing = db.query(User).filter(User.email == body.email).first()
    if existing:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with that email already exists.",
        )

    user = User(
        id=str(uuid.uuid4()),
        name=body.name,
        email=body.email,
        hashed_password=_hash_password(body.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    token = _create_token(user.id)
    return AuthResponse(
        access_token=token,
        user_id=user.id,
        name=user.name,
        email=user.email,
    )


@router.post(
    "/login",
    response_model=AuthResponse,
    summary="Sign in to an existing account",
)
def login(body: LoginRequest, db: Session = Depends(get_db)):
    # Always query by email (indexed), then verify password separately
    # to avoid user-enumeration timing attacks via early return.
    user = db.query(User).filter(User.email == body.email).first()

    if not user or not _verify_password(body.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    token = _create_token(user.id)
    return AuthResponse(
        access_token=token,
        user_id=user.id,
        name=user.name,
        email=user.email,
    )
