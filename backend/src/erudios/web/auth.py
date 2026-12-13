"""
erudios/web/auth.py

Authentication helpers: password hashing, CSRF tokens, session cookie.

Passwords are hashed with Argon2id via argon2-cffi.
CSRF uses a double-submit cookie pattern (HMAC-signed token in both
a cookie and a hidden form field, verified on state-changing routes).
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from datetime import UTC, datetime

from argon2 import PasswordHasher
from argon2.exceptions import VerifyMismatchError
from fastapi import Cookie, Form, HTTPException, Request, status

from erudios.db import repo

# Production-strength Argon2id parameters (argon2-cffi defaults: time_cost=3,
# memory_cost=65536 KiB, parallelism=4).  These are intentionally not changed.
_PH_PROD = PasswordHasher()

# Fast parameters used ONLY when FAST_HASHER=1 (set exclusively by test conftest.py).
# time_cost=1, memory_cost=8 KiB, parallelism=1 — deliberately weak, test-only.
_PH_FAST = PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)


def _get_hasher() -> PasswordHasher:
    """Return the appropriate hasher. Fast only in test environments."""
    return _PH_FAST if os.getenv("FAST_HASHER") == "1" else _PH_PROD

# ---------------------------------------------------------------------------
# Session secret (from env)
# ---------------------------------------------------------------------------


def _get_secret() -> bytes:
    s = os.getenv("SESSION_SECRET", "change-me")
    return s.encode()


# ---------------------------------------------------------------------------
# Password helpers
# ---------------------------------------------------------------------------


def hash_password(password: str) -> str:
    return _get_hasher().hash(password)


def verify_password(hash_: str, password: str) -> bool:
    try:
        return _get_hasher().verify(hash_, password)
    except VerifyMismatchError:
        return False


# ---------------------------------------------------------------------------
# Session cookie
# ---------------------------------------------------------------------------

COOKIE_NAME = "session"
COOKIE_MAX_AGE = 72 * 3600  # 72 hours


def set_session_cookie(response: object, token: str) -> None:
    response.set_cookie(  # type: ignore[attr-defined]
        key=COOKIE_NAME,
        value=token,
        max_age=COOKIE_MAX_AGE,
        httponly=True,
        samesite="lax",
        secure=False,  # set True behind HTTPS in production
    )


def clear_session_cookie(response: object) -> None:
    response.delete_cookie(COOKIE_NAME)


def get_current_user(request: Request) -> dict | None:
    """Return user dict or None (never raises)."""
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    session = repo.get_session(token)
    if session is None:
        return None
    user = repo.get_user_by_id(session["user_id"])
    return dict(user) if user else None


def require_user(request: Request) -> dict:
    """Dependency: return user or redirect to login."""
    user = get_current_user(request)
    if user is None:
        raise HTTPException(status_code=status.HTTP_303_SEE_OTHER, headers={"Location": "/login"})
    return user


# ---------------------------------------------------------------------------
# CSRF (double-submit cookie)
# ---------------------------------------------------------------------------

CSRF_COOKIE = "csrf_token"


def _make_csrf_token() -> str:
    raw = secrets.token_hex(32)
    sig = hmac.new(_get_secret(), raw.encode(), hashlib.sha256).hexdigest()
    return f"{raw}.{sig}"


def _verify_csrf_token(token: str) -> bool:
    if "." not in token:
        return False
    raw, _, sig = token.partition(".")
    expected = hmac.new(_get_secret(), raw.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig, expected)


def set_csrf_cookie(response: object, token: str) -> None:
    response.set_cookie(  # type: ignore[attr-defined]
        key=CSRF_COOKIE,
        value=token,
        httponly=False,  # JS needs to read it for AJAX
        samesite="lax",
        secure=False,
    )


def get_or_create_csrf_token(request: Request, response: object | None = None) -> str:
    existing = request.cookies.get(CSRF_COOKIE)
    if existing and _verify_csrf_token(existing):
        if response is not None:
            set_csrf_cookie(response, existing)
        return existing
    token = _make_csrf_token()
    if response is not None:
        set_csrf_cookie(response, token)
    return token


def verify_csrf(
    request: Request,
    csrf_token: str = Form(default=""),
    csrf_cookie: str | None = Cookie(default=None, alias=CSRF_COOKIE),
) -> None:
    """FastAPI dependency: verify CSRF on state-changing form or JSON submissions."""
    if not csrf_cookie or not _verify_csrf_token(csrf_cookie):
        raise HTTPException(status_code=403, detail="Invalid CSRF cookie")
    submitted = csrf_token or request.headers.get("x-csrf-token", "")
    if not submitted or submitted != csrf_cookie:
        raise HTTPException(status_code=403, detail="CSRF token mismatch")


# ---------------------------------------------------------------------------
# Simulation clock
# ---------------------------------------------------------------------------


def resolve_ts(request: Request) -> str:
    """
    Return the current timestamp as ISO-8601 UTC.

    When SIMULATION=1, the X-Sim-Time header may override the clock.
    When SIMULATION is unset or not '1', the header is ignored.
    """
    sim_mode = os.getenv("SIMULATION", "0") == "1"
    if sim_mode:
        sim_time = request.headers.get("X-Sim-Time")
        if sim_time:
            return sim_time
    return datetime.now(UTC).isoformat()
