"""
erudios/web/routes/auth_routes.py

Sign-up / login / logout routes.
"""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends, Form, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from erudios.db import repo
from erudios.web.auth import (
    clear_session_cookie,
    get_or_create_csrf_token,
    hash_password,
    set_csrf_cookie,
    set_session_cookie,
    verify_csrf,
    verify_password,
)

router = APIRouter()
templates = Jinja2Templates(directory=str(__import__("pathlib").Path(__file__).parents[1] / "templates"))


@router.get("/signup", response_class=HTMLResponse)
async def signup_form(request: Request) -> HTMLResponse:
    csrf = get_or_create_csrf_token(request)
    resp = templates.TemplateResponse(
        request=request, name="signup.html", context={"csrf_token": csrf, "error": None}
    )
    set_csrf_cookie(resp, csrf)
    return resp


@router.post("/signup")
async def signup_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    _csrf: None = Depends(verify_csrf),
) -> Response:
    if len(username) < 3 or len(password) < 6:
        csrf = get_or_create_csrf_token(request)
        resp = templates.TemplateResponse(
            request=request,
            name="signup.html",
            context={"csrf_token": csrf, "error": "Username ≥ 3 chars and password ≥ 6 chars required."},
            status_code=400,
        )
        set_csrf_cookie(resp, csrf)
        return resp
    import os
    is_sim = username.startswith("sim_") and os.getenv("SIMULATION", "0") == "1"
    try:
        user_id = repo.create_user(username, hash_password(password), is_simulated=is_sim)
    except sqlite3.IntegrityError:
        csrf = get_or_create_csrf_token(request)
        resp = templates.TemplateResponse(
            request=request,
            name="signup.html",
            context={"csrf_token": csrf, "error": "Username already taken."},
            status_code=400,
        )
        set_csrf_cookie(resp, csrf)
        return resp
    token = repo.create_session(user_id)
    redirect = RedirectResponse(url="/onboarding", status_code=status.HTTP_303_SEE_OTHER)
    set_session_cookie(redirect, token)
    return redirect


@router.get("/login", response_class=HTMLResponse)
async def login_form(request: Request) -> HTMLResponse:
    csrf = get_or_create_csrf_token(request)
    resp = templates.TemplateResponse(
        request=request, name="login.html", context={"csrf_token": csrf, "error": None}
    )
    set_csrf_cookie(resp, csrf)
    return resp


@router.post("/login")
async def login_submit(
    request: Request,
    username: str = Form(...),
    password: str = Form(...),
    _csrf: None = Depends(verify_csrf),
) -> Response:
    user = repo.get_user_by_username(username)
    if user is None or not verify_password(user["password_hash"], password):
        csrf = get_or_create_csrf_token(request)
        resp = templates.TemplateResponse(
            request=request,
            name="login.html",
            context={"csrf_token": csrf, "error": "Invalid username or password."},
            status_code=401,
        )
        set_csrf_cookie(resp, csrf)
        return resp
    token = repo.create_session(user["id"])
    redirect = RedirectResponse(url="/feed", status_code=status.HTTP_303_SEE_OTHER)
    set_session_cookie(redirect, token)
    return redirect
    token = repo.create_session(user["id"])
    redirect = RedirectResponse(url="/feed", status_code=status.HTTP_303_SEE_OTHER)
    set_session_cookie(redirect, token)
    return redirect


@router.post("/logout")
async def logout(
    request: Request,
    _csrf: None = Depends(verify_csrf),
) -> Response:
    token = request.cookies.get("session")
    if token:
        repo.delete_session(token)
    redirect = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    clear_session_cookie(redirect)
    return redirect
