"""
erudios/web/app.py

FastAPI application factory for mini-erudios.

Usage:
    uv run uvicorn erudios.web.app:app --reload --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from erudios.llm.client import load_dotenv
from erudios.web.routes.auth_routes import router as auth_router
from erudios.web.routes.feed_routes import _ensure_corpus_loaded
from erudios.web.routes.feed_routes import router as feed_router

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # App startup: load corpus and fit TF-IDF index
    _ensure_corpus_loaded()
    yield


app = FastAPI(title="mini-erudios", docs_url="/api/docs", lifespan=lifespan)

# Static files
_STATIC = Path(__file__).parent / "static"
_STATIC.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(_STATIC)), name="static")

# Routers
app.include_router(auth_router)
app.include_router(feed_router)


@app.get("/")
async def root(request: Request) -> RedirectResponse:
    from erudios.web.auth import get_current_user  # noqa: PLC0415
    user = get_current_user(request)
    if user:
        return RedirectResponse(url="/feed")
    return RedirectResponse(url="/login")
