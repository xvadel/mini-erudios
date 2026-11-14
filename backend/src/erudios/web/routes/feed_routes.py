"""
erudios/web/routes/feed_routes.py

Feed, reader, saved, onboarding, interests and trending pages.
Also handles event-logging endpoints (AJAX).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from erudios.db import repo
from erudios.recsys.interface import make_recommender, new_request_id
from erudios.web.auth import (
    get_or_create_csrf_token,
    require_user,
    resolve_ts,
    set_csrf_cookie,
    verify_csrf,
)

router = APIRouter()
_TMPL_DIR = Path(__file__).parents[1] / "templates"
templates = Jinja2Templates(directory=str(_TMPL_DIR))

# Load taxonomy for onboarding
_TAXONOMY_PATH = Path(__file__).resolve().parents[5] / "data" / "taxonomy.yml"


def _load_taxonomy() -> list[dict[str, str]]:
    import yaml  # noqa: PLC0415
    if not _TAXONOMY_PATH.exists():
        return []
    with _TAXONOMY_PATH.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data.get("topics", [])


# Load corpus docs into DB on startup (idempotent)
_corpus_loaded = False


def sync_tfidf_index() -> Any:
    """Build or refit global TF-IDF index over all documents in repository."""
    from erudios.recsys.cb import build_tfidf  # noqa: PLC0415

    all_rows = repo.list_docs(limit=100000)
    docs = sorted([dict(r) for r in all_rows], key=lambda d: str(d.get("id", "")))
    return build_tfidf(docs)


def _ensure_corpus_loaded() -> None:
    global _corpus_loaded
    from erudios.recsys.cb import get_global_index  # noqa: PLC0415

    if not _corpus_loaded:
        # Load labels mapping if present (M2 topic tags)
        labels_map: dict[str, list[str]] = {}
        labels_file = Path(__file__).resolve().parents[5] / "data" / "labels" / "topics.jsonl"
        if labels_file.exists():
            for line in labels_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        lb = json.loads(line)
                        if "id" in lb and "topics" in lb:
                            labels_map[lb["id"]] = lb["topics"]
                    except Exception:
                        pass

        corpus_dir = Path(__file__).resolve().parents[5] / "data" / "corpus"
        if corpus_dir.exists():
            for path in sorted(corpus_dir.glob("*.jsonl")):
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        try:
                            doc = json.loads(line)
                            if doc.get("id") in labels_map and not doc.get("topics"):
                                doc["topics"] = labels_map[doc["id"]]
                            repo.upsert_doc(doc)
                        except (json.JSONDecodeError, KeyError):
                            pass
        _corpus_loaded = True
        sync_tfidf_index()

    elif get_global_index() is None:
        sync_tfidf_index()


# ---------------------------------------------------------------------------
# Onboarding
# ---------------------------------------------------------------------------

@router.get("/onboarding", response_class=HTMLResponse)
async def onboarding_form(
    request: Request,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    csrf = get_or_create_csrf_token(request)
    taxonomy = _load_taxonomy()
    resp = templates.TemplateResponse(
        request=request,
        name="onboarding.html",
        context={"csrf_token": csrf, "taxonomy": taxonomy, "user": user},
    )
    set_csrf_cookie(resp, csrf)
    return resp


@router.post("/onboarding")
async def onboarding_submit(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> Response:
    form = await request.form()
    topics = form.getlist("topics")
    level = form.get("level", "")
    languages = form.getlist("languages")
    repo.set_interests(user["id"], topics, source="onboarding")
    # Store level and languages as meta-interests so the recommender can filter by them
    if level:
        repo.set_user_meta(user["id"], "level", level)
    if languages:
        repo.set_user_meta(user["id"], "languages", ",".join(languages))
    return RedirectResponse(url="/feed", status_code=status.HTTP_303_SEE_OTHER)


# ---------------------------------------------------------------------------
# Feed
# ---------------------------------------------------------------------------

@router.get("/feed", response_class=HTMLResponse)
async def feed(
    request: Request,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    _ensure_corpus_loaded()
    recommender = make_recommender()
    request_id = new_request_id()
    csrf = get_or_create_csrf_token(request)
    ts = resolve_ts(request)
    from erudios.recsys.cb import _parse_iso_ts  # noqa: PLC0415
    from erudios.recsys.explain import explain  # noqa: PLC0415

    parsed_now = _parse_iso_ts(ts)
    docs = recommender.recommend(user["id"], k=20, now=parsed_now)

    # Attach structured explanation to each doc
    for doc in docs:
        doc["explanation"] = explain(
            user["id"], doc["id"], now=parsed_now, shelf=doc.get("shelf")
        )

    # Log impressions
    for rank, doc in enumerate(docs, start=1):
        repo.log_event(
            user_id=user["id"],
            doc_id=doc["id"],
            event_type="impression",
            ts=ts,
            rank_position=rank,
            shelf=doc.get("shelf", "recent"),
            request_id=request_id,
        )

    all_muted = False
    if not docs:
        muted_topics = repo.get_muted_topics(user["id"])
        if muted_topics:
            from erudios.recsys.cb import INTERACTION_EVENT_TYPES  # noqa: PLC0415

            raw_events = repo.get_user_events(user["id"], limit=5000)
            seen = {
                str(ev["doc_id"])
                for ev in raw_events
                if ev.get("type") in INTERACTION_EVENT_TYPES
            }
            all_docs = repo.list_docs(limit=5000)
            unread_docs = [d for d in all_docs if str(d["id"]) not in seen]
            if unread_docs:
                all_unread_muted = True
                for d in unread_docs:
                    topics_raw = d["topics"] if "topics" in d.keys() else d.get("topics")
                    dt = json.loads(topics_raw) if isinstance(topics_raw, str) else (topics_raw or [])
                    if not dt or not set(dt).issubset(muted_topics):
                        all_unread_muted = False
                        break
                all_muted = all_unread_muted

    resp = templates.TemplateResponse(
        request=request,
        name="feed.html",
        context={
            "user": user,
            "docs": docs,
            "all_muted": all_muted,
            "csrf_token": csrf,
            "request_id": request_id,
        },
    )
    set_csrf_cookie(resp, csrf)
    return resp


@router.get("/api/explain/{doc_id}", response_class=JSONResponse)
async def api_explain_doc(
    doc_id: str,
    request: Request,
    user: dict = Depends(require_user),
) -> JSONResponse:
    _ensure_corpus_loaded()
    ts = resolve_ts(request)
    from erudios.recsys.cb import _parse_iso_ts  # noqa: PLC0415
    from erudios.recsys.explain import explain  # noqa: PLC0415

    exp = explain(user["id"], doc_id, now=_parse_iso_ts(ts))
    return JSONResponse(content={"doc_id": doc_id, "explanation": exp})


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------

@router.get("/doc/{doc_id}", response_class=HTMLResponse)
async def reader(
    doc_id: str,
    request: Request,
    response: Response,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    _ensure_corpus_loaded()

    # Load full text from corpus file (not stored in DB to save space)
    doc_row = repo.get_doc(doc_id)
    if doc_row is None:
        return templates.TemplateResponse(
            request=request,
            name="error.html",
            context={"user": user, "message": "Document not found."},
            status_code=404,
        )

    # Find full text in corpus jsonl
    full_text = ""
    corpus_dir = Path(__file__).resolve().parents[5] / "data" / "corpus"
    for path in corpus_dir.glob("*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    d = json.loads(line)
                    if d.get("id") == doc_id:
                        full_text = d.get("text", "")
                        break
                except (json.JSONDecodeError, KeyError):
                    pass
        if full_text:
            break

    csrf = get_or_create_csrf_token(request, response)
    ts = resolve_ts(request)

    # Log open event
    repo.log_event(
        user_id=user["id"],
        doc_id=doc_id,
        event_type="open",
        ts=ts,
    )

    saved = repo.is_saved(user["id"], doc_id)
    current_rating = repo.get_latest_rating(user["id"], doc_id)
    doc_dict = dict(doc_row)
    if isinstance(doc_dict.get("topics"), str):
        try:
            doc_dict["topics"] = json.loads(doc_dict["topics"])
        except (json.JSONDecodeError, TypeError):
            doc_dict["topics"] = []

    resp = templates.TemplateResponse(
        request=request,
        name="reader.html",
        context={
            "user": user,
            "doc": doc_dict,
            "full_text": full_text,
            "csrf_token": csrf,
            "saved": saved,
            "current_rating": current_rating,
        },
    )
    set_csrf_cookie(resp, csrf)
    return resp


# ---------------------------------------------------------------------------
# Event AJAX endpoints
# ---------------------------------------------------------------------------

@router.post("/event/dwell")
async def log_dwell(
    request: Request,
    user: dict = Depends(require_user),
) -> JSONResponse:
    """Called by JS heartbeat every 15 s while reading a doc."""
    body = await request.json()
    doc_id = body.get("doc_id", "")
    dwell = float(body.get("dwell_seconds", 0))
    ts = resolve_ts(request)

    if doc_id and dwell >= 60:  # only log 'read' events if >= 60s
        repo.log_event(
            user_id=user["id"],
            doc_id=doc_id,
            event_type="read",
            ts=ts,
            dwell_seconds=dwell,
        )
    return JSONResponse({"ok": True})


@router.post("/event/action")
async def log_action(
    request: Request,
    user: dict = Depends(require_user),
) -> JSONResponse:
    """Called for save / dismiss / rate actions."""
    body = await request.json()
    doc_id = body.get("doc_id", "")
    action = body.get("action", "")  # save|dismiss|rate

    _allowed_actions = {"save", "dismiss", "rate"}
    if action not in _allowed_actions or not doc_id:
        return JSONResponse({"ok": False, "error": "invalid"}, status_code=400)

    # For rate events, extract and validate value (1–5)
    value: int | None = None
    if action == "rate":
        raw_value = body.get("value")
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            return JSONResponse({"ok": False, "error": "rate requires integer value 1-5"}, status_code=400)
        if value not in range(1, 6):
            return JSONResponse({"ok": False, "error": "rate value must be 1-5"}, status_code=400)

    ts = resolve_ts(request)
    repo.log_event(user_id=user["id"], doc_id=doc_id, event_type=action, ts=ts, value=value)

    if action == "save":
        repo.save_doc(user["id"], doc_id)
    elif action == "dismiss":
        repo.unsave_doc(user["id"], doc_id)  # remove from saved if present

    return JSONResponse({"ok": True})


# ---------------------------------------------------------------------------
# Saved page
# ---------------------------------------------------------------------------

@router.get("/saved", response_class=HTMLResponse)
async def saved_page(
    request: Request,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    csrf = get_or_create_csrf_token(request)
    docs = repo.get_saved_docs(user["id"])
    docs_list = []
    for row in docs:
        d = dict(row)
        if isinstance(d.get("topics"), str):
            try:
                d["topics"] = json.loads(d["topics"])
            except (json.JSONDecodeError, TypeError):
                d["topics"] = []
        docs_list.append(d)
    resp = templates.TemplateResponse(
        request=request,
        name="saved.html",
        context={"user": user, "docs": docs_list, "csrf_token": csrf},
    )
    set_csrf_cookie(resp, csrf)
    return resp


# ---------------------------------------------------------------------------
# My interests (scrutable profile + muting)
# ---------------------------------------------------------------------------

@router.get("/interests", response_class=HTMLResponse)
async def interests_page(
    request: Request,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    _ensure_corpus_loaded()
    csrf = get_or_create_csrf_token(request)
    ts = resolve_ts(request)
    import numpy as np  # noqa: PLC0415

    from erudios.recsys.cb import (  # noqa: PLC0415
        INTERACTION_EVENT_TYPES,
        _parse_iso_ts,
        get_global_index,
        user_profile,
    )

    onboarding_interests = repo.get_interests(user["id"])
    muted_topics = repo.get_muted_topics(user["id"])

    # Compute inferred topic activity from user interaction events
    raw_events = repo.get_user_events(user["id"], limit=5000)
    topic_scores: dict[str, float] = {}
    for ev in raw_events:
        if ev["type"] in INTERACTION_EVENT_TYPES:
            doc_row = repo.get_doc(ev["doc_id"])
            if doc_row and doc_row["topics"]:
                try:
                    dt = json.loads(doc_row["topics"]) if isinstance(doc_row["topics"], str) else doc_row["topics"]
                    for t in dt:
                        topic_scores[t] = topic_scores.get(t, 0.0) + 1.0
                except Exception:
                    pass

    # Top profile terms from TF-IDF user profile
    index = get_global_index()
    top_terms: list[tuple[str, float]] = []
    if index is not None and len(index.doc_ids) > 0:
        doc_vectors = {did: index.doc_matrix[i] for i, did in enumerate(index.doc_ids)}
        events_list = [dict(r) for r in raw_events]
        profile_events = []
        for ev in events_list:
            d_row = repo.get_doc(ev.get("doc_id", ""))
            if d_row and d_row["topics"] and muted_topics:
                try:
                    dt = json.loads(d_row["topics"]) if isinstance(d_row["topics"], str) else d_row["topics"]
                    if dt and set(dt).issubset(muted_topics):
                        continue
                except Exception:
                    pass
            profile_events.append(ev)

        user_topics = {row["topic"] for row in onboarding_interests} - muted_topics
        old_profile = None
        if user_topics:
            matching_indices = []
            for i, did in enumerate(index.doc_ids):
                row = repo.get_doc(did)
                if row and row["topics"]:
                    try:
                        dt = json.loads(row["topics"]) if isinstance(row["topics"], str) else row["topics"]
                        if set(dt) & user_topics:
                            matching_indices.append(i)
                    except Exception:
                        pass
            if matching_indices:
                mv = np.mean(index.doc_matrix[matching_indices], axis=0)
                norm = np.linalg.norm(mv)
                if norm > 1e-12:
                    old_profile = mv / norm

        p = user_profile(profile_events, doc_vectors, now=_parse_iso_ts(ts), old_profile=old_profile)
        if np.linalg.norm(p) > 1e-12:
            inv_vocab = {col: term for term, col in index.vocabulary.items()}
            term_pairs = [(inv_vocab[i], float(p[i])) for i in range(len(p)) if p[i] > 1e-6]
            term_pairs.sort(key=lambda x: (-x[1], x[0]))
            top_terms = term_pairs[:10]

    # Combine onboarding and inferred topics
    all_known_topics: set[str] = set()
    for row in onboarding_interests:
        all_known_topics.add(row["topic"])
    for t in topic_scores:
        all_known_topics.add(t)

    topic_list = []
    for t in sorted(all_known_topics):
        is_onboarding = any(row["topic"] == t for row in onboarding_interests)
        score = topic_scores.get(t, 1.0 if is_onboarding else 0.0)
        topic_list.append(
            {
                "topic": t,
                "source": "onboarding" if is_onboarding else "inferred",
                "weight": score,
                "is_muted": t in muted_topics,
            }
        )
    topic_list.sort(key=lambda x: (-x["weight"], x["topic"]))

    resp = templates.TemplateResponse(
        request=request,
        name="interests.html",
        context={
            "user": user,
            "topics": topic_list,
            "muted_topics": sorted(muted_topics),
            "top_terms": top_terms,
            "csrf_token": csrf,
        },
    )
    set_csrf_cookie(resp, csrf)
    return resp


@router.post("/interests/mute")
async def mute_topic_route(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> Response:
    form = await request.form()
    topic = form.get("topic", "").strip()
    if topic:
        repo.mute_topic(user["id"], topic)
    return RedirectResponse(url="/interests", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/interests/unmute")
async def unmute_topic_route(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> Response:
    form = await request.form()
    topic = form.get("topic", "").strip()
    if topic:
        repo.unmute_topic(user["id"], topic)
    return RedirectResponse(url="/interests", status_code=status.HTTP_303_SEE_OTHER)


# ---------------------------------------------------------------------------
# Trending (stub)
# ---------------------------------------------------------------------------

@router.get("/trending", response_class=HTMLResponse)
async def trending_page(
    request: Request,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    _ensure_corpus_loaded()
    # Stub: show 20 most recent docs until M10 implements the real trending score
    docs = repo.list_docs(limit=20, order_by="fetched_at DESC")
    docs_list = []
    for row in docs:
        d = dict(row)
        if isinstance(d.get("topics"), str):
            try:
                d["topics"] = json.loads(d["topics"])
            except (json.JSONDecodeError, TypeError):
                d["topics"] = []
        docs_list.append(d)
    return templates.TemplateResponse(
        request=request,
        name="trending.html",
        context={"user": user, "docs": docs_list},
    )
