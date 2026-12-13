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
    from erudios.recsys.cb import sync_tfidf_index as _cb_sync_tfidf_index  # noqa: PLC0415

    return _cb_sync_tfidf_index()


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
        from erudios.search import ensure_fts_synced  # noqa: PLC0415
        ensure_fts_synced(corpus_dir=corpus_dir)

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

    # Knowledge-based filter constraints (KB -> CB cascade)
    from urllib.parse import urlencode  # noqa: PLC0415

    from erudios.recsys.kb import (  # noqa: PLC0415
        Constraint,
        filter_docs,
        max_reading_minutes_constraint,
        recency_window_constraint,
        source_constraint,
        topic_include_constraint,
        type_constraint,
    )
    from erudios.recsys.quickxplain import quickxplain  # noqa: PLC0415

    qparams = request.query_params
    filter_type = qparams.get("filter_type", "").strip()
    filter_source = qparams.get("filter_source", "").strip()
    filter_topic = qparams.get("filter_topic", "").strip()
    filter_max_minutes_raw = qparams.get("filter_max_minutes", "").strip()
    filter_recency_days_raw = qparams.get("filter_recency_days", "").strip()

    active_constraints: list[Constraint] = []
    active_filters: dict[str, Any] = {}

    if filter_type:
        active_constraints.append(type_constraint(filter_type))
        active_filters["filter_type"] = filter_type
    if filter_source:
        active_constraints.append(source_constraint(filter_source))
        active_filters["filter_source"] = filter_source
    if filter_topic:
        active_constraints.append(topic_include_constraint(filter_topic))
        active_filters["filter_topic"] = filter_topic
    if filter_max_minutes_raw:
        try:
            m = float(filter_max_minutes_raw)
            active_constraints.append(max_reading_minutes_constraint(m))
            active_filters["filter_max_minutes"] = m
        except ValueError:
            pass
    if filter_recency_days_raw:
        try:
            d = float(filter_recency_days_raw)
            active_constraints.append(recency_window_constraint(d, now=parsed_now))
            active_filters["filter_recency_days"] = d
        except ValueError:
            pass

    docs = recommender.recommend(
        user["id"], k=20, now=parsed_now, constraints=active_constraints or None
    )

    minimal_conflict: list[dict[str, str]] = []
    if active_constraints and not docs:
        all_corpus_rows = repo.list_docs(limit=5000, user_id=user["id"])
        corpus_dicts = []
        for r in all_corpus_rows:
            cd = dict(r)
            if isinstance(cd.get("topics"), str):
                try:
                    cd["topics"] = json.loads(cd["topics"])
                except Exception:
                    cd["topics"] = []
            corpus_dicts.append(cd)

        def _is_consistent(subset: list[Constraint]) -> bool:
            return len(filter_docs(corpus_dicts, subset)) > 0

        conflict_subset = quickxplain(active_constraints, _is_consistent)
        for c in conflict_subset:
            param_to_remove = ""
            if c.name.startswith("type =="):
                param_to_remove = "filter_type"
            elif c.name.startswith("source =="):
                param_to_remove = "filter_source"
            elif c.name.startswith("includes topic"):
                param_to_remove = "filter_topic"
            elif c.name.startswith("reading time <="):
                param_to_remove = "filter_max_minutes"
            elif c.name.startswith("published within"):
                param_to_remove = "filter_recency_days"

            new_qp = dict(qparams)
            new_qp.pop(param_to_remove, None)
            repair_url = f"/feed?{urlencode(new_qp)}" if new_qp else "/feed"

            minimal_conflict.append({
                "name": c.name,
                "param_key": param_to_remove,
                "repair_url": repair_url,
            })

    # Attach structured explanation to each doc
    for doc in docs:
        doc["explanation"] = explain(
            user["id"], doc["id"], now=parsed_now, shelf=doc.get("shelf")
        )
        if doc.get("reason"):
            doc["explanation"]["reason"] = doc["reason"]
            if doc.get("shelf") == "for_you_topics":
                doc["explanation"]["text"] = f"Recommended on the For You (Topics) shelf because it {doc['reason']}."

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
    if not docs and not active_constraints:
        muted_topics = repo.get_muted_topics(user["id"])
        if muted_topics:
            from erudios.recsys.cb import INTERACTION_EVENT_TYPES  # noqa: PLC0415

            raw_events = repo.get_user_events(user["id"], limit=5000)
            seen = {
                str(ev["doc_id"])
                for ev in raw_events
                if ev.get("type") in INTERACTION_EVENT_TYPES
            }
            all_docs = repo.list_docs(limit=5000, user_id=user["id"])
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
            "minimal_conflict": minimal_conflict,
            "active_filters": active_filters,
            "taxonomy": _load_taxonomy(),
            "csrf_token": csrf,
            "request_id": request_id,
            "current_page": "feed",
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
    if doc_row is None or not repo.can_user_access_doc(user["id"], doc_id):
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

    if not full_text:
        content_row = repo.get_doc_content(doc_id)
        if content_row and content_row["content"]:
            full_text = str(content_row["content"])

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
        context={"user": user, "docs": docs_list, "csrf_token": csrf, "current_page": "saved"},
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

    all_tax = _load_taxonomy()
    existing_onboarding = {row["topic"] for row in onboarding_interests}
    available_to_add = [t for t in all_tax if t["slug"] not in existing_onboarding]

    resp = templates.TemplateResponse(
        request=request,
        name="interests.html",
        context={
            "user": user,
            "topics": topic_list,
            "muted_topics": sorted(muted_topics),
            "top_terms": top_terms,
            "available_topics": available_to_add,
            "csrf_token": csrf,
            "current_page": "interests",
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


@router.post("/interests/add")
async def add_interest_route(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> Response:
    form = await request.form()
    topic = str(form.get("topic", "")).strip().lower()
    valid_slugs = {t["slug"] for t in _load_taxonomy()}
    if topic and topic in valid_slugs:
        repo.add_onboarding_interest(user["id"], topic)
    return RedirectResponse(url="/interests", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/interests/remove")
async def remove_interest_route(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> Response:
    form = await request.form()
    topic = str(form.get("topic", "")).strip()
    if topic:
        repo.remove_onboarding_interest(user["id"], topic)
    return RedirectResponse(url="/interests", status_code=status.HTTP_303_SEE_OTHER)


# ---------------------------------------------------------------------------
# Trending (S4 / M9)
# ---------------------------------------------------------------------------

@router.get("/trending", response_class=HTMLResponse)
async def trending_page(
    request: Request,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    _ensure_corpus_loaded()
    from erudios.analytics.trending import get_trending  # noqa: PLC0415
    from erudios.recsys.cb import _parse_iso_ts  # noqa: PLC0415

    # Determine window (7-day vs 30-day)
    qparams = request.query_params
    raw_window = qparams.get("window") or qparams.get("days") or "7"
    try:
        window_days = int(raw_window)
        if window_days not in (7, 30):
            window_days = 7
    except ValueError:
        window_days = 7

    # Optional reference time
    explicit_now_str = qparams.get("now")
    parsed_now = None
    if explicit_now_str:
        parsed_now = _parse_iso_ts(explicit_now_str)
    elif request.headers.get("X-Sim-Time"):
        parsed_now = _parse_iso_ts(resolve_ts(request))

    trending_docs, trending_topics = get_trending(
        window_days=window_days,
        now=parsed_now,
        limit=20,
    )

    csrf = get_or_create_csrf_token(request)
    resp = templates.TemplateResponse(
        request=request,
        name="trending.html",
        context={
            "user": user,
            "docs": trending_docs,
            "topics": trending_topics,
            "window": window_days,
            "csrf_token": csrf,
            "current_page": "trending",
        },
    )
    set_csrf_cookie(resp, csrf)
    return resp


# ---------------------------------------------------------------------------
# Personalized Conversational RAG Chat (+ Optional Agent Discovery Mode)
# ---------------------------------------------------------------------------


def _format_chat_messages(rows: list[Any]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for row in rows:
        d = dict(row)
        try:
            d["sources"] = json.loads(d.get("sources_json") or "[]")
        except (json.JSONDecodeError, TypeError):
            d["sources"] = []
        formatted.append(d)
    return formatted


@router.get("/chat", response_class=HTMLResponse)
async def chat_page(
    request: Request,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    _ensure_corpus_loaded()
    csrf = get_or_create_csrf_token(request)
    qparams = request.query_params
    query = qparams.get("q", "").strip() or qparams.get("query", "").strip()

    # Optional explicit web discovery agent path (preserved separately from normal chat)
    if query:
        from erudios.agent.loop import run_agent_loop  # noqa: PLC0415
        from erudios.recsys.cb import _parse_iso_ts  # noqa: PLC0415

        ts = resolve_ts(request)
        loop_res = run_agent_loop(user_id=user["id"], now=_parse_iso_ts(ts), query=query)
        recommendations = loop_res.get("recommendations", [])
        ingested_docs = loop_res.get("ingested_docs", [])
        web_results = loop_res.get("web_results", [])
        error_msg = loop_res.get("error")

        trace_json = ""
        trace_file = loop_res.get("trace_file")
        if trace_file and Path(trace_file).exists():
            try:
                trace_json = Path(trace_file).read_text(encoding="utf-8")
            except Exception:
                trace_json = ""

        if not trace_json:
            trace_dir = Path(__file__).resolve().parents[5] / "logs" / "agent_traces"
            if trace_dir.exists():
                traces = sorted(
                    trace_dir.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True
                )
                if traces:
                    try:
                        trace_json = traces[0].read_text(encoding="utf-8")
                    except Exception:
                        trace_json = ""

        resp = templates.TemplateResponse(
            request=request,
            name="chat.html",
            context={
                "user": user,
                "agent_mode": True,
                "query": query,
                "recommendations": recommendations,
                "ingested_docs": ingested_docs,
                "web_results": web_results,
                "error": error_msg,
                "trace_json": trace_json,
                "csrf_token": csrf,
                "current_page": "chat",
            },
        )
        set_csrf_cookie(resp, csrf)
        return resp

    # Default mode: Personalized Conversational RAG Assistant
    conversations = [dict(c) for c in repo.list_conversations(user["id"], limit=30)]
    active_conv_id: int | None = None
    raw_conv_id = qparams.get("conversation_id", "").strip()
    is_new = qparams.get("new", "").strip() == "1"

    if raw_conv_id:
        try:
            cid = int(raw_conv_id)
            if repo.get_conversation(cid, user["id"]) is not None:
                active_conv_id = cid
        except ValueError:
            active_conv_id = None
    elif conversations and not is_new:
        active_conv_id = int(conversations[0]["id"])

    messages: list[dict[str, Any]] = []
    if active_conv_id is not None:
        messages = _format_chat_messages(
            repo.get_conversation_messages(active_conv_id, user["id"], limit=50)
        )

    muted = repo.get_muted_topics(user["id"])
    user_interests = [
        str(r["topic"])
        for r in repo.get_interests(user["id"])
        if r["topic"] and str(r["topic"]) not in muted
    ]
    chat_error = qparams.get("error", "").strip() or None
    research_uploads = _format_research_uploads(repo.list_user_uploads(user["id"], limit=20))
    research_sessions = _format_research_sessions(user["id"], limit=5)

    resp = templates.TemplateResponse(
        request=request,
        name="chat.html",
        context={
            "user": user,
            "agent_mode": False,
            "conversations": conversations,
            "active_conversation_id": active_conv_id,
            "messages": messages,
            "user_interests": user_interests,
            "research_uploads": research_uploads,
            "research_sessions": research_sessions,
            "library_doc_count": repo.count_docs(),
            "error": chat_error,
            "csrf_token": csrf,
            "current_page": "chat",
        },
    )
    set_csrf_cookie(resp, csrf)
    return resp


@router.post("/chat/new")
async def chat_new_conversation(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> RedirectResponse:
    ts = resolve_ts(request)
    conv_id = repo.create_conversation(user["id"], title="New Conversation", now_iso=ts)
    return RedirectResponse(url=f"/chat?conversation_id={conv_id}", status_code=303)


@router.post("/chat")
async def chat_post(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> RedirectResponse:
    _ensure_corpus_loaded()
    form = await request.form()
    message = str(form.get("message", "")).strip()
    raw_conv_id = str(form.get("conversation_id", "")).strip()

    conv_id: int | None = None
    if raw_conv_id:
        try:
            conv_id = int(raw_conv_id)
        except ValueError:
            conv_id = None

    if not message:
        target = f"/chat?conversation_id={conv_id}" if conv_id else "/chat"
        return RedirectResponse(url=target, status_code=303)

    from urllib.parse import urlencode  # noqa: PLC0415

    from erudios.rag.service import answer_question  # noqa: PLC0415

    ts = resolve_ts(request)
    rag_res = answer_question(
        user_id=user["id"],
        question=message,
        conversation_id=conv_id,
        now_iso=ts,
    )
    params: dict[str, Any] = {"conversation_id": rag_res.conversation_id}
    if not rag_res.ok and rag_res.error:
        params["error"] = rag_res.error
    return RedirectResponse(url=f"/chat?{urlencode(params)}", status_code=303)


@router.post("/api/chat", response_class=JSONResponse)
async def api_chat(
    request: Request,
    user: dict = Depends(require_user),
) -> JSONResponse:
    """Conversational RAG JSON endpoint for interactive chat turns."""
    _ensure_corpus_loaded()
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON payload."}, status_code=400)

    message = str(body.get("message", "")).strip()
    if not message:
        return JSONResponse({"ok": False, "error": "Message must not be empty."}, status_code=400)

    raw_conv_id = body.get("conversation_id")
    conv_id: int | None = None
    if raw_conv_id is not None and str(raw_conv_id).strip():
        try:
            conv_id = int(raw_conv_id)
        except (TypeError, ValueError):
            conv_id = None

    from erudios.rag.service import answer_question  # noqa: PLC0415

    raw_research_doc_id = str(body.get("research_doc_id") or "").strip() or None
    raw_session_id = body.get("research_session_id")
    session_id: int | None = None
    if raw_session_id is not None and str(raw_session_id).strip():
        try:
            session_id = int(raw_session_id)
        except (TypeError, ValueError):
            session_id = None
    raw_focus_topic = str(body.get("focus_topic") or "").strip() or None
    raw_scope_mode = str(body.get("scope_mode") or "hybrid").strip().lower()
    scope_mode = "session_only" if raw_scope_mode == "session_only" else "hybrid"

    ts = resolve_ts(request)
    rag_res = answer_question(
        user_id=user["id"],
        question=message,
        conversation_id=conv_id,
        research_doc_id=raw_research_doc_id,
        research_session_id=session_id,
        focus_topic=raw_focus_topic,
        scope_mode=scope_mode,  # type: ignore[arg-type]
        now_iso=ts,
    )
    return JSONResponse(content=rag_res.to_dict())


@router.get("/api/chat/conversations", response_class=JSONResponse)
async def api_list_chat_conversations(
    user: dict = Depends(require_user),
) -> JSONResponse:
    """List saved chat conversations belonging to the current user."""
    convs = [dict(c) for c in repo.list_conversations(user["id"], limit=50)]
    return JSONResponse(content={"conversations": convs})


@router.get("/api/chat/conversations/{conversation_id}", response_class=JSONResponse)
async def api_get_chat_conversation(
    conversation_id: int,
    user: dict = Depends(require_user),
) -> JSONResponse:
    """Recall one stored conversation and its messages for the current user."""
    conv = repo.get_conversation(conversation_id, user["id"])
    if conv is None:
        return JSONResponse({"ok": False, "error": "Conversation not found."}, status_code=404)
    msgs = _format_chat_messages(
        repo.get_conversation_messages(conversation_id, user["id"], limit=100)
    )
    return JSONResponse(content={"conversation": dict(conv), "messages": msgs})


@router.patch("/api/chat/conversations/{conversation_id}", response_class=JSONResponse)
async def api_rename_chat_conversation(
    conversation_id: int,
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Rename a chat conversation strictly owned by the current user."""
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)

    new_title = str((body or {}).get("title") or "").strip()
    if not new_title:
        return JSONResponse({"ok": False, "error": "Conversation title must not be empty."}, status_code=400)

    updated = repo.update_conversation_title(
        conversation_id,
        user["id"],
        new_title[:120],
        now_iso=resolve_ts(request),
    )
    if not updated:
        return JSONResponse({"ok": False, "error": "Conversation not found."}, status_code=404)
    return JSONResponse(content={"ok": True, "conversation_id": conversation_id, "title": new_title[:120]})


@router.delete("/api/chat/conversations/{conversation_id}", response_class=JSONResponse)
async def api_delete_chat_conversation(
    conversation_id: int,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Delete a chat conversation and its messages strictly owned by the current user."""
    deleted = repo.delete_conversation(conversation_id, user["id"])
    if not deleted:
        return JSONResponse({"ok": False, "error": "Conversation not found."}, status_code=404)
    return JSONResponse(content={"ok": True, "conversation_id": conversation_id})


@router.post("/api/chat/conversations/clear", response_class=JSONResponse)
async def api_clear_chat_conversations(
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Delete all chat conversations belonging to the current user."""
    count = repo.clear_conversations(user["id"])
    return JSONResponse(content={"ok": True, "deleted_count": count})


# ---------------------------------------------------------------------------
# Full-Text Library Search (+ Optional Separate External Discovery)
# ---------------------------------------------------------------------------

@router.get("/search", response_class=HTMLResponse)
async def search_page(
    request: Request,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    _ensure_corpus_loaded()
    csrf = get_or_create_csrf_token(request)
    qparams = request.query_params
    query = qparams.get("q", "").strip() or qparams.get("query", "").strip()
    discover_requested = qparams.get("discover", "").strip() == "1"

    # Active filters (reusing knowledge-based predicates; never silently applied)
    from urllib.parse import urlencode  # noqa: PLC0415

    from erudios.recsys.cb import _parse_iso_ts  # noqa: PLC0415
    from erudios.recsys.kb import (  # noqa: PLC0415
        Constraint,
        max_reading_minutes_constraint,
        recency_window_constraint,
        source_constraint,
        topic_exclude_constraint,
        topic_include_constraint,
        type_constraint,
    )

    parsed_now = _parse_iso_ts(resolve_ts(request))
    active_constraints: list[Constraint] = []
    active_filters: list[dict[str, str]] = []
    filter_values: dict[str, str] = {}

    filter_type = qparams.get("filter_type", "").strip()
    if filter_type:
        active_constraints.append(type_constraint(filter_type))
        active_filters.append({"key": "filter_type", "label": f"Type: {filter_type}"})
        filter_values["filter_type"] = filter_type

    filter_source = qparams.get("filter_source", "").strip()
    if filter_source:
        active_constraints.append(source_constraint(filter_source))
        active_filters.append({"key": "filter_source", "label": f"Source: {filter_source}"})
        filter_values["filter_source"] = filter_source

    filter_recency_days = qparams.get("filter_recency_days", "").strip()
    if filter_recency_days:
        try:
            days = float(filter_recency_days)
            active_constraints.append(recency_window_constraint(days, now=parsed_now))
            active_filters.append({"key": "filter_recency_days", "label": f"Within {days:g}d"})
            filter_values["filter_recency_days"] = filter_recency_days
        except ValueError:
            pass

    filter_max_minutes = qparams.get("filter_max_minutes", "").strip()
    if filter_max_minutes:
        try:
            mins = float(filter_max_minutes)
            active_constraints.append(max_reading_minutes_constraint(mins))
            active_filters.append({"key": "filter_max_minutes", "label": f"≤ {mins:g} min"})
            filter_values["filter_max_minutes"] = filter_max_minutes
        except ValueError:
            pass

    filter_topic_include = qparams.get("filter_topic_include", "").strip()
    if filter_topic_include:
        active_constraints.append(topic_include_constraint(filter_topic_include))
        active_filters.append({"key": "filter_topic_include", "label": f"Topic: {filter_topic_include}"})
        filter_values["filter_topic_include"] = filter_topic_include

    filter_topic_exclude = qparams.get("filter_topic_exclude", "").strip()
    if filter_topic_exclude:
        active_constraints.append(topic_exclude_constraint(filter_topic_exclude))
        active_filters.append({"key": "filter_topic_exclude", "label": f"Exclude: {filter_topic_exclude}"})
        filter_values["filter_topic_exclude"] = filter_topic_exclude

    for f in active_filters:
        new_qp = dict(qparams)
        new_qp.pop(f["key"], None)
        f["remove_url"] = f"/search?{urlencode(new_qp)}" if new_qp else "/search"

    clear_filters_url = f"/search?{urlencode({'q': query})}" if query else "/search"
    discover_url = f"/search?{urlencode({'q': query, 'discover': '1'})}" if query else "/search"

    empty_query = not bool(query)
    no_results = False
    docs: list[dict[str, Any]] = []
    unfiltered_count = 0

    if query:
        from erudios.search import search_library  # noqa: PLC0415

        docs = search_library(
            query,
            constraints=active_constraints or None,
            limit=30,
            user_id=user["id"],
        )
        if not docs and active_constraints:
            unfiltered_count = len(search_library(query, constraints=None, limit=30, user_id=user["id"]))

        if not docs:
            no_results = True
        else:
            ts = resolve_ts(request)
            repo.log_event(
                user_id=user["id"],
                doc_id=docs[0]["id"],
                event_type="search",
                ts=ts,
                shelf="search",
                request_id=query,
            )

    # Optional external discovery (ONLY when explicitly requested via Discover More)
    external_results: list[dict[str, Any]] = []
    discover_error: str | None = None
    if query and discover_requested:
        from erudios.agent.tavily import reset_budget as reset_tavily_budget  # noqa: PLC0415
        from erudios.agent.tavily import search as tavily_search  # noqa: PLC0415

        try:
            reset_tavily_budget()
            external_results = tavily_search(query, max_results=5)
        except Exception as exc:
            discover_error = str(exc)

    ingested_id = qparams.get("ingested_id", "").strip()
    ingest_error = qparams.get("ingest_error", "").strip()

    resp = templates.TemplateResponse(
        request=request,
        name="search.html",
        context={
            "user": user,
            "query": query,
            "docs": docs,
            "empty_query": empty_query,
            "no_results": no_results,
            "unfiltered_count": unfiltered_count,
            "active_filters": active_filters,
            "filter_values": filter_values,
            "clear_filters_url": clear_filters_url,
            "discover_url": discover_url,
            "discover_requested": discover_requested,
            "external_results": external_results,
            "discover_error": discover_error,
            "ingested_id": ingested_id,
            "ingest_error": ingest_error,
            "taxonomy": _load_taxonomy(),
            "csrf_token": csrf,
            "current_page": "search",
        },
    )
    set_csrf_cookie(resp, csrf)
    return resp


@router.post("/search/ingest")
async def search_ingest_external(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> RedirectResponse:
    """Explicitly ingest a user-selected external Discover More URL into the library."""
    from urllib.parse import urlencode  # noqa: PLC0415

    form = await request.form()
    url = str(form.get("url", "")).strip()
    query = str(form.get("q", "")).strip()

    if not url:
        return RedirectResponse(url=f"/search?{urlencode({'q': query})}", status_code=303)

    from erudios.agent.tools import fetch_and_ingest, reset_agent_budget  # noqa: PLC0415
    from erudios.corpus.schema import canonicalize_url, sha1  # noqa: PLC0415

    try:
        reset_agent_budget()
        canon_id = sha1(canonicalize_url(url))
        existed_before = repo.get_doc(canon_id) is not None
        doc_id = fetch_and_ingest(url, allow_all_domains=True)
        if not existed_before or doc_id != canon_id:
            sync_tfidf_index()
        params = {"q": query, "ingested_id": doc_id}
    except Exception as exc:
        params = {"q": query, "discover": "1", "ingest_error": str(exc)}

    return RedirectResponse(url=f"/search?{urlencode(params)}", status_code=303)


# ---------------------------------------------------------------------------
# Research Document Upload & Analysis API (M1/M2)
# ---------------------------------------------------------------------------


def _format_research_sessions(user_id: int, *, limit: int = 5) -> list[dict[str, Any]]:
    """Serialize M6 research_sessions with dynamic topics, queries, provider status, and sources."""
    from erudios.rag.unified_research import _serialize_session_source  # noqa: PLC0415

    sessions: list[dict[str, Any]] = []
    for row in repo.list_research_sessions(user_id, limit=limit):
        item = dict(row)
        for jcol, ocol, default in (
            ("dynamic_topics_json", "dynamic_topics", []),
            ("queries_json", "queries", []),
            ("provider_status_json", "provider_status", {}),
        ):
            try:
                item[ocol] = json.loads(item.pop(jcol, "") or json.dumps(default))
            except Exception:
                item[ocol] = default
        item["sources"] = [
            _serialize_session_source(s)
            for s in repo.list_research_session_sources(user_id, int(item["id"]))
        ]
        sessions.append(item)
    return sessions


def _format_research_uploads(rows: list[Any], *, user_id: int | None = None) -> list[dict[str, Any]]:
    """Serialize research_uploads rows with parsed analysis, selected topics, and discovery data."""
    formatted: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        raw_analysis = item.get("analysis_json")
        if raw_analysis:
            try:
                item["analysis"] = json.loads(raw_analysis)
            except Exception:
                item["analysis"] = None
        else:
            item["analysis"] = None
        raw_sel = item.get("selected_topics_json") or "[]"
        try:
            parsed_sel = json.loads(raw_sel)
            item["selected_topics"] = parsed_sel if isinstance(parsed_sel, list) else []
        except Exception:
            item["selected_topics"] = []
        raw_q = item.get("discovery_queries_json") or "[]"
        try:
            parsed_q = json.loads(raw_q)
            item["discovery_queries"] = parsed_q if isinstance(parsed_q, list) else []
        except Exception:
            item["discovery_queries"] = []
        owner_id = user_id if user_id is not None else item.get("user_id")
        doc_id = item.get("doc_id")
        if owner_id is not None and doc_id:
            item["discovery_sources"] = [
                dict(s) for s in repo.list_discovery_sources(int(owner_id), str(doc_id))
            ]
        else:
            item["discovery_sources"] = []
        formatted.append(item)
    return formatted


@router.post("/api/research/upload", response_class=JSONResponse)
async def api_research_upload(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Upload, validate, extract, and persist a PDF, DOCX, or Markdown research document."""
    from starlette.datastructures import UploadFile  # noqa: PLC0415

    from erudios.ingest.research_files import (  # noqa: PLC0415
        ResearchFileError,
        ingest_research_upload,
        read_upload_bytes,
    )

    form = await request.form()
    uploaded = form.get("file")
    if not isinstance(uploaded, UploadFile):
        return JSONResponse({"ok": False, "error": "Missing file upload."}, status_code=400)

    raw_conv_id = str(form.get("conversation_id", "")).strip()
    conv_id: int | None = None
    if raw_conv_id:
        try:
            conv_id = int(raw_conv_id)
        except ValueError:
            conv_id = None

    try:
        raw_bytes = await read_upload_bytes(uploaded)
        ts = resolve_ts(request)
        res = ingest_research_upload(
            user_id=user["id"],
            filename=uploaded.filename or "",
            raw_bytes=raw_bytes,
            content_type=uploaded.content_type,
            now_iso=ts,
        )
        if conv_id is not None:
            repo.set_research_upload_conversation(user["id"], res.doc_id, conv_id)
        if not res.duplicate:
            sync_tfidf_index()
    except ResearchFileError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=exc.status_code)

    upload_row = repo.get_research_upload_for_doc(user["id"], res.doc_id)
    formatted = _format_research_uploads([upload_row])[0] if upload_row else {}

    return JSONResponse(
        content={
            "ok": True,
            "doc_id": res.doc_id,
            "upload_id": res.upload_id,
            "title": res.title,
            "original_name": uploaded.filename or res.title,
            "file_ext": res.file_ext,
            "file_size_bytes": res.file_size_bytes,
            "content_hash": res.content_hash,
            "page_count": res.page_count,
            "word_count": res.word_count,
            "status": formatted.get("status", res.status),
            "duplicate": res.duplicate,
            "analysis": formatted.get("analysis"),
            "analysis_error": formatted.get("analysis_error"),
            "selected_topics": formatted.get("selected_topics", []),
            "conversation_id": formatted.get("conversation_id"),
        },
        status_code=200 if res.duplicate else 201,
    )


@router.get("/api/research/uploads", response_class=JSONResponse)
async def api_list_research_uploads(
    user: dict = Depends(require_user),
) -> JSONResponse:
    """List research documents uploaded by the current user."""
    rows = _format_research_uploads(repo.list_user_uploads(user["id"]))
    return JSONResponse(content={"uploads": rows})


@router.post("/api/research/{doc_id}/analyze", response_class=JSONResponse)
async def api_research_analyze(
    doc_id: str,
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Run (or return cached) structured LLM topic analysis for an owned upload."""
    from erudios.rag.research_analysis import analyze_research_upload  # noqa: PLC0415

    force = False
    ctype = (request.headers.get("content-type") or "").lower()
    if "application/json" in ctype:
        try:
            body = await request.json()
            if isinstance(body, dict):
                force = bool(body.get("force", False))
        except Exception:
            force = False
    else:
        try:
            form = await request.form()
            force = str(form.get("force", "")).strip().lower() in {"1", "true", "yes"}
        except Exception:
            force = False

    outcome = analyze_research_upload(user["id"], doc_id, force=force)
    if outcome.status == "not_found":
        return JSONResponse(
            content={"ok": False, "doc_id": doc_id, "status": "not_found", "error": outcome.error},
            status_code=404,
        )
    if not outcome.ok or outcome.analysis is None:
        return JSONResponse(
            content={
                "ok": False,
                "doc_id": doc_id,
                "status": outcome.status,
                "model": outcome.model,
                "error": outcome.error or "Document analysis failed.",
            },
            status_code=502,
        )

    upload_row = repo.get_research_upload_for_doc(user["id"], doc_id)
    selected_topics: list[str] = []
    if upload_row:
        try:
            parsed_sel = json.loads(upload_row["selected_topics_json"] or "[]")
            if isinstance(parsed_sel, list):
                selected_topics = parsed_sel
        except Exception:
            selected_topics = []

    return JSONResponse(
        content={
            "ok": True,
            "doc_id": doc_id,
            "status": outcome.status,
            "model": outcome.model,
            "cached": outcome.cached,
            "analysis": outcome.analysis.model_dump(),
            "verified_evidence_count": outcome.analysis.verified_evidence_count,
            "unverified_evidence_count": outcome.analysis.unverified_evidence_count,
            "selected_topics": selected_topics,
        },
        status_code=200,
    )


@router.post("/api/research/{doc_id}/topics", response_class=JSONResponse)
async def api_research_select_topics(
    doc_id: str,
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Persist user-selected topics from an owned research document's analysis."""
    upload_row = repo.get_research_upload_for_doc(user["id"], doc_id)
    if upload_row is None:
        return JSONResponse(
            content={"ok": False, "error": "Uploaded document not found."},
            status_code=404,
        )

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(content={"ok": False, "error": "Invalid JSON body."}, status_code=400)

    raw_topics = payload.get("topics") if isinstance(payload, dict) else None
    if not isinstance(raw_topics, list):
        return JSONResponse(
            content={"ok": False, "error": "Field 'topics' must be a list of strings."},
            status_code=400,
        )

    cleaned: list[str] = []
    seen: set[str] = set()
    for t in raw_topics:
        name = str(t or "").strip()[:120]
        if name and name.lower() not in seen:
            seen.add(name.lower())
            cleaned.append(name)
        if len(cleaned) >= 10:
            break

    repo.save_research_selected_topics(user["id"], doc_id, cleaned)
    return JSONResponse(
        content={"ok": True, "doc_id": doc_id, "selected_topics": cleaned},
        status_code=200,
    )


@router.post("/api/research/{doc_id}/discover", response_class=JSONResponse)
async def api_research_discover(
    doc_id: str,
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Generate focused search queries and discover external sources for a selected topic."""
    from erudios.rag.research_discovery import discover_research_sources  # noqa: PLC0415

    if repo.get_research_upload_for_doc(user["id"], doc_id) is None:
        return JSONResponse(
            content={"ok": False, "error": "Uploaded document not found."},
            status_code=404,
        )

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse(content={"ok": False, "error": "Invalid JSON body."}, status_code=400)

    selected_topic = str((payload or {}).get("topic") or "").strip()
    instructions = str((payload or {}).get("instructions") or "").strip()
    if not selected_topic:
        return JSONResponse(
            content={"ok": False, "error": "Please select a topic before running discovery."},
            status_code=400,
        )

    outcome = discover_research_sources(
        user["id"],
        doc_id,
        selected_topic=selected_topic,
        instructions=instructions,
    )
    if not outcome.ok:
        return JSONResponse(
            content={
                "ok": False,
                "origin_doc_id": doc_id,
                "selected_topic": selected_topic,
                "error": outcome.error or "Research discovery failed.",
            },
            status_code=502,
        )

    return JSONResponse(
        content={
            "ok": True,
            "origin_doc_id": doc_id,
            "selected_topic": outcome.selected_topic,
            "objective": outcome.objective,
            "queries": outcome.queries,
            "sources": outcome.sources,
        },
        status_code=200,
    )


@router.post("/api/research/sources/{source_id}/save", response_class=JSONResponse)
async def api_research_save_source(
    source_id: int,
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Explicitly save a successfully extracted discovered source to the user's private library."""
    from erudios.rag.research_discovery import save_discovered_source_to_library  # noqa: PLC0415

    row = repo.get_discovery_source(user["id"], source_id)
    if row is None:
        return JSONResponse(
            content={"ok": False, "error": "Discovered source not found."},
            status_code=404,
        )

    outcome = save_discovered_source_to_library(
        user["id"],
        source_id,
        now_iso=resolve_ts(request),
    )
    if not outcome.ok:
        return JSONResponse(
            content={"ok": False, "source_id": source_id, "error": outcome.error},
            status_code=400,
        )
    return JSONResponse(
        content={
            "ok": True,
            "source_id": source_id,
            "saved_doc_id": outcome.saved_doc_id,
            "duplicate": outcome.duplicate,
        },
        status_code=200 if outcome.duplicate else 201,
    )


# ---------------------------------------------------------------------------
# Personal Library Management (M5)
# ---------------------------------------------------------------------------


def _safe_unlink_upload(storage_path: str | None) -> bool:
    """Delete an uploaded file on disk ONLY if strictly inside resolve_upload_dir()."""
    if not storage_path:
        return False
    from erudios.ingest.research_files import resolve_upload_dir  # noqa: PLC0415

    try:
        upload_root = resolve_upload_dir().resolve()
        candidate = Path(storage_path).resolve()
        if not candidate.is_relative_to(upload_root):
            return False
        if candidate.is_file():
            candidate.unlink()
            return True
    except Exception:
        return False
    return False


@router.get("/library", response_class=HTMLResponse)
async def library_page(
    request: Request,
    user: dict = Depends(require_user),
) -> HTMLResponse:
    """Render the user's personal Research Library (uploads + saved discovered sources)."""
    csrf = get_or_create_csrf_token(request)
    qparams = request.query_params
    query = qparams.get("q", "").strip()
    filter_type = qparams.get("type", "").strip().lower()
    filter_origin = qparams.get("origin", "").strip().lower()
    filter_status = qparams.get("status", "").strip().lower()

    all_items = repo.list_user_library_items(user["id"])

    filtered: list[dict[str, Any]] = []
    q_low = query.lower()
    for item in all_items:
        if q_low:
            haystack = " ".join(
                [
                    item["title"],
                    item["source"],
                    item["provenance"],
                    " ".join(item["topics"]),
                    item["original_name"],
                ]
            ).lower()
            if q_low not in haystack:
                continue
        if filter_type and item["doc_type"].lower() != filter_type:
            continue
        if filter_origin and item["origin_kind"].lower() != filter_origin:
            continue
        if filter_status and item["analysis_status"].lower() != filter_status:
            continue
        filtered.append(item)

    page_size = 15
    try:
        page = max(1, int(qparams.get("page", "1")))
    except ValueError:
        page = 1
    total_items = len(filtered)
    total_pages = max(1, (total_items + page_size - 1) // page_size)
    page = min(page, total_pages)
    start = (page - 1) * page_size
    paged_items = filtered[start : start + page_size]

    available_types = sorted({it["doc_type"] for it in all_items if it["doc_type"]})
    available_statuses = sorted({it["analysis_status"] for it in all_items if it["analysis_status"]})

    resp = templates.TemplateResponse(
        request=request,
        name="library.html",
        context={
            "user": user,
            "items": paged_items,
            "total_all": len(all_items),
            "total_filtered": total_items,
            "page": page,
            "total_pages": total_pages,
            "query": query,
            "filter_type": filter_type,
            "filter_origin": filter_origin,
            "filter_status": filter_status,
            "available_types": available_types,
            "available_statuses": available_statuses,
            "notice": qparams.get("msg", "").strip() or None,
            "error": qparams.get("error", "").strip() or None,
            "csrf_token": csrf,
            "current_page": "library",
        },
    )
    set_csrf_cookie(resp, csrf)
    return resp


@router.post("/library/{doc_id}/delete")
async def library_delete_form(
    doc_id: str,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> RedirectResponse:
    """Form-based deletion of a user-owned library document."""
    from urllib.parse import urlencode  # noqa: PLC0415

    deleted, storage_path, err = repo.delete_user_library_doc(user["id"], doc_id)
    if not deleted:
        return RedirectResponse(
            url=f"/library?{urlencode({'error': err or 'Could not delete document.'})}",
            status_code=303,
        )
    _safe_unlink_upload(storage_path)
    return RedirectResponse(
        url=f"/library?{urlencode({'msg': 'Document deleted from your library.'})}",
        status_code=303,
    )


@router.delete("/api/library/{doc_id}", response_class=JSONResponse)
async def api_library_delete(
    doc_id: str,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """JSON API deletion of a user-owned library document."""
    deleted, storage_path, err = repo.delete_user_library_doc(user["id"], doc_id)
    if not deleted:
        return JSONResponse(
            content={"ok": False, "error": err or "Document not found."},
            status_code=404,
        )
    file_removed = _safe_unlink_upload(storage_path)
    return JSONResponse(
        content={"ok": True, "doc_id": doc_id, "file_removed": file_removed},
        status_code=200,
    )


# ---------------------------------------------------------------------------
# Dynamic Topic Discovery & Academic Search API (M6)
# ---------------------------------------------------------------------------


@router.post("/api/research/sessions", response_class=JSONResponse)
async def api_research_create_session(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Run dynamic topic extraction + academic & web search for any research question."""
    from erudios.rag.unified_research import run_unified_research  # noqa: PLC0415

    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)

    question = str((payload or {}).get("question") or "").strip()
    if not question:
        return JSONResponse({"ok": False, "error": "Research question must not be empty."}, status_code=400)

    origin_doc_id = str((payload or {}).get("origin_doc_id") or "").strip() or None
    instructions = str((payload or {}).get("instructions") or "").strip()
    raw_providers = (payload or {}).get("providers")
    providers = [str(p) for p in raw_providers] if isinstance(raw_providers, list) and raw_providers else None

    outcome = run_unified_research(
        user["id"],
        question,
        origin_doc_id=origin_doc_id,
        instructions=instructions,
        providers=providers,
    )
    if not outcome.ok:
        return JSONResponse(
            content={"ok": False, "error": outcome.error or "Research discovery failed."},
            status_code=502,
        )

    return JSONResponse(
        content={
            "ok": True,
            "session_id": outcome.session_id,
            "research_question": outcome.research_question,
            "main_topic": outcome.main_topic,
            "dynamic_topics": outcome.dynamic_topics,
            "queries": outcome.queries,
            "sources": outcome.sources,
            "provider_status": outcome.provider_status,
            "scholar_url": outcome.scholar_url,
        },
        status_code=201,
    )


@router.post("/api/research/session-sources/{source_id}/save", response_class=JSONResponse)
async def api_research_save_session_source(
    source_id: int,
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Explicitly save a discovered academic/web session source into the user's Library."""
    from erudios.rag.unified_research import save_session_source_to_library  # noqa: PLC0415

    row = repo.get_research_session_source(user["id"], source_id)
    if row is None:
        return JSONResponse({"ok": False, "error": "Source not found."}, status_code=404)

    outcome = save_session_source_to_library(
        user["id"],
        source_id,
        now_iso=resolve_ts(request),
    )
    if not outcome.ok:
        return JSONResponse({"ok": False, "error": outcome.error}, status_code=400)
    return JSONResponse(
        content={
            "ok": True,
            "source_id": source_id,
            "saved_doc_id": outcome.saved_doc_id,
            "duplicate": outcome.duplicate,
        },
        status_code=200 if outcome.duplicate else 201,
    )


@router.post("/api/research/topics/add-interest", response_class=JSONResponse)
async def api_research_add_interest(
    request: Request,
    user: dict = Depends(require_user),
    _csrf: None = Depends(verify_csrf),
) -> JSONResponse:
    """Explicitly add a taxonomy-supported discovered topic to My Interests."""
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"ok": False, "error": "Invalid JSON body."}, status_code=400)

    slug = str((payload or {}).get("taxonomy_slug") or "").strip().lower()
    valid_slugs = {t["slug"] for t in _load_taxonomy()}
    if not slug or slug not in valid_slugs:
        return JSONResponse(
            {
                "ok": False,
                "error": "Topic is outside the 25-topic personal interest taxonomy and cannot be added to My Interests.",
            },
            status_code=400,
        )
    repo.add_onboarding_interest(user["id"], slug)
    return JSONResponse({"ok": True, "added_slug": slug}, status_code=200)


