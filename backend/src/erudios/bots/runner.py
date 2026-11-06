"""
erudios/bots/runner.py

Simulates 40 behaviour accounts across 21 days driving the real HTTP API
using httpx.AsyncClient and ASGITransport with SIMULATION=1 and X-Sim-Time.

Rules:
- Relevance comes ONLY from bot's hidden interest vector vs document topic tags.
- NEVER imports erudios.db, erudios.recsys, or sqlite3.
- Writes ground truth to data/simulated/ground_truth.json outside the DB.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from erudios.bots.archetypes import (
    ARCHETYPE_PARAMS,
    BotConfig,
    compute_click_probability,
    compute_relevance,
    create_bot_configs,
    sample_actions,
    sample_dwell_time,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_DEFAULT_GROUND_TRUTH = _PROJECT_ROOT / "data" / "simulated" / "ground_truth.json"


def parse_feed_cards(html: str) -> list[dict[str, Any]]:
    """
    Parse document cards from feed HTML without importing DB/recsys code.
    Returns list of dicts with doc_id, shelf, topics, and rank_position.
    """
    cards: list[dict[str, Any]] = []
    blocks = html.split('<div class="card">')[1:]
    for rank, block in enumerate(blocks, start=1):
        m_id = re.search(r'href="/doc/([^"]+)"', block)
        if not m_id:
            continue
        doc_id = m_id.group(1).strip()

        m_shelf = re.search(r'class="shelf-label">([^<]+)<', block)
        shelf = m_shelf.group(1).strip() if m_shelf else "recency"

        topics = re.findall(r'class="chip">([^<]+)<', block)
        cleaned_topics = [t.strip() for t in topics if t.strip()]

        cards.append({
            "doc_id": doc_id,
            "shelf": shelf,
            "topics": cleaned_topics,
            "rank_position": rank,
        })
    return cards


def save_ground_truth(configs: list[BotConfig], path: Path) -> None:
    """Save bot configurations outside DB for future analysis (Rule 3)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    for bot in configs:
        payload[bot.bot_id] = {
            "username": bot.username,
            "archetype": bot.archetype.value,
            "level": bot.level,
            "languages": bot.languages,
            "onboarding_topics": bot.onboarding_topics,
            "interests": bot.interests,
            "drift_day": bot.drift_day,
            "drifted_interests": bot.drifted_interests,
            "drifted_onboarding": bot.drifted_onboarding,
        }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class BotRunner:
    """Orchestrates HTTP API calls for a single bot over simulated time."""

    def __init__(self, bot: BotConfig, client: httpx.AsyncClient, rng: random.Random) -> None:
        self.bot = bot
        self.client = client
        self.rng = rng
        self.params = ARCHETYPE_PARAMS[bot.archetype]
        self.is_registered = False

    async def register_and_onboard(self, sim_ts: str) -> bool:
        """Register account and complete onboarding via the HTTP API."""
        headers = {"X-Sim-Time": sim_ts}

        # 1. GET /signup to establish session and get CSRF cookie
        r_get_signup = await self.client.get("/signup", headers=headers)
        if r_get_signup.status_code != 200:
            return False
        csrf = self.client.cookies.get("csrf_token", "")

        # 2. POST /signup
        r_post_signup = await self.client.post(
            "/signup",
            data={
                "username": self.bot.username,
                "password": self.bot.password,
                "csrf_token": csrf,
            },
            headers=headers,
            follow_redirects=False,
        )
        if r_post_signup.status_code not in (302, 303):
            return False

        # 3. POST /onboarding
        csrf = self.client.cookies.get("csrf_token", "")
        onboard_data = {
            "csrf_token": csrf,
            "topics": self.bot.onboarding_topics,
            "level": self.bot.level,
            "languages": self.bot.languages,
        }

        r_onboard = await self.client.post(
            "/onboarding",
            data=onboard_data,
            headers=headers,
            follow_redirects=False,
        )
        self.is_registered = r_onboard.status_code in (302, 303)
        return self.is_registered

    async def run_session(self, current_ts: datetime, sim_day: int) -> tuple[int, datetime]:
        """
        Execute one active reading session:
        1. Fetch /feed (logs 20 impressions on server)
        2. Evaluate each card using ONLY bot's hidden interests vs doc topic tags
        3. Click cards based on softmax relevance + position bias
        4. For each opened doc: log dwell, evaluate save/dismiss/rate
        """
        sim_ts = current_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
        headers = {"X-Sim-Time": sim_ts}

        # Step 1: Fetch feed
        r_feed = await self.client.get("/feed", headers=headers)
        if r_feed.status_code != 200:
            return 0, current_ts

        cards = parse_feed_cards(r_feed.text)
        if not cards:
            return 0, current_ts

        active_interests = self.bot.get_current_interests(sim_day)
        action_count = 0

        # Step 2: Decide which cards to click
        clicked_cards: list[tuple[dict[str, Any], float]] = []
        for card in cards:
            rel = compute_relevance(active_interests, card["topics"])
            p_click = compute_click_probability(rel, card["rank_position"], self.params)
            if self.rng.random() < p_click:
                clicked_cards.append((card, rel))

        # Skimmers may open up to 6 cards; deep readers usually open 1–3
        max_opens = 6 if self.bot.archetype.value == "skimmer" else 3
        if len(clicked_cards) > max_opens:
            clicked_cards = clicked_cards[:max_opens]

        # Step 3: Interact with opened cards
        for card, rel in clicked_cards:
            current_ts += timedelta(seconds=self.rng.randint(3, 10))
            doc_ts = current_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
            doc_headers = {"X-Sim-Time": doc_ts}

            r_open = await self.client.get(f"/doc/{card['doc_id']}", headers=doc_headers)
            if r_open.status_code != 200:
                continue
            action_count += 1

            dwell = sample_dwell_time(rel, self.params, self.rng)
            current_ts += timedelta(seconds=int(dwell))
            dwell_ts = current_ts.strftime("%Y-%m-%dT%H:%M:%SZ")

            if dwell >= 60.0:
                await self.client.post(
                    "/event/dwell",
                    json={"doc_id": card["doc_id"], "dwell_seconds": dwell},
                    headers={"X-Sim-Time": dwell_ts},
                )
                action_count += 1

            acts = sample_actions(rel, dwell, self.params, self.rng)
            action_ts = (current_ts + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")

            if acts["save"]:
                await self.client.post(
                    "/event/action",
                    json={"doc_id": card["doc_id"], "action": "save"},
                    headers={"X-Sim-Time": action_ts},
                )
                action_count += 1
            elif acts["dismiss"]:
                await self.client.post(
                    "/event/action",
                    json={"doc_id": card["doc_id"], "action": "dismiss"},
                    headers={"X-Sim-Time": action_ts},
                )
                action_count += 1

            if acts["rating"] is not None:
                await self.client.post(
                    "/event/action",
                    json={"doc_id": card["doc_id"], "action": "rate", "value": acts["rating"]},
                    headers={"X-Sim-Time": action_ts},
                )
                action_count += 1

            current_ts += timedelta(seconds=self.rng.randint(5, 20))

        return action_count, current_ts


async def _async_run_simulation(
    app: Any,
    days: int,
    seed: int,
    ground_truth_path: Path | None,
    start_date: datetime | None,
) -> dict[str, Any]:
    os.environ["SIMULATION"] = "1"
    rng = random.Random(seed)
    configs = create_bot_configs(seed)

    gt_path = ground_truth_path or _DEFAULT_GROUND_TRUTH
    save_ground_truth(configs, gt_path)

    if start_date is None:
        start_date = datetime(2026, 10, 1, 0, 0, 0, tzinfo=UTC)

    transport = httpx.ASGITransport(app=app)
    stats: dict[str, Any] = {
        "days": days,
        "bots_count": len(configs),
        "sessions_run": 0,
        "actions_dispatched": 0,
        "per_archetype_sessions": {},
    }

    runners: list[tuple[BotRunner, BotConfig]] = []
    for bot in configs:
        client = httpx.AsyncClient(transport=transport, base_url="http://test")
        runner = BotRunner(bot=bot, client=client, rng=random.Random(rng.randint(0, 10**6)))
        runners.append((runner, bot))

    # Day 0: Onboarding for all bots
    init_ts = (start_date - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
    for runner, _bot in runners:
        await runner.register_and_onboard(init_ts)

    # 21 Simulated Days
    for day_idx in range(1, days + 1):
        day_date = start_date + timedelta(days=day_idx - 1)

        for runner, bot in runners:
            mean_sessions = runner.params.sessions_per_day_mean
            num_sessions = max(1, round(runner.rng.gauss(mean_sessions, 0.6)))

            hours_pool = list(range(24))
            chosen_hours = runner.rng.choices(hours_pool, weights=bot.active_hours, k=num_sessions)
            chosen_hours.sort()

            arch_key = bot.archetype.value
            stats["per_archetype_sessions"][arch_key] = (
                stats["per_archetype_sessions"].get(arch_key, 0) + len(chosen_hours)
            )

            for hour in chosen_hours:
                minute = runner.rng.randint(0, 59)
                second = runner.rng.randint(0, 59)
                session_time = day_date.replace(hour=hour, minute=minute, second=second)

                acts, _ = await runner.run_session(session_time, sim_day=day_idx)
                stats["sessions_run"] += 1
                stats["actions_dispatched"] += acts

    # Close clients
    for runner, _ in runners:
        await runner.client.aclose()

    return stats


def run_simulation(
    app: Any,
    days: int = 21,
    seed: int = 42,
    ground_truth_path: Path | None = None,
    start_date: datetime | None = None,
) -> dict[str, Any]:
    """Synchronous entry point that runs the async simulation loop."""
    return asyncio.run(
        _async_run_simulation(
            app=app,
            days=days,
            seed=seed,
            ground_truth_path=ground_truth_path,
            start_date=start_date,
        )
    )
