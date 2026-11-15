#!/usr/bin/env python3
"""scripts/seed_demo.py

Seed demo accounts for mini-erudios:
- demo_new: 0 interactions, fresh onboarding preferences (cold-start feed -> recent shelf)
- demo_active: cloned interaction and preference history from a focused_deep_reader bot (warm-start feed -> for_you shelf with 'Why this?' explanations)

Idempotent: can be run repeatedly without duplicating records or corrupting bot accounts.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in sys.path
_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_SRC = _ROOT / "backend" / "src"
if str(_BACKEND_SRC) not in sys.path:
    sys.path.insert(0, str(_BACKEND_SRC))

from erudios.db import repo  # noqa: E402
from erudios.web.auth import hash_password  # noqa: E402

PASSWORD_NEW = "demopass123"
PASSWORD_ACTIVE = "demopass123"


def seed_demo_accounts() -> None:
    conn = repo.get_conn()

    print("==================================================")
    print("🌱 Seeding mini-erudios Demo Accounts")
    print("==================================================")

    # 1. Setup demo_new
    user_new = repo.get_user_by_username("demo_new")
    if user_new is None:
        user_new_id = repo.create_user("demo_new", hash_password(PASSWORD_NEW), is_simulated=False)
        print(f"Created user 'demo_new' (id: {user_new_id})")
    else:
        user_new_id = user_new["id"]
        # Reset password
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (hash_password(PASSWORD_NEW), user_new_id),
        )
        # Clear previous events/saved/interests to keep it 0 interactions
        conn.execute("DELETE FROM events WHERE user_id = ?", (user_new_id,))
        conn.execute("DELETE FROM saved WHERE user_id = ?", (user_new_id,))
        conn.execute("DELETE FROM interests WHERE user_id = ?", (user_new_id,))
        conn.execute("DELETE FROM user_meta WHERE user_id = ?", (user_new_id,))
        conn.execute("DELETE FROM muted_topics WHERE user_id = ?", (user_new_id,))
        conn.commit()
        print(f"Reset existing user 'demo_new' (id: {user_new_id}) to 0 interactions")

    # Set initial onboarding preferences for demo_new
    repo.set_interests(user_new_id, ["llm", "rag"], source="onboarding")
    repo.set_user_meta(user_new_id, "level", "intermediate")
    repo.set_user_meta(user_new_id, "languages", "en")

    # 2. Setup demo_active
    # Find focused_deep_reader bot template (sim_deep_01)
    source_bot = repo.get_user_by_username("sim_deep_01")
    if source_bot is None:
        # Fallback to any simulated user if sim_deep_01 is not found
        sim_user = conn.execute(
            "SELECT id, username FROM users WHERE is_simulated = 1 LIMIT 1"
        ).fetchone()
        if sim_user is None:
            raise RuntimeError("No simulated bot found to clone history from.")
        source_id = sim_user["id"]
        source_name = sim_user["username"]
    else:
        source_id = source_bot["id"]
        source_name = "sim_deep_01"

    user_active = repo.get_user_by_username("demo_active")
    if user_active is None:
        user_active_id = repo.create_user("demo_active", hash_password(PASSWORD_ACTIVE), is_simulated=False)
        print(f"Created user 'demo_active' (id: {user_active_id})")
    else:
        user_active_id = user_active["id"]
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE id = ?",
            (hash_password(PASSWORD_ACTIVE), user_active_id),
        )
        conn.execute("DELETE FROM events WHERE user_id = ?", (user_active_id,))
        conn.execute("DELETE FROM saved WHERE user_id = ?", (user_active_id,))
        conn.execute("DELETE FROM interests WHERE user_id = ?", (user_active_id,))
        conn.execute("DELETE FROM user_meta WHERE user_id = ?", (user_active_id,))
        conn.execute("DELETE FROM muted_topics WHERE user_id = ?", (user_active_id,))
        conn.commit()
        print(f"Refreshed existing user 'demo_active' (id: {user_active_id})")

    # Clone interests
    bot_interests = conn.execute(
        "SELECT topic, source, weight FROM interests WHERE user_id = ?", (source_id,)
    ).fetchall()
    for row in bot_interests:
        conn.execute(
            "INSERT OR REPLACE INTO interests (user_id, topic, source, weight) VALUES (?, ?, ?, ?)",
            (user_active_id, row["topic"], row["source"], row["weight"]),
        )

    # Clone user_meta
    bot_meta = conn.execute(
        "SELECT key, value FROM user_meta WHERE user_id = ?", (source_id,)
    ).fetchall()
    for row in bot_meta:
        conn.execute(
            "INSERT OR REPLACE INTO user_meta (user_id, key, value) VALUES (?, ?, ?)",
            (user_active_id, row["key"], row["value"]),
        )

    # Clone saved docs
    bot_saved = conn.execute(
        "SELECT doc_id, saved_at FROM saved WHERE user_id = ?", (source_id,)
    ).fetchall()
    for row in bot_saved:
        conn.execute(
            "INSERT OR REPLACE INTO saved (user_id, doc_id, saved_at) VALUES (?, ?, ?)",
            (user_active_id, row["doc_id"], row["saved_at"]),
        )

    # Clone events
    bot_events = conn.execute(
        "SELECT doc_id, type, ts, dwell_seconds, value, rank_position, shelf, request_id "
        "FROM events WHERE user_id = ?",
        (source_id,),
    ).fetchall()
    for ev in bot_events:
        conn.execute(
            "INSERT INTO events (user_id, doc_id, type, ts, dwell_seconds, value, rank_position, shelf, request_id) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_active_id,
                ev["doc_id"],
                ev["type"],
                ev["ts"],
                ev["dwell_seconds"],
                ev["value"],
                ev["rank_position"],
                ev["shelf"],
                ev["request_id"],
            ),
        )
    conn.commit()

    print(f"Cloned {len(bot_events)} events, {len(bot_saved)} saved docs, and {len(bot_interests)} interests from '{source_name}' to 'demo_active'")
    print("==================================================")
    print("🔑 Demo Credentials:")
    print(f"1. Cold-start user (0 interactions):  demo_new    / {PASSWORD_NEW}")
    print(f"2. Active reader   (Warm profile):    demo_active / {PASSWORD_ACTIVE}")
    print("==================================================")


if __name__ == "__main__":
    seed_demo_accounts()

