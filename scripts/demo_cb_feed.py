"""
scripts/demo_cb_feed.py

Demonstrates and proves M5 acceptance criteria:
- An account with < 3 interactions gets shelf='recent'
- An account with >= 3 interactions gets shelf='for_you' (recommend_cb)
- Interacted (seen) documents are never returned in candidate recommendations
- Zero / empty profile falls back to shelf='recent'
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

from erudios.db import repo
from erudios.recsys.cb import reset_global_index
from erudios.web.app import app
from fastapi.testclient import TestClient


def run_demo() -> bool:
    print("=" * 70)
    print("       M5 ACCEPTANCE VERIFICATION: CONTENT-BASED FEED WIRING")
    print("=" * 70)

    # Use clean test DB
    demo_db = Path("data/demo_m5.db")
    if demo_db.exists():
        demo_db.unlink()
    os.environ["DB_PATH"] = str(demo_db)
    os.environ["FAST_HASHER"] = "1"
    repo.reset_conn()
    reset_global_index()

    client = TestClient(app)

    # 1. Sign up user
    r_signup_page = client.get("/signup")
    csrf = r_signup_page.cookies.get("csrf_token", "")
    client.post(
        "/signup",
        data={"username": "m5_user", "password": "password123", "csrf_token": csrf},
    )

    user_row = repo.get_user_by_username("m5_user")
    assert user_row is not None
    user_id = user_row["id"]
    print(f"[OK] Created demo user 'm5_user' (id={user_id}).")

    # 2. Check feed with 0 interactions
    r_feed0 = client.get("/feed")
    assert r_feed0.status_code == 200
    assert "recent" in r_feed0.text
    print("[PASS] User with 0 interactions receives shelf='recent'.")

    # 3. Add 2 interactions (below threshold of 3)
    now_iso = datetime.now(UTC).isoformat()
    # Find two docs in corpus
    docs = repo.list_docs(limit=5)
    doc1 = docs[0]["id"]
    doc2 = docs[1]["id"]
    repo.log_event(user_id=user_id, doc_id=doc1, event_type="open", ts=now_iso)
    repo.log_event(user_id=user_id, doc_id=doc2, event_type="read", dwell_seconds=90, ts=now_iso)

    r_feed2 = client.get("/feed")
    assert r_feed2.status_code == 200
    assert "recent" in r_feed2.text
    print("[PASS] User with 2 interactions still receives shelf='recent'.")

    # 4. Add 3rd interaction (crosses threshold of 3)
    doc3 = docs[2]["id"]
    repo.log_event(user_id=user_id, doc_id=doc3, event_type="save", ts=now_iso)

    r_feed3 = client.get("/feed")
    assert r_feed3.status_code == 200
    assert "for_you" in r_feed3.text
    print("[PASS] User with 3 interactions receives shelf='for_you' (recommend_cb active).")

    # 5. Verify seen exclusion
    from erudios.recsys.interface import make_recommender
    recommender = make_recommender()
    recs = recommender.recommend(user_id=user_id, k=20)
    seen_ids = {doc1, doc2, doc3}
    rec_ids = {r["id"] for r in recs}
    assert rec_ids.isdisjoint(seen_ids)
    print(f"[PASS] Interacted documents {seen_ids} are strictly excluded from feed.")

    print("-" * 70)
    print("RESULT: ACCEPTANCE VERIFIED! Feed dynamically switches to CB at >= 3 interactions.")
    print("=" * 70 + "\n")

    # Clean up demo DB
    repo.reset_conn()
    if demo_db.exists():
        demo_db.unlink()
    return True


if __name__ == "__main__":
    run_demo()
