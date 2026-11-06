"""
scripts/verify_simulated_bots.py

Reads events directly from the SQLite database to verify the simulated bot activity:
1. Per-archetype counts of impressions, opens, reads, saves, dismisses, and ratings.
2. Rating distribution across 1–5 stars.
3. Weekly topic share transition for Drifters (saved to data/simulated/drifter_topic_share.png).
4. Canonical event hash for reproducibility auditing.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = PROJECT_ROOT / "data" / "erudios.db"
DEFAULT_GT = PROJECT_ROOT / "data" / "simulated" / "ground_truth.json"
PLOT_OUTPUT = PROJECT_ROOT / "data" / "simulated" / "drifter_topic_share.png"


def compute_event_hash(conn: sqlite3.Connection) -> str:
    """
    Compute reproducibility hash over (username, doc_id, type, value, rank_position, shelf, ts)
    excluding autoincrement ids, request_id, and password hashes.
    """
    rows = conn.execute(
        """
        SELECT u.username, e.doc_id, e.type, e.value, e.rank_position, e.shelf, e.ts
        FROM events e
        JOIN users u ON u.id = e.user_id
        WHERE u.is_simulated = 1
        ORDER BY e.ts ASC, u.username ASC, e.doc_id ASC, e.type ASC
        """
    ).fetchall()
    hasher = hashlib.sha256()
    for r in rows:
        line = f"{r[0]}|{r[1]}|{r[2]}|{r[3]}|{r[4]}|{r[5]}|{r[6]}\n"
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def generate_report(db_path: Path | None = None, gt_path: Path | None = None) -> dict:
    db = db_path or DEFAULT_DB
    gt_file = gt_path or DEFAULT_GT

    if not db.exists():
        print(f"[ERROR] Database file not found: {db}")
        return {}

    gt_data: dict = {}
    if gt_file.exists():
        gt_data = json.loads(gt_file.read_text(encoding="utf-8"))

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row

    # 1. Total simulated users
    sim_users = conn.execute("SELECT id, username FROM users WHERE is_simulated = 1").fetchall()
    user_to_arch = {}
    for u in sim_users:
        uname = u["username"]
        arch = gt_data.get(uname, {}).get("archetype", "unknown")
        user_to_arch[u["id"]] = arch

    # 2. Per-archetype event breakdown
    events = conn.execute(
        """
        SELECT e.user_id, e.doc_id, e.type, e.value, e.ts, d.topics
        FROM events e
        JOIN users u ON u.id = e.user_id
        LEFT JOIN docs d ON d.id = e.doc_id
        WHERE u.is_simulated = 1
        ORDER BY e.ts ASC
        """
    ).fetchall()

    per_arch_events: dict[str, Counter] = {}
    rating_dist = Counter()
    drifter_weekly_topics: dict[int, Counter] = {1: Counter(), 2: Counter(), 3: Counter()}

    # Reference start date: 2026-10-01
    start_date = datetime(2026, 10, 1)

    for ev in events:
        arch = user_to_arch.get(ev["user_id"], "unknown")
        if arch not in per_arch_events:
            per_arch_events[arch] = Counter()
        ev_type = ev["type"]
        per_arch_events[arch][ev_type] += 1

        if ev_type == "rate" and ev["value"] is not None:
            rating_dist[ev["value"]] += 1

        # Track drifter topic interactions (open, read, rate, save)
        if arch == "drifter" and ev_type in ("open", "read", "save", "rate") and ev["topics"]:
            try:
                ev_dt = datetime.fromisoformat(ev["ts"].replace("Z", "+00:00")).replace(tzinfo=None)
                day_offset = (ev_dt - start_date).days
                week = 1 if day_offset < 7 else (2 if day_offset < 14 else 3)
                topics = json.loads(ev["topics"])
                for t in topics:
                    if t in ("python", "backend", "apis", "data-engineering", "security"):
                        drifter_weekly_topics[week]["Backend Cluster"] += 1
                    elif t in ("llm", "rag", "evals", "prompting", "llm-agents", "fine-tuning", "open-models"):
                        drifter_weekly_topics[week]["AI/LLM Cluster"] += 1
                    else:
                        drifter_weekly_topics[week]["Other Topics"] += 1
            except Exception:
                pass

    # 3. Shelf Comparison: 'for_you' vs 'recent'
    # Track the latest shelf presenting each (user_id, doc_id)
    doc_user_shelf: dict[tuple[int, str], str] = {}
    shelf_impressions = Counter()
    for imp in conn.execute(
        """
        SELECT user_id, doc_id, shelf
        FROM events
        WHERE type = 'impression'
        ORDER BY ts ASC
        """
    ).fetchall():
        shelf_name = imp["shelf"] or "recent"
        doc_user_shelf[(imp["user_id"], imp["doc_id"])] = shelf_name
        shelf_impressions[shelf_name] += 1

    shelf_opens = Counter()
    shelf_saves = Counter()
    shelf_reads = Counter()
    shelf_dismisses = Counter()
    shelf_ratings = Counter()

    for act in conn.execute(
        """
        SELECT user_id, doc_id, type
        FROM events
        WHERE type IN ('open', 'save', 'read', 'dismiss', 'rate')
        """
    ).fetchall():
        s = doc_user_shelf.get((act["user_id"], act["doc_id"]), "recent")
        if act["type"] == "open":
            shelf_opens[s] += 1
        elif act["type"] == "save":
            shelf_saves[s] += 1
        elif act["type"] == "read":
            shelf_reads[s] += 1
        elif act["type"] == "dismiss":
            shelf_dismisses[s] += 1
        elif act["type"] == "rate":
            shelf_ratings[s] += 1

    event_hash = compute_event_hash(conn)
    total_events = len(events)

    # Print summary
    print("\n" + "=" * 78)
    print("                 MINI-ERUDIOS M5 BEHAVIOUR BOTS SUMMARY")
    print("=" * 78)
    print(f"Total simulated accounts: {len(sim_users)}")
    print(f"Total events in database: {total_events:,}")
    print(f"Reproducibility Hash:     {event_hash[:16]}...{event_hash[-16:]}")
    print("-" * 78)
    print(f"{'Archetype':<22} | {'Impressions':<11} | {'Opens':<6} | {'Reads':<6} | {'Saves':<6} | {'Dismiss':<7} | {'Ratings':<7}")
    print("-" * 78)

    for arch, counts in sorted(per_arch_events.items()):
        print(
            f"{arch:<22} | "
            f"{counts['impression']:<11} | "
            f"{counts['open']:<6} | "
            f"{counts['read']:<6} | "
            f"{counts['save']:<6} | "
            f"{counts['dismiss']:<7} | "
            f"{counts['rate']:<7}"
        )

    print("-" * 78)
    print("Shelf Performance Comparison ('for_you' vs 'recent'):")
    print("NOTE: Bot relevance originates purely from hidden interest vectors and the")
    print("comparison is simulated and shares generative assumptions with the recommender.")
    print("-" * 78)
    print(f"{'Shelf':<12} | {'Impressions':<11} | {'Opens':<7} | {'Reads':<7} | {'Saves':<7} | {'Open-Rate':<10} | {'Save-Rate':<9}")
    print("-" * 78)
    for s_name in sorted(set(shelf_impressions.keys()) | {"for_you", "recent"}):
        if not s_name:
            continue
        im = shelf_impressions[s_name]
        op = shelf_opens[s_name]
        rd = shelf_reads[s_name]
        sv = shelf_saves[s_name]
        op_rate = (op / im * 100.0) if im > 0 else 0.0
        sv_rate = (sv / im * 100.0) if im > 0 else 0.0
        print(f"{s_name:<12} | {im:<11} | {op:<7} | {rd:<7} | {sv:<7} | {op_rate:>8.2f}% | {sv_rate:>7.2f}%")

    print("-" * 78)
    print("Rating Distribution (1 to 5 stars):")
    for star in range(1, 6):
        bar = "*" * star + " " + "#" * (rating_dist[star] // 15)
        print(f"  {star}*: {rating_dist[star]:>4} ratings {bar}")
    print("=" * 78 + "\n")

    # Generate Drifter Topic Share Plot
    PLOT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    weeks = ["Week 1 (Days 1–7)", "Week 2 (Days 8–14, Drift)", "Week 3 (Days 15–21)"]
    backend_shares = []
    ai_shares = []

    for w in [1, 2, 3]:
        tot = sum(drifter_weekly_topics[w].values()) or 1
        backend_shares.append(100.0 * drifter_weekly_topics[w]["Backend Cluster"] / tot)
        ai_shares.append(100.0 * drifter_weekly_topics[w]["AI/LLM Cluster"] / tot)

    plt.figure(figsize=(8, 4.5))
    plt.plot(weeks, backend_shares, marker="o", linewidth=2.5, color="#2563eb", label="Backend Cluster (Initial Focus)")
    plt.plot(weeks, ai_shares, marker="s", linewidth=2.5, color="#dc2626", label="AI/LLM Cluster (Target of Drift)")
    plt.axvline(x=1.0, color="gray", linestyle="--", alpha=0.7, label="Drift Threshold (Day 11)")
    plt.title("Drifter Archetype: Topic Share Transition Across 21 Simulated Days", fontsize=12, fontweight="bold")
    plt.xlabel("Simulation Period", fontsize=10)
    plt.ylabel("Topic Share (% of interactions)", fontsize=10)
    plt.ylim(0, 100)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="center right")
    plt.tight_layout()
    plt.savefig(str(PLOT_OUTPUT), dpi=150)
    plt.close()
    print(f"[OK] Drifter weekly topic transition plot saved to: {PLOT_OUTPUT}\n")

    return {
        "total_events": total_events,
        "per_archetype_events": per_arch_events,
        "rating_dist": dict(rating_dist),
        "event_hash": event_hash,
    }


if __name__ == "__main__":
    generate_report()
