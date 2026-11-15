"""
erudios/analytics/run.py

Runs the mini-erudios analytics pipeline (S4 / M9):
1. Trending docs and topics (7-day and 30-day).
2. Topic share per week (line chart).
3. Engagement funnel per shelf and per archetype (multi-panel bar chart).
4. for_you vs recent CTR and save rate comparison (grouped bar chart).
5. Generates reports/analytics/results.md and reports/analytics/*.png.

Usage:
    uv run python -m erudios.analytics.run
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from erudios.analytics.trending import get_trending
from erudios.db import repo

REPO_ROOT = Path(__file__).resolve().parents[4]
REPORT_DIR = REPO_ROOT / "reports" / "analytics"
DEFAULT_DB = REPO_ROOT / "data" / "erudios.db"
DEFAULT_GT = REPO_ROOT / "data" / "simulated" / "ground_truth.json"


def _get_gt_data() -> dict[str, Any]:
    if DEFAULT_GT.exists():
        try:
            return json.loads(DEFAULT_GT.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


# ---------------------------------------------------------------------------
# 1. Topic Share per Week (Line Chart)
# ---------------------------------------------------------------------------


def plot_topic_share_per_week(conn: sqlite3.Connection, output_path: Path) -> dict[str, Any]:
    start_date = datetime(2026, 10, 1)

    events = conn.execute(
        """
        SELECT e.ts, d.topics
        FROM events e
        JOIN docs d ON d.id = e.doc_id
        WHERE e.type IN ('open', 'read', 'save', 'rate')
          AND d.topics IS NOT NULL AND d.topics != '[]'
        ORDER BY e.ts ASC
        """
    ).fetchall()

    weekly_cluster_counts: dict[int, Counter] = {1: Counter(), 2: Counter(), 3: Counter()}
    weekly_topic_counts: dict[int, Counter] = {1: Counter(), 2: Counter(), 3: Counter()}

    for ev in events:
        try:
            ev_dt = datetime.fromisoformat(ev["ts"].replace("Z", "+00:00")).replace(tzinfo=None)
            day_offset = (ev_dt - start_date).days
            week = 1 if day_offset < 7 else (2 if day_offset < 14 else 3)
            topics = json.loads(ev["topics"]) if isinstance(ev["topics"], str) else ev["topics"]
            for t in topics:
                weekly_topic_counts[week][t] += 1
                if t in ("python", "backend", "apis", "data-engineering", "security"):
                    weekly_cluster_counts[week]["Backend & APIs"] += 1
                elif t in ("llm", "rag", "evals", "prompting", "llm-agents", "fine-tuning", "open-models", "ai-engineering"):
                    weekly_cluster_counts[week]["AI & LLMs"] += 1
                elif t in ("search", "information-retrieval", "vector-search", "embeddings"):
                    weekly_cluster_counts[week]["IRS & Search"] += 1
                else:
                    weekly_cluster_counts[week]["Other Topics"] += 1
        except Exception:
            continue

    weeks = ["Week 1 (Days 1–7)", "Week 2 (Days 8–14, Drift)", "Week 3 (Days 15–21)"]

    plt.figure(figsize=(9, 5))

    clusters = ["Backend & APIs", "AI & LLMs", "IRS & Search", "Other Topics"]
    colors = ["#2563eb", "#dc2626", "#059669", "#7c3aed"]
    markers = ["o", "s", "^", "d"]

    cluster_shares: dict[str, list[float]] = {}
    for cluster, color, marker in zip(clusters, colors, markers, strict=False):
        shares = []
        for w in [1, 2, 3]:
            tot = sum(weekly_cluster_counts[w].values()) or 1
            shares.append(100.0 * weekly_cluster_counts[w][cluster] / tot)
        cluster_shares[cluster] = shares
        plt.plot(weeks, shares, marker=marker, linewidth=2.5, markersize=8, color=color, label=cluster)

    plt.axvline(x=1.0, color="#9ca3af", linestyle="--", linewidth=1.5, label="Drift Period (Day 11)")
    plt.title("[SIMULATED] Topic Engagement Share per Week Across 21 Days", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Simulation Week", fontsize=10, labelpad=8)
    plt.ylabel("Share of Interactions (%)", fontsize=10, labelpad=8)
    plt.ylim(0, 70)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="upper left", framealpha=0.9)
    plt.annotate(
        "Notice: AI & LLM share increases\nas Drifter bots transition on Day 11",
        xy=(1.8, cluster_shares["AI & LLMs"][2]),
        xytext=(1.2, 55),
        arrowprops={"facecolor": "#dc2626", "shrink": 0.08, "width": 1.5, "headwidth": 6},
        fontsize=9,
        color="#991b1b",
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150)
    plt.close()

    return {
        "weeks": weeks,
        "shares": cluster_shares,
    }


# ---------------------------------------------------------------------------
# 2. Funnel per Shelf and per Archetype (Multi-Panel Bar Chart)
# ---------------------------------------------------------------------------


def plot_funnel_shelf_and_archetype(
    conn: sqlite3.Connection,
    gt_data: dict[str, Any],
    output_path: Path,
) -> dict[str, Any]:
    # Map user_id to archetype
    sim_users = conn.execute("SELECT id, username FROM users WHERE is_simulated = 1").fetchall()
    user_to_arch = {u["id"]: gt_data.get(u["username"], {}).get("archetype", "unknown") for u in sim_users}

    # Track impressions and subsequent actions by shelf and by archetype
    doc_user_shelf: dict[tuple[int, str], str] = {}
    for imp in conn.execute(
        "SELECT user_id, doc_id, shelf FROM events WHERE type = 'impression' ORDER BY ts ASC"
    ).fetchall():
        doc_user_shelf[(imp["user_id"], imp["doc_id"])] = imp["shelf"] or "recent"

    # Per shelf counts
    shelf_funnel: dict[str, dict[str, int]] = {
        "for_you": {"Impression": 0, "Open": 0, "Read": 0, "Save": 0},
        "recent": {"Impression": 0, "Open": 0, "Read": 0, "Save": 0},
    }

    # Per archetype counts
    archetypes = ["focused_deep_reader", "broad_explorer", "skimmer", "drifter"]
    arch_funnel: dict[str, dict[str, int]] = {
        arch: {"Impression": 0, "Open": 0, "Read": 0, "Save": 0} for arch in archetypes
    }

    for ev in conn.execute("SELECT user_id, doc_id, type, shelf FROM events").fetchall():
        ev_type = ev["type"]
        uid = ev["user_id"]
        did = ev["doc_id"]
        arch = user_to_arch.get(uid)

        # Shelf determination
        if ev_type == "impression":
            s = ev["shelf"] or "recent"
            if s in shelf_funnel:
                shelf_funnel[s]["Impression"] += 1
            if arch in arch_funnel:
                arch_funnel[arch]["Impression"] += 1
        elif ev_type in ("open", "read", "save"):
            stage = ev_type.capitalize()
            s = doc_user_shelf.get((uid, did), "recent")
            if s in shelf_funnel:
                shelf_funnel[s][stage] += 1
            if arch in arch_funnel:
                arch_funnel[arch][stage] += 1

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    stages = ["Impression", "Open", "Read", "Save"]

    # Panel 1: Per Shelf Funnel (log scale for visibility or conversion %)
    x = np.arange(len(stages))
    width = 0.35

    fy_counts = [shelf_funnel["for_you"][st] for st in stages]
    rc_counts = [shelf_funnel["recent"][st] for st in stages]

    ax1.bar(x - width / 2, fy_counts, width, label="for_you shelf", color="#2563eb", alpha=0.9)
    ax1.bar(x + width / 2, rc_counts, width, label="recent shelf", color="#f59e0b", alpha=0.9)

    ax1.set_yscale("log")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Event Count (Log Scale)", fontsize=10)
    ax1.set_title("A. Funnel by Recommendation Shelf", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle=":", alpha=0.6, which="both")
    ax1.legend()

    # Annotate conversion rates from impression
    for i, (fy, rc) in enumerate(zip(fy_counts, rc_counts, strict=False)):
        fy_pct = f"{fy / fy_counts[0] * 100:.1f}%" if fy_counts[0] > 0 else "0%"
        rc_pct = f"{rc / rc_counts[0] * 100:.1f}%" if rc_counts[0] > 0 else "0%"
        ax1.text(i - width / 2, fy * 1.15, fy_pct, ha="center", va="bottom", fontsize=8, color="#1e3a8a", fontweight="bold")
        ax1.text(i + width / 2, rc * 1.15, rc_pct, ha="center", va="bottom", fontsize=8, color="#b45309", fontweight="bold")

    # Panel 2: Per Archetype Conversion
    width_arch = 0.18
    arch_colors = ["#10b981", "#6366f1", "#ec4899", "#8b5cf6"]

    for idx, (arch, col) in enumerate(zip(archetypes, arch_colors, strict=False)):
        counts = [arch_funnel[arch][st] for st in stages]
        pos = x + (idx - 1.5) * width_arch
        ax2.bar(pos, counts, width_arch, label=arch.replace("_", " "), color=col, alpha=0.9)

    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(stages, fontsize=10, fontweight="bold")
    ax2.set_ylabel("Event Count (Log Scale)", fontsize=10)
    ax2.set_title("B. Funnel by Behaviour Archetype", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.6, which="both")
    ax2.legend(fontsize=8)

    plt.suptitle("[SIMULATED] Engagement Funnel: Impression → Open → Read → Save", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()
    plt.savefig(str(output_path), dpi=150)
    plt.close()

    return {
        "shelf_funnel": shelf_funnel,
        "arch_funnel": arch_funnel,
    }


# ---------------------------------------------------------------------------
# 3. for_you vs recent CTR and Save Rate (Grouped Bar Chart)
# ---------------------------------------------------------------------------


def plot_ctr_save_rate_comparison(conn: sqlite3.Connection, output_path: Path) -> dict[str, Any]:
    doc_user_shelf: dict[tuple[int, str], str] = {}
    shelf_impressions = Counter()
    for imp in conn.execute(
        "SELECT user_id, doc_id, shelf FROM events WHERE type = 'impression' ORDER BY ts ASC"
    ).fetchall():
        shelf_name = imp["shelf"] or "recent"
        doc_user_shelf[(imp["user_id"], imp["doc_id"])] = shelf_name
        shelf_impressions[shelf_name] += 1

    shelf_opens = Counter()
    shelf_saves = Counter()

    for act in conn.execute(
        "SELECT user_id, doc_id, type FROM events WHERE type IN ('open', 'save')"
    ).fetchall():
        s = doc_user_shelf.get((act["user_id"], act["doc_id"]), "recent")
        if act["type"] == "open":
            shelf_opens[s] += 1
        elif act["type"] == "save":
            shelf_saves[s] += 1

    shelves = ["for_you", "recent"]
    ctr_values = []
    save_values = []

    for s in shelves:
        im = shelf_impressions[s]
        op = shelf_opens[s]
        sv = shelf_saves[s]
        ctr_values.append((op / im * 100.0) if im > 0 else 0.0)
        save_values.append((sv / im * 100.0) if im > 0 else 0.0)

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(shelves))
    width = 0.32

    rects1 = ax.bar(x - width / 2, ctr_values, width, label="Click-Through Rate (CTR %)", color="#2563eb", alpha=0.9)
    rects2 = ax.bar(x + width / 2, save_values, width, label="Save Rate (%)", color="#10b981", alpha=0.9)

    ax.set_ylabel("Rate (%)", fontsize=11, fontweight="bold")
    ax.set_title("[SIMULATED] Personalised ('for_you') vs Baseline ('recent') Shelf Performance", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(["for_you\n(Content-Based Personalisation)", "recent\n(Recency Baseline)"], fontsize=10, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")
    ax.set_ylim(0, 20)
    ax.legend(fontsize=10)

    def autolabel(rects: Any) -> None:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.2f}%",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9,
            )

    autolabel(rects1)
    autolabel(rects2)

    # Circularity note
    plt.figtext(
        0.5,
        0.01,
        "Circularity Caveat: Bot interest vectors share topic-tag matching assumptions with the CB recommender.\n"
        "Performance elevation on 'for_you' reflects generative model alignment, not human experiment data.",
        ha="center",
        fontsize=8,
        color="#4b5563",
        style="italic",
    )

    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(str(output_path), dpi=150)
    plt.close()

    return {
        "shelves": shelves,
        "impressions": [shelf_impressions[s] for s in shelves],
        "opens": [shelf_opens[s] for s in shelves],
        "saves": [shelf_saves[s] for s in shelves],
        "ctr": ctr_values,
        "save_rate": save_values,
    }


# ---------------------------------------------------------------------------
# 4. Results Markdown Generation
# ---------------------------------------------------------------------------


def generate_results_markdown(
    report_dir: Path,
    trending_7: tuple[list[dict], list[dict]],
    trending_30: tuple[list[dict], list[dict]],
    topic_data: dict[str, Any],
    funnel_data: dict[str, Any],
    rates_data: dict[str, Any],
) -> None:
    docs_7, topics_7 = trending_7
    docs_30, topics_30 = trending_30

    md = []
    md.append("# mini-erudios Analytics & Trending Report (S4 / M9)\n")
    md.append("> **Simulated Data Notice:** Results are based on 40 simulated bots across 21 days (SEED=42).")
    md.append("> Bot actions share generative topic-affinity assumptions with the recommender algorithms.\n")

    md.append("## 1. Trending Content: 7-Day vs 30-Day Comparison\n")
    md.append("Trending scores are computed using time-decayed engagement popularity ($half\\_life = 3.0$ days).\n")

    md.append("### 1.1 Top Trending Topics\n")
    md.append("| Rank | 7-Day Trending Topic | 7-Day Score | 30-Day Trending Topic | 30-Day Score |")
    md.append("|---|---|---|---|---|")
    for i in range(min(5, max(len(topics_7), len(topics_30)))):
        t7 = topics_7[i] if i < len(topics_7) else {"topic": "-", "score": 0.0}
        t30 = topics_30[i] if i < len(topics_30) else {"topic": "-", "score": 0.0}
        md.append(f"| #{i+1} | `{t7['topic']}` | {t7['score']} | `{t30['topic']}` | {t30['score']} |")

    md.append("\n### 1.2 Top Trending Documents\n")
    md.append("| Window | Top Document Title | Source | Score | Topics |")
    md.append("|---|---|---|---|---|")
    for d in docs_7[:3]:
        topics_str = ", ".join(d.get("topics", [])[:3])
        md.append(f"| **7-Day** | [{d.get('title')}]({d.get('url')}) | {d.get('source')} | **{d.get('trending_score')}** | {topics_str} |")
    for d in docs_30[:3]:
        topics_str = ", ".join(d.get("topics", [])[:3])
        md.append(f"| **30-Day** | [{d.get('title')}]({d.get('url')}) | {d.get('source')} | **{d.get('trending_score')}** | {topics_str} |")

    md.append("\n---\n")
    md.append("## 2. Topic Share Transition Across 3 Weeks\n")
    md.append("![Topic Share per Week](topic_share_per_week.png)\n")
    md.append("| Cluster | Week 1 Share (%) | Week 2 Share (%) | Week 3 Share (%) |")
    md.append("|---|---|---|---|")
    for cluster, shares in topic_data["shares"].items():
        md.append(f"| {cluster} | {shares[0]:.2f}% | {shares[1]:.2f}% | {shares[2]:.2f}% |")

    md.append("\n---\n")
    md.append("## 3. Engagement Funnel: Impression → Open → Read → Save\n")
    md.append("![Engagement Funnel](funnel_shelf_archetype.png)\n")

    md.append("### 3.1 Funnel by Shelf\n")
    md.append("| Shelf | Impressions | Opens | Reads | Saves | Open/Imp (CTR) | Save/Imp |")
    md.append("|---|---|---|---|---|---|---|")
    for s, counts in funnel_data["shelf_funnel"].items():
        im = counts["Impression"]
        op = counts["Open"]
        rd = counts["Read"]
        sv = counts["Save"]
        ctr = f"{op/im*100:.2f}%" if im > 0 else "0%"
        svr = f"{sv/im*100:.2f}%" if im > 0 else "0%"
        md.append(f"| `{s}` | {im:,} | {op:,} | {rd:,} | {sv:,} | **{ctr}** | **{svr}** |")

    md.append("\n### 3.2 Funnel by Archetype\n")
    md.append("| Archetype | Impressions | Opens | Reads | Saves | Read/Open Rate | Save/Open Rate |")
    md.append("|---|---|---|---|---|---|---|")
    for arch, counts in funnel_data["arch_funnel"].items():
        im = counts["Impression"]
        op = counts["Open"]
        rd = counts["Read"]
        sv = counts["Save"]
        ror = f"{rd/op*100:.2f}%" if op > 0 else "0%"
        sor = f"{sv/op*100:.2f}%" if op > 0 else "0%"
        md.append(f"| `{arch}` | {im:,} | {op:,} | {rd:,} | {sv:,} | {ror} | {sor} |")

    md.append("\n---\n")
    md.append("## 4. Personalised ('for_you') vs Baseline ('recent') Performance\n")
    md.append("![CTR and Save Rate Comparison](for_you_vs_recent_rates.png)\n")
    md.append("| Metric | `for_you` (CB) | `recent` (Baseline) | Relative Lift |")
    md.append("|---|---|---|---|")
    fy_ctr, rc_ctr = rates_data["ctr"][0], rates_data["ctr"][1]
    fy_sv, rc_sv = rates_data["save_rate"][0], rates_data["save_rate"][1]
    lift_ctr = f"+{(fy_ctr - rc_ctr)/rc_ctr * 100:.1f}%" if rc_ctr > 0 else "N/A"
    lift_sv = f"+{(fy_sv - rc_sv)/rc_sv * 100:.1f}%" if rc_sv > 0 else "N/A"
    md.append(f"| **CTR (Open / Imp %)** | **{fy_ctr:.2f}%** | {rc_ctr:.2f}% | **{lift_ctr}** |")
    md.append(f"| **Save Rate (Save / Imp %)** | **{fy_sv:.2f}%** | {rc_sv:.2f}% | **{lift_sv}** |")

    (report_dir / "results.md").write_text("\n".join(md), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def run_analytics() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    conn = repo.get_conn()
    gt_data = _get_gt_data()

    print("=" * 76)
    print("               MINI-ERUDIOS S4 / M9 ANALYTICS PIPELINE")
    print("=" * 76)

    # 1. Compute Trending
    print("[1/4] Computing trending documents and topics (7-day and 30-day)...")
    t7 = get_trending(window_days=7)
    t30 = get_trending(window_days=30)
    print(f"      -> 7-day #1 doc:  {t7[0][0]['title'][:50]}... (Score: {t7[0][0]['trending_score']})")
    print(f"      -> 30-day #1 doc: {t30[0][0]['title'][:50]}... (Score: {t30[0][0]['trending_score']})")
    print(f"      -> 7-day #1 topic:  #{t7[1][0]['topic']} (Score: {t7[1][0]['score']})")
    print(f"      -> 30-day #1 topic: #{t30[1][0]['topic']} (Score: {t30[1][0]['score']})")

    # 2. Topic Share Plot
    print("[2/4] Generating Plot 1: Topic share per week...")
    p1 = REPORT_DIR / "topic_share_per_week.png"
    topic_data = plot_topic_share_per_week(conn, p1)
    print(f"      -> Saved to: {p1.relative_to(REPO_ROOT)}")

    # 3. Funnel Plot
    print("[3/4] Generating Plot 2: Funnel per shelf and per archetype...")
    p2 = REPORT_DIR / "funnel_shelf_archetype.png"
    funnel_data = plot_funnel_shelf_and_archetype(conn, gt_data, p2)
    print(f"      -> Saved to: {p2.relative_to(REPO_ROOT)}")

    # 4. Rates Plot
    print("[4/4] Generating Plot 3: for_you vs recent CTR and save rate...")
    p3 = REPORT_DIR / "for_you_vs_recent_rates.png"
    rates_data = plot_ctr_save_rate_comparison(conn, p3)
    print(f"      -> Saved to: {p3.relative_to(REPO_ROOT)}")

    # 5. Write results.md
    print("Writing markdown analytics report to reports/analytics/results.md...")
    generate_results_markdown(REPORT_DIR, t7, t30, topic_data, funnel_data, rates_data)
    print(f"      -> Summary written to: {(REPORT_DIR / 'results.md').relative_to(REPO_ROOT)}")

    print("-" * 76)
    print(f"{'Shelf':<12} | {'Impressions':<11} | {'Opens':<7} | {'Saves':<7} | {'CTR':<9} | {'Save Rate':<9}")
    print("-" * 76)
    for s, im, op, sv, ctr, svr in zip(
        rates_data["shelves"],
        rates_data["impressions"],
        rates_data["opens"],
        rates_data["saves"],
        rates_data["ctr"],
        rates_data["save_rate"],
        strict=False,
    ):
        print(f"{s:<12} | {im:<11,}| {op:<7,}| {sv:<7,}| {ctr:>7.2f}% | {svr:>7.2f}%")
    print("=" * 76)
    print("[DONE] All 3 plots and results.md generated successfully.")


if __name__ == "__main__":
    run_analytics()
