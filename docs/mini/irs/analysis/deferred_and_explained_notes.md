# Deferred and Explained-Only IRS Concepts — mini-erudios

This note documents Intelligent Recommender Systems (IRS) traceability-matrix concepts that are **intentionally omitted or deferred** in the MVP scope (`MILESTONES_MVP.md`), alongside the reasons and existing partial hooks.

---

## 1. Module 4 — Interactive Critiquing (`Shorter` / `Newer` & Compound Critiques) *(not implemented in MVP UI)*

- **Theoretical role:** Conversational/critiquing knowledge-based recommenders let users refine active constraints via directional unit critiques (`shorter`, `newer`) or compound critiques over multiple attributes.
- **Current repo state:** `backend/src/erudios/recsys/kb.py` defines `max_reading_minutes_constraint` and `recency_window_constraint`, and `backend/src/erudios/web/templates/feed.html` + `backend/src/erudios/web/routes/feed_routes.py` expose numeric filter inputs (`filter_max_minutes`, `filter_recency_days`) plus QuickXPlain one-click constraint removal links on empty results. Dedicated `Shorter` / `Newer` critique buttons and compound critiques are not implemented in the MVP UI.

## 2. Module 9 — Filter-Bubble Risk & Exploration Slice *(deferred from MVP cut list)*

- **Theoretical role:** Mixed/diversified hybrid architectures reserve an explicit exploration slice (e.g., $\ge 20\%$ long-tail or under-explored topics) to counteract filter-bubble over-specialisation from pure Rocchio exploitation.
- **Current repo state:** Deferred per `MILESTONES_MVP.md` cut list ("exploration slice and Burke cascade/mixed beyond KB→CB"). Cold-start topic diversification is partially addressed in `backend/src/erudios/recsys/cb.py` (`for_you_topics`), and over-specialisation risk is measured offline via `catalog_coverage` and `intra_list_diversity` in `backend/src/erudios/eval/metrics.py` (reported in `reports/results.md`).
