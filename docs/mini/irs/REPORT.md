# IRS Module Report — mini-erudios

> **Scope:** Concepts from Modules 1–9 of the Information Retrieval Systems course, plus Agent Tools and Guardrails.
> Rows marked **explained only** or **justified** cover concepts not implemented; each links to supporting documentation.
> All metric tables are loaded from `reports/`.

---

## Module 1 — RS Paradigms: Overview

**Concept → How applied**

Mini-erudios implements **all four paradigms** in a layered hybrid architecture:

| Paradigm | Role in mini-erudios |
|---|---|
| **Content-Based (CB)** | Rocchio centroid profile + TF-IDF cosine ranking on the `for_you` shelf |
| **Collaborative Filtering (CF)** | Intentionally omitted — see Module 2 below |
| **Knowledge-Based (KB)** | Constraint predicates filter candidates; QuickXPlain repairs conflicts |
| **Hybrid** | Burke switching (cold-start → CB) + Burke cascade (KB → CB) |

---

## Module 1 — Preference Elicitation (Onboarding)

**Concept → How applied**

At sign-up, users complete an onboarding form ([`backend/src/erudios/web/templates/onboarding.html`](../../../backend/src/erudios/web/templates/onboarding.html)) that captures:
- **Topics** — multi-select checkboxes from the 25-topic taxonomy (`data/taxonomy.yml`).
- **Level** — radio buttons (`beginner`, `intermediate`, `advanced`).
- **Languages** — multi-select (reading language preferences).

Selections are stored in the `interests` and `user_meta` tables via [`backend/src/erudios/db/repo.py`](../../../backend/src/erudios/db/repo.py) and immediately seed the Rocchio profile before any interactions exist.

**Files:** `backend/src/erudios/web/routes/feed_routes.py`, `backend/src/erudios/web/templates/onboarding.html`, `backend/src/erudios/db/repo.py`  
**Tests:** `backend/tests/web/test_web.py`

---

## Module 1 — User Activity Capture (Event Logging)

**Concept → How applied**

Every user action is append-only logged to the `events` table via the HTTP API:

| Event type | Trigger | Implicit score contribution |
|---|---|---|
| `impression` | Doc visible in feed | 0 |
| `open` | Card click | 0.5 |
| `read` | ≥ 60 s dwell | 1.0 |
| `save` | Bookmark | 2.0 |
| `dismiss` | Swipe / hide | −1.0 |
| `rate` | 1–5 stars | star value − 2 |

Events carry `ts`, `user_id`, `doc_id`, `event_type`, and optional payload. The latest `rate` event per `(user_id, doc_id)` pair wins when computing implicit scores.

**Files:** `backend/src/erudios/web/routes/feed_routes.py`, `backend/src/erudios/db/schema.sql`, `backend/src/erudios/db/repo.py`  
**Tests:** `backend/tests/web/test_web.py`

---

## Module 2 — Collaborative Filtering *(justified — intentionally not implemented)*

**Decision:** CF was deliberately omitted. The full justification is in [`docs/mini/irs/why_not_cf.md`](why_not_cf.md). Key numbers:

| Metric | Value |
|---|---|
| Total users / documents | 48 / 215 |
| Interaction matrix density | **49.25%** (inflated by bot simulation) |
| Explicit rating density | **13.08%** (1,350 / 10,320 cells) |
| Docs with < 3 interactors | **4 / 215 (1.86%)** |

**Four reasons CF was omitted:**

1. **Circularity of simulated data** — bots follow the same topic-affinity model as the recommender; a CF model would recover the bot generator's mathematics, not emergent human patterns.
2. **New-item cold start** — the agent (`agent/tavily.py` + `agent/loop.py`) continuously ingests new articles; a freshly ingested doc has zero interactions, making it invisible to CF but immediately rankable by TF-IDF cosine.
3. **Artificial density vs. real-world sparsity** — 49% density is unrealistic; production CF requires co-rating overlap ($|U_{ij}|$) that cannot be guaranteed at this scale.
4. **Explicability requirements** — the course emphasises scrutability; Rocchio profiles provide deterministic, term-level explanations (shared TF-IDF terms, similar read docs) that CF latent dimensions cannot match.

**Evidence:** `reports/analytics/results.md`

---

## Module 3 — Content-Based: TF-IDF / Cosine Similarity

**Concept → How applied**

[`backend/src/erudios/recsys/cb.py`](../../../backend/src/erudios/recsys/cb.py) implements TF-IDF from scratch:
- **TF:** raw term frequency (no sublinear scaling).
- **IDF:** smooth IDF — $\log\left(\frac{N+1}{df+1}\right)+1$.
- **Normalisation:** L2 row normalisation (unit vectors).
- **Similarity:** cosine dot product between normalised document and query vectors.

The offline evaluation (Module 7, below) confirms this representation substantially outperforms frequency baselines.

**Files:** `backend/src/erudios/recsys/cb.py`  
**Tests:** `backend/tests/recsys/test_cb.py`, `backend/tests/recsys/test_cb_feed_integration.py`

---

## Module 3 — Content-Based: Rocchio + Time Decay

**Concept → How applied**

User profiles are Rocchio centroids updated after each interaction:

$$\vec{p}_u \leftarrow \alpha \vec{p}_u + \beta \cdot \sum_{d^+ \in D^+} w(d^+) \vec{v}_{d^+} - \gamma \cdot \sum_{d^- \in D^-} w(d^-) \vec{v}_{d^-}$$

where $w(d) = \text{implicit\_score}(d) \cdot e^{-\lambda (t_{\text{now}} - t_d)}$ with a 7-day half-life ($\lambda = \ln 2 / 7$).

The drifter archetype (simulated bot that shifts topic preference mid-simulation) validates that the profile adapts: `data/simulated/drifter_topic_share.png` shows the centroid migrating across topic clusters over 21 days. The adaptation curve (Module 7) places the inflection point at **N = 3 interactions**.

**Files:** `backend/src/erudios/recsys/cb.py`  
**Tests:** `backend/tests/recsys/test_cb.py`, `backend/tests/recsys/test_cb_feed_integration.py`  
**Evidence:** `data/simulated/README.md`, `data/simulated/drifter_topic_share.png`

---

## Module 4 — Knowledge-Based: CSP / Constraint Filtering

**Concept → How applied**

User constraints are modelled as typed `Constraint` predicates in [`backend/src/erudios/recsys/kb.py`](../../../backend/src/erudios/recsys/kb.py):

| Constraint | Type | Example |
|---|---|---|
| `type` | equality | `type=docs` |
| `source` | equality | `source=arxiv` |
| `recency_days` | threshold | `recency_days=7` |
| `max_reading_time` | threshold | `max_reading_time=5` |
| `topics_include` | set membership | `topics_include=llm` |
| `topics_exclude` | set exclusion | `topics_exclude=rlhf` |

`filter_docs(candidates, constraints)` removes any doc failing at least one predicate. The filtered candidate set is then ranked by CB cosine similarity (Burke cascade).

**Files:** `backend/src/erudios/recsys/kb.py`, `backend/src/erudios/web/routes/feed_routes.py`, `backend/src/erudios/web/templates/feed.html`  
**Tests:** `backend/tests/recsys/test_quickxplain.py`

---

## Module 4 — Knowledge-Based: QuickXPlain — Conflict Explanation

**Concept → How applied**

When no document satisfies all active constraints, [`backend/src/erudios/recsys/quickxplain.py`](../../../backend/src/erudios/recsys/quickxplain.py) applies Junker's QuickXPlain algorithm to identify the **minimal conflicting constraint subset (CS)**:

1. If $C = \emptyset$ or `filter_docs(D, B ∪ C) ≠ ∅`, return `{}`.
2. Divide $C$ into $C_1$, $C_2$.
3. $D_1 \leftarrow$ QuickXPlain($C_2$, $B \cup C_1$); $D_2 \leftarrow$ QuickXPlain($C_1$, $B \cup D_1$).
4. Return $D_1 \cup D_2$.

The feed template renders the minimal CS with one-click **repair buttons** that relax any conflicting constraint (e.g., "Extend recency to 30 days" or "Remove type filter").

**Files:** `backend/src/erudios/recsys/quickxplain.py`, `backend/src/erudios/web/routes/feed_routes.py`, `backend/src/erudios/web/templates/feed.html`  
**Tests:** `backend/tests/recsys/test_quickxplain.py`

---

## Module 5 — Hybrid: Burke Hybrid Taxonomy

**Concept → How applied**

Mini-erudios implements two Burke hybrid strategies:

| Strategy | Trigger | Mechanism |
|---|---|---|
| **Switching hybrid** | `len(interactions) < 3` | Cold-start: serve `recent` shelf (popularity/recency) |
| **Switching hybrid** | `len(interactions) >= 3` | Warm-start: serve `for_you` shelf (Rocchio CB) |
| **Cascade hybrid** | Any active KB filter | KB constraint filter prunes candidates → CB cosine ranks survivors |

The threshold of 3 interactions is confirmed by the adaptation curve (inflection at N = 3, see Module 7).

**Files:** `backend/src/erudios/recsys/interface.py`, `backend/src/erudios/recsys/cb.py`, `backend/src/erudios/recsys/kb.py`, `backend/src/erudios/web/routes/feed_routes.py`  
**Tests:** `backend/tests/recsys/test_explain.py`, `backend/tests/recsys/test_quickxplain.py`, `backend/tests/recsys/test_cb_feed_integration.py`

---

## Module 6 — Explanations: Structured Explanations + Scrutable Profile

**Concept → How applied**

Every recommended document exposes a `Why this?` explanation generated by [`backend/src/erudios/recsys/explain.py`](../../../backend/src/erudios/recsys/explain.py). The explanation is a deterministic struct:

```json
{
  "shelf": "for_you",
  "similar_read_docs": ["FastAPI Internals (sim=0.72)", "ASGI Deep Dive (sim=0.68)"],
  "shared_terms": ["asyncio", "middleware", "uvicorn"],
  "source": "eugeneyan.com"
}
```

Users can visit `/interests` to view their inferred Rocchio profile (top terms per topic cluster) and **mute** unwanted topics, which suppresses related candidates from future feeds (scrutable profile).

**Files:** `backend/src/erudios/recsys/explain.py`, `backend/src/erudios/web/routes/feed_routes.py`, `backend/src/erudios/web/templates/feed.html`, `backend/src/erudios/web/templates/interests.html`  
**Tests:** `backend/tests/recsys/test_explain.py`

---

## Module 7 — Evaluation: Offline Metrics

**Concept → How applied**

Offline evaluation is implemented in `backend/src/erudios/eval/` with hand-coded metrics (no sklearn):

- `precision_at_k`, `ndcg_at_k` — ranking accuracy.
- `catalog_coverage` — fraction of corpus items appearing in recommendations.
- `intra_list_diversity` — mean pairwise TF-IDF cosine distance within a recommendation list.

**Evaluation protocol:** Time-based per-user split (earliest 80% → train, latest 20% → test), stored once to `data/splits/time_split.json`. Relevance threshold: `implicit_score >= 2.0` (read ≥ 60 s, save, or rate ≥ 4). 33 of 40 split users had ≥ 1 positive test item (mean 11.27 relevant items per evaluated user). Three seeds (42, 43, 44).

**Algorithm Performance Comparison** (loaded from [`reports/results.md`](../../../reports/results.md)):

| Method | Precision@5 | Precision@10 | nDCG@5 | nDCG@10 | Coverage@10 | ILD@10 |
|---|---|---|---|---|---|---|
| `random` | 0.079 ± 0.018 | 0.075 ± 0.009 | 0.075 ± 0.018 | 0.078 ± 0.010 | 0.755 ± 0.006 | 0.950 ± 0.005 |
| `popularity` | 0.279 ± 0.000 | 0.245 ± 0.000 | 0.280 ± 0.000 | 0.269 ± 0.000 | 0.363 ± 0.000 | 0.832 ± 0.000 |
| `recency` | 0.176 ± 0.000 | 0.164 ± 0.000 | 0.173 ± 0.000 | 0.185 ± 0.000 | 0.186 ± 0.000 | 0.873 ± 0.000 |
| **`cb_tfidf`** | **0.376 ± 0.000** | **0.355 ± 0.000** | **0.355 ± 0.000** | **0.371 ± 0.000** | 0.656 ± 0.000 | 0.910 ± 0.000 |

> **Simulated data caveat:** Bots share foundational assumptions with the recommender (topic-tag matching, sigmoidal preference response); metrics reflect these programmed assumptions and do not substitute for real human user experiments.

**Files:** `backend/src/erudios/eval/metrics.py`, `backend/src/erudios/eval/splits.py`, `backend/src/erudios/eval/run.py`  
**Tests:** `backend/tests/eval/test_metrics.py`  
**Evidence:** `reports/results.json`, `reports/results.md`

---

## Module 7 — Evaluation: Offline / Online Mismatch

**Concept → How applied**

Every metric docstring in [`backend/src/erudios/eval/metrics.py`](../../../backend/src/erudios/eval/metrics.py) states explicitly:

> *"Unseen items are treated as unknown, not negative (exposure bias is present: all test interactions are on the `for_you` shelf, so position bias is uniform within that shelf)."*

Additional caveats in `reports/results.md`:
- 100% of test interactions occurred on the `for_you` shelf (no `recent` shelf events in the test split), creating a pure exposure-bias scenario.
- Bot ground truth reflects generative topic affinities; it does not replace human experimentation.

---

## Module 7 — Evaluation: Beyond-Accuracy Metrics

**Concept → How applied**

Catalog coverage and intra-list diversity (ILD) are reported alongside accuracy metrics for all four recommenders (table above). Key observations:

- `cb_tfidf` reaches **65.6% catalog coverage**, distributing recommendations broadly across 215 docs.
- `recency` suffers severe exposure concentration (**18.6% coverage**) — it re-recommends a small window of recent articles to everyone.
- **ILD ≥ 0.83** for all methods, confirming that individual recommendation lists contain topically varied items even for single-topic profiled users.

---

## Module 8 — Case-Study Metrics: Engagement Funnel

**Concept → How applied**

[`backend/src/erudios/analytics/run.py`](../../../backend/src/erudios/analytics/run.py) computes the full impression → open → read → save funnel, broken down by shelf and archetype. Numbers loaded from [`reports/analytics/results.md`](../../../reports/analytics/results.md):

### Funnel by Shelf

| Shelf | Impressions | Opens | Reads | Saves | CTR | Save/Imp |
|---|---|---|---|---|---|---|
| `for_you` | 31,028 | 4,939 | 1,784 | 895 | **15.92%** | **2.88%** |
| `recent` | 900 | 131 | 55 | 16 | 14.56% | 1.78% |

**Relative lift of CB over baseline:** CTR +9.4%, Save rate +62.3%.

### Funnel by Archetype

| Archetype | Read/Open Rate | Save/Open Rate |
|---|---|---|
| `drifter` | 83.66% | 41.08% |
| `focused_deep_reader` | 74.33% | 37.83% |
| `broad_explorer` | 29.19% | 10.54% |
| `skimmer` | 0.00% | 2.16% |

The `skimmer` archetype (0% read rate) validates that the dwell-time threshold (60 s) correctly gates the `read` event.

### Trending Topics (7-Day / 30-Day)

| Rank | 7-Day Topic | 7-Day Score | 30-Day Topic | 30-Day Score |
|---|---|---|---|---|
| #1 | `llm` | 845.05 | `llm` | 1079.88 |
| #2 | `ai-engineering` | 529.07 | `ai-engineering` | 707.5 |
| #3 | `llm-agents` | 487.19 | `llm-agents` | 616.62 |
| #4 | `evals` | 471.76 | `evals` | 591.56 |
| #5 | `llm-apps` | 422.06 | `llm-apps` | 535.15 |

Trending score formula (time-decayed engagement): $s(d, t) = \sum_{e \in E_d} w(e) \cdot e^{-\ln 2 \cdot \Delta t / h}$, where $h = 3.0$ days and $w$ encodes event weight (save > read > open > impression).

**Files:** `backend/src/erudios/analytics/run.py`, `backend/src/erudios/analytics/trending.py`  
**Tests:** `backend/tests/analytics/test_trending.py`  
**Evidence:** `reports/analytics/results.md`, `reports/analytics/funnel_shelf_archetype.png`, `reports/analytics/for_you_vs_recent_rates.png`

---

## Module 9 — Consumer Effects: Filter-Bubble Risk *(todo in matrix)*

**Concept:** The mixed hybrid should allocate ≥ 20% of the feed to under-explored topics (long-tail shelf) to counteract over-specialisation. This row remains `todo` in the traceability matrix; it is a planned extension and is not evaluated in this sprint.

---

## Agent Tools — search_web, fetch_and_ingest, recommend

**Concept → How applied** (see also LLM Report)

- `search_web` calls Tavily (budget 3/run, cached).
- `fetch_and_ingest` safely downloads, strips HTML, and upserts new documents.
- `recommend` wraps the CB/KB feed slice.

**Files:** `backend/src/erudios/agent/tools.py`  
**Tests:** `backend/tests/scripts/test_golden_tasks.py`

---

## Agent Tools — Guardrails

**Concept → How applied**

SSRF prevention, content-type checks, 512 KB size cap, HTML sanitisation, and injection tests are all in [`backend/src/erudios/agent/guardrails.py`](../../../backend/src/erudios/agent/guardrails.py). The poisoned-page fixture (`backend/tests/fixtures/poisoned.html`) confirms that injection-pattern content is blocked before it reaches the agent context.

**Files:** `backend/src/erudios/agent/guardrails.py`  
**Tests:** `backend/tests/scripts/test_golden_tasks.py`

---

*Report generated from traceability matrix rows in `docs/mini/irs/README.md` and evidence files in `reports/`.*
