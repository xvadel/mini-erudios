# Architectural Decision: Why Collaborative Filtering Was Intentionally Not Implemented

**Course Requirement Reference:** Information Retrieval Systems (IRS) — Module 2 & Milestone M9 / S4  
**Status:** Justified / Intentionally Not Implemented  
**Date:** November 2026  
**Artifact:** `docs/mini/irs/why_not_cf.md`  

---

## 1. Executive Summary

In designing **mini-erudios** (an adaptive, scrutability-focused technical documentation and article reading platform), we intentionally chose **not** to implement Collaborative Filtering (CF)—neither memory-based (User-based Pearson, Item-based adjusted cosine) nor model-based (Matrix Factorization / SVD).

Instead, mini-erudios implements a hybrid recommendation architecture combining:
1. **Burke Switching Hybrid:** Cold-start onboarding topic preferences transitioning to Rocchio Content-Based (CB) profile vectors once $\ge 3$ interactions occur.
2. **Burke Cascade Hybrid:** Knowledge-Based (KB) constraint predicates (e.g., reading time, document type, publication recency, topic filters) pruning candidate sets prior to cosine-similarity ranking, backed by QuickXPlain for minimal conflict resolution.
3. **Time-Decayed Trending & Exploration:** Time-decayed popularity ranking for discovering rising content across 7-day and 30-day windows.

This document justifies this decision through empirical data analysis of our database and theoretical alignment with the domain requirements.

---

## 2. Empirical Matrix Analysis (Real Numbers from mini-erudios Data)

The following metrics are computed directly from the project's SQLite database (`data/erudios.db`) containing the full 21-day simulation history (40 behaviour bots, SEED=42, 4 archetypes) plus administrative and test user sessions:

| Metric | All Users (48 accounts) | Simulated Bots Only (40 accounts) | Analysis & Implication |
|---|---|---|---|
| **Total Registered Users ($|U|$)** | **48** | **40** | Small, focused cohort of readers. |
| **Total Corpus Documents ($|D|$)** | **215** | **215** | Technical articles, documentation, repositories. |
| **Matrix Dimensions ($|U| \times |D|$)** | **10,320 cells** | **8,600 cells** | Total potential user-item interaction pairs. |
| **Total Interaction Events** | **9,708** | **9,694** | Open, read ($\ge 60$s), save, dismiss, rate. |
| **Unique $(u, d)$ Interacted Pairs** | **5,083** | **5,069** | Unique user-document connections formed. |
| **Interaction Matrix Density** | **49.25%** | **58.94%** | Uncharacteristically dense due to automated bot browsing. |
| **Explicit Rating Density (1–5 Stars)** | **13.08%** ($1,350 / 10,320$) | **15.70%** ($1,350 / 8,600$) | Sparse explicit ratings matrix. |
| **Median Interactions per User** | **218.0** (min=1, max=357) | **238.0** (min=77, max=357) | High interaction volume driven by simulation. |
| **Median Interactions per Document** | **45.0** (min=0, max=86) | **45.0** (min=0, max=86) | Document engagement is distributed across catalog. |
| **Median Distinct Users per Document** | **23.0** (min=0, max=39) | **23.0** (min=0, max=39) | ~50% of users interact with each median document. |
| **Docs with $< 3$ Interactors** | **4 / 215 (1.86%)** | **6 / 215 (2.79%)** | Only 4 documents have fewer than 3 interactors. |

---

## 3. Four Core Reasons Why Collaborative Filtering Was Omitted

### 3.1 The Circularity of Simulated Bot Data
In mini-erudios, user interactions are driven by 40 simulated behaviour bots executing across 21 simulated days. Each bot was instantiated with a hidden ground-truth interest vector over the 25-topic taxonomy and makes probabilistic choices using logistic acceptance curves based on document topic-tag relevance:
$$r(d) = 0.70 \cdot \max_{t \in T_d} I(t) + 0.30 \cdot \frac{1}{|T_d|} \sum_{t \in T_d} I(t)$$
If we were to train an item-item collaborative filter or an SVD latent-factor model on this event log, the algorithm would simply learn the mathematical rules of our own bot generator script. **The evaluation would be circular**: high precision or low RMSE would merely prove that CF recovered the programmed archetype clusters, rather than proving that CF captures emergent human collaborative patterns.

### 3.2 The New-Item Cold-Start Dilemma
Mini-erudios is designed as a living, continuously updated technical knowledge base. In Phase S3, we introduced an autonomous agent (`agent/tavily.py` and `agent/loop.py`) that searches the live web via the Tavily Search API, safely fetches external articles, extracts text via Trafilatura, and upserts new documents directly into the corpus.
- **The CF Failure Mode:** Pure collaborative filtering cannot recommend a newly ingested document to *any* user because that document has 0 historical interactions ($\vec{r}_d = \vec{0}$). It remains completely invisible in the collaborative space.
- **The Content-Based Solution:** In our content-based pipeline, a new document is instantly vectorized via TF-IDF upon ingestion. Its cosine similarity with existing Rocchio user profiles can be evaluated immediately ($O(1)$ lookup against active user centroids), providing true zero-delay recommendations for breaking technical content.

### 3.3 Artificial Simulation Density vs. Real-World Sparsity
While our synthetic simulation produced an interaction density of **49.25%** (because 40 bots systematically evaluated feeds over 21 days), real-world production recommendation matrices typically exhibit densities below **0.1%** ($< 1$ interaction per 1,000 pairs).
- Furthermore, when examining **explicit 1–5 star ratings** in our database, the density drops to **13.08%**. For memory-based CF (such as Pearson correlation or adjusted cosine), calculating item-item similarities requires co-rated items:
  $$\text{sim}(i, j) = \frac{\sum_{u \in U_{ij}} (r_{u,i} - \bar{r}_u)(r_{u,j} - \bar{r}_u)}{\sqrt{\sum_{u \in U_{ij}} (r_{u,i} - \bar{r}_u)^2} \sqrt{\sum_{u \in U_{ij}} (r_{u,j} - \bar{r}_u)^2}}$$
  When $|U_{ij}|$ is small, correlation coefficients are noisy and unreliable. Substituting implicit binary interactions requires arbitrary heuristics (e.g., treating unobserved items as negative), which distorts neighbourhood rankings.

### 3.4 Content-First Domain Requirements & Transparent Explanations
Mini-erudios is not an e-commerce store or entertainment streaming service where serendipitous social co-consumption dominates. It is an educational and reference platform for software engineers and researchers:
1. **Semantic Relevance Over Social Clustering:** A developer learning about Python async web frameworks cares whether an article explains ASGI middleware and event loops—not whether other users who read about Docker also clicked that link.
2. **Explicability & Scrutability:** The IRS course emphasizes user trust and transparency. Mini-erudios provides deterministic, structured explanations:
   - *"Recommended because you read 'FastAPI Internals' (cosine similarity 0.72) and shares profile terms: `asyncio`, `middleware`, `uvicorn`."*
   - Users can visit `/interests` to inspect their inferred Rocchio profile and explicitly mute unwanted topics.
   Collaborative filtering produces black-box latent dimensions (in SVD) or uninformative explanations (*"Users like you also viewed this"*), which undermines user control and cannot interface with constraint-repair algorithms like QuickXPlain.

---

## 4. Traceability Matrix Alignment

In the IRS traceability matrix (`docs/mini/irs/README.md`), this architectural decision corresponds to:

- **Module / Lecture:** `Module 2 — Collaborative Filtering`
- **Concept:** `Collaborative filtering — intentionally not implemented`
- **Status:** `justified`
- **Reference File:** `docs/mini/irs/why_not_cf.md`

By replacing an ungrounded collaborative filter with rigorous content-based Rocchio profiling, knowledge-based constraint cascades, and time-decayed trending analysis, mini-erudios satisfies the pedagogical goals of the IRS course while maintaining architectural integrity.

