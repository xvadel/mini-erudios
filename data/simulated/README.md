# Simulated Behaviour Bots — mini-erudios (M5)

This folder contains simulated user accounts, generated data, and evaluation ground truth for **mini-erudios** under Content-Based Recommendation (M5).

> [!WARNING]
> **SIMULATED DATA NOTICE & CIRCULARITY CAVEAT:**
> All accounts prefixed with `sim_` and marked `is_simulated = 1` are artificial bots running on a simulated clock.
> **Circularity Caveat:** The generative behavioral model used by the bots shares foundational assumptions with the recommender algorithms (e.g. topic-tag matching, sigmoidal preference responses). Results and offline evaluation metrics derived from bot activity reflect these programmed assumptions and do not substitute for real human user experiments.
>
> **M4 Baseline Archive:** The initial recency baseline run is archived in `data/simulated/m4_recency/`.

---

## 1. Generative Behavioral Model

Each bot belongs to one of **4 behavioral archetypes** and holds a hidden interest vector $I \in [0, 1]^{|\mathcal{T}|}$ over the 25-topic closed taxonomy $\mathcal{T}$.

### 1.1 Document Relevance
For a document $d$ with topic tags $T_d \subseteq \mathcal{T}$ (extracted during M1/M2), the bot evaluates relevance $r(d) \in [0, 1]$ purely using its own hidden interest vector:

$$r(d) = 0.70 \cdot \max_{t \in T_d} I(t) + 0.30 \cdot \frac{1}{|T_d|} \sum_{t \in T_d} I(t)$$

If $T_d = \emptyset$, a baseline exploratory curiosity score $r(d) = 0.05$ is assigned.
**Relevance never reads recommender predictions, database ratings, or external scores.**

### 1.2 Click Model (Relevance + Position Bias)
When the bot inspects its feed, each candidate document at rank position $k \in \{1, \dots, 20\}$ is clicked with probability:

$$P(\text{click} \mid r(d), k) = \Big( (1 - p_{\min}) \cdot \sigma\big(\beta \cdot (r(d) - 0.45)\big) + p_{\min} \Big) \cdot \frac{1}{\sqrt{k}}$$

where:
- $\sigma(z) = \frac{1}{1 + e^{-z}}$ is the logistic sigmoid,
- $\beta$ is the archetype's sensitivity to relevance,
- $p_{\min}$ is the archetype's baseline exploratory click rate,
- $\frac{1}{\sqrt{k}}$ models position discount (log-linear rank bias).

### 1.3 Dwell Time
Upon opening a document, the dwell time (reading duration in seconds) is sampled from a truncated normal distribution $\mathcal{N}(\mu, \sigma^2)$ bounded in $[5, 300]$:

$$\mu = r(d) \cdot \mu_{\text{rel}} + (1 - r(d)) \cdot \mu_{\text{irrel}}$$
$$\sigma = r(d) \cdot \sigma_{\text{rel}} + (1 - r(d)) \cdot \sigma_{\text{irrel}}$$

If dwell time $\ge 60$ seconds, the reading heartbeat POSTs to `/event/dwell` and an official `read` event is recorded.

### 1.4 Post-Reading Actions (Save, Dismiss, Rate)
- **Save Probability:** $P(\text{save}) = p_{\text{save\_max}} \cdot r(d)^{1.5} \cdot (\text{boost if dwell} \ge 60\text{s})$.
- **Dismiss Probability:** If not saved, $P(\text{dismiss}) = p_{\text{dismiss\_max}} \cdot (1 - r(d))^2$.
- **1–5 Star Rating:** Conditional on the archetype's rating frequency $p_{\text{rate}}$, an integer rating $v \in \{1, 2, 3, 4, 5\}$ is sampled with expected value:
  $$E[v] = 1.0 + 3.8 \cdot r(d)$$
  Ratings correlate directly with true content relevance.

---

## 2. Archetypes & Parameters

| Archetype | Count | $\beta$ (Relevance) | $p_{\min}$ | Mean Dwell (rel/irrel) | Save Max | Dismiss Max | Rate Prob | Active Hours |
|---|---|---|---|---|---|---|---|---|
| **focused_deep_reader** | 10 | 4.5 | 0.04 | 160s / 30s | 0.65 | 0.25 | 0.50 | 19:00 – 23:00 |
| **broad_explorer** | 10 | 2.2 | 0.18 | 70s / 35s | 0.30 | 0.15 | 0.30 | 10:00 – 16:00 |
| **skimmer** | 10 | 1.8 | 0.28 | 35s / 18s | 0.10 | 0.40 | 0.08 | Commutes / lunch |
| **drifter** | 10 | 3.5 | 0.08 | 120s / 30s | 0.45 | 0.25 | 0.40 | 14:00 – 21:00 |

### 2.1 The Drifter Topic Transition
All 10 Drifter accounts undergo an interest drift on **Day 11**:
- **Days 1–10 (Initial Cluster - Backend Engineering):** Primary interests centered on `python` (0.95), `backend` (0.90), `apis` (0.85), `data-engineering` (0.75).
- **Days 11–21 (Drifted Cluster - Generative AI / LLMs):** Interests switch sharply to `llm` (0.95), `rag` (0.90), `evals` (0.85), `llm-agents` (0.80), `prompting` (0.75).
- The transition is documented visually in `drifter_topic_share.png`.

---

## 3. M5 Results & Shelf Comparison

In M5, bots with $\ge 3$ interactions receive content-based recommendations served on `shelf='for_you'`; new bots in cold-start ($< 3$ interactions) or empty-profile fallback receive `shelf='recent'`.

### 3.1 Event Summary (40 Bots × 21 Days, SEED=42)
- **Total simulated accounts:** 40
- **Total events:** 20,063
- **Canonical Reproducibility Hash:** `f3af5a5cf41fd0b6db4151099bbae4a191cccf69f6f9ed2df3110d3cf8ee0cdd`

```
Archetype              | Impressions | Opens  | Reads  | Saves  | Dismiss | Ratings
---------------------------------------------------------------------------------
broad_explorer         | 3,595       | 550    | 105    | 42     | 54      | 178    
drifter                | 4,502       | 550    | 270    | 131    | 78      | 214    
focused_deep_reader    | 5,607       | 469    | 164    | 80     | 58      | 235    
skimmer                | 2,462       | 550    | 0      | 9      | 120     | 40     
```

### 3.2 Shelf Performance ('for_you' vs 'recent')

```
Shelf        | Impressions | Opens   | Reads   | Saves   | Open-Rate  | Save-Rate
--------------------------------------------------------------------------------
for_you      | 15,226      | 1,991   | 507     | 244     |    13.08% |    1.60%
recent       | 940         | 128     | 32      | 18      |    13.62% |    1.91%
```

> [!NOTE]
> **Observation on Metrics:** Over the 21 days, `for_you` served 94.2% of all impressions (15,226 items) as bots quickly crossed the 3-interaction threshold. Open-rate is 13.08% on `for_you` vs 13.62% on `recent`, and save-rate is 1.60% vs 1.91%. In our small 55-document corpus, after bots interact with their top-preference items in the first few sessions, candidate saturation and position discount lead to lower marginal conversion rates across the long tail of the 21-day simulation.

---

## 4. Implementation Details & Architectural Caveats

1. **In-Process ASGI Transport (`httpx.ASGITransport`):**
   Bots communicate strictly via HTTP client calls through `httpx.ASGITransport(app=app)`. This executes the full ASGI pipeline (middleware, sessions, CSRF token validation, route matching, templates, error handling) in-memory without operating over raw network TCP sockets.
2. **Ground Truth Isolation:**
   Each bot's true archetype, reading level, and complete hidden interest vector are persisted in `data/simulated/ground_truth.json` completely outside the SQLite application database. Recommender modules cannot read this file.
3. **Reproducibility:**
   With fixed seed `SEED = 42`, running the simulation against a fresh database produces a bitwise identical event sequence and reproducible event hash over `(username, doc_id, type, value, rank_position, shelf, ts)`.

