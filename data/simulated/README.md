# Simulated Behaviour Bots — mini-erudios (S0 freeze)

This folder contains simulated user accounts, generated data, and evaluation ground truth for **mini-erudios** under Content-Based Recommendation (M5 / S0).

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

### 1.5 Drifter Topic Transition
All 10 Drifter accounts undergo an interest drift on **Day 11**:
- **Days 1–10 (Initial Cluster - Backend Engineering):** Primary interests centered on `python` (0.95), `backend` (0.90), `apis` (0.85), `data-engineering` (0.75).
- **Days 11–21 (Drifted Cluster - Generative AI / LLMs):** Interests switch sharply to `llm` (0.95), `rag` (0.90), `evals` (0.85), `llm-agents` (0.80), `prompting` (0.75).
- The transition is documented visually in `drifter_topic_share.png`.

---

## 2. Archetype Parameters

| Archetype | Accounts | β (relevance sensitivity) | p_min (exploration) | Dwell profile |
|---|---|---|---|---|
| focused_deep_reader | 10 | high | low | long dwell, high rating freq |
| broad_explorer | 10 | medium | medium | medium dwell, medium rating freq |
| skimmer | 10 | low | high | very short dwell, never reads (< 60 s) |
| drifter | 10 | medium | low | long dwell, drifts at Day 11 |

---

## 3. S0 Results — CB Feed (40 Bots × 21 Days, SEED=42)

> **Data frozen at S0.** Run: `uv run python scripts/run_simulation.py` on a fresh DB.

### 3.1 Event Summary

| Property | Value |
|---|---|
| Total simulated accounts | 40 |
| Total events | 41,602 |
| Canonical Reproducibility Hash | `754aeb3094c5c3eefb116c0aa09425610c5d04d789c74bc29c70eb001281766f` |

```
Archetype              | Impressions | Opens  | Reads  | Saves  | Dismiss | Ratings
----------------------------------------------------------------------------------
broad_explorer         | 8,000       | 1,110  | 324    | 117    | 53      | 328
drifter                | 8,080       | 1,132  | 947    | 465    | 30      | 449
focused_deep_reader    | 6,440       | 748    | 556    | 283    | 38      | 392
skimmer                | 9,388       | 2,079  | 0      | 45     | 416     | 182
```

### 3.2 Shelf Performance ('for_you' vs 'recent')

```
Shelf        | Impressions | Opens   | Reads   | Saves   | Open-Rate  | Save-Rate
----------------------------------------------------------------------------------
for_you      | 31,008      | 4,939   | 1,784   | 895     |    15.93% |    2.89%
recent       | 900         | 130     | 43      | 15      |    14.44% |    1.67%
```

> [!NOTE]
> `for_you` served 97.2% of all impressions. Bots cross the 3-interaction threshold quickly.
> Open-rate is higher on `for_you` (15.93% vs 14.44%) and save-rate is higher (2.89% vs 1.67%),
> consistent with CB personalisation providing relevant items once a profile is established.
> **Circularity caveat:** bots' hidden interest vectors share assumptions with the topic-tag matching
> in the CB recommender; these numbers reflect that shared model, not independent human preferences.

### 3.3 Rating Distribution

```
1*:  236   2*:  128   3*:  399   4*:  495   5*:   93
```

---

## 4. Implementation Details & Architectural Caveats

1. **In-Process ASGI Transport (`httpx.ASGITransport`):**
   Bots communicate strictly via HTTP client calls through `httpx.ASGITransport(app=app)`. This executes the full ASGI pipeline (middleware, sessions, CSRF token validation, route matching, templates, error handling) in-memory without operating over raw network TCP sockets.
2. **Ground Truth Isolation:**
   Each bot's true archetype, reading level, and complete hidden interest vector are persisted in `data/simulated/ground_truth.json` completely outside the SQLite application database. Recommender modules cannot read this file.
3. **Reproducibility:**
   With fixed seed `SEED = 42`, running the simulation against a fresh database produces a bitwise identical event sequence and reproducible event hash over `(username, doc_id, type, value, rank_position, shelf, ts)`.
4. **Comparison with M5 baseline:**
   The M5 run (archived in `m4_recency/`) used an earlier DB state with 20,063 events. The S0 freeze run on a clean DB yields 41,602 events due to the larger candidate pool available after earlier interactions are excluded from the seen set over 21 days.
