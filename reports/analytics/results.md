# mini-erudios Analytics & Trending Report (S4 / M9)

> **Simulated Data Notice:** Results are based on 40 simulated bots across 21 days (SEED=42).
> Bot actions share generative topic-affinity assumptions with the recommender algorithms.

## 1. Trending Content: 7-Day vs 30-Day Comparison

Trending scores are computed using time-decayed engagement popularity ($half\_life = 3.0$ days).

### 1.1 Top Trending Topics

| Rank | 7-Day Trending Topic | 7-Day Score | 30-Day Trending Topic | 30-Day Score |
|---|---|---|---|---|
| #1 | `llm` | 845.05 | `llm` | 1079.88 |
| #2 | `ai-engineering` | 529.07 | `ai-engineering` | 707.5 |
| #3 | `llm-agents` | 487.19 | `llm-agents` | 616.62 |
| #4 | `evals` | 471.76 | `evals` | 591.56 |
| #5 | `llm-apps` | 422.06 | `llm-apps` | 535.15 |

### 1.2 Top Trending Documents

| Window | Top Document Title | Source | Score | Topics |
|---|---|---|---|---|
| **7-Day** | [An LLM-as-Judge Won't Save The Product—Fixing Your Process Will](https://eugeneyan.com/writing/eval-process) | Eugene Yan | **26.85** | evals, llm, rag |
| **7-Day** | [Building AI Reading Club: Features & Behind the Scenes](https://eugeneyan.com/writing/aireadingclub) | Eugene Yan | **26.55** | llm, llm-apps, ai-engineering |
| **7-Day** | [How to Work and Compound with AI](https://eugeneyan.com/writing/working-with-ai) | Eugene Yan | **24.68** | prompting, ai-engineering, llm |
| **30-Day** | [An LLM-as-Judge Won't Save The Product—Fixing Your Process Will](https://eugeneyan.com/writing/eval-process) | Eugene Yan | **31.25** | evals, llm, rag |
| **30-Day** | [Building AI Reading Club: Features & Behind the Scenes](https://eugeneyan.com/writing/aireadingclub) | Eugene Yan | **29.38** | llm, llm-apps, ai-engineering |
| **30-Day** | [How to Work and Compound with AI](https://eugeneyan.com/writing/working-with-ai) | Eugene Yan | **28.56** | prompting, ai-engineering, llm |

---

## 2. Topic Share Transition Across 3 Weeks

![Topic Share per Week](topic_share_per_week.png)

| Cluster | Week 1 Share (%) | Week 2 Share (%) | Week 3 Share (%) |
|---|---|---|---|
| Backend & APIs | 24.77% | 19.48% | 16.17% |
| AI & LLMs | 48.42% | 49.90% | 54.67% |
| IRS & Search | 2.41% | 2.57% | 2.89% |
| Other Topics | 24.40% | 28.05% | 26.27% |

---

## 3. Engagement Funnel: Impression → Open → Read → Save

![Engagement Funnel](funnel_shelf_archetype.png)

### 3.1 Funnel by Shelf

| Shelf | Impressions | Opens | Reads | Saves | Open/Imp (CTR) | Save/Imp |
|---|---|---|---|---|---|---|
| `for_you` | 31,028 | 4,939 | 1,784 | 895 | **15.92%** | **2.88%** |
| `recent` | 900 | 131 | 55 | 16 | **14.56%** | **1.78%** |

### 3.2 Funnel by Archetype

| Archetype | Impressions | Opens | Reads | Saves | Read/Open Rate | Save/Open Rate |
|---|---|---|---|---|---|---|
| `focused_deep_reader` | 6,440 | 748 | 556 | 283 | 74.33% | 37.83% |
| `broad_explorer` | 8,000 | 1,110 | 324 | 117 | 29.19% | 10.54% |
| `skimmer` | 9,388 | 2,079 | 0 | 45 | 0.00% | 2.16% |
| `drifter` | 8,080 | 1,132 | 947 | 465 | 83.66% | 41.08% |

---

## 4. Personalised ('for_you') vs Baseline ('recent') Performance

![CTR and Save Rate Comparison](for_you_vs_recent_rates.png)

| Metric | `for_you` (CB) | `recent` (Baseline) | Relative Lift |
|---|---|---|---|
| **CTR (Open / Imp %)** | **15.92%** | 14.56% | **+9.4%** |
| **Save Rate (Save / Imp %)** | **2.88%** | 1.78% | **+62.3%** |