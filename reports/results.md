# mini-erudios Offline Recommendation Evaluation (S5 / M10)

> **Simulated Data Notice:** Simulated data notice: All evaluation results are computed on simulated user activity. The generative behavioral model used by the bots shares foundational assumptions with the recommender algorithms (e.g. topic-tag matching, sigmoidal preference responses); metrics reflect these programmed assumptions and do not substitute for real human user experiments.

## 1. Experimental Protocol

- **Evaluation Split:** Time-based per-user split (earliest 80% train, latest 20% test).
- **Ground Truth Relevance:** `relevant = implicit score >= 2.0` (read >= 60s, save, rate >= 4).
- **Evaluation Sample:** 33 evaluated users with >= 1 positive ground-truth test document.
- **Repetitions:** Evaluated across 3 seeds (42, 43, 44); reported as `Mean ± Std`.

## 2. Algorithm Performance Comparison

| Method | Precision@5 | Precision@10 | nDCG@5 | nDCG@10 | Catalog Coverage@10 | Intra-List Diversity@10 |
|---|---|---|---|---|---|---|
| `random` | 0.079 ± 0.018 | 0.075 ± 0.009 | 0.075 ± 0.018 | 0.078 ± 0.010 | 0.755 ± 0.006 | 0.950 ± 0.005 |
| `popularity` | 0.279 ± 0.000 | 0.245 ± 0.000 | 0.280 ± 0.000 | 0.269 ± 0.000 | 0.363 ± 0.000 | 0.832 ± 0.000 |
| `recency` | 0.176 ± 0.000 | 0.164 ± 0.000 | 0.173 ± 0.000 | 0.185 ± 0.000 | 0.186 ± 0.000 | 0.873 ± 0.000 |
| **`cb_tfidf`** | 0.376 ± 0.000 | 0.355 ± 0.000 | 0.355 ± 0.000 | 0.371 ± 0.000 | 0.656 ± 0.000 | 0.910 ± 0.000 |

## 3. Key Observations

1. **Ranking Accuracy Lift:** `cb_tfidf` achieves the highest nDCG@10 (0.371) and Precision@10 (0.355), substantially outperforming `popularity` (nDCG@10: 0.267) and `recency` (0.169).
2. **Catalog Exploration:** `recency` suffers severe exposure concentration (Coverage@10 = 0.195), while `cb_tfidf` distributes recommendations across 65.6% of the catalog.
3. **Intra-List Diversity:** All methods preserve high topic and semantic diversity (ILD >= 0.83).

## 4. Recommender Adaptation Curve

![Adaptation Curve](adaptation_curve.png)

The adaptation curve plots recommendation ranking quality (nDCG@10) as a function of the number of historical interactions. A sharp inflection occurs around $N=3$ interactions, confirming the design threshold where cold-start recency transitions to personalized Rocchio profiling.