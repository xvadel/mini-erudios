# Tagging Evaluation Report

Labelled docs: 40 | Corpus docs: 209

Empty gold docs: 11 | Tagged anyway: 11

## Prompt Comparison

| prompt_version | micro_F1 | schema_valid_rate | avg_latency_ms | total_cost_usd | n_docs | empty_gold | tagged_anyway |
|---|---|---|---|---|---|---|---|
| v1 | 0.3093 | 1.0000 | 0.0 | 0.000000 | 40 | 11 | 11 |
| v2 | 0.2921 | 1.0000 | 7632.6 | 0.000000 | 40 | 11 | 10 |

## Per-topic Metrics

| topic | v1_precision | v1_recall | v2_precision | v2_recall |
|---|---|---|---|---|
| llm | 0.556 | 0.625 | 0.714 | 0.625 |
| fine-tuning | 0.333 | 1.000 | 0.000 | 0.000 |
| open-models | 0.167 | 0.250 | 0.333 | 0.500 |
| embeddings | 0.250 | 1.000 | 0.250 | 1.000 |
| llm-agents | 0.500 | 0.714 | 0.500 | 0.714 |
| rag | 0.000 | 0.000 | 0.000 | 0.000 |
| transformers | 0.000 | 0.000 | 0.000 | 0.000 |
| rlhf | 0.000 | 0.000 | 0.000 | 0.000 |
| prompting | 0.000 | 0.000 | 0.000 | 0.000 |
| evals | 0.111 | 1.000 | 0.143 | 1.000 |
| llm-apps | 0.333 | 0.400 | 0.143 | 0.200 |
| mlops | 0.000 | 0.000 | 0.000 | 0.000 |
| ai-engineering | 0.250 | 1.000 | 0.286 | 0.667 |
| recommender-systems | 0.200 | 0.500 | 0.200 | 0.500 |
| collaborative-filtering | 0.000 | 0.000 | 0.000 | 0.000 |
| python | 0.143 | 0.667 | 0.154 | 0.667 |
| backend | 0.143 | 0.500 | 0.000 | 0.000 |
| apis | 0.286 | 1.000 | 0.286 | 1.000 |
| vector-db | 0.000 | 0.000 | 0.000 | 0.000 |
| tool-calling | 0.143 | 0.500 | 0.125 | 0.500 |
| security | 0.200 | 1.000 | 0.200 | 1.000 |
| data-engineering | 0.000 | 0.000 | 0.000 | 0.000 |
| nlp | 0.333 | 0.500 | 0.333 | 0.250 |
| benchmarks | 0.000 | 0.000 | 0.000 | 0.000 |
| math-cs-foundations | 0.333 | 1.000 | 0.333 | 1.000 |
