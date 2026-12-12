# Embedding calibration

| Experiment | Model | Queries | Recall@5 | Recall@20 | nDCG@10 | Mean query latency (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| E1 | BAAI/bge-m3 | 11 | 0.18181818181818182 | 0.45454545454545453 | 0.11256438552814622 | 139.8648862727069 |
| E2 | Qwen/Qwen3-Embedding-0.6B | 11 | 0.45454545454545453 | 0.45454545454545453 | 0.16566949732910838 | 66.70145800006304 |

FinanceBench `cc39aeb4afdf33909ee1412188bf89035950c2eb`, seed 42, code `b18099ba4b29d4eed4a80531e9c36bcc6924724d`. [Experiment register](../../brain.md#phase-1-verified-runs). Calibration split, Tesla T4, float32. No reranking or NLI thresholds. Latency includes encoding and retrieval. Recall is the mean fraction of gold pages recovered per query. [Model revisions](../../data/processed/embedding.json) and [raw traces](../../data/processed/traces/).
