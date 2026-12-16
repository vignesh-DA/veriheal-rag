# Phase 5 v1 cache import

Place `starting_cache.json` beside `data/processed/phase5/test_run_646c76c/workload.json`. Use a trusted v1 export, independent of later versions and review labels.

Top-level fields are `schema` (veriheal-starting-cache-v1), `document_sha256` (v1 PDF), and three arrays:

| Array | Required row keys |
|---|---|
| responses | query_id, query_embedding, as_of_date, answer_text, hit_count, last_hit_at |
| claims | query_id, claim_index, chunk_index, statement, verbatim_quote, claim_embedding, structured_features, calculation_json, math_verified, quote_exact_match, nli_score |
| gaps | query_id, query_embedding, as_of_date, structured_features, top_rerank_score |

Each workload query has one response or gap. Each response has one or more claims. Preserve the original evidence, scores, 1024-dimensional embeddings, ISO dates and timezone-aware last-hit timestamp. Use distinct nonnegative claim indexes per response and zero-based v1 chunk indexes. The importer derives deterministic IDs and edges. An existing tenant with differing cache contents is rejected.

Run `python -m scripts.seed_phase5_v1 --dry-run` for structural validation. Omit the flag to seed the isolated PostgreSQL tenant in a transaction. Override the paths with `--workload` and `--starting-cache`.
