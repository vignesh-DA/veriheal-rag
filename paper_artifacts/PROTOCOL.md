# Paper artifact protocol

Create and maintain a dedicated `paper_artifacts/` directory (with `tables/`, `figures/`, and `examples/` subfolders) alongside `brain.md`. Do NOT install PaperOrchestra yet—just save clean, publication-ready artifacts at the end of each phase so Phase 6 paper drafting is plug-and-play.

Global Rules for Every Saved Artifact:
- Assign every experiment a sequential ID (`E1`, `E2`, ...) in `brain.md` with: Git commit SHA, dataset version, split (`calibration` vs `test`), random seed, pinned model IDs (`Qwen/Qwen3-Embedding-0.6B`, `BAAI/bge-reranker-v2-m3`, `openai/gpt-oss-120b`, `HHEM-2.1-Open`, DeBERTa-v3), exact thresholds, hardware used, and raw JSONL trace path.
- Always log `inference_latency_ms` separately from `rate_limit_backoff_ms`.
- Export figures in both high-res PNG (300 DPI) and vector PDF/SVG.
- Export tables in both Markdown (`.md`) and CSV (`.csv`).
- Never write API keys, secrets, or local absolute paths into `paper_artifacts/` or `brain.md`.

Phase-by-Phase Deliverables to Save:

1. Phase 1 (Backfill now into `paper_artifacts/`):
   - `tables/t1_embedding_calibration.{md,csv}`: BGE-M3 vs Qwen3-Embedding-0.6B (Recall@5, Recall@20, nDCG@10, query latency).
   - `tables/t1b_phase1_error_audit.{md,csv}`: Manual breakdown of the 16 HHEM-flagged baseline claims (9 arithmetic/unit conversion, 3 compound summary, 2 wrong scope, 2 direct table reading, 0 truncation) with FinanceBench IDs.
   - `examples/phase1_hhem_table_failure.json`: The Lockheed Martin 2020/2022 sales case showing an explicit table value falsely rejected by HHEM.
   - Corpus stats in `brain.md`: 28 PDFs, 24,973 chunks, SHA-256 manifest path.

2. Phase 2 (Save upon Phase 2 completion):
   - `tables/t2_ablation_static.{md,csv}` (Ablation Table #1): 4-stage held-out test comparison (`Naive` -> `+Hybrid/Rerank` -> `+Abstention Gate` -> `+Quote/AST/HHEM Verifier`) covering Unsupported Claim Rate, Citation Precision, Abstention F1, Math Accuracy, and P95 `inference_latency_ms`.
   - `tables/t2b_calibration_summary.{md,csv}`: Full-precision thresholds from `data/processed/phase2/thresholds.json`, balanced accuracy, answerable passed, unanswerable blocked (strictly from the 25% calibration split).
   - `figures/fig2_risk_coverage.{png,pdf}`: Risk–Coverage curve across the test split.
   - `examples/phase2_ast_math_case.json`: 1–2 real traces showing atomic claim decomposition + AST/`Decimal` math verification catching/verifying a calculation that HHEM alone fails on.
   - Exact system prompt + strict JSON schema saved to `paper_artifacts/appendix_prompts_and_schema.md`.

3. Phase 3 (Save upon Phase 3 completion):
   - `tables/t3_cache_and_provenance.{md,csv}`: Cache hit P50/P95 latency (<100 ms target), cache hit rate across `v1 -> v2` for unaffected `STABLE` queries, and Recursive SQL CTE provenance traversal latency.
   - `examples/phase3_provenance_graph.json`: One complete `Document -> Chunk -> Claim -> CachedResponse` provenance chain exported for the paper's architecture walkthrough.

4. Phase 4 (Save upon Phase 4 completion):
   - `tables/t4_self_healing_unit_metrics.{md,csv}`: Explicit diff vs 3-collection implicit reverse retrieval (`VALID` claims, `knowledge_gaps`, `STALE` claims) precision/recall on RBI 2017 -> 2024 -> 2025 updates, including subtle numeric/negation changes.
   - `examples/phase4_amendment_case_study.json`: A concrete end-to-end before/after case study (e.g., an RBI amendment updating a numeric limit or permission rule) showing original verified claim, incoming amendment, contradiction detection, soft invalidation (`invalid_at`), and surgical repair with preserved audit history.

5. Phase 5 (Save upon Phase 5 completion):
   - `tables/t5_verihealbench_main.{md,csv}`: 5-system longitudinal comparison (`B1` Static Cache, `B2` Full Flush, `B3` Embedding-Only Invalidation, `B4` Global Re-verification, `VeriHeal`) across Stale Answer Rate, False Negative Invalidation (FNI), Token/Compute Savings (%), and Cache Hit Latency.
   - `tables/t5b_repair_policies.{md,csv}` & `figures/fig3_repair_policies.{png,pdf}`: Eager vs Lazy vs Hybrid repair latency/cost trade-off.
   - `figures/fig4_topk_sensitivity.{png,pdf}`: Top-K reverse retrieval sensitivity (`K in {10, 20, 50}`) plotting missed invalidations (FNI) vs retrieval/NLI cost.
   - `examples/phase5_failure_modes.json`: 2–3 real failure cases (e.g., missed implicit contradiction beyond Top-K, or HHEM false negative) for the Limitations & Error Analysis section.

6. Phase 6 (Paper-Prep Packaging):
   - Compile `paper_artifacts/idea_sparse.md` (problem statement, novelty, 13 locked decisions) and `paper_artifacts/experimental_log.md` (all `E1..En` results from `brain.md`) + `paper_artifacts/figures/` so the folder is directly compatible with PaperOrchestra's `--raw_materials_dir`.
