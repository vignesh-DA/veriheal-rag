# Frozen experiment index

This index identifies committed records. Consult the linked manifests and `brain.md` for run provenance and recorded limitations.

| IDs | Experiment | Tracked evidence |
|---|---|---|
| E1, E2 | FinanceBench embedding calibration, BGE-M3 and Qwen | [Table 1](paper_artifacts/tables/t1_embedding_calibration.csv) |
| E3 | FinanceBench naive baseline and error audit | [Phase 1 archive](results/phase1/README.md), [Table 1b](paper_artifacts/tables/t1b_phase1_error_audit.csv) |
| E4, E5 | NLI and reranker calibration | [Lock manifest](paper_artifacts/locks/manifest.json), including missing Phase 2 provenance fields |
| E6–E9 | Naive, hybrid, abstention, claim verification | [Table 2](paper_artifacts/tables/t2_ablation_static.csv), freeze `df2ac2e` |
| E10 | RBI cache similarity calibration | [Cache lock manifest](paper_artifacts/locks/tau_cache.json) |
| E11, E13 | RBI v1 generation/cache seed and instrumented replay | [Frozen replay](paper_artifacts/phase3/f580c80aa724d846cf4c8949686b09f9dd9894d4/tables/t3_cache_and_provenance.md) |
| E12 | Local contradiction calibration | [E12 lock](data/processed/phase4/E12/lock.json) |
| E14 | B3 one-class null-FPR calibration | [E14 lock](data/processed/phase5/E14_b3_null_fpr/lock.json) |

Phase 5 held-out results are pending.
