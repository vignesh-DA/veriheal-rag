# VeriHeal — Living Project Brain (`brain.md`)

> **Instructions for GPT-6.2 Astra:**  
> Read this file at the start of every session. Update it immediately after completing any module, migration, test suite, or evaluation run. Never record simulated or estimated metrics—only real outputs backed by saved JSONL trace paths.

---

## 1. Current Status
- **Active Phase:** Phase 1 — Scaffold, Schema, Docling Ingestion & Naive Baseline
- **Overall Progress:** Not Started (Planning & ADR-001 Frozen)
- **Last Updated:** 2026-12-11
- **Last Verified Git Commit:** `pending_init`

### Phase Checklist
- [ ] **Phase 1:** `uv` scaffold, Docker Compose (`pgvector 1.0`), Alembic `001` (7 tables + HNSW/GIN), Docling parser (`bboxes` + `structured_features`), embedding check (`BGE-M3` vs `Qwen3-Embedding-0.6B`), FinanceBench Naive RAG baseline
- [ ] **Phase 2:** Hybrid retrieval (RRF), `BGE-Reranker-v2-m3`, CUAD ingestion, calibrated abstention gate (`knowledge_gaps`), atomic claim JSON + AST/`Decimal` math + HHEM-2.1-Open, Static Ablation Table #1
- [ ] **Phase 3:** Transactional version fencing (`active_corpus_version`), semantic answer cache (<100 ms), provenance DAG persistence, RBI $v_1$ ingestion & `VeriHealBench` seeding
- [ ] **Phase 4:** Section diff engine ($C_{\text{explicit}}$), mandatory 3-collection hybrid reverse retrieval ($C_{\text{implicit}}$) + 3-class DeBERTa NLI contradiction triage, soft-invalidation + Eager/Lazy/Hybrid surgical repair, RBI $v_2$ & $v_3$ ingestion
- [ ] **Phase 5:** 5-baseline longitudinal benchmark (`VeriHealBench`), 3 internal ablations, Error Propagation Audit (FNI/FPI), Matplotlib Pareto & Risk-Coverage plots
- [ ] **Phase 6:** Light-theme React + React Flow + PDF.js workbench, `docs/ADR.md`, CI verification, arXiv preprint & open benchmark release

---

## 2. Locked Parameters & Runtime Registry (Update as Calibrated)
| Parameter | Value | Calibration Source (`calibration` split only) | Status |
| :--- | :--- | :--- | :--- |
| **Generator LLM** | `TBD (pin exact ID, temp=0)` | — | Pending Phase 1 |
| **Embedding Model & Dim** | `BAAI/bge-m3` (1024) vs `Qwen3-Embedding-0.6B` | `eval/calibration.py --task embedding_check` | Pending Phase 1 |
| **Reranker Model** | `BAAI/bge-reranker-v2-m3` | — | Locked |
| **Query Faithfulness Model** | `vectara/hallucination_evaluation_model` (HHEM-2.1-Open) | Benchmarked vs LettuceDetect | Locked |
| **3-Class Contradiction NLI** | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli` | Lazy-loaded during invalidation | Locked |
| **$\tau_{\text{rerank}}$ (Abstention Cutoff)** | `TBD` | Calibration sweep (FinanceBench + CUAD) | Pending Phase 2 |
| **$\tau_{\text{nli}}$ (Claim Faithfulness Cutoff)** | `TBD` | Calibration sweep | Pending Phase 2 |
| **$\tau_{\text{contra}}$ (Contradiction Cutoff)** | `TBD` | Calibration sweep (`VeriHealBench`) | Pending Phase 4 |
| **Reverse Retrieval Top-$K$** | `20` | Bounded hybrid candidate cap | Locked |

---

## 3. Completed Modules & File Registry
*(Astra: add one row per created/updated module with test status.)*

| File Path | Phase | Purpose | Test Status |
| :--- | :--- | :--- | :--- |
| `IMPLEMENTATION_PLAN.md` | Setup | Full engineering & evaluation blueprint | Ready |
| `brain.md` | Setup | Persistent project state & metrics ledger | Ready |

---

## 4. Empirical Results Ledger (Real Runs Only)

### Table 1 — Query-Time Faithfulness Ablation (FinanceBench + CUAD Locked `test` Split)
| Stage | Unsupported Claim Rate (%) | Citation Precision | Abstention F1 | Math Accuracy (%) | P95 Latency (ms) | Trace File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Naive RAG | — | — | — | — | — | `pending` |
| + Hybrid & Rerank | — | — | — | — | — | `pending` |
| + Abstention Gate | — | — | — | — | — | `pending` |
| + Quote + AST Math + HHEM | — | — | — | — | — | `pending` |

### Table 2 — Longitudinal 5-Baseline Benchmark (`VeriHealBench` $v_1 \to v_2 \to v_3$)
| Baseline / System | Stale-Answer Rate (%) | Inval. Precision | Inval. Recall (Numeric/Negation) | `ADDED` Recovery (%) | Token Savings vs B4 (%) | Trace File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| B1: Static Cache (No Inval.) | — | — | — | — | — | `pending` |
| B2: Document-Level Flush | — | — | — | — | — | `pending` |
| B3: CacheSense-Style Embedding | — | — | — | — | — | `pending` |
| B4: Global Re-Verification | — | — | — | — | 0.0% | `pending` |
| VeriHeal (Eager) | — | — | — | — | — | `pending` |
| VeriHeal (Lazy) | — | — | — | — | — | `pending` |
| VeriHeal (Hybrid) | — | — | — | — | — | `pending` |

### Table 3 — Error Propagation & Internal Ablations
*(Astra: populate FNI/FPI counts and $C_{\text{explicit}}$ vs. cosine-only vs. full $C_{\text{implicit}}$ ablation after Phase 5.)*

---

## 5. Known Bugs, Blockers & Decisions Log
- **2026-12-11:** Locked all 13 ADR-001 decisions, including mandatory 3-collection reverse retrieval ($C_{\text{affected}} = C_{\text{explicit}} \cup C_{\text{implicit}}$), dropping `langchain-postgres` in favor of a custom SQLAlchemy `BaseRetriever` over our 7-table `pgvector 1.0` schema, using PostgreSQL `tsvector` + GIN for ACID lexical search, lazy-loading `DeBERTa-v3` NLI during invalidation, and persisting Docling `prov.bbox` for `PDF.js`.

---

## 6. Next Session Handoff Prompt
> Start **Phase 1, Step 1**: initialize `pyproject.toml` with `uv` (Python 3.12), create `docker-compose.yml` (`pgvector/pgvector:pg18-trixie`), implement `src/veriheal/db/models.py` + `session.py` (Psycopg 3 + `register_vector_async`) and Alembic migration `001_initial_schema.py` for all 7 tables and indexes, verify with `pytest`, and update `brain.md`.