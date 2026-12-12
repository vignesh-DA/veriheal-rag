# VeriHeal — Living Project Brain (`brain.md`)

> **Instructions for GPT-6.2 Astra:**  
> Read this file at the start of every session. Update it immediately after completing any module, migration, test suite, or evaluation run. Never record simulated or estimated metrics—only real outputs backed by saved JSONL trace paths.

---

## 1. Current Status
- **Active Phase:** Phase 1 — Scaffold, Schema, Docling Ingestion & Naive Baseline
- **Overall Progress:** Phase 1 in progress. Database and API verified. Corpus parsing and empirical runs pending.
- **Last Updated:** 2026-12-12
- **Starting Git Commit:** `39e71a3b8445db509ac55db04519ffdcabd2c446`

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
| **Generator LLM** | Groq Free Tier, `openai/gpt-oss-120b`, temperature 0, 131K context | User decision for Phases 1–5 | Locked |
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
| `implementation_prompt.md` and `plan.md` | Setup | Local engineering and research blueprints | Reviewed |
| `pyproject.toml`, `uv.lock`, `.python-version` | 1 | Python 3.12 environment with optional ingestion dependencies | Installed locally |
| `Dockerfile`, `docker-compose.yml`, `src/veriheal/api.py` | 1 | Database and API | Compose build passed and live /health returned 001 |
| `alembic.ini`, `migrations/`, `src/veriheal/db/`, `src/veriheal/config.py` | 1 | Initial schema and database connectivity | Live migration passed, four HNSW and six GIN indexes tested |
| `scripts/download_datasets.py`, `data/corpus_manifest.json` | 1 | Pinned corpus and grouped split | 28 PDFs, 11 calibration and 33 test questions |
| `scripts/parse_corpus.py`, `src/veriheal/ingestion/` | 1 | Docling chunking with page coordinates and financial features | Full corpus verification pending |
| `eval/calibration.py`, `scripts/ingest_corpus.py` | 1 | Embedding comparison and selected-vector ingestion | Awaiting parsed corpus |
| `src/veriheal/experiments.py`, `src/veriheal/generation.py`, `eval/run_static_ablation.py` | 1 | JSONL checkpoints, Groq budget, naive baseline and offline scoring | Checkpoint and budget tests passed, live evaluation pending |
| `tests/test_phase1.py` | 1 | Split, features, budget, checkpoint, strict JSON transport and live database checks | 6 passed in 46.79 s, Ruff passed |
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
- The desktop session ended during CPU parsing. The next check found 804 checkpointed pages and no active worker. `scripts/finish_phase1.py` resumes the parser, calibration, indexing and live evaluation in sequence, runs the verification gates, and publishes only the verified artifacts when invoked with `--publish`. Live stage and runner logs are under `data/processed/`.
- **Groq credential verified.** The Phase 1 adapter completed a live strict-schema request to `openai/gpt-oss-120b`, parsed one claim, and received the remaining-request header. The earlier credential blocker is resolved. This was a connectivity check using a separate example and is excluded from benchmark results.
- Local CPU run continued after commit `3955cd6`. Checked 272 chunks from pages 1–40 of the 3M filing: all had text and bounding boxes (484 boxes total). The corpus contains 4,163 PDF pages. The first five completed eight-page checkpoints are under `data/processed/chunks/faf10c53fc6f1a8aa346ec3db79145e3ae6fbb3753c8064924e174d0a973934d/`. The parser is resumable. Calibration, selected-vector ingestion and the baseline were queued in dependency order; the live baseline needs a local Groq credential. These counts are parser diagnostics, not benchmark results.
- The Groq client captures rate-limit headers at the HTTP transport so the strict JSON parsing path can observe them. An offline HTTP test verified the outbound model, temperature, strict schema, absence of tools, and the returned request budget.
- Phase 1 infrastructure verified on local Python 3.12.15 and Docker Engine in Ubuntu WSL. FinanceBench revision `cc39aeb4afdf33909ee1412188bf89035950c2eb`, seed 42. Preserve unknown effective dates as NULL for filings where the source metadata gives only a reporting period. Scope indexes use the actual lifecycle columns available on each table.
- Full-document CPU conversion consumed 96% of system RAM. The local parser now caps in-flight pages at one and checkpoints each eight-page range. Section and table context can end at a range boundary. Confirm original page coordinates and evaluate citation performance on the resulting corpus. API credential pending. No model-selection or baseline result yet.
- **2026-12-12 — Feasibility audit and owner decisions.** Research publication and portfolio are the priorities. Develop locally (7.7 GiB usable RAM, Intel Iris Xe), with Colab/Kaggle GPU fallback. Docker CLI was unavailable on PATH and Python 3.12 availability still needs verification. Download datasets automatically in their phases and preserve checksums. Resolve minor inconsistencies autonomously and log them here. Push each verified phase to the existing private GitHub origin and obtain approval before advancing.
- Use Groq's OpenAI-compatible endpoint with strict JSON Schema, temperature 0 and tool calling disabled. Put the static prompt first, cap the complete input below 4,500 tokens, budget completion tokens, enforce 10 RPM / 100 RPD / 8,000 TPM / 200,000 TPD locally, and respect tighter provider limits. Read remaining-request, remaining-token and retry-after headers. Pace requests and back off on transient limits. All evaluation scripts need deterministic JSONL checkpoint/resume, including clean pauses on exhausted daily budgets.
- Groq's public rate-limit table checked on December 12 lists 30 RPM / 1,000 RPD for this model. The requested lower ceilings apply from the first call. The announced December 14 effective date was not independently confirmed. No live model or benchmark run was part of this audit.
- Evaluation design: freeze document-grouped splits and the PDF-to-question mapping before calibration. Record the denominator for abstention F1 and report it as undefined if the sample has no positive abstention cases. Verify that the RBI baseline snapshot predates the standalone amendment. Relevant overlap includes selective cache invalidation and longitudinal query taxonomies. Test claim-level repair and recovery against those baselines.
- **2026-12-11:** Locked all 13 ADR-001 decisions, including mandatory 3-collection reverse retrieval ($C_{\text{affected}} = C_{\text{explicit}} \cup C_{\text{implicit}}$), dropping `langchain-postgres` in favor of a custom SQLAlchemy `BaseRetriever` over our 7-table `pgvector 1.0` schema, using PostgreSQL `tsvector` + GIN for ACID lexical search, lazy-loading `DeBERTa-v3` NLI during invalidation, and persisting Docling `prov.bbox` for `PDF.js`.

---

## 6. Next Session Handoff Prompt
> Finish Docling extraction of the pinned corpus and inspect real PDF bounding boxes.
> Run calibration, ingest the selected vectors, then run the locked dense baseline with the free-tier credential.
> Record real traces, metrics and code SHA, verify the phase, push to origin and review before Phase 2.
