# VeriHeal — Living Project Brain (`brain.md`)

> **Instructions for GPT-6.2 Astra:**  
> Read this file at the start of every session. Update it immediately after completing any module, migration, test suite, or evaluation run. Never record simulated or estimated metrics—only real outputs backed by saved JSONL trace paths.

---

## 1. Current Status
- **Commit style:** Keep messages short and natural. Use plain language to say what changed.
- **Agent rules:** Read `AGENTS.md` for experiment provenance, leakage controls, and the required Changed, Tested, and Unverified handoff.
- **Active Phase:** Phase 2 — Fail-Closed Core, AST Math & Decoupled Claim Verification
- **Overall Progress:** Phase 1 verified. Phase 2 approved. CUAD indexing and the checkpointed evaluation are in progress.
- **Last Updated:** 2026-12-12
- **Starting Git Commit:** `39e71a3b8445db509ac55db04519ffdcabd2c446`

### Phase Checklist
- [x] **Phase 1:** `uv` scaffold, Docker Compose (`pgvector 1.0`), Alembic `001` (7 tables + HNSW/GIN), Docling parser (`bboxes` + `structured_features`), embedding check (`BGE-M3` vs `Qwen3-Embedding-0.6B`), FinanceBench Naive RAG baseline
- [x] **Phase 2:** Hybrid retrieval (RRF), `BGE-Reranker-v2-m3`, CUAD ingestion, calibrated abstention gate (`knowledge_gaps`), atomic claim JSON + AST/`Decimal` math + HHEM-2.1-Open, Static Ablation Table #1
- [ ] **Phase 3:** Transactional version fencing (`active_corpus_version`), semantic answer cache (<100 ms), provenance DAG persistence, RBI $v_1$ ingestion & `VeriHealBench` seeding
- [ ] **Phase 4:** Section diff engine ($C_{\text{explicit}}$), mandatory 3-collection hybrid reverse retrieval ($C_{\text{implicit}}$) + 3-class DeBERTa NLI contradiction triage, soft-invalidation + Eager/Lazy/Hybrid surgical repair, RBI $v_2$ & $v_3$ ingestion
- [ ] **Phase 5:** 5-baseline longitudinal benchmark (`VeriHealBench`), 3 internal ablations, Error Propagation Audit (FNI/FPI), Matplotlib Pareto & Risk-Coverage plots
- [ ] **Phase 6:** Light-theme React + React Flow + PDF.js workbench, `docs/ADR.md`, CI verification, arXiv preprint & open benchmark release

---

## 2. Locked Parameters & Runtime Registry (Update as Calibrated)
| Parameter | Value | Calibration Source (`calibration` split only) | Status |
| :--- | :--- | :--- | :--- |
| **Generator LLM** | Groq Free Tier, `openai/gpt-oss-120b`, temperature 0, 131K context | User decision for Phases 1–5 | Locked |
| **Embedding Model & Dim** | `Qwen/Qwen3-Embedding-0.6B` (1024) | E1–E2 | Locked |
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
| `scripts/parse_corpus.py`, `src/veriheal/ingestion/` | 1 | Docling chunking with page coordinates and financial features | Verified against the manifest and indexed chunks |
| `eval/calibration.py`, `scripts/ingest_corpus.py` | 1 | Embedding comparison and selected-vector ingestion | Verified against E1–E3 |
| `src/veriheal/experiments.py`, `src/veriheal/generation.py`, `eval/run_static_ablation.py` | 1 | JSONL checkpoints, Groq budget, naive baseline and offline scoring | Checkpoint and budget tests passed, E3 verified |
| `tests/test_phase1.py` | 1 | Split, features, budget, checkpoint, strict JSON transport and live database checks | 6 passed in 46.79 s, Ruff passed |
| `brain.md` | Setup | Persistent project state & metrics ledger | Ready |
| `notebooks/colab_gpu_test.ipynb` | 1 | Check remote GPU and matrix multiplication | User confirmed Tesla T4 with PyTorch 2.11.0+cu130 and CUDA 13.0 |
| `notebooks/phase1_colab.ipynb`, `scripts/import_colab.py` | 1 | Reverse-order GPU processing and validated import | All 20 T4 exports validated, 16 imported |

---

## 4. Empirical Results Ledger (Real Runs Only)

### Phase 1 verified runs

[Paper protocol](paper_artifacts/PROTOCOL.md) applies through Phase 6. [Embedding table](paper_artifacts/tables/t1_embedding_calibration.md) | [Claim audit](paper_artifacts/tables/t1b_phase1_error_audit.md) | [Lockheed evidence](paper_artifacts/examples/phase1_hhem_table_failure.json)

- E1-E3 share 28 PDFs and 24,973 chunks. [SHA-256 manifest and splits](data/corpus_manifest.json). All source PDF hashes and final per-document JSONL counts checked during backfill.
- E1 and E2 used a Tesla T4, float32, maximum sequence length 512, without reranking or NLI thresholds. E3 used the pinned E2 revision with local retrieval and HHEM, hosted Groq generation and no reranking gate. E3 did not record the exact hardware or separate backoff durations. Leave them unknown.
- The first audit export stopped because the commentary mentions 00669 twice. The corrected export uses the enumerated IDs and checks the full multiset of rejected claims. The Lockheed example shows the cited row and the first claim. Individual HHEM scores were unavailable.

Recorded 2026-12-12T13:01:38+05:30. FinanceBench revision `cc39aeb4afdf33909ee1412188bf89035950c2eb`, seed 42. Verified 28 documents and 24973 database chunks.

- E1 used BAAI/bge-m3@5617a9f61b028005a4858fdac845db406aefb181 on calibration (n=11), code `b18099ba4b29d4eed4a80531e9c36bcc6924724d`, metrics `{"recall5": 0.18181818181818182, "recall20": 0.45454545454545453, "ndcg10": 0.11256438552814622, "latency_ms": 139.8648862727069}`, trace `data/processed/traces/bge-m3_calibration.jsonl`.
- E2 used Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3 on calibration (n=11), code `b18099ba4b29d4eed4a80531e9c36bcc6924724d`, metrics `{"recall5": 0.45454545454545453, "recall20": 0.45454545454545453, "ndcg10": 0.16566949732910838, "latency_ms": 66.70145800006304}`, trace `data/processed/traces/Qwen3-Embedding-0.6B_calibration.jsonl`.
- E3 used openai/gpt-oss-120b at temperature 0 with Qwen/Qwen3-Embedding-0.6B and vectara/hallucination_evaluation_model@de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8 (cutoff 0.5), locked test, code `b18099ba4b29d4eed4a80531e9c36bcc6924724d`, metrics `{"queries": 33, "claims": 17, "citations": 25, "unsupported_claim_rate_pct": 94.11764705882354, "citation_precision": 0.6, "abstention_f1": null, "gold_unanswerable_count": 0, "abstentions": 17, "p95_latency_ms": 64727.06084000055}`, trace `data/processed/traces/phase1_naive_test.jsonl`. All gold questions were answerable.

### Table 1 — Query-Time Faithfulness Ablation (FinanceBench + CUAD Locked `test` Split)
| Stage | Unsupported Claim Rate (%) | Citation Precision | Abstention F1 | Math Accuracy (%) | P95 Latency (ms) | Trace File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Naive RAG (FinanceBench) | 94.11764705882354 | 0.6 | Undefined | — | 64727.06084000055 | `data/processed/traces/phase1_naive_test.jsonl` |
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
- Verified the downloaded calibration ZIP against the pinned inputs and both 11-query traces. Qwen led on Recall@5 (45.45% vs 18.18%) and nDCG@10 (0.1657 vs 0.1126). Recall@20 tied at 45.45%. These are calibration results only. The GPU latency measurement includes retrieval and cannot be compared directly with end-to-end baseline latency.
- Colab calibration at `b18099b` uses 11 calibration questions, pinned model revisions, CUDA float32 and batches of 16. Run `data/processed/phase1_calibration_colab.ipynb`. Preserve Git HEAD until import. Resume with `python -m scripts.finish_phase1 --calibration-zip data/processed/veriheal_calibration.zip --publish`. Local synthetic smoke test passed for checkpoint reuse and ZIP import. GPU results pending.
- 2026-12-12 — Verified the local archive `data/processed/veriheal_chunks.zip` against the pinned PDFs and validated all 18,140 chunks in a temporary directory. The T4 covered 2,914 pages in 371 batches. The full corpus contains 4,163 pages in 531 batches across 28 filings. Kept 11 completed CPU outputs and imported 16 GPU outputs. Three GPU filings overlapped completed CPU work and a fourth covered the active Coca-Cola 2017 10-K. Preserved that CPU job and its checkpoints. Count each filing once.
- Saved T4 recovery output showed 13 completed filings in the ZIP and 259 page batches. Duplicate launch now displays progress instead of raising an exception. Syntax and the active-job branch passed local checks. Verify live progress by comparing checkpoint counts.
- Colab recovery check added as the first code cell of `notebooks/phase1_colab.ipynb`. Existing outputs preserved and cell syntax checked. The latest saved output showed 11 ZIP saves followed by General Mills pages 17–24. Current remote runtime availability requires a live check.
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
> Check the Phase 2 worker logs and saved query checkpoints. Verify all 258 test IDs in each stage before reporting Table 1.

### Phase 1 baseline diagnostic (2026-12-12)

The locked trace has 33 questions, 17 abstentions and 16 answered questions. Lockheed contributed two claims. HHEM accepted Amcor packaging (01148) and rejected 16 of 17 claims. The following is a manual primary classification against the cited excerpts. A thresholded score cannot establish its own cause.

| Primary finding | Count | FinanceBench IDs and evidence |
|---|---:|---|
| Extrinsic scope error | 2 | 02987 uses Activision segment revenue as consolidated revenue. 00460 uses Best Buy domestic-format counts for the whole chain. Both calculations are internally consistent with the wrong operands. |
| Numerical derivation or unit conversion | 9 | 00684 margins from gross profit and sales, 05718 millions to billions, 04254 EBITDA sum, 03473 ROA from income and balance sheet totals, 10136 retention from dividend and EPS, 00669 changes in sales and cost, 00711 inventory turnover, 03718 claim 2 CAGR, 04302 three-year average. A derivation label identifies the operation, without certifying the answer. In particular 00669 describes the accounting movement and omits the gold answer’s business drivers. |
| Compound summary or interpretive scope | 3 | 01936 combines liability composition, classification and timing and omits the requested employee share. 00956 combines four figures and a growth judgment. 02049 generalizes a VaR change to overall risk. |
| Direct table reading | 2 | 01346 cites a flattened row explicitly labeled 20% change, with an ambiguous prior-year cell. 03718 claim 1 exactly matches both sales totals. |
| Demonstrable scorer truncation | 0 | The pinned HHEM predict implementation tokenizes the formatted pair with padding and no truncation. Retrieval chunk boundaries can remove context upstream. |

Phase 1 used a manually prefixed financial query instruction and unprefixed stored documents. The pinned Qwen model's named query prompt differs. The published 45.45% Recall@5 and 66.70 ms apply to the original instruction. New query encodings use the named query prompt. Phase 1 P95 of 64.73 s sums retrieval and successful request duration. Explicit pacing and backoff occurred outside the timer. Historical wait durations were never captured.


### Phase 2 execution record

#### Phase 2 experiment register (provisional)

FinanceBench uses the E1 revision and CUAD v1 uses source SHA-256 `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae`. Both split seeds are 42. Local CPU evaluation with hosted Groq generation. Exact hardware per row and original working tree revisions were not captured. Keep E4-E9 out of formal reporting pending provenance review. The worker started from a modified checkout based on `00dc47ce4bd8cf59c2738aab053c868cac19a7f4`. This is not a verified experiment commit.

- E4, calibration, HHEM-2.1-Open `vectara/hallucination_evaluation_model@de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8`, tau_nli=0.30665290355682373. Trace `data/processed/phase2/calibration_nli.jsonl`.
- E5, calibration, E2 embedding revision with named query prompt and `BAAI/bge-reranker-v2-m3@953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`, tau_rerank=-2.146930694580078. Trace `data/processed/phase2/calibration_retrieval.jsonl`. Both calibration fingerprints match `data/processed/phase2/thresholds.json`.
- E6-E9, locked test, planned traces under `data/processed/phase2/`. All stages use E2 with the named query prompt and `openai/gpt-oss-120b` at temperature 0. E6 dense `test_naive.jsonl`, E7 adds E5 retrieval without a cutoff `test_hybrid.jsonl`, E8 adds the E5 threshold `test_gate.jsonl`, E9 adds quote checks, arithmetic tolerance 0.5% and the E4 threshold `test_verified.jsonl`. Independent text scoring uses HHEM cutoff 0.5.
- Export check on Dec 12: sandbox pytest failed on database and tokenizer connections (3 failed, 9 passed). Retry with access after isolating fixture outputs passed all 12. Ruff passed. A running controller retains its loaded code. Check both figure formats manually at the exit gate and use the inference percentile separately from system latency and pacing.

- Sampled 150 answerable and 150 annotated empty-answer CUAD questions from the official release. Eight contracts supply 38/37 positive/negative calibration questions and 24 other contracts supply 112/113 test questions. Negatives have a category answered in another contract of the same split and are ranked by overlap between its definition and the target contract. The minimum observed overlap is 2/3. Source SHA-256 is `ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae`. The prepared split SHA-256 is `2520769d7ec885135dce044dc9689c98fbd701d0747547cd7faf3108c7ac83e0`.
- CUAD retrieval is scoped to the contract named by the task. FinanceBench searches its full tenant. PostgreSQL returned 20 candidates in the live RRF smoke test. The reranker uses raw logits from `BAAI/bge-reranker-v2-m3@953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`. For threshold selection, maximize balanced accuracy and break ties toward the higher threshold. Rerank uses 86 calibration queries. NLI uses 17 calibration excerpts paired with manually written entailed and contradicted statements (34 labels).
- Phase 2 compares the same atomic prompt across all four stages. Dense and hybrid generations are checkpointed. Gated and verified stages reuse eligible hybrid outputs for paired comparisons. A single failed claim abstains the entire answer. Risk is the fraction of answered queries with any HHEM-rejected claim. Coverage uses all 258 eligible questions. Math accuracy measures grounded arithmetic consistency of emitted calculations. It is distinct from gold financial answer correctness.
- Live Groq calibration smoke on 01254 returned one dividend claim with an exact quote, 411 input tokens and 236 output tokens. Its inference time was 1425 ms and measured explicit backoff was zero. Wire tests caught ChatGroq changing 0 to epsilon and verified the corrected serialized temperature. Local tests exercised checkpoint recovery with synthetic outputs. Thresholds and Table 1 require completed real traces.

### Phase 2 routing and budget update (December 12)

- Layer 5 checks every quote against its cited raw chunk. Claims with a calculation require verbatim operands, allowlisted decimal arithmetic, agreement with the stated result and the 0.5% tolerance. HHEM gates textual claims. Each ablation stage uses the same arithmetic scoring rule. Separate trace fields retain HHEM disagreements and candidate table-reading false negatives for manual review.
- Reviewed table evidence from Phase 1: FinanceBench 03718 claim 1 gives 2020 net sales of $65,398 million and 2022 net sales of $65,984 million. Both match the cited Lockheed table and HHEM rejected the claim. Corning 01346 has an ambiguous prior-year cell, so its status remains unresolved.
- The Phase 2 dense baseline and hybrid encoder both call Qwen with `prompt_name="query"`; document encodings use the model's empty document prefix. Phase 1's historical result is retained separately.
- On December 12, the pinned model returned a daily request limit of 1,000 and 998 remaining on one calibration response. That response reported 443 input tokens and 344 output tokens. No cache-read tokens were reported. Use a 1,000 ceiling through December 13 IST, then 100 from December 14 per owner direction, bounded by provider headers. Reserve full estimated usage before calling and reconcile to actual input plus output minus confirmed cache reads afterward. The 200,000-token daily ceiling, 10 RPM, and 8,000 TPM still apply. Static instructions precede variable evidence.

- NLI calibration completed on 34 calibration pairs. Locked tau_nli=0.30665290355682373. Scores in data/processed/phase2/calibration_nli.jsonl.

- At the locked NLI threshold, HHEM accepted 15/17 entailed calibration claims and rejected 11/17 contradicted ones (76.47% balanced accuracy on the calibration sample). In FinanceBench 00724 the Pfizer quarterly US revenues row reports 6,185 versus 11,222 million and (45)% change. HHEM scored the entailed 45% decline statement 0.00333. This is a reviewed direct table-reading false negative. The second positive rejection, 00283, was a prose paraphrase about $700 million in expected Upjohn separation costs (0.12831). These two errors come from calibration.

- Verified CUAD GPU import: the saved ZIP contains 28 matrices for 1,523 chunks. PostgreSQL contains all 32 contracts and 1,697 chunks, including 24 contracts (1,343 chunks) from the T4 and 8 (354 chunks) completed locally. The importer preserved existing contracts.

- CUAD ingestion verified in PostgreSQL. 32 active contracts, 1697 chunks, 75 calibration and 225 test questions.

- Prepared data/processed/phase2/rerank_calibration_t4.ipynb from local RRF candidates for 71 pending calibration questions (1,420 pairs). The Colab payload includes question and candidate text plus query IDs. Gold annotations and credentials stay local. The notebook uses the pinned BGE reranker in float32 and checkpoints raw logits per query. On import, retain CPU-completed rows and record T4 scoring time and device on imported rows. Calibration and test retrieval timings may include both devices.

- Dec 12, 16:29 IST: Continued Phase 2 on the local CPU after the Colab session ended. Windows restarted after the 23rd saved calibration result. Resumed from the existing checkpoint and verified that the worker saved result 24. NLI calibration remains complete; the reranker threshold and held-out evaluation are pending.

- Calibration locked tau_rerank=-2.14693069 from 86 questions and tau_nli=0.306652904 from 34 labeled pairs. Full precision in data/processed/phase2/thresholds.json.

- Dec 12, 17:19 IST: Local CPU reranking finished all 86 calibration queries. At the locked threshold, the gate passed 28/49 answerable queries and blocked 29/37 unanswerable queries (67.76% balanced accuracy). Thresholds were selected on calibration data. The held-out benchmark was started afterward.

- Exported the 208 held-out questions still missing reranker scores (4,038 candidate pairs) to data/processed/phase2/rerank_test_candidates.jsonl and embedded the same bytes in rerank_test_t4.ipynb. The existing 50 CPU reranks are preserved. The score importer validates the payload digest and retains earlier checkpoints. GPU runtime and mixed-device retrieval latency must be reported from measured runs.
- Set both Groq adapters and the HTTP transport to 60 seconds. The worker streams request attempts, HTTP 429 Retry-After sleeps, timeout retries, and local budget waits to its log. A failed background generation now logs as soon as it happens. The previous process had exited after another Windows restart, so the original stall cause could not be recovered from its buffered output. Phase 2 focused tests: 6 passed. Ruff passed.

- Dec 12, 21:25 IST: Continued held-out evaluation on CPU after Colab T4 was unavailable. Groq rejected strict JSON for financebench_id_10136. Added a bounded retry for provider JSON-validation errors with unchanged request settings. Six Phase 2 tests and Ruff passed. Restarted from checkpoints and verified further progress in both CPU reranking and Groq generation.

- 2026-12-12T23:53:31.687261+05:30 Pre-shutdown snapshot `data/processed/backups/phase2-20261212-235331.zip`. CRC and SHA-256 verified. Both calibration fingerprints matched. Locked retrieval and query vectors complete. 36 unique naive Groq responses matched the resume configuration. Daily quota pause. After reboot start PostgreSQL and resume the locked evaluation with `.venv/Scripts/python.exe -m eval.run_static_ablation --stage all`. Preserve existing thresholds and budget. Run the remaining exit checks before publishing.
- December 13 Phase 2 recovery: three provider strict-output failures on the Neoforma audit-rights question stopped the controller. Resume defers exhausted strict-output queries within the pass, preserves failure logs, and blocks the report until all queries are resolved. Generation settings and checkpoint keys are unchanged.
- December 13: changed the Phase 2 daily-quota retry interval from one hour to 15 minutes. Restarted the sleeping controller after confirming no evaluation child was active. The 58-response checkpoint had identical SHA-256 before and after restart.
- Phase 2 efficiency change on December 13 after 67 naive checkpoints (SHA-256 8e1500aca243998c2843f589ff8bcc09283309af71063f188c98e4a40c1d3aaf). Earlier responses used an output ceiling of 1200. Subsequent atomic requests reserve 2048 and record the ceiling on success; disclose mixed ceilings in any benchmark comparison. A provider json_validate_failed response is deferred on the first failure and checkpointed separately across quota resumes; other retry policies are unchanged. Successful responses subtract provider-reported cached input tokens exactly once, falling back to LangChain cache_read. Failed calls retain their original reservations when usage is unknown. A first edit attempt hit a Windows UTF-8 decoding error while updating tests; corrected. Phase 2 tests passed (6 passed in 26.44s) and Ruff passed. The existing supervisor starts a fresh evaluation interpreter on each quota retry.
- Extended Phase 2 restart regression to exercise persisted strict-output failures across two passes with zero duplicate generation attempts. Final command pytest -q tests/test_phase2.py --tb=short returned 7 passed in 38.91s. Repository Ruff check passed.
December 13, AIcredits Phase 2 compatibility check. Corrected the local gateway URL and sent one calibration request with pinned Groq routing, fallbacks disabled, the existing atomic prompt, temperature zero and 2048 output tokens. HTTP 503: No configured providers available for this model. Raw failure: data/processed/phase2/aicredits_smoke_1797170254368233900.jsonl. No batch switch or paid retry. Original 67-response file SHA-256 remained 8e1500aca243998c2843f589ff8bcc09283309af71063f188c98e4a40c1d3aaf. The opt-in gateway path bypasses only the local Groq ledger and records the provider. Two sandbox test attempts failed fetching the tokenizer (3 failures before adding the new test, then 4). With host cache access, pytest -q tests/test_phase2.py --tb=short: 8 passed in 12.77s. Changed-file Ruff passed. Live structured output, wallet charge and upstream availability unverified.
December 13. Enabled AIcredits default routing for Phase 2 after HTTP 200, local strict-schema parsing, and successful append/reopen of data/processed/phase2/aicredits_default_smoke_1797178722382302300.jsonl (calibration only). The smoke response reported deepinfra, model openai/gpt-oss-120b, and INR 0.033810. The first new benchmark checkpoint identifies aicredits. The 67-row original prefix retained SHA-256 8e1500aca243998c2843f589ff8bcc09283309af71063f188c98e4a40c1d3aaf. Report mixed direct/gateway routing, upstream identities where returned, and 1200/2048 output limits. Keep the prompt and temperature fixed. Gateway calls bypass the local Groq ledger, enforce the 60 RPM cap, and allow one strict-output retry. Generation and ablation are in progress.
December 13. Removed the direct Groq credential from the project .env and pinned the Phase 2 prediction path to AIcredits, including after restart. Preserved the AIcredits configuration, historical provider labels, and original checkpoints.
December 13. AIcredits timed out on hybrid financebench_id_05718 at 22:37:59 IST. Confirmed 256 naive and 13 hybrid checkpoints. Added one transport-timeout retry independent of the strict-output retry, logged attempts and included timeout duration in inference timing. Restarted the supervisor from checkpoints.

- naive scored 256 locked test queries. Deterministic arithmetic accepted 0 claims flagged by the independent HHEM audit. Table-reading cases for manual review (3): financebench_id_01079, financebench_id_01936, financebench_id_05718.

- hybrid scored 256 locked test queries. Deterministic arithmetic accepted 0 claims flagged by the independent HHEM audit. Table-reading cases for manual review (3): financebench_id_01079, financebench_id_01936, financebench_id_01346.

- gate scored 256 locked test queries. Deterministic arithmetic accepted 0 claims flagged by the independent HHEM audit. Table-reading cases for manual review (3): financebench_id_01079, financebench_id_01936, financebench_id_01346.

- verified scored 256 locked test queries. Deterministic arithmetic accepted 0 claims flagged by the independent HHEM audit. Table-reading cases for manual review (1): financebench_id_01346.

- Four-stage risk–coverage plot generated from the locked test traces at data/processed/phase2/risk_coverage.png.
December 14. E6–E9 offline scoring completed on the locked 258 test questions and 254 paired valid IDs. Reports and failure IDs: data/processed/phase2/ablation.json and ablation_paired_valid.json. Full decision accuracy gives schema failures zero credit; coverage includes them in N. Claim metrics use emitted claims, abstention F1 and P95 use valid rows. Risk–coverage figures and both ablation views exported to paper_artifacts. Recorded prediction charges INR 21.291267 and calibration smoke INR 0.033810; billing for failed calls unverified. Earlier scoring attempts exited on checkpoint identity and lock contention. Exact original generation commit remains unverified.
