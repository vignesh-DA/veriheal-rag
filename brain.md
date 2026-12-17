# VeriHeal — Living Project Brain (`brain.md`)

> **Instructions for GPT-6.2 Astra:**  
> Read this file at the start of every session. Update it immediately after completing any module, migration, test suite, or evaluation run. Never record simulated or estimated metrics—only real outputs backed by saved JSONL trace paths.

---

## 1. Current Status
- **Commit style:** Keep messages short and natural. Use plain language to say what changed.
- **Active Phase:** Phase 2 — Fail-Closed Core, AST Math & Decoupled Claim Verification
- **Overall Progress:** Phase 1 verified. Phase 2 approved. CUAD indexing and the checkpointed evaluation are in progress.
- **Last Updated:** 2026-12-12
- **Starting Git Commit:** `39e71a3b8445db509ac55db04519ffdcabd2c446`

### Phase Checklist
- [x] **Phase 1:** `uv` scaffold, Docker Compose (`pgvector 1.0`), Alembic `001` (7 tables + HNSW/GIN), Docling parser (`bboxes` + `structured_features`), embedding check (`BGE-M3` vs `Qwen3-Embedding-0.6B`), FinanceBench Naive RAG baseline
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

### Phase 3A engineering exception (2026-12-13)

The owner approved isolated core engineering while Phase 2 remains open. This branch starts at `2c459ee11f6116e754a69639a66b216d8bf5ce0b`. Keep the main checkout's newer Phase 2 work and experiment register when integrating. No Phase 3 results or experimental IDs are claimed here.

- Implementation `198ae41dd7ec7c7bb4ac0e4f8a705cc7fd9ef1ea`. Applied migration 002 only to local `veriheal_phase3a_test`. One active document per tenant and key, unique live support edges. Text claims require a score. Verified calculations use SQL NULL for the skipped HHEM score. Downgrade intentionally fails if those rows exist.
- Stage parsed chunks with PDF locations, then publish with the tenant's expected version. Cache reads and writes hold a shared tenant lock. Publication holds an exclusive lock and soft-invalidates superseded chunks. Retrieval must capture the fence before gathering evidence and pass that version to store. Discard late writes on VersionConflict. All concurrent corpus writers must use the same protocol.
- The caller supplies the pinned encoder, unprefixed claim vectors and verified retrieval context. Use query_cache for named query encoding. A missing tau_cache disables hits. The nearest candidate must match structured query features and retain a complete live source path for every claim. Historical lineage remains accessible. Structural edge confidence denotes a recorded link, not a model probability.
- Initial Ruff check reported import and dictionary-style issues. Corrected and reran `ruff check src scripts tests eval migrations` successfully. Offline suite with VERIHEAL_LOCAL_HHEM=1 and the isolated database ran `pytest -q --tb=short` (17 passed), including pinned HHEM for a mixed claim response. Added and ran two further checks with `pytest -q tests/test_phase3a.py -k "publish_failure or reader_waits" --tb=short` (2 passed, 5 deselected). Database fixtures use synthetic vectors for engineering assertions only. No publication measurements.
- Pending the Phase 2 gate and Phase 3B approval are RBI ingestion, independently labeled calibration, tau_cache selection, real Qwen hit and latency measurements, seeding, benchmark evaluation and paper outputs. No integration into the running Phase 2 evaluation, no Groq requests and no Phase 4 work.

### Phase 3B approved on 2026-12-13, execution pending

The owner approved the full Phase 3 implementation, reserving the next Groq calls for Phase 2. Isolated PostgreSQL database `veriheal_phase3`. Do not send its data to the Phase 2 database. No Phase 4 ingestion or repair has started.

- Historical source [RBI circular RBI/DNBR/2017-18/57](https://www.dtf.in/wp-content/files/RBI_Circular_dated_04.10.2017-Master_Direction_-_Non-Banking_Financial_Company_-_Peer_to_Peer_Lending_Platform_Reserve_Bank_Direction_2017.pdf), 2017-10-04, SHA-256 `c4e0d6da3e22ea1ca8d1df6d8f17674772e60a6cfe1d024c1802693b0504150a`. Archived third-party copy, no independently published official digest. Title and creation metadata checked. Docling warned about an intermediate sequence length. The final Qwen inputs fit 512 tokens. Parsed 22 pages, verified all 78 stored chunk hashes in order. Input index `data/processed/phase3/chunks.jsonl` and embeddings `data/processed/phase3/doc_vectors.jsonl`. Index commits 4f6f7bc9d0fb0fab7e18d84c93c434dfd254560d and 7d44ba475ecf88e8e739e0998da2893cf63bed96 differ only in the unused Groq adapter. Model loading reported CPU bfloat16.
- E10, calibration, seed metadata 42 (fixed grouping, no random sampling), CPU Intel64 Family 6 Model 140 Stepping 1, GenuineIntel, Qwen/Qwen3-Embedding-0.6B@97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3, revision `7d44ba475ecf88e8e739e0998da2893cf63bed96`, run `17fae9c0104da2b91614ed69aa29b66c7081d3833cb0af7f98f0e20a4b921110`. Locked tau_cache=0.6469484567642212 from `data/processed/phase3/cache_pairs.jsonl` and `data/processed/phase3/cache_lock.json`. Positive labels pair each question with its authored paraphrase. Negatives contrast distinct questions within a topic. Select the smallest observed positive score strictly above all negative scores. No feasible threshold disables hits. This is a calibration criterion only. Independent human review and held-out paraphrase performance remain open.
- E11, implementation bda327aeae5a3c868472ff4534c6532a5d7017b3. Suite SHA-256 `7a709fa7f4e32b6e79ceda3c49987c0e87cd496bedf3b0bec25ab17863853512`, same snapshot, CPU, seed metadata and Qwen as E10. Separate calibration and test JSONL files. Seeding both splits, reporting replay latency on test only. No label fields enter generation. BAAI/bge-reranker-v2-m3@953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e, openai/gpt-oss-120b temperature 0, vectara/hallucination_evaluation_model@de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8. tau_rerank=-2.146930694580078, tau_nli=0.30665290355682373, E10 cache threshold, arithmetic tolerance 0.5%. Traces under `data/processed/phase3/` are queries.jsonl, rank.jsonl, generate.jsonl, claims.jsonl, seed.jsonl and probe.jsonl. See seed_config.json and runs.jsonl. Execution and metrics are recorded below.

#### E11 execution record, 2026-12-14

- Dataset: RBI 2017 v1 snapshot, manifest SHA-256 `c4e0d6da3e22ea1ca8d1df6d8f17674772e60a6cfe1d024c1802693b0504150a`; suite SHA-256 `7a709fa7f4e32b6e79ceda3c49987c0e87cd496bedf3b0bec25ab17863853512`; 32 calibration and 96 test queries; fixed grouping seed metadata 42. Generator `openai/gpt-oss-120b`, AiCredits, temperature 0, max completion 2048; Qwen, reranker, HHEM, and thresholds are recorded in the E11 lock above.
- The Phase 2 guard accepted the frozen 256 valid predictions plus two recorded `json_validate_failed` IDs per generation stage, matching `ablation.json`. Its preflight read Phase 2 traces and metadata only. E10 cache lock/pairs and the 128 E11 query and rank rows were not rewritten.
- Verification attempts: the standalone `pytest.exe` launcher failed before collection with Windows `Illegal System DLL Relocation`; Anaconda Python could not collect tests because `pgvector` was absent; project Python first returned 5 passed/7 skipped without the DB URL, then 11 passed/1 skipped with PostgreSQL, and enabling HHEM with the default Hugging Face path returned 11 passed/1 failed because the cache was elsewhere. With the dedicated `veriheal_phase3a_test` database and `HF_HOME` set to the existing project cache, `pytest -q tests/test_phase3a.py tests/test_phase3b.py --tb=line` returned 12 passed in 42.72 s. Initial Ruff findings (unused prompt-size variable and Decimal constructor style) were corrected; final `ruff check --no-cache` passed for both edited modules and the Phase 3 tests.
- AiCredits calibration smoke: HTTP 200, valid strict JSON, query `rbi-01-1`, one claim, appended to `data/processed/phase3/generate.jsonl`; cost metadata `0.024738` INR, inference latency `9988.242600000376` ms, backoff `0.0` ms.
- Full command: `python -m eval.phase3 --task all --shared-data E:\ProVault\VeriHeal\data\processed`, with `HF_HUB_OFFLINE=1` and the existing local model cache. All six traces contain 128 unique query IDs. Generation statuses: 82 `generated`, 45 `abstained`, and one `json_validate_failed` (`rbi-23-3`) after its one strict-JSON retry. No per-query settings changed. The 83 AiCredits response rows report `3.622520` INR total across their recorded response/retry cost headers; 45 local abstentions have no API cost. All 128 query embeddings and reranks remain unchanged.
- Seed statuses: 58 `cached`, 45 `abstained`, 15 `Unsupported textual claim`, 8 `Missing live source, quote or PDF location`, 1 `Citation outside prompt`, and 1 `json_validate_failed`. Preserve these as observed outcomes.
- Raw report `data/processed/phase3/summary.json`: `test_queries=96`, `test_exact_replay_hits=38`, `test_hit_p50_ms=678.4415499996612`, `test_hit_p95_ms=1090.4381700008344`, `test_recursive_cte_p50_ms=3.27114999981859`, `test_recursive_cte_p95_ms=5.078080000293993`, `all_cached=58`, `all_open_gaps=70`, `all_wrong_response_ids=18`; report `gate=false`. The gate failed: fewer than 100 cached responses, 18 wrong response IDs, and test hit P95 exceeded 100 ms. The report preserved this negative result and exited nonzero after writing the summary and table artifacts. Do not mark Phase 3 complete or tune using the test split.
- Raw traces: `data/processed/phase3/{queries,rank,generate,claims,seed,probe}.jsonl`. Artifacts: `data/processed/phase3/summary.json`, `paper_artifacts/tables/t3_cache_and_provenance.{csv,md}`, and `paper_artifacts/examples/phase3_provenance_graph.json`. Trace Git SHAs are `54353aff4919f8df44d37e3bffefead90c378888`, `76722f9b7502e3eb0829d90b9dc4b166ca9cb2c2`, `bda327aeae5a3c868472ff4534c6532a5d7017b3`, `c628194cf250348e67d705b00a57f4ec63fc9e38`, and `c709e68063d88b1820c76fcac067a88f4efe3baa`. The adapter and guard fixes are uncommitted on `feat/phase3-4-self-healing`; therefore the code used for new rows has no committed source SHA yet and this run is not a fully frozen paper artifact. No commit or push was made.
- [2024 amendment](https://www.rbi.org.in/Scripts/BS_ViewMasDirections.aspx?id=12721) and [2025 P2P directions](https://www.rbi.org.in/scripts/BS_ViewMasDirections.aspx?id=12934) informed the draft question tags. These are selected snapshots with intervening changes. REMOVED means explicit text leaves the standalone P2P document, including replacement by a cross-reference. It does not establish repeal of an obligation. The tags are provisional and need review against both later documents and their effective dates before longitudinal scoring. The generator under evaluation did not create the labels.
- Initial Ruff checks flagged formatting and an implicit subprocess flag, corrected before the run. Ruff passed. The isolated Phase 3 suite excluding the previous live HHEM check passed (11 passed, 1 deselected). Priority preflight against the real ledger returned Phase2Pending and exit 75 before any Phase 3 Groq call. The loaded adapter enforces 60-second timeouts. Keep the shared budget and the two complete Phase 2 prediction files.
- Resume with `python -m eval.phase3 --task all --shared-data <primary processed directory>` in this worktree with the isolated database URL and the local model cache configured. Each model is loaded in its own subprocess. Exit 75 is a checkpointed pause, not completion. Verify the database, report, lineage and paper outputs before checking the Phase 3 exit box. Exact-query replay cannot measure stable-query retention across versions, which needs Phase 4.

### Phase 3 milestone on feat/phase3-4-self-healing (2026-12-13)

- E10 Qwen cache threshold `0.6469484567642212` confirmed against the calibration trace and lock above. The cache calibration remains separate from Phase 4 contradiction triage.
- `pytest -q tests/test_phase3b.py --tb=short` returned 5 passed in 12.92s. Ruff passed for the Phase 3 runner and test module. Earlier Phase 3A checks and the E10 configuration remain recorded above.
- Hold live RBI generation until the main Phase 2 worker writes its completion marker, report, both generation traces and all four scored traces. Offline reranking may continue. Phase 3 has not passed its research gate. Owner authorized Phase 4 implementation and mocked repair tests on this branch only.

### Phase 4 engineering milestone, 2026-12-13

- Phase 2 controller resumed on main. Its December 13 02:27 IST generation attempt stopped at the local rolling token reservation and scheduled the hourly checkpoint retry. Phase 3 generation retains the Phase 2 completion guard.
- Added structural chunk alignment, explicit recursive traversal, and bounded reverse retrieval across VALID claims, OPEN gaps and STALE claims. The default total candidate cap is 20 per changed chunk. Domain and tenant filters apply before ranking. Scoring fuses cosine, lexical and numeric/unit/entity/negation overlap. The structured branch currently scans scoped features; its scale cost is unmeasured.
- Publication accepts the healing callback inside the tenant version transaction. Supply explicit authority references for standalone supersession. Ambiguous contradictions are flagged. Gap recovery requires verified live lineage. Selective repairs retain retired claims, create replacement links and recheck quote and math or HHEM. Eager, lazy cache access and hybrid scheduling are implemented. Real ingestion must explicitly pass Healing and a calibrated contradiction threshold.
- Offline DeBERTa three-class inference smoke check passed for MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli revision 6f5cf0a2b59cabb106aca4c287eed12e357e90eb. No live Groq calls from Phase 4. Initial Ruff style findings corrected. Focused pytest: 3 passed. Full pytest after lazy cache wiring: 26 passed, 1 skipped (optional local HHEM fixture). Ruff passed. Mocked publication and lazy repair used PostgreSQL and real arithmetic verification. The fixture thresholds and synthetic claims are engineering inputs only.
- Pending independent calibration of tau_contra, RBI 2024/2025 ingestion and longitudinal experiments, production wiring and validation of all recovery paths. No Phase 4 paper metrics or research exit claim.

### RBI amendment corpus and VeriHealBench engineering milestone, 2026-12-13

- Archived the 2024 P2P clarification, 2025 Digital Lending Directions, and November 2025 P2P Directions in `data/raw/rbi/`. `data/rbi_amendments.json` records the issuing circular, source URL, PDF SHA-256, immutable page trace and its SHA-256. The 2024 official endpoint returned HTML and an initial mirror failed. The retained 2024 and Digital Lending PDFs are mirror copies. The 2025 P2P PDF is from RBI. The ingestion checks the circular on the title page and refuses to replace an existing artifact. Reprocessing returned 8, 24 and 24 pages in manifest order. Effective dates and authority relationships still need independent review before publishing a version to the research database.
- Phase 5 replay gives each condition the same seeded traffic over a fresh v1 cache. Static retains answers, Full Flush invalidates all, Embedding-Only compares cached embeddings to changed vectors using a separately locked cosine cutoff, and Global Re-verification checks every active response. Compare costs against Global Re-verification. The primary VeriHeal setting is Hybrid at K=20, fixed before held-out scoring. Sweep all Eager/Lazy/Hybrid combinations with K=10/20/50. Audit requests use an isolated fork after the measured traffic. Preserve failed attempts and verify completed trace hashes before exporting CSV, Markdown, PNG and PDF. No Phase 5 results are registered.
- Stale-answer scoring and missed invalidations require independently reviewed accepted and obsolete answer variants for each version. An unmatched answer cannot automatically be classified as stale. Report stale per request alongside stale per answered request, and distinguish exact-match accuracy from entailment. The production run requires seeded v1 state, the reviewed answer variants, locked B3 threshold, and a backend factory for isolated snapshots, evidence activation, measurement and real verified regeneration. The database publication adapter exercises Phase 4 soft invalidation and selective repair before any measurement. Offline fixtures are restricted to engineering verification.
- No live Groq requests from this milestone. The Phase 2 ledger enforces at most ten reservations in each rolling minute and the existing controller logged a daily quota pause followed by an hourly retry. Phase 3 reranking continued on CPU.
- E12 used the 2017 RBI snapshot SHA-256 `c4e0d6da3e22ea1ca8d1df6d8f17674772e60a6cfe1d024c1802693b0504150a`, split `calibration`, seed metadata 42, commit `6912e1cb9a3ac443e277c7677aca23d4d3a6dc66`, CPU Intel64 Family 6 Model 140 Stepping 1, GenuineIntel. Model `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb`. Each of the 32 calibration question IDs contributes one authored entailment, one authored contradiction and one neutral claim paired across topics. These labels are independent of DeBERTa, pending human review. Raw scores in `data/processed/phase4/E12/scores.jsonl`, lock in `data/processed/phase4/E12/lock.json`. No held-out question or live Groq request was used to choose the threshold.
- `python -m eval.verify_contradiction` reproduced `tau_contradict=0.83837890625`, balanced accuracy `0.921875`, TP=27, TN=64, FP=0, FN=5 across 96 calibration pairs. The rule requires contradiction to be the unique highest class and its score to reach the cutoff. Threshold search used balanced accuracy and the highest cutoff on ties. No claim about held-out amendment detection or deterministic override performance. The five missed positives remain in the raw trace.
- Verification history: initial Ruff import/style findings corrected. The first replay/export test passed. A later suite returned 2 failed, 28 passed after a new test incorrectly required already-repaired Eager and Hybrid claims to remain STALE. Corrected the assertion to require RETIRED for already-repaired claims, preserving both invalidation time and predecessor linkage. No production repair logic change.
- Final verification on the isolated PostgreSQL test database with local HHEM enabled and the Hub offline: `python -m pytest -q --tb=short` returned `31 passed in 168.77s`. Focused replay/plot checks returned `2 passed in 10.74s`. `python -m ruff check src scripts tests eval migrations` returned `All checks passed!`. Verified Git-staged bytes for all three PDFs and their page traces against the manifest. Fixture charts stay in pytest temporary output.

### Phase 5 calibration preparation, December 13

Prepared the blinded calibration worksheet in data/review/phase5_calibration with 32 question IDs and hashed amendment sources. All 32 draft calibration tags are STABLE. Draft tags were excluded from the worksheet. Independent reviewers must determine whether actual cached answers remain current at each update. A single label class cannot support balanced-accuracy calibration. Held-out questions were not opened for tuning.

Added the B3 cosine threshold selector using the same cosine calculation as replay, verified answer hashes, independent review rows, append-only run directories and checksummed score evidence. Production replay checks the selected threshold against its lock. No real B3 threshold or Phase 5 result is reported. Actual cached-answer snapshots, human review and backend wiring are pending. Engineering verification: ruff check src scripts eval tests migrations returned All checks passed; pytest -q tests/test_b3_calibration.py tests/test_verihealbench.py returned 3 passed. Phase 5 made zero live Groq calls.
- Added a read-only repeatable-read exporter for the real calibration cache, including gap IDs. The real preflight exited with Seed incomplete at rbi-01-1 and produced no partial snapshot. The B3 selector requires full calibration coverage per version and retains gap identities. Successfully exporting a fully seeded real v1 snapshot remains pending. The local offline rerank worker resumed from 88 results while live Phase 3 generation stays gated.

### RBI blind calibration review sheet

Added data/review/phase5_calibration/RBI_blind_review.xlsx with a dated amendment rubric, paragraph crosswalks, blank per-version verdicts, and source provenance. Cached-answer review and independent citations are pending. Count distinct reviewed calibration question IDs with a stale answer across either update, retaining per-version counts and unresolved gaps. For 0–3 stale IDs, pause and consult before any blind full-pool review and fixed-seed re-split. For 4–7, request a decision. For 8 or more with both classes and complete review/snapshot evidence, lock labels and run B3 on calibration only. No test access or threshold run in this task.

### E13 — Phase 3 instrumentation replay of RBI v1 (2026-12-14)

- Replay code commit: `f580c80aa724d846cf4c8949686b09f9dd9894d4`, committed at 08:39:50 IST before the replay began at 08:40:38 IST. The derived `claims.jsonl`, `seed.jsonl`, and `probe.jsonl` rows all carry this commit. The run log records `claims`, `seed`, `probe`, then `report`; the report wrote artifacts and returned nonzero because the acceptance gate was false.
- Dataset: RBI 2017 v1, manifest SHA-256 `c4e0d6da3e22ea1ca8d1df6d8f17674772e60a6cfe1d024c1802693b0504150a`; suite SHA-256 `7a709fa7f4e32b6e79ceda3c49987c0e87cd496bedf3b0bec25ab17863853512`; 32 calibration and 96 test queries; fixed grouping seed metadata 42. Probe encoder Qwen/Qwen3-Embedding-0.6B@`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, CPU Intel64 Family 6 Model 140 Stepping 1. Locked thresholds: `tau_cache=0.6469484567642212`, `tau_rerank=-2.146930694580078`, `tau_nli=0.30665290355682373`. No generator API was called by this replay; the query encoder and local PostgreSQL were used.
- Seed outcome changed from 58 to 60 cached responses: `rbi-04-2` and `rbi-04-4` now pass the U+2011 normalized continuous quote matcher. The six discontinuous-quote rows `rbi-06-2`, `rbi-08-3`, `rbi-14-3`, `rbi-17-1`, `rbi-19-2`, and `rbi-26-3` remain rejected as `Missing live source, quote or PDF location`.
- Calibration: cached exact replay 22/22; open-gap false hits 2/10. Test: cached exact replay 38/38; open-gap false hits 15/58. Across all splits, 60 cached, 68 open gaps, and 17 open-gap false hits. The 77 returned hits have cosine similarity scores from `0.6495597725067009` to `1.0`.
- Test exact-hit component latency in ms: `embed_ms` P50/P95 `1486.6269500000726` / `4968.61892000005`; `db_lookup_ms` `111.57490000005055` / `452.2342499998671`; nested `cte_ms` `8.348550000050636` / `37.9775100000188`; `total_ms` `1580.8056500001157` / `5205.920180000019`. Independent audit CTE P50/P95 `7.739399999991292` / `23.050889999888113`.
- Raw replay summary records `gate=false`; this is a negative result, not a completed acceptance gate. The saved `t3_cache_and_provenance.md` and CSV include component timing and split metrics but omit the cosine-score range and gate field; the score range is in `data/processed/phase3/replays/f580c80aa724d846cf4c8949686b09f9dd9894d4/probe.jsonl`, and the gate is in the sibling `summary.json`.
- Provenance: replay `summary.json` records input SHA-256 for `queries.jsonl` `3c2a843156562bd200fcf89b073d9beeeac2b199ae9f50e648dcf79ee61e2f59`, `rank.jsonl` `6dbe499dcee6dab7cf34b3e565be1dedc1f221d2c175b0966552b9d445aa29dc`, and `generate.jsonl` `fcb659d18304136649d700d9cff29bc64bffaf4e2e7da9686169f1b27e3cab8f`. No Phase 2 files or E11 generation rows were changed. Replay made zero API calls and incurred no new AiCredits spend.
- Top-level `paper_artifacts/tables/t3_cache_and_provenance.{csv,md}` were synchronized byte-for-byte with the commit-specific replay copies. Raw traces and replay summary remain under `data/processed/phase3/replays/f580c80aa724d846cf4c8949686b09f9dd9894d4/`.

### Phase 4/5 engineering components (December 14, 2026)

- Added `scripts/convert_blind_review.py` for strict XLSX/snapshot validation and calibration JSONL conversion. It requires both reviewed amendment versions for each cached answer, preserves the README citation field, validates answer hashes and embeddings, and skips the 10 open gaps. Clarified the exact workbook label and citation-entry convention in the review README.
- Added `src/veriheal/healing/aicredits_repair.py`, an async `generate(old.statement, docs)` callback using the pinned AiCredits adapter, one strict-output retry, local unprefixed Qwen claim embeddings, and cumulative token/cost accounting. No API call was made.
- Added `eval/phase5_backend.py` with a condition factory and local PostgreSQL tenant graph cloning, soft invalidation, DeBERTa-backed verification, publication/healing integration, lazy repair, and audit forks. Production model and threshold loading remain lazy/configured; integration tests inject mocks.
- Added `tests/test_phase5_components.py`. Final verification on the dedicated local `veriheal_phase3a_test` DB: `HF_HUB_OFFLINE=1 uv run pytest -q tests/test_phase4.py tests/test_phase5_components.py --tb=line` returned 14 passed in 78.74 seconds. `uv run ruff check --no-cache src scripts tests eval` returned `All checks passed!`.
- Run history: the first attempt used the default `veriheal` DB and skipped PostgreSQL cases; a second attempt used the test DB with fallback credentials and failed authentication (5 failed, 8 passed). The successful run used the existing local container credentials in process memory only; no credentials were printed or saved. These are engineering tests, not a registered paper experiment; no experiment metrics were produced.
- Frozen Phase 2 and Phase 3 artifacts were not modified. The review workbook was not edited during this task. No commit or push.
- Final populated-graph rerun history: the added tenant-clone integration test first exposed a self-referential document FK ordering error (1 failed, 13 passed). Cloning now inserts predecessor document versions first. Final command on the dedicated local test database returned 14 passed in 61.22 s. Ruff passed after the fix.
- Follow-up gap-recovery wiring: `Backend.ask()` now runs the existing open-gap recovery writer against active replacement chunks, uses the local HHEM claim gate for cache insertion, then refreshes the query/response mapping. The backend integration test mocks generation and both local verifiers. Its first run exposed missing optional torch in the base test environment, then a stale query/response map after recovery; the test now stubs only `torch.nn.Identity`, and the map is refreshed after a recovered gap. Final offline suite: 14 passed in 68.40 seconds. No live provider request.

### Baseline-error audit support follow-up (2026-12-14)

- Extended the review JSONL schema to retain exact `BASELINE_ERROR` verdicts as `stale: null`, `baseline_error: true`, and `exclude_from_b3: true`; B3 writes those rows to `exclusions.jsonl` and does not score them. The B3 lock records excluded query/pair counts and scored-pair precision, recall, and false-positive staleness rate. Added synthetic tests for audit retention and paired exclusion. Ruff passed; focused converter/exclusion tests returned 13 passed, 3 deselected; `tests/test_b3_calibration.py` returned 1 passed.
- No real review export or calibration was run. The on-disk workbook still has the old 2025 citations in K31/K33 and `STABLE` in H/J for `rbi-13-1`; an Excel user-input event prevented further workbook UI edits. The timestamped backup remains the earlier byte-identical copy and was not refreshed.
- Snapshot builder audit: no script currently produces B3 versioned snapshots. `scripts/ingest_amendments.py` stores raw RBI PDFs plus page-text JSONL only; `scripts/prepare_rbi.py` is the v1-only Docling `HybridChunker` pipeline, and `scripts/index_rbi.py` is the v1-only Qwen embedding/indexer. Raw v2/v3 PDFs and page text are present. The approved one-time Qwen download stalled at an incomplete weight size of 478306231 bytes and was interrupted; the exact revision still fails loading because `model.safetensors` is incomplete. No approved v2/v3 chunk-to-change crosswalk exists to define changed provision vectors.
- No experiment ID was registered because the workbook and v2/v3 changed-vector snapshots are not ready; no held-out test data, live API, threshold or metrics were accessed or produced.

### RBI review export gate (2026-12-14)

- Backed up the current annotated workbook before validation to a timestamped folder outside the worktree. The backup and worktree workbook SHA-256 values match: `eb0f97b766f2c5b7c84577ae6568562ccc5a0a202778110c20828a0be8e9b054`.
- Tightened `scripts/convert_blind_review.py` to accept only exact uppercase `STABLE` / `STALE` labels, matching the current task's strict export requirement. Focused converter tests passed: `uv run --no-sync pytest -q tests/test_phase5_components.py -k blind_review_converter -p no:cacheprovider --tb=line` (9 passed, 3 deselected). Ruff passed for the converter and component test file.
- Workbook audit found 32 matching query IDs (22 cached, 10 open gaps), all 22 cached answers match both Column G and the frozen snapshot SHA-256, all cached review cells H–L are populated, all verdicts are exact `STABLE` or `STALE`, and all review cells for open gaps are blank. No JSONL export or B3 calibration was run.
- Export is blocked pending reviewer correction: 2025 citation cells for `rbi-12-1` and `rbi-12-3` contain 2024 crosswalk/2017 evidence. `rbi-13-1` is a source/answer mismatch: its question and mapped 2017 paragraph 14(1) concern IT-driven operations, while the frozen answer and its citations concern the Fair Practices Code. No baseline-error field exists in the review/export/B3 schema, so the row's treatment must be decided before calibration.
- B3 is also blocked because `snapshots/` currently contains only the frozen v1 snapshot; versioned 2024 and 2025 calibration snapshots with `changed_vectors` and explicit open-gap rows are absent. A whole-file `tests/test_phase5_components.py` run returned 9 passed, 2 failed, 1 skipped; failures were in the AiCredits repair and PostgreSQL backend cases, not the converter tests. This is not a Phase 5 calibration result.

### Baseline-error audit support follow-up (2026-12-14)

- Extended the review JSONL schema to retain exact `BASELINE_ERROR` verdicts as `stale: null`, `baseline_error: true`, and `exclude_from_b3: true`; B3 writes those rows to `exclusions.jsonl` and does not score them. The B3 lock records excluded query/pair counts and scored-pair precision, recall, and false-positive staleness rate. Added synthetic tests for audit retention and paired exclusion. Ruff passed; focused converter/exclusion tests returned 13 passed, 3 deselected; `tests/test_b3_calibration.py` returned 1 passed.
- No real review export or calibration was run. The on-disk workbook still has the old 2025 citations in K31/K33 and `STABLE` in H/J for `rbi-13-1`; an Excel user-input event prevented further workbook UI edits. The timestamped backup remains the earlier byte-identical copy and was not refreshed.
- Snapshot builder audit: no script currently produces B3 versioned snapshots. `scripts/ingest_amendments.py` stores raw RBI PDFs plus page-text JSONL only; `scripts/prepare_rbi.py` is the v1-only Docling `HybridChunker` pipeline, and `scripts/index_rbi.py` is the v1-only Qwen embedding/indexer. Raw v2/v3 PDFs and page text are present, and the pinned Qwen model revision is cached locally, but no approved v2/v3 chunk-to-change crosswalk exists to define changed provision vectors. Do not use all pages of the 2025 consolidated Directions as changed vectors without documenting and validating that choice.
- No experiment ID was registered because the workbook and v2/v3 changed-vector snapshots are not ready; no held-out test data, live API, threshold or metrics were accessed or produced.

### Phase 5 reviewed calibration gate
Verified the workbook against the frozen f580c80 snapshot and exported review_rows.jsonl. Of 44 versioned audit rows, two for rbi-13-1 are BASELINE_ERROR. The 42 eligible pairs have zero stale queries in 2024 and one in 2025. The owner retained the 0-3 pause rule. No real B3 scoring or threshold selection. Use all document chunks for each update independently of labels.

### Phase 5 label-independent snapshot build (2026-12-14)

- Built `data/review/phase5_calibration/snapshots/f580c80_v2024_v2025.jsonl.gz` from the frozen f580c80 calibration snapshot plus every Docling `HybridChunker` chunk from the August 2024 circular and November 2025 consolidated RBI Directions. The update PDFs and their SHA-256 values are checked against `data/rbi_amendments.json`; the frozen v1 snapshot was not changed.
- Used the same pinned offline Qwen encoder as v1: `Qwen/Qwen3-Embedding-0.6B` revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, CPU, unprefixed document chunks, 512-token input guard, normalized 1024-dimensional vectors. Build output contains 17 v2 and 71 v3 changed-chunk vectors, with 22 cached calibration rows and 10 explicit `gap_id` rows per version (64 rows total). The gzip is 5,379,645 bytes, SHA-256 `2fe669013933b3188dcb3c0d9823418339d7cdcb099835e038169cc432d78b92`.
- `uv run --offline ruff check --no-cache scripts/prepare_rbi.py scripts/build_b3_snapshots.py` passed. `uv run --offline pytest -q tests/test_phase5_components.py -k blind_review_converter -p no:cacheprovider --tb=line` returned 12 passed, 5 deselected; `uv run --offline pytest -q tests/test_b3_calibration.py -p no:cacheprovider --tb=line` returned 2 passed. `uv` printed a sandbox warning that it could not acquire `.venv/.lock`; commands completed successfully using the existing environment and a temporary `UV_CACHE_DIR`.
- This is data preparation, not an evaluation experiment. No B3 similarities, scores, threshold, test-split content, or live API calls were run. Keep the 0–3 distinct-stale-query pause gate; current independently reviewed labels remain 0 stale for 2024 and 1 for 2025, so B3 calibration remains paused.
- The 10 open-gap mappings are in `data/review/phase5_calibration/open_gap_crosswalk.csv`; each maps to its 2017 source paragraph, and the 2024 crosswalk states no direct replacement in the circular. The file notes the related Annex provisions where relevant.

### RBI split and token-length audit (2026-12-14)

- Split provenance is incomplete: the repo has no RBI split-generation script or split manifest/seed. Commit `4f6f7bc` added the already-partitioned `data/rbi_calibration.jsonl` and `data/rbi_test.jsonl`; `scripts/index_rbi.py` only loads and validates them. Metadata is section/prefix-disjoint, not random. Seed `42` in the E10/E11 records is experiment metadata, not documented split provenance. Whether the grouping was deliberately chapter-based or manually assigned is unverified.
- Metadata-only query counts by RBI prefix and 2017 section:

| Prefix | 2017 section | Calibration | Test |
|---|---|---:|---:|
| rbi-01 | 4 | 4 | 0 |
| rbi-02 | 5(1) | 0 | 4 |
| rbi-03 | 5(2) | 4 | 0 |
| rbi-04 | 5(2) | 4 | 0 |
| rbi-05 | 6(1) | 0 | 4 |
| rbi-06 | 6(2) | 4 | 0 |
| rbi-07 | 6(1)(vi)-(x) | 0 | 4 |
| rbi-08 | 7 | 0 | 4 |
| rbi-09 | 9 | 0 | 4 |
| rbi-10 | 11(1)-(3) | 0 | 4 |
| rbi-11 | 12 | 4 | 0 |
| rbi-12 | 13 | 4 | 0 |
| rbi-13 | 14(1)-(3) | 4 | 0 |
| rbi-14 | 14(4)-(5) | 4 | 0 |

- Repo metadata confirms an earlier held-out test evaluation exists: E11/Phase 3 execution and replay artifacts are recorded under `data/processed/phase3/`, with a replay `summary.json` and published Phase 3 artifacts. No test answers, verdicts, or metrics were inspected for this audit.
- Using the pinned Qwen tokenizer at `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` on the exact contextualized chunk text (no query prefix; special tokens included), v2 had 0/17 chunks over 512 tokens, maximum 255; v3 had 0/71 over 512, maximum 250. The long-sequence warning during Docling parsing was for an intermediate parser input; the resulting Qwen chunk inputs are within the limit, so no additional sub-512 split is indicated.
- At the time of the split/token audit, no B3 scores or threshold had been computed. The subsequent calibration run and its results are recorded under E14 below; the supervised 0–3 gate remains active.

### E14 — B3 one-class null-FPR calibration (2026-12-14)

- Run: `uv run --offline python -m eval.b3_calibration calibrate --review data/review/phase5_calibration/review_rows.jsonl --snapshots data/review/phase5_calibration/snapshots/f580c80_v2024_v2025.jsonl.gz --out data/processed/phase5/E14_b3_null_fpr --experiment E14 --objective one_class_null_fpr --target-fpr 0.05` with `HF_HUB_OFFLINE=1`. The run read the 32-query calibration definition only. It used 42 reviewed versioned cached pairs, excluded 2 `BASELINE_ERROR` pairs, and retained the 20 open-gap version rows in coverage validation.
- Provenance: RBI 2017 v1 SHA-256 `c4e0d6da3e22ea1ca8d1df6d8f17674772e60a6cfe1d024c1802693b0504150a`; amendment snapshot SHA-256 `2fe669013933b3188dcb3c0d9823418339d7cdcb099835e038169cc432d78b92`; review SHA-256 `b79b36f2b8bbafe93cc9a667536d48dabcaaa76b15cc2c896f907d2979525c75`; code commit `af13e6ccc4c711a7190998c2a1f134c432530778`; score trace SHA-256 `578ae351d4c845ab703f26a3c729228f28d825a5e442ca0d280e6a1104e2db99`; lock SHA-256 `d87ab1299e0f32d2bc228b375bf42832bcf0e04fdce59b63cd1a6921ba602be4`.
- Calibration: Qwen/Qwen3-Embedding-0.6B@`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, CPU, seed 42, calibration split. One distinct stale query was recorded descriptively and not used for fitting. The fit used 41 `STABLE` scores. With `n=41`, target FPR `0.05`, `k=40`, the order statistic was `0.5969185460672755`; the tie-safe cutoff for the evaluator's `score >= b3_cosine` comparator is `b3_cosine=0.5969185460672756`.
- Stable score summary (linear-interpolated P95) and empirical FPR:

| Version | Stable pairs | Min | Median | P95 | Max | Empirical FPR |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | 21 | 0.2381005213740127 | 0.3385202264620694 | 0.4901619665803828 | 0.4921628189997747 | 0.0 |
| 2025 | 20 | 0.3895531872924669 | 0.5163055577438195 | 0.6039137397382208 | 0.7368224194861815 | 0.05 |

- Overall empirical calibration FPR was `0.024390243902439025` (1/41). The single stale pair's score was `0.5196247791639864`; `scores.jsonl` marks it `used_for_threshold=false` and `threshold_role=descriptive_only`. Lock validation through `eval.verihealbench.verify_b3_lock` passed. No held-out test split was accessed or run.
- Raw artifacts: `data/processed/phase5/E14_b3_null_fpr/{scores.jsonl,exclusions.jsonl,lock.json}`. No supervised F1 or balanced-accuracy threshold was fitted; the 0–3 gate remains the controlling rule for deciding whether to proceed to held-out evaluation.

### VeriHealBench API budget guard (engineering, 2026-12-15)

- Added `--max-api-calls` (default 0, so live generation is blocked unless explicitly capped) and `--dry-run` to `eval/verihealbench.py`. The global counter is persisted in each run's `api_call_summary.json` before each AiCredits HTTP attempt, spans conditions and audit forks, and aborts before an attempt would exceed the cap. Attempt traces retain the failed condition. No held-out workload was run and no live API call was made.
- The production AiCredits repair callback passes the guard down to each HTTP attempt, including its one permitted strict-JSON retry. This is an engineering guard, not an evaluation result.
- Verification: `.venv/Scripts/python.exe -m pytest -q tests/test_verihealbench.py --tb=short -p no:cacheprovider` returned 3 passed. Ruff was run on the modified runner, generation adapter, repair adapter and runner tests; see task handoff for the exact output.
- Diagnostic-only test rerun: the AiCredits repair test failed because `tiktoken` attempted to fetch the missing `o200k_base` encoding cache and network access was unavailable; its HTTP mock was never reached. The PostgreSQL test failed before connecting because `DATABASE_URL` was unset; the test accesses it before its intended skip guard. These are local setup/test-skip issues, not evidence of an API or database logic failure. No credentials were read or used.

### Phase 5 local test readiness (2026-12-15)

- `tiktoken` `o200k_base` is not cached at the active cache path. The exact default file path is `%TEMP%\data-gym-cache\fb374d419588a4632f3f557e76b4b70aebbca790`; set `TIKTOKEN_CACHE_DIR` to the containing cache directory. `DATA_GYM_CACHE_DIR` is the legacy alternative. No file was downloaded. The mocked AiCredits repair unit test now stubs only token counting so the HTTP transport test runs offline.
- The PostgreSQL test now skips cleanly if `DATABASE_URL` is absent. On this host it is absent, localhost:5432 refused TCP connections, and service-manager access was denied; migrations and database readiness therefore remain unverified. Targeted test result: 1 passed, 1 skipped; Ruff passed.
- No threshold/calibration artifacts were changed. No live AiCredits calls or held-out evaluation were performed.

### Phase 5 held-out review tooling (engineering, 2026-12-15)

- Added a blank test-gold workbook builder that reads only `query_id`, question, 2017 section, and page from RBI query metadata, and requires a separately supplied exact 2024/2025 paragraph crosswalk. No crosswalk file was present, so the real 96-row workbook was not generated and no test labels were reviewed.
- Added a strict converter for completed workbooks. It validates the 96-row schema, required answers/references/citations/reviewers, exact query-ID set against metadata, accepted/obsolete separation, and writes the harness `2024` / `2025` gold schema plus reviewed metadata hashes. Synthetic tests only; no RBI test labels were read.
- Structural verification: `.venv\Scripts\ruff.exe check --no-cache scripts/build_test_gold_review.py scripts/convert_test_gold.py tests/test_test_gold_tools.py` passed. `.venv\Scripts\python.exe -m pytest -q tests/test_test_gold_tools.py tests/test_verihealbench.py --tb=short -p no:cacheprovider` returned 18 passed. A `--dry-run` with a temporary synthetic gold stub validated the local workload structure: 13 conditions, 2 updates, 96 query IDs, and `requests_per_update=1`; it made zero API calls and wrote no evaluation traces.
- Runner call-path audit: per condition and update, the harness performs one traffic `ask` plus one audit `ask` for each workload ID, so the configured workload entails 2,522 `ask` executions across 13 conditions and two updates (26 traffic, 2,496 audit). `K` is passed to Phase 4 reverse retrieval during publication; it does not control the audit count. Each condition clones the same v1 tenant into a fresh tenant. Cache misses may invoke gap recovery or Lazy on-demand repair; Eager and Hybrid may also generate during publication repair. The exact HTTP attempt count is data-dependent and unmeasured, with the existing global API-call cap guarding actual attempts. No live API calls, threshold changes, test-answer inspection, or held-out evaluation occurred.

### Frozen threshold snapshots (2026-12-15)

- Added tracked per-threshold JSON snapshots and `paper_artifacts/locks/manifest.json`. Their values are copied from the Phase 2 calibration lock and the E10, E12, and E14 calibration locks; source-artifact SHA-256 values and calibration provenance are recorded. No ignored runtime lock was edited.
- The Phase 2 source `data/processed/phase2/thresholds.json` remains ignored/local-only and is absent from the feature worktree. Its source SHA-256 is recorded, along with the calibration split, objective, and component revisions. Its experiment ID, dataset digest, and seed were not present in that source file and are explicitly marked missing; do not claim complete Phase 2 threshold provenance until those fields are recovered from a verifiable artifact.

### Phase 5 deterministic v1 corpus seeder (engineering, 2026-12-15)

- Added `scripts/seed_phase5_v1.py`, which validates only the workload's 2017 base document/chunks, assigns stable UUIDv5 IDs, and idempotently inserts tenant/document/chunk/support-edge rows into an explicitly named local `veriheal_phase3_replay_<12 hex>` database. An existing mismatched tenant is rejected; no rows are overwritten or deleted.
- The workload contains 78 base chunks and no cached responses, claims, or knowledge gaps. The seeder therefore initializes the corpus only. It does not read Phase 3 answer traces, and it does not establish the baseline cache needed for a scientifically valid held-out run. Keep live Phase 5 evaluation blocked until the baseline cache is represented in a permitted, provenance-locked workload input.
- Verification: `ruff check --no-cache scripts/seed_phase5_v1.py tests/test_seed_phase5_v1.py` passed; `pytest -q tests/test_seed_phase5_v1.py --tb=short -p no:cacheprovider` returned 4 passed. `python -m scripts.seed_phase5_v1 --workload data/processed/phase5/test_run_646c76c/workload.json --dry-run` validated the 78-chunk payload without connecting to PostgreSQL. No live API calls or test answers/labels were accessed.

### Phase 5 blind test review materials (2026-12-15)

- Built a 96-query statutory crosswalk from permitted query metadata and local RBI source text. The crosswalk records 31 amended and 65 unchanged 2024 references, 96 mapped 2025 references, and 0 VERIFY_IN_REVIEW entries. Generated the blank review workbook with all judgment cells empty.
- Verification: Ruff passed for scripts/build_test_crosswalk.py and scripts/build_test_gold_review.py; pytest -q tests/test_test_gold_tools.py -p no:cacheprovider --tb=line returned 17 passed. No test answers, labels, predictions, or live API calls were used.


### Phase 5 blind statutory pointers, revision 2

The builder wrote 96 unique IDs to `data/review/phase5_test/test_crosswalk.jsonl`. For 2024 it resolved 79 references and flagged 17 for review. For 2025 it resolved 72 and flagged 24. These counts describe automated pointers only. Independent review starts in `RBI_test_gold_review_v2.xlsx`; the original workbook is preserved.
### Phase 4 PostgreSQL exit verification (2026-12-16)

On feature commit `1a6e750`, the dedicated local `veriheal_phase3a_test` database was verified at Alembic head `002` with pgvector `1.0.0`. The initial Windows connection was refused and a temporary relay attempt closed unexpectedly. Keeping Ubuntu WSL running restored localhost access. The final command `python -m pytest -q -rs -p no:cacheprovider --tb=line tests/test_phase4.py tests/test_phase5_components.py::test_postgres_backend_factory_isolates_tenant_and_implements_contract` returned **6 passed in 6.70s**, zero failures and zero skips. Generation was mocked throughout.

### Phase 5 frozen starting-cache export and preflight

The r50 and r100 exports have identical SHA-256 `fa2e2e6f8326a31c9a51cdac8cf4fc3f531627f0101be2b94d4622a1e3a67726`. Each covers 96 queries with 38 cached responses, 38 claims and 58 open gaps. No warm-up or live AiCredits calls were used. Both zero-cap preflights passed frozen artifacts, offline tokenizer, replay database revision and starting-cache validation. Both returned exit 1 for missing gold.json and reviewed_metadata.json; the budget dry-run remains pending. Two seed invocations against the isolated replay database ending in fa2e2e6f8326 failed with psycopg.InterfaceError on the Windows ProactorEventLoop. Database seed idempotency is unverified.

### Phase 5 Windows replay seed verification (2026-12-17)

With the Windows selector loop enabled, two consecutive seed CLI processes used the verified `preflight_r50/starting_cache.json` (SHA-256 `fa2e2e6f8326a31c9a51cdac8cf4fc3f531627f0101be2b94d4622a1e3a67726`) against `veriheal_phase3_replay_fa2e2e6f8326`. The first returned `seeded` and the second returned `already_seeded` after verifying existing rows. Both reported 78 chunks, 38 responses, 38 claims and 58 open gaps. Both benchmarks remain paused pending human-reviewed gold and metadata (0/192 filled). Zero live AiCredits calls.
