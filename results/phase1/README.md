# Phase 1 research results

FinanceBench revision `cc39aeb4afdf33909ee1412188bf89035950c2eb`, seed 42. [Document hashes and locked splits](../../data/corpus_manifest.json) / [Experiment code](https://github.com/vignesh-DA/veriheal-rag/tree/b18099ba4b29d4eed4a80531e9c36bcc6924724d)

## Embedding selection

Calibration only. No reranking or NLI thresholds. Recall measures the fraction of gold evidence pages recovered per question, averaged across questions. Latency includes query encoding and retrieval. [Saved model selection](../../data/processed/embedding.json)

| ID | Model | Questions | Recall@5 | Recall@20 | nDCG@10 | Mean ms |
|---|---|---:|---:|---:|---:|---:|
| E1 | [BAAI/bge-m3](../../data/processed/traces/bge-m3_calibration.jsonl) | 11 | 0.18181818181818182 | 0.45454545454545453 | 0.11256438552814622 | 139.8648862727069 |
| E2 | [Qwen/Qwen3-Embedding-0.6B](../../data/processed/traces/Qwen3-Embedding-0.6B_calibration.jsonl) | 11 | 0.45454545454545453 | 0.45454545454545453 | 0.16566949732910838 | 66.70145800006304 |

- E1 revision `5617a9f61b028005a4858fdac845db406aefb181`, run `13a147c62f73c459c666ba54f3b6c1da48eb1677f4f92f738a689da0b757b209`
- E2 revision `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`, run `908eef462cd7521243ed7274cfdb0322367cd60908cedb2f2966cbd1530f3a1d`

## E3 / Naive RAG on locked test questions

Run `8afe7029303212eaaba4012903b7f25650e2a1c274d09cf9cab4d381fdc56fb8`. Generator `openai/gpt-oss-120b` at temperature 0 with the E2 embedding model. No reranking gate. Verifier `vectara/hallucination_evaluation_model@de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8` with cutoff 0.5.

[Raw predictions](phase1_predictions.jsonl) / [Scored trace](../../data/processed/traces/phase1_naive_test.jsonl) / [Saved aggregates](../../data/processed/traces/phase1_naive_test.metrics.json)

| Measure | Value |
|---|---:|
| Questions answered | 16 / 33 |
| Abstentions | 17 |
| Claims flagged unsupported | 16 / 17 |
| Unsupported claim rate (%) | 94.11764705882354 |
| Citations with a gold document and page match | 15 / 25 |
| Citation precision | 0.6 |
| P95 latency (ms) | 64727.06084000055 |
| Abstention F1 | Undefined, all questions answerable |

The unsupported rate measures verifier decisions. It cannot establish the frequency of factual errors. P95 includes retrieval and successful generation. Explicit pacing and retry waits were outside the timer and were never recorded. Phase 1 used a manual query instruction. Use the matched query prompt baseline for Phase 2 comparisons.

## Manual review of E3

The locked trace has 33 questions, 17 abstentions and 16 answered questions. Lockheed contributed two claims. HHEM accepted Amcor packaging (01148) and rejected 16 of 17 claims. The following is a manual primary classification against the cited excerpts. A thresholded score cannot establish its own cause.

| Primary finding | Count | FinanceBench IDs and evidence |
|---|---:|---|
| Extrinsic scope error | 2 | 02987 uses Activision segment revenue as consolidated revenue. 00460 uses Best Buy domestic-format counts for the whole chain. Both calculations are internally consistent with the wrong operands. |
| Numerical derivation or unit conversion | 9 | 00684 margins from gross profit and sales, 05718 millions to billions, 04254 EBITDA sum, 03473 ROA from income and balance sheet totals, 10136 retention from dividend and EPS, 00669 changes in sales and cost, 00711 inventory turnover, 03718 claim 2 CAGR, 04302 three-year average. A derivation label identifies the operation, without certifying the answer. In particular 00669 describes the accounting movement and omits the gold answer’s business drivers. |
| Compound summary or interpretive scope | 3 | 01936 combines liability composition, classification and timing and omits the requested employee share. 00956 combines four figures and a growth judgment. 02049 generalizes a VaR change to overall risk. |
| Direct table reading | 2 | 01346 cites a flattened row explicitly labeled 20% change, with an ambiguous prior-year cell. 03718 claim 1 exactly matches both sales totals. |
| Demonstrable scorer truncation | 0 | The pinned HHEM predict implementation tokenizes the formatted pair with padding and no truncation. Retrieval chunk boundaries can remove context upstream. |

[SHA-256 manifest](SHA256SUMS) covers the result files and corpus manifest with line endings normalized to LF. Paths are relative to the repository root.
