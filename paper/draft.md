# VeriHeal: evidence verification and selective repair for versioned answers

## Problem setup

A cached financial or regulatory answer can accurately quote an earlier document and still be wrong after an amendment. We study two separate questions. Can a system support the original answer from the passages available at generation time? After publication of a new version, can it identify and repair affected answers while retaining valid ones? Static verification alone cannot establish the second result.

## System architecture

VeriHeal stores document versions, chunks, atomic claims and responses in PostgreSQL. Evidence edges identify the passages supporting each claim. The static pipeline retrieves by dense and lexical search, fuses candidates, reranks and gates generation. A verifier checks continuous quotations, validates arithmetic with verbatim operands and Decimal arithmetic, and scores textual entailment locally. Version fencing and soft invalidation preserve the evidence behind earlier responses. The update path combines explicit dependencies, reverse retrieval and contradiction triage. [Architecture decisions](../docs/ADR.md)

## Methodology

FinanceBench provides the embedding comparison and a claim-level baseline error audit. The static FinanceBench/CUAD ablation compares naive retrieval, hybrid retrieval with reranking, an abstention gate, and claim verification. The primary denominator includes strict-schema failures; a sensitivity analysis uses only paired valid generations. RBI cache replay distinguishes exact replay of seeded answers from false hits on open gaps. Lookup latency and total latency measure different operations. Threshold selection uses calibration data. The planned longitudinal evaluation separates simulated traffic from a forked audit and requires independently reviewed versioned gold. [Frozen experiment index](../experimental_log.md)

## Frozen empirical results

- **T1, E1/E2.** On the FinanceBench calibration split, BAAI/bge-m3 and Qwen/Qwen3-Embedding-0.6B both attained Recall@20 of 0.45454545454545453. Their Recall@5 values were 0.18181818181818182 and 0.45454545454545453, respectively. These are retrieval measurements with no generation or abstention threshold. Dataset revision `cc39aeb4afdf33909ee1412188bf89035950c2eb`, seed 42, code `b18099ba4b29d4eed4a80531e9c36bcc6924724d`. The archive identifies both exact model revisions and raw traces. [T1](../paper_artifacts/tables/t1_embedding_calibration.csv) · [Run provenance](../results/phase1/README.md)
- **T1b, E3.** The audit classified 9 flagged claims as numerical derivations or unit conversions, 3 as compound summaries or interpretive scope, 2 as direct table readings and 2 as extrinsic scope errors. Demonstrable truncation accounted for 0. These are counts of flagged claims. The audit used the locked FinanceBench test split, the Phase 1 dataset revision and seed above, Qwen retrieval, `openai/gpt-oss-120b`, and HHEM at 0.5 without reranking. The archive links the scored trace; the diagnostic's separate execution commit is unverified. [T1b](../paper_artifacts/tables/t1b_phase1_error_audit.csv) · [E3 record](../results/phase1/README.md)
- **T2, E6–E9.** In the frozen full-denominator table, hybrid retrieval improved decision accuracy over naive retrieval while reducing coverage. Adding verification reduced unsupported answers and further reduced coverage and decision accuracy. The paper must report this trade-off alongside the paired sensitivity analysis. The freeze is `df2ac2e`. The Phase 2 threshold snapshots flag missing original provenance fields; withhold formal numerical claims that require them until reconciled. [T2](../paper_artifacts/tables/t2_ablation_static.csv) · [Locks](../paper_artifacts/locks/manifest.json)
- **T3, E10/E11/E13.** The RBI v1 replay missed its acceptance gate. Correct cache replay on seeded entries did not prevent open-gap false hits. Preserve this negative result in the paper and keep the instrumented replay at `f580c80` as the reference. No new held-out evaluation was performed for this draft. [T3](../paper_artifacts/tables/t3_cache_and_provenance.md)

## Longitudinal results

| Output | Status |
|---|---|
| T4 update detection and repair | PENDING_PHASE5_RUN |
| T5 system comparison | PENDING_PHASE5_RUN |
| T5b repair policies | PENDING_PHASE5_RUN |
| Top-K sensitivity | PENDING_PHASE5_RUN |
| Error-propagation audit | PENDING_PHASE5_RUN |

Populate these entries from the capped run's trace hashes, manifest and generated report after independent review. No longitudinal performance claim is made here.
