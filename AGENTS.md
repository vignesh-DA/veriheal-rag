# VeriHeal agent rules

Read `brain.md` before working. Keep commit messages short and natural.

## Results and metrics

- Report only exact measurements from scripts that save raw JSONL traces. Never invent, estimate, round up, illustrate, mock, or hardcode experiment results.
- Include the experiment ID, dataset version, split, seed, model ID, thresholds, and Git commit with every reported experiment result. Mark missing provenance explicitly and withhold the result from formal reporting until it can be verified.
- Log every run and retry, including failures. Preserve negative results and report when hybrid retrieval underperforms embedding-only retrieval.

## Data and leakage

- Use only the calibration split to select models, tune parameters, or set thresholds. Read the test split only for the locked evaluation.
- Keep synthetic-edit generation and judging independent. The system under evaluation may not generate its own ground-truth stale labels.
- Preserve raw PDFs and existing files under `data/`. Record SHA-256 hashes in the manifest. Save new runs to new paths and use append-only checkpoints for resumable runs.

## Scope and core logic

- Stay within the current task and phase. Verify the current phase's exit gate before starting the next phase. Keep workbench features on hold until the core experiment has results.
- Add no frameworks, libraries, or infrastructure without the user's request. This includes LangChain, Kubernetes, and PaperOrchestra. Refactor working code only when asked.
- Keep generation and grading separate. Verify arithmetic deterministically. Never use Python's `eval()`.
- Preserve chunks, claims, and edges. Stamp `invalid_at` to invalidate them. Tell the user before substituting a simpler reverse retrieval or triage method.
- Run the applicable tests and evaluation scripts before calling a task complete.

## Baselines and paper

- Preserve fair baselines. Use the name CacheSense only for a faithful reimplementation. Use CacheSense-style for a variant and document every difference.
- Open and read papers before citing them. Mark unchecked references `[UNVERIFIED]`. Document the related-work check before claiming novelty.
- Back paper claims with logged experiment IDs. Keep hypotheses and measured results in separate sections.
- Keep API keys, secrets, and credentials out of code, logs, and `brain.md`.

## Communication and handoff

- Ask the user when a material requirement is unclear. Report bugs and surprising numbers promptly. Show the commands run and their actual outputs when reporting verification.
- After every task or handoff, list **Changed**, **Tested**, and **Unverified**. Include known gaps under **Unverified**, even when the rest of the task is complete.

## Paper artifacts

Follow [the artifact protocol](paper_artifacts/PROTOCOL.md) at every phase gate. Register sequential experiment IDs in brain.md. Preserve full precision, distinguish inference from backoff, and verify each artifact against its raw traces. Record missing evidence explicitly.
