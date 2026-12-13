# RBI calibration review

Use questions.csv and the dated documents listed in sources.json. The 2017 PDF is the starting snapshot. Check issue dates, effective dates, authority, and cross-references before deciding which later evidence applies. Reviewers should have access to the cached answer and source evidence for that version. Hide retrieval scores, system decisions, and draft change tags during review.

For each pre-update cached answer, independently record one JSONL row with query_id, split (calibration), version, cached_answer_sha256 (SHA-256 of the UTF-8 answer), stale (boolean), reviewer, and citation (document version, page and supporting text). Retain disagreements and resolve them before calibration. A missing answer requires separate gap evaluation.

The matching snapshot JSONL provides query_id, split, version, answer, embedding (the same cached-record representation used in B3), and changed_vectors (the same normalized Qwen vectors used in replay). Save real snapshot exports and review rows to new paths. Register an experiment ID before the first real calibration run.

Run python -m eval.b3_calibration calibrate --review REVIEW --snapshots SNAPSHOTS --experiment EXPERIMENT --out NEW_RUN_DIRECTORY. The runner requires both label classes, writes the raw cosine scores, and selects the highest threshold among ties in balanced accuracy. The replay metadata takes the resulting b3_lock path and b3_lock_sha256. Preserve the scores.jsonl file alongside the lock.

After v1 seeding completes, run python -m eval.export_calibration_cache --out NEW_SNAPSHOT.jsonl with DATABASE_URL set to the isolated veriheal_phase3 database. It reads a repeatable snapshot of the 32 calibration questions and preserves both cached answers and gaps. For each update version, carry gap rows into the snapshot inputs with their gap_id and omit them from the answer review rows.
