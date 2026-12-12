"""Select a three-way NLI operating point using only RBI v1 calibration IDs."""

import json
import platform
import time
from pathlib import Path

from filelock import FileLock

from scripts.index_rbi import locked, questions, revision
from scripts.prepare_rbi import OUT, SOURCE
from veriheal.experiments import Checkpoint, fingerprint, read_rows
from veriheal.healing.nli import MODEL, REV, Deberta


def run():
    root = Path("data/processed/phase4/E12")
    root.mkdir(parents=True, exist_ok=True)
    pairs = json.loads(Path("eval/rbi_contradiction_pairs.json").read_bytes())
    cal = {r["query_id"]: r for r in questions("calibration")}
    if len(pairs) != 32 or set(cal) != {p["query_id"] for p in pairs}:
        raise ValueError("Require all 32 calibration IDs exactly once")
    chunks = list(read_rows(OUT / "chunks.jsonl"))
    if fingerprint(chunks) != json.loads((OUT / "cache_lock.json").read_bytes())["chunks"]:
        raise ValueError("Source mismatch")
    cfg = {
        "experiment": "E12",
        "dataset": SOURCE["sha256"],
        "split": "calibration",
        "seed": 42,
        "revision": REV,
        "model": MODEL,
        "git_sha": revision(),
        "hardware": platform.processor(),
        "pairs": fingerprint(pairs),
    }
    with FileLock(str(root / "run.lock"), timeout=0):
        trace = Checkpoint(root / "scores.jsonl", cfg)
        model = Deberta(".cache/hub")
        for i, p in enumerate(pairs):
            chunk = chunks[p["chunk"]]
            if cal[p["query_id"]]["v1_page"] not in chunk["page_numbers"]:
                raise ValueError(p["query_id"])
            premise = chunk["raw_text"].splitlines()[p["line"]]
            contrasts = [
                ("entailment", p["entailed"]),
                ("contradiction", p["contradicted"]),
                ("neutral", pairs[(i + 16) % len(pairs)]["entailed"]),
            ]
            batch = [
                (p["query_id"] + "-" + label, label, h)
                for label, h in contrasts
                if p["query_id"] + "-" + label not in trace.done
            ]
            if not batch:
                continue
            t = time.perf_counter()
            scores = model.predict([(premise, h) for _, _, h in batch])
            ms = (time.perf_counter() - t) * 1000
            for (qid, label, h), s in zip(batch, scores, strict=True):
                trace.save(
                    {
                        "query_id": qid,
                        "premise": premise,
                        "hypothesis": h,
                        "label": label,
                        "scores": s,
                        "batch_inference_latency_ms": ms,
                        "rate_limit_backoff_ms": 0,
                    }
                )
        rows = list(trace.done.values())

        def objective(t):
            def predicts(r):
                s = r["scores"]
                return s["contradiction"] >= t and s["contradiction"] > max(
                    s["entailment"], s["neutral"]
                )

            return sum(
                sum(
                    predicts(r) == target for r in rows if (r["label"] == "contradiction") == target
                )
                / sum((r["label"] == "contradiction") == target for r in rows)
                for target in [True, False]
            ) / 2, t

        acc, t = max(objective(t) for t in [1.0, *[r["scores"]["contradiction"] for r in rows]])
        locked(
            root / "lock.json",
            dict(
                **cfg,
                tau_contradict=t,
                balanced_accuracy=acc,
                trace=fingerprint(rows),
                objective="balanced accuracy, highest threshold on ties, contradiction argmax",
            ),
        )
        print("Locked", t, flush=True)


if __name__ == "__main__":
    run()
