"""Validate the E12 lock and its recorded calibration scores without loading a model."""

import json
from pathlib import Path

from eval.calibrate_contradiction import MODEL, REV
from scripts.index_rbi import questions
from scripts.prepare_rbi import SOURCE
from veriheal.experiments import fingerprint, read_rows


def verify():
    root = Path("data/processed/phase4/E12")
    lock = json.loads((root / "lock.json").read_bytes())
    rows = list(read_rows(root / "scores.jsonl"))
    pairs = json.loads(Path("eval/rbi_contradiction_pairs.json").read_bytes())
    ids = {q["query_id"] for q in questions("calibration")}
    labels = {"entailment", "neutral", "contradiction"}
    expected = {q + "-" + label for q in ids for label in labels}
    if (
        len(ids) != 32
        or len(rows) != len(expected)
        or {r["query_id"] for r in rows} != expected
        or fingerprint(rows) != lock["trace"]
        or fingerprint(pairs) != lock["pairs"]
        or lock["model"] != MODEL
        or lock["revision"] != REV
        or lock["dataset"] != SOURCE["sha256"]
        or lock["split"] != "calibration"
    ):
        raise ValueError("Contradiction lock provenance mismatch")
    config = {
        k: lock[k]
        for k in (
            "experiment",
            "dataset",
            "split",
            "seed",
            "model",
            "revision",
            "git_sha",
            "hardware",
            "pairs",
        )
    }
    if {r["run_id"] for r in rows} != {fingerprint(config)}:
        raise ValueError("Score provenance mismatch")

    def counts(tau):
        tp = tn = fp = fn = 0
        for r in rows:
            s = r["scores"]
            pred = s["contradiction"] >= tau and s["contradiction"] > max(
                s["neutral"], s["entailment"]
            )
            target = r["label"] == "contradiction"
            tp += int(pred and target)
            tn += int(not pred and not target)
            fp += int(pred and not target)
            fn += int(not pred and target)
        return tp, tn, fp, fn

    def objective(tau):
        tp, tn, fp, fn = counts(tau)
        return (tp / (tp + fn) + tn / (tn + fp)) / 2, tau

    best = max(objective(t) for t in {1.0, *[r["scores"]["contradiction"] for r in rows]})
    if best != (lock["balanced_accuracy"], lock["tau_contradict"]):
        raise ValueError("Threshold cannot be reproduced")
    print(json.dumps({**lock, "counts_tp_tn_fp_fn": counts(best[1]), "rows": len(rows)}))
    return lock


if __name__ == "__main__":
    verify()
