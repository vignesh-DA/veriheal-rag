"""Prepare a blinded RBI calibration worksheet and lock B3 on independently reviewed pairs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from eval.verihealbench import cosine
from scripts.index_rbi import questions, revision
from scripts.prepare_rbi import SOURCE
from veriheal.experiments import fingerprint, read_rows


def prepare(out):
    amendments = json.loads(Path("data/rbi_amendments.json").read_bytes())
    for doc in amendments:
        for field, digest in (("path", "sha256"), ("evidence", "evidence_sha256")):
            if hashlib.sha256(Path(doc[field]).read_bytes()).hexdigest() != doc[digest]:
                raise ValueError(f"Source mismatch for {doc['version']}")
    cal = questions("calibration")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "questions.csv").open("x", encoding="utf8", newline="") as stream:
        fields = ["query_id", "question", "section", "v1_page"]
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(cal)
    with (out / "sources.json").open("x") as stream:
        json.dump(
            {
                "split": "calibration",
                "questions_sha256": fingerprint(cal),
                "v1": SOURCE,
                "amendments": sorted(amendments, key=lambda d: d["issued"]),
            },
            stream,
            indent=2,
        )


def select_threshold(rows):
    positives = sum(r["stale"] for r in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        raise ValueError("Independent calibration requires both stale and non-stale answers")

    def objective(t):
        tp = sum(r["stale"] and r["score"] >= t for r in rows)
        tn = sum(not r["stale"] and r["score"] < t for r in rows)
        return (tp / positives + tn / negatives) / 2, t

    return max(objective(t) for t in {1.0, -1.0, *(r["score"] for r in rows)})


def calibrate(review, snapshots, out, experiment):
    # Snapshots come from the same initialized cache and change vectors as replay.
    # The reviewer supplies labels separately, without seeing similarity scores.
    ids = {q["query_id"] for q in questions("calibration")}
    labels = {}
    for r in read_rows(review):
        key = (r["version"], r["query_id"])
        if (
            r["split"] != "calibration"
            or key[1] not in ids
            or key in labels
            or type(r["stale"]) is not bool
            or not r["reviewer"]
            or not r["citation"]
            or not r["cached_answer_sha256"]
        ):
            raise ValueError("Invalid independently reviewed calibration pair")
        labels[key] = r
    rows = []
    seen = set()
    gaps = set()
    for r in read_rows(snapshots):
        key = (r["version"], r["query_id"])
        if r["split"] != "calibration" or key[1] not in ids or key in seen:
            raise ValueError("Calibration snapshots and reviewed pairs differ")
        seen.add(key)
        if r.get("status") == "gap":
            if not r.get("gap_id") or key in labels:
                raise ValueError("Invalid calibration gap")
            gaps.add(key)
            continue
        if key not in labels:
            raise ValueError("Missing independent answer review")
        if hashlib.sha256(r["answer"].encode()).hexdigest() != labels[key]["cached_answer_sha256"]:
            raise ValueError("Reviewed answer differs from cached answer")
        score = max(cosine(r["embedding"], v) for v in r["changed_vectors"])
        rows.append(
            {
                "version": key[0],
                "query_id": key[1],
                "stale": labels[key]["stale"],
                "score": score,
                "experiment": experiment,
            }
        )
    versions = {v for v, _ in seen}
    if (
        not versions
        or seen - gaps != set(labels)
        or seen != {(v, q) for v in versions for q in ids}
    ):
        raise ValueError("Incomplete calibration coverage")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "scores.jsonl").open("x") as stream:
        for r in rows:
            stream.write(json.dumps(r) + "\n")
    accuracy, threshold = select_threshold(rows)
    seed = json.loads(Path("data/processed/phase3/seed_config.json").read_bytes())["cache"]
    lock = {
        "experiment": experiment,
        "split": "calibration",
        "model": seed["model"],
        "revision": seed["revision"],
        "hardware": seed["hardware"],
        "seed": seed["seed"],
        "dataset": seed["dataset"],
        "amendments_sha256": hashlib.sha256(
            Path("data/rbi_amendments.json").read_bytes()
        ).hexdigest(),
        "git_sha": revision(),
        "trace": fingerprint(rows),
        "gaps": sorted(gaps),
        "review_sha256": hashlib.sha256(review.read_bytes()).hexdigest(),
        "snapshots_sha256": hashlib.sha256(snapshots.read_bytes()).hexdigest(),
        "balanced_accuracy": accuracy,
        "b3_cosine": threshold,
        "objective": "balanced accuracy, highest threshold on ties",
    }
    with (out / "lock.json").open("x") as stream:
        json.dump(lock, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="task", required=True)
    subs.add_parser("prepare").add_argument("--out", type=Path, required=True)
    p = subs.add_parser("calibrate")
    for field in ("review", "snapshots", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--experiment", required=True)
    args = parser.parse_args()
    if args.task == "prepare":
        prepare(args.out)
    else:
        calibrate(args.review, args.snapshots, args.out, args.experiment)
