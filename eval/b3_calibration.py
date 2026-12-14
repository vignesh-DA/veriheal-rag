"""Prepare a blinded RBI calibration worksheet and lock B3 on independently reviewed pairs."""

import argparse
import csv
import gzip
import hashlib
import json
import math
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


def select_null_fpr_threshold(stable_scores, alpha):
    """Select a tie-safe cutoff for verihealbench's score >= threshold comparator."""
    if not 0 < alpha < 1:
        raise ValueError("target_fpr must be between 0 and 1")
    scores = sorted(float(score) for score in stable_scores)
    if not scores or any(not math.isfinite(score) for score in scores):
        raise ValueError("One-class calibration requires finite STABLE scores")
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    order_statistic = scores[min(k, n) - 1]
    # Exclude ties at the conformal quantile while retaining the evaluator's >= rule.
    threshold = math.nextafter(order_statistic, math.inf)
    fpr = sum(score >= threshold for score in scores) / n
    if fpr > alpha:
        raise RuntimeError("Tie-safe one-class cutoff exceeded target FPR")
    return threshold, k, order_statistic, fpr


def _read_snapshot_rows(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf8") as stream:
            yield from (json.loads(line) for line in stream)
    else:
        yield from read_rows(path)


def _score_summary(scores):
    values = sorted(float(score) for score in scores)
    if not values:
        raise ValueError("Cannot summarize an empty score list")
    position = 0.95 * (len(values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    p95 = values[lower] + (values[upper] - values[lower]) * (position - lower)
    middle = len(values) // 2
    median = values[middle] if len(values) % 2 else (values[middle - 1] + values[middle]) / 2
    return {"min": values[0], "median": median, "p95_linear": p95, "max": values[-1]}


def classification_metrics(rows, threshold):
    tp = sum(bool(r["stale"]) and r["score"] >= threshold for r in rows)
    fp = sum(not r["stale"] and r["score"] >= threshold for r in rows)
    tn = sum(not r["stale"] and r["score"] < threshold for r in rows)
    fn = sum(bool(r["stale"]) and r["score"] < threshold for r in rows)
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "false_positive_staleness_rate": fp / (fp + tn) if fp + tn else None,
    }


def calibrate(review, snapshots, out, experiment, objective="auto", target_fpr=0.05):
    # Snapshots come from the same initialized cache and change vectors as replay.
    # The reviewer supplies labels separately, without seeing similarity scores.
    ids = {q["query_id"] for q in questions("calibration")}
    labels = {}
    for r in read_rows(review):
        key = (r["version"], r["query_id"])
        baseline_error = r.get("baseline_error", False)
        excluded = r.get("exclude_from_b3", False)
        if type(baseline_error) is not bool or type(excluded) is not bool:
            raise ValueError("Invalid baseline-error exclusion flags")
        if (
            r["split"] != "calibration"
            or key[1] not in ids
            or key in labels
            or not r["reviewer"]
            or not r["citation"]
            or not r["cached_answer_sha256"]
            or (baseline_error != excluded)
            or (baseline_error and (r.get("verdict") != "BASELINE_ERROR" or r["stale"] is not None))
            or (not baseline_error and (r.get("verdict") not in (None, "STABLE", "STALE") or type(r["stale"]) is not bool))
        ):
            raise ValueError("Invalid independently reviewed calibration pair")
        labels[key] = r
    baseline_state = {}
    for (version, query_id), row in labels.items():
        baseline_state.setdefault(query_id, set()).add(row.get("exclude_from_b3", False))
    if any(len(states) != 1 for states in baseline_state.values()):
        raise ValueError("A baseline-error query must be excluded in every reviewed version")
    rows = []
    exclusions = []
    seen = set()
    gaps = set()
    for r in _read_snapshot_rows(snapshots):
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
        if labels[key].get("exclude_from_b3", False):
            exclusions.append(
                {
                    "version": key[0],
                    "query_id": key[1],
                    "reason": "BASELINE_ERROR",
                    "review": labels[key],
                    "experiment": experiment,
                }
            )
            continue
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

    stale_ids = {r["query_id"] for r in rows if r["stale"]}
    if objective not in {"auto", "balanced_accuracy", "one_class_null_fpr"}:
        raise ValueError(f"Unknown calibration objective: {objective}")
    if len(stale_ids) <= 3:
        if objective == "balanced_accuracy":
            raise ValueError("The 0-3 distinct-stale gate requires one_class_null_fpr")
        active_objective = "one_class_null_fpr"
    else:
        if objective == "one_class_null_fpr":
            raise ValueError("Four or more distinct stale IDs use balanced_accuracy")
        active_objective = "balanced_accuracy"

    stable_rows = [r for r in rows if not r["stale"]]
    if active_objective == "one_class_null_fpr":
        threshold, quantile_k, order_statistic, calibration_fpr = select_null_fpr_threshold(
            [r["score"] for r in stable_rows], target_fpr
        )
        accuracy = None
        metrics = None
        per_version_metrics = None
        calibration_fpr_by_version = {
            version: sum(
                r["score"] >= threshold for r in stable_rows if r["version"] == version
            ) / sum(r["version"] == version for r in stable_rows)
            for version in sorted({r["version"] for r in stable_rows})
        }
        stable_score_summary_by_version = {
            version: _score_summary(
                r["score"] for r in stable_rows if r["version"] == version
            )
            for version in sorted({r["version"] for r in stable_rows})
        }
    else:
        accuracy, threshold = select_threshold(rows)
        metrics = classification_metrics(rows, threshold)
        per_version_metrics = {
            version: classification_metrics([r for r in rows if r["version"] == version], threshold)
            for version in sorted({r["version"] for r in rows})
        }
        calibration_fpr = None
        calibration_fpr_by_version = None
        stable_score_summary_by_version = None
        quantile_k = None
        order_statistic = None

    for row in rows:
        row["used_for_threshold"] = active_objective == "balanced_accuracy" or not row["stale"]
        row["threshold_role"] = (
            "descriptive_only" if row["stale"] and active_objective == "one_class_null_fpr"
            else "threshold_fit"
        )

    out.mkdir(parents=True, exist_ok=False)
    with (out / "scores.jsonl").open("x") as stream:
        for r in rows:
            stream.write(json.dumps(r) + "\n")
    with (out / "exclusions.jsonl").open("x") as stream:
        for r in exclusions:
            stream.write(json.dumps(r) + "\n")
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
        "scored_pairs": len(rows),
        "excluded_baseline_error_queries": sorted({r["query_id"] for r in exclusions}),
        "excluded_baseline_error_pairs": len(exclusions),
        "classification_metrics": metrics,
        "classification_metrics_by_version": per_version_metrics,
        "calibration_fpr": calibration_fpr,
        "calibration_fpr_by_version": calibration_fpr_by_version,
        "stable_score_summary_by_version": stable_score_summary_by_version,
        "calibration_objective": active_objective,
        "target_fpr": target_fpr if active_objective == "one_class_null_fpr" else None,
        "gate_fallback_reason": (
            "distinct_stale_ids_in_0_to_3" if active_objective == "one_class_null_fpr" else None
        ),
        "distinct_stale_ids": len(stale_ids),
        "stable_pairs_used_for_threshold": len(stable_rows),
        "null_fpr_quantile_k": quantile_k,
        "null_fpr_order_statistic": order_statistic,
        "review_sha256": hashlib.sha256(review.read_bytes()).hexdigest(),
        "snapshots_sha256": hashlib.sha256(snapshots.read_bytes()).hexdigest(),
        "balanced_accuracy": accuracy,
        "b3_cosine": threshold,
        "objective": (
            "finite-sample null-FPR quantile from STABLE scores; tie-safe >= comparator"
            if active_objective == "one_class_null_fpr"
            else "balanced accuracy, highest threshold on ties"
        ),
    }
    with (out / "lock.json").open("x") as stream:
        json.dump(lock, stream, indent=2)
    print(
        f"scored_pairs={len(rows)} excluded_baseline_error_queries="
        f"{len(lock['excluded_baseline_error_queries'])} "
        f"excluded_baseline_error_pairs={len(exclusions)} "
        f"objective={active_objective} balanced_accuracy={accuracy!r} "
        f"calibration_fpr={calibration_fpr!r} b3_cosine={threshold!r}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    subs = parser.add_subparsers(dest="task", required=True)
    subs.add_parser("prepare").add_argument("--out", type=Path, required=True)
    p = subs.add_parser("calibrate")
    for field in ("review", "snapshots", "out"):
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--experiment", required=True)
    p.add_argument(
        "--objective",
        choices=("auto", "balanced_accuracy", "one_class_null_fpr"),
        default="auto",
    )
    p.add_argument("--target-fpr", type=float, default=0.05)
    args = parser.parse_args()
    if args.task == "prepare":
        prepare(args.out)
    else:
        calibrate(
            args.review,
            args.snapshots,
            args.out,
            args.experiment,
            objective=args.objective,
            target_fpr=args.target_fpr,
        )
