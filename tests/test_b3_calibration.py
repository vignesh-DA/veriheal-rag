import gzip
import json
import math
from hashlib import sha256

import pytest

from eval.b3_calibration import calibrate, select_null_fpr_threshold
from eval.verihealbench import verify_b3_lock
from scripts.index_rbi import questions


def test_calibration_lock_and_degenerate_labels(tmp_path):
    reviews = []
    snapshots = []
    for i, q in enumerate(questions("calibration")):
        common = {"query_id": q["query_id"], "split": "calibration", "version": "fixture"}
        reviews.append(
            {
                **common,
                "stale": bool(i % 2),
                "reviewer": "fixture",
                "citation": "fixture",
                "cached_answer_sha256": sha256(b"fixture").hexdigest(),
            }
        )
        snapshots.append(
            {
                **common,
                "answer": "fixture",
                "embedding": [1, 0],
                "changed_vectors": [[1, 0] if i % 2 else [0, 1]],
            }
        )

    def dump(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    review = dump("review", reviews)
    snapshot = dump("snapshot", snapshots)
    run = tmp_path / "run"
    calibrate(review, snapshot, run, "fixture")
    lock = run / "lock.json"
    meta = {
        "b3_lock": str(lock),
        "b3_lock_sha256": sha256(lock.read_bytes()).hexdigest(),
        "thresholds": {"b3_cosine": 1},
    }
    verify_b3_lock(meta)
    meta["thresholds"]["b3_cosine"] = 0
    with pytest.raises(ValueError, match="threshold"):
        verify_b3_lock(meta)
    for r in reviews:
        r["stale"] = False
    single = dump("single", reviews)
    fallback = tmp_path / "fallback"
    calibrate(single, snapshot, fallback, "fixture")
    fallback_lock = json.loads((fallback / "lock.json").read_text(encoding="utf-8"))
    assert fallback_lock["calibration_objective"] == "one_class_null_fpr"
    assert fallback_lock["distinct_stale_ids"] == 0
    assert fallback_lock["b3_cosine"] == math.nextafter(1.0, math.inf)
    fallback_lock_path = fallback / "lock.json"
    verify_b3_lock(
        {
            "b3_lock": str(fallback_lock_path),
            "b3_lock_sha256": sha256(fallback_lock_path.read_bytes()).hexdigest(),
            "thresholds": {"b3_cosine": fallback_lock["b3_cosine"]},
        }
    )
    with pytest.raises(ValueError, match="0-3 distinct-stale gate"):
        calibrate(single, snapshot, tmp_path / "failed", "fixture", objective="balanced_accuracy")
    assert not (tmp_path / "failed" / "lock.json").exists()


def test_b3_calibration_excludes_and_logs_baseline_error_pairs(tmp_path):
    reviews = []
    snapshots = []
    for i, q in enumerate(questions("calibration")):
        answer = f"Frozen answer {i}"
        digest = sha256(answer.encode()).hexdigest()
        for version in ("2024", "2025"):
            baseline = i == 0
            verdict = "BASELINE_ERROR" if baseline else ("STALE" if i % 2 else "STABLE")
            reviews.append(
                {
                    "query_id": q["query_id"], "split": "calibration", "version": version,
                    "cached_answer_sha256": digest, "verdict": verdict,
                    "stale": None if baseline else verdict == "STALE",
                    "baseline_error": baseline, "exclude_from_b3": baseline,
                    "reviewer": "fixture", "citation": "BASELINE_ERROR fixture note" if baseline else "fixture",
                }
            )
            snapshots.append(
                {
                    "query_id": q["query_id"], "split": "calibration", "version": version,
                    "status": "cached", "answer": answer, "embedding": [1.0, 0.0],
                    "changed_vectors": [[1.0, 0.0] if i % 2 else [0.0, 1.0]],
                }
            )

    def dump(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    run = tmp_path / "baseline-error-run"
    calibrate(dump("review.jsonl", reviews), dump("snapshots.jsonl", snapshots), run, "fixture")
    lock = json.loads((run / "lock.json").read_text(encoding="utf-8"))
    scored = [json.loads(line) for line in (run / "scores.jsonl").read_text(encoding="utf-8").splitlines()]
    excluded = [json.loads(line) for line in (run / "exclusions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lock["scored_pairs"] == 62
    assert lock["excluded_baseline_error_queries"] == [questions("calibration")[0]["query_id"]]
    assert lock["excluded_baseline_error_pairs"] == 2
    assert len(scored) == 62 and len(excluded) == 2
    assert all(r["query_id"] != questions("calibration")[0]["query_id"] for r in scored)
    assert all(r["reason"] == "BASELINE_ERROR" for r in excluded)
    assert "precision" in lock["classification_metrics"]
    assert "recall" in lock["classification_metrics"]
    assert "false_positive_staleness_rate" in lock["classification_metrics"]


def test_null_fpr_cutoff_uses_finite_sample_order_statistic_and_breaks_ties():
    scores = [0.1] * 39 + [0.8, 0.8]
    threshold, k, order_statistic, fpr = select_null_fpr_threshold(scores, 0.05)

    assert k == math.ceil((41 + 1) * (1 - 0.05)) == 40
    assert order_statistic == 0.8
    assert threshold == math.nextafter(0.8, math.inf)
    assert sum(score >= threshold for score in scores) == 0
    assert fpr == 0.0


def test_one_class_fallback_excludes_stale_score_and_verifies_lock(tmp_path):
    reviews = []
    snapshots = []
    calibration = questions("calibration")
    stable_scores = [0.1 + i * 0.02 for i in range(len(calibration) - 1)]
    for i, q in enumerate(calibration):
        stale = i == 0
        answer = f"Frozen answer {i}"
        digest = sha256(answer.encode()).hexdigest()
        score = 1.0 if stale else stable_scores[i - 1]
        reviews.append(
            {
                "query_id": q["query_id"],
                "split": "calibration",
                "version": "2025",
                "cached_answer_sha256": digest,
                "verdict": "STALE" if stale else "STABLE",
                "stale": stale,
                "reviewer": "fixture",
                "citation": "fixture evidence",
            }
        )
        snapshots.append(
            {
                "query_id": q["query_id"],
                "split": "calibration",
                "version": "2025",
                "status": "cached",
                "answer": answer,
                "embedding": [1.0, 0.0],
                "changed_vectors": [[score, math.sqrt(1 - score**2)]],
            }
        )

    def dump(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    review = dump("one-class-review.jsonl", reviews)
    snapshot = tmp_path / "one-class-snapshot.jsonl.gz"
    snapshot.write_bytes(
        gzip.compress("".join(json.dumps(row) + "\n" for row in snapshots).encode())
    )
    run = tmp_path / "one-class-run"
    calibrate(review, snapshot, run, "fixture", objective="one_class_null_fpr")

    lock_path = run / "lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    score_rows = [
        json.loads(line)
        for line in (run / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    stable = [row for row in score_rows if not row["stale"]]
    stale = [row for row in score_rows if row["stale"]]
    expected, k, order_statistic, expected_fpr = select_null_fpr_threshold(
        [row["score"] for row in stable], 0.05
    )

    assert lock["calibration_objective"] == "one_class_null_fpr"
    assert lock["target_fpr"] == 0.05
    assert lock["gate_fallback_reason"] == "distinct_stale_ids_in_0_to_3"
    assert lock["distinct_stale_ids"] == 1
    assert lock["stable_pairs_used_for_threshold"] == len(calibration) - 1
    assert lock["null_fpr_quantile_k"] == k
    assert lock["null_fpr_order_statistic"] == order_statistic
    assert lock["b3_cosine"] == expected
    assert lock["calibration_fpr"] == expected_fpr <= 0.05
    assert len(stale) == 1 and stale[0]["score"] == pytest.approx(1.0)
    assert stale[0]["used_for_threshold"] is False
    assert stale[0]["threshold_role"] == "descriptive_only"
    assert all(row["used_for_threshold"] for row in stable)

    verify_b3_lock(
        {
            "b3_lock": str(lock_path),
            "b3_lock_sha256": sha256(lock_path.read_bytes()).hexdigest(),
            "thresholds": {"b3_cosine": lock["b3_cosine"]},
        }
    )
