import json
from hashlib import sha256

import pytest

from eval.b3_calibration import calibrate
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
    with pytest.raises(ValueError, match="both stale"):
        calibrate(dump("single", reviews), snapshot, tmp_path / "failed", "fixture")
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
