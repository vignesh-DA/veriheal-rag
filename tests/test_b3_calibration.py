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
