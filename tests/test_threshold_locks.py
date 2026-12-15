"""Integrity checks for the tracked frozen threshold snapshots."""

import hashlib
import json
import re
from pathlib import Path

LOCK_DIR = Path(__file__).parents[1] / "paper_artifacts" / "locks"
EXPECTED = {
    "tau_rerank": -2.146930694580078,
    "tau_nli": 0.30665290355682373,
    "tau_cache": 0.6469484567642212,
    "tau_contradict": 0.83837890625,
    "b3_cosine": 0.5969185460672756,
}


def test_frozen_threshold_snapshots_keep_values_and_hash_manifest():
    manifest = json.loads((LOCK_DIR / "manifest.json").read_bytes())
    assert manifest["status"] == "frozen"
    assert set(manifest["threshold_files"]) == {f"{key}.json" for key in EXPECTED}

    for name, expected in EXPECTED.items():
        path = LOCK_DIR / f"{name}.json"
        payload = path.read_bytes()
        lock = json.loads(payload)
        assert lock["threshold"] == name
        assert lock["value"] == expected
        assert lock["split"] == "calibration"
        assert re.fullmatch(r"[0-9a-f]{64}", lock["source_artifact_sha256"])
        assert manifest["threshold_files"][path.name] == hashlib.sha256(payload).hexdigest()


def test_phase2_missing_provenance_is_explicit():
    manifest = json.loads((LOCK_DIR / "manifest.json").read_bytes())
    assert manifest["phase2_threshold_source_present_in_feature_worktree"] is False
    for name in ("tau_rerank", "tau_nli"):
        lock = json.loads((LOCK_DIR / f"{name}.json").read_bytes())
        assert lock["provenance_complete"] is False
        assert set(lock["missing_provenance"]) == {"experiment_id", "dataset_sha256", "seed"}
