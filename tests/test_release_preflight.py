import json
import shutil

import pytest

from scripts import phase5_preflight as flight
from scripts import verify_release_artifacts as release


def test_artifact_tamper_detected(tmp_path):
    src = release.ROOT / "paper_artifacts"
    for folder in ("locks", "tables", "figures"):
        shutil.copytree(src / folder, tmp_path / "paper_artifacts" / folder)
    release.verify_files(tmp_path)
    (tmp_path / "paper_artifacts/locks/tau_cache.json").write_text("{}")
    with pytest.raises(ValueError, match="Digest mismatch"):
        release.verify_files(tmp_path)


def test_offline_tokenizer_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="Missing or invalid"):
        release.verify_tokenizer()
    assert not list(tmp_path.iterdir())


def test_preflight_missing_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(flight, "check_database", lambda: None)
    monkeypatch.setattr(flight, "verify_tokenizer", lambda: None)
    assert not flight.preflight(tmp_path, 0)
    assert not list(tmp_path.iterdir())


def test_preflight_invokes_only_dry_runs(tmp_path, monkeypatch):
    for name in ("workload.json", "reviewed_metadata.json", "gold.json"):
        (tmp_path / name).write_text("{}")

    async def validate(path, *, starting_cache, dry_run):
        assert dry_run and starting_cache == tmp_path / "starting_cache.json"

    calls = []
    monkeypatch.setattr(flight, "validate_seed", validate)
    monkeypatch.setattr(flight, "check_review", lambda *args: None)
    monkeypatch.setattr(flight, "check_database", lambda: None)
    monkeypatch.setattr(flight, "verify_tokenizer", lambda: None)
    monkeypatch.setattr(flight.subprocess, "run", lambda args, **kwargs: calls.append(args))
    assert flight.preflight(tmp_path, 10)
    assert len(calls) == 1 and "--dry-run" in calls[0] and "10" in calls[0]


def test_review_hash_mismatch(tmp_path):
    gold = tmp_path / "gold.json"
    meta = tmp_path / "metadata.json"
    gold.write_text("{}")
    meta.write_text(json.dumps({"gold_review": True, "gold_review_schema": "verihealbench-v1",
                                "mocked": False, "split": "test", "gold_sha256": "mismatch"}))
    with pytest.raises(ValueError, match="provenance mismatch"):
        flight.check_review(gold, meta)
