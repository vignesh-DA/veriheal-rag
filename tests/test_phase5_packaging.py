"""Offline tests for label-free Phase 5 workload and provenance packaging."""

import hashlib
import json

from scripts.build_phase5_workload import build_metadata, build_workload

V = [1.0] + [0.0] * 1023
REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf8")


def _chunk(index, text):
    return {
        "chunk_index": index,
        "section_path": "Section 1",
        "page_numbers": [1],
        "bboxes": [{"page": 1, "l": 0.1, "r": 0.9, "t": 0.9, "b": 0.1}],
        "raw_text": text,
        "contextualized_text": text,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
        "structured_features": {},
    }


def _jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def _fixture(root):
    pdf = root / "data/raw/rbi/v1.pdf"
    pdf.parent.mkdir(parents=True)
    pdf.write_bytes(b"fixture v1 pdf")
    v1_hash = hashlib.sha256(pdf.read_bytes()).hexdigest()
    _write_json(root / "data/rbi_v1_manifest.json", {
        "issued": "2017-10-04", "circular": "RBI 2017", "path": "data/raw/rbi/v1.pdf",
        "sha256": v1_hash,
    })
    _jsonl(root / "data/rbi_test.jsonl", [{
        "query_id": "rbi-test-fixture", "question": "Fixture question?", "section": "7",
        "split": "test", "v1_page": 1, "tag": "must-not-copy", "comparison": "must-not-copy",
    }])
    c1 = _chunk(0, "2017 source text")
    _jsonl(root / "data/processed/phase3/chunks.jsonl", [c1])
    _jsonl(root / "data/processed/phase3/doc_vectors.jsonl", [{"query_id": "0", "vector": V}])
    manifests = []
    for version, year, digest in (("v2", "2024", "a" * 64), ("v3-p2p", "2025", "b" * 64)):
        raw = root / f"data/raw/rbi/{version}.pdf"
        raw.write_bytes(version.encode())
        digest = hashlib.sha256(raw.read_bytes()).hexdigest()
        manifests.append({
            "version": version, "issued": f"{year}-01-01", "circular": f"RBI {year}",
            "path": raw.relative_to(root).as_posix(), "sha256": digest,
        })
        directory = root / "data/processed/phase5/b3_chunks" / digest
        chunk = _chunk(0, f"{year} public source text")
        _jsonl(directory / "chunks.jsonl", [chunk])
        _write_json(directory / f"qwen-{REV}-0.json", {
            "inputs": [chunk["contextualized_text"]], "vectors": [V],
        })
    _write_json(root / "data/rbi_amendments.json", manifests)
    return v1_hash, manifests


def test_workload_builder_uses_all_versions_and_drops_test_labels(tmp_path):
    _fixture(tmp_path)
    workload = build_workload(tmp_path, expected_query_count=1)
    assert workload["query_ids"] == ["rbi-test-fixture"]
    assert workload["queries"] == [{
        "query_id": "rbi-test-fixture", "question": "Fixture question?", "section": "7",
        "v1_page": 1, "split": "test",
    }]
    assert len(workload["base"]["chunks"]) == 1
    assert [row["version"] for row in workload["updates"]] == ["2024", "2025"]
    assert all(len(row["chunks"]) == len(row["changed_vectors"]) == 1 for row in workload["updates"])


def test_workload_builder_accepts_traffic_request_counts(tmp_path):
    _fixture(tmp_path)
    for count in (50, 100):
        workload = build_workload(tmp_path, requests_per_update=count, expected_query_count=1)
        assert workload["requests_per_update"] == count
    assert "must-not-copy" not in json.dumps(workload)


def test_metadata_builder_reads_and_checks_all_frozen_locks(tmp_path, monkeypatch):
    _, _ = _fixture(tmp_path)
    phase2 = tmp_path / "phase2-thresholds.json"
    _write_json(phase2, {
        "split": "calibration", "tau_rerank": -2.146930694580078,
        "tau_nli": 0.30665290355682373,
    })
    _write_json(tmp_path / "data/processed/phase3/cache_lock.json", {
        "split": "calibration", "tau_cache": 0.6469484567642212,
    })
    _write_json(tmp_path / "data/processed/phase4/E12/lock.json", {
        "split": "calibration", "tau_contradict": 0.83837890625,
    })
    b3 = tmp_path / "data/processed/phase5/E14_b3_null_fpr/lock.json"
    _write_json(b3, {"experiment": "E14", "split": "calibration", "b3_cosine": 0.5969185460672756})
    monkeypatch.setattr("scripts.build_phase5_workload.subprocess.check_output", lambda *a, **k: "commit")
    metadata = build_metadata(tmp_path, phase2)
    assert metadata["thresholds"] == {
        "tau_cache": 0.6469484567642212,
        "tau_rerank": -2.146930694580078,
        "tau_nli": 0.30665290355682373,
        "tau_contradict": 0.83837890625,
        "b3_cosine": 0.5969185460672756,
    }
    assert metadata["b3_lock_sha256"] == hashlib.sha256(b3.read_bytes()).hexdigest()
    assert metadata["gold_review"] is False
