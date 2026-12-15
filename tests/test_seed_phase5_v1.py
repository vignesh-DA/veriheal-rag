"""Offline tests for deterministic Phase 5 v1 corpus seeding."""

import hashlib

import pytest

from scripts.seed_phase5_v1 import build_seed_payload


def _workload():
    text = "Synthetic source passage for a corpus seeder test."
    digest = hashlib.sha256(text.encode()).hexdigest()
    vector = [0.0] * 1024
    vector[0] = 1.0
    return {
        "base": {
            "version": "2017",
            "document": {
                "logical_doc_key": "rbi-p2p",
                "version_num": 1,
                "title": "Synthetic RBI fixture",
                "domain": "regulatory",
                "file_path": "synthetic.pdf",
                "sha256": digest,
                "effective_date": "2017-10-04",
            },
            "chunks": [
                {
                    "chunk_index": 0,
                    "section_path": "Synthetic section",
                    "page_numbers": [1],
                    "bboxes": [{"page": 1, "l": 0.1, "t": 0.1, "r": 0.9, "b": 0.8}],
                    "raw_text": text,
                    "contextualized_text": text,
                    "embedding": vector,
                    "structured_features": {},
                    "sha256": digest,
                }
            ],
        }
    }


def test_seed_payload_is_deterministic_and_corpus_only():
    first = build_seed_payload(_workload())
    second = build_seed_payload(_workload())
    assert first == second
    assert first["tenant"]["active_corpus_version"] == 1
    assert len(first["chunks"]) == len(first["edges"]) == 1
    assert first["edges"][0]["edge_type"] == "SUPPORTS"
    assert "cached_responses" not in first
    assert "claims" not in first


@pytest.mark.parametrize("mutate", [
    lambda workload: workload["base"].update(version="2024"),
    lambda workload: workload["base"]["chunks"][0].update(chunk_index=2),
    lambda workload: workload["base"]["chunks"][0].update(embedding=[0.0] * 1023),
])
def test_seed_payload_rejects_inconsistent_v1_corpus(mutate):
    workload = _workload()
    mutate(workload)
    with pytest.raises(ValueError):
        build_seed_payload(workload)
