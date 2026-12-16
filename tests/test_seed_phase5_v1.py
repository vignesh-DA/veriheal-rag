"""Offline tests for deterministic Phase 5 v1 corpus seeding."""

import asyncio
import hashlib
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from scripts.phase5_starting_cache import attach_cache
from scripts.seed_phase5_v1 import CACHE_TABLES, build_seed_payload, check_existing_cache, run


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


def test_starting_cache_dry_run_and_existing_state(tmp_path):
    w = _workload()
    w.update(query_ids=["a", "b"], queries=[{"query_id": q, "question": q} for q in ("a", "b")])
    vec = w["base"]["chunks"][0]["embedding"]
    common = {"as_of_date": "2017-10-04", "query_embedding": vec}
    snapshot = {
        "schema": "veriheal-starting-cache-v1", "document_sha256": w["base"]["document"]["sha256"],
        "responses": [{**common, "query_id": "a", "answer_text": "synthetic",
                       "hit_count": 1, "last_hit_at": "2017-10-04T00:00:00Z"}],
        "claims": [{"query_id": "a", "claim_index": 0, "chunk_index": 0, "statement": "synthetic",
                    "verbatim_quote": "source passage", "claim_embedding": vec, "structured_features": {},
                    "calculation_json": None, "math_verified": None, "quote_exact_match": True, "nli_score": 1}],
        "gaps": [{**common, "query_id": "b", "structured_features": {}, "top_rerank_score": -1}],
    }
    workload_path = tmp_path / "workload.json"
    workload_path.write_text(json.dumps(w))
    (tmp_path / "starting_cache.json").write_text(json.dumps(snapshot))
    summary = asyncio.run(run(workload_path, dry_run=True))
    assert (summary["responses"], summary["claims"], summary["gaps"]) == (1, 1, 1)
    assert summary["status"] == "validated_only"
    payload = attach_cache(build_seed_payload(w), w, snapshot)
    assert attach_cache(build_seed_payload(w), w, snapshot) == payload
    results = []
    for _, key in CACHE_TABLES:
        cursor = MagicMock()
        cursor.mappings.return_value = payload[key]
        results.append(cursor)
    db = AsyncMock()
    db.execute.side_effect = results
    asyncio.run(check_existing_cache(db, payload))
    results[0].mappings.return_value = []
    db.execute.side_effect = results
    with pytest.raises(ValueError, match="differs"):
        asyncio.run(check_existing_cache(db, payload))
    snapshot["claims"][0]["chunk_index"] = 999
    with pytest.raises(ValueError, match="provenance"):
        attach_cache(build_seed_payload(w), w, snapshot)
