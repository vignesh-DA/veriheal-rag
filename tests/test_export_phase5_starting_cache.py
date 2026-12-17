import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from test_seed_phase5_v1 import _workload

from scripts import export_phase5_starting_cache as exporter
from scripts.seed_phase5_v1 import run


@pytest.fixture
def data():
    w = _workload()
    w.update(query_ids=["a", "b"], queries=[{"query_id": k, "question": k} for k in ("a", "b")])
    vec = w["base"]["chunks"][0]["embedding"]
    common = {"as_of_date": "2017-10-04", "query_embedding": vec}
    s = exporter.empty(w)
    s["responses"].append(
        dict(
            common,
            query_id="a",
            answer_text="Synthetic answer",
            hit_count=0,
            last_hit_at="2017-10-04T00:00:00Z",
        )
    )
    s["claims"].append(
        {
            "query_id": "a",
            "claim_index": 0,
            "chunk_index": 0,
            "statement": "Synthetic answer",
            "verbatim_quote": "Synthetic",
            "claim_embedding": vec,
            "structured_features": {},
            "calculation_json": None,
            "math_verified": None,
            "quote_exact_match": True,
            "nli_score": 1.0,
        }
    )
    s["gaps"].append(dict(common, query_id="b", top_rerank_score=-1.0, structured_features={}))
    return w, s


def test_export_import_roundtrip(tmp_path, data):
    w, s = data
    wp = tmp_path / "workload.json"
    wp.write_text(json.dumps(w))
    args = SimpleNamespace(out=None, workload=wp, copy_to=[tmp_path / "second"])
    exporter.publish(args, w, s)
    assert (tmp_path / "starting_cache.json").read_bytes() == (
        tmp_path / "second/starting_cache.json"
    ).read_bytes()
    summary = asyncio.run(run(wp, dry_run=True))
    assert (summary["responses"], summary["claims"], summary["gaps"]) == (1, 1, 1)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "claimless", "document"])
def test_reject_invalid_export(tmp_path, data, fault):
    w, s = data
    if fault == "missing":
        s["gaps"].clear()
    elif fault == "duplicate":
        s["gaps"].append(s["gaps"][0])
    elif fault == "claimless":
        s["claims"].clear()
    else:
        s["document_sha256"] = "0" * 64
    path = tmp_path / "starting_cache.json"
    with pytest.raises(ValueError):
        exporter.publish(SimpleNamespace(out=path, copy_to=[]), w, s)
    assert not path.exists()


def test_warmup_dry_run_counts_only_missing(tmp_path, data, monkeypatch, capsys):
    w, s = data
    s["gaps"].clear()
    wp, sp = tmp_path / "workload.json", tmp_path / "partial.json"
    wp.write_text(json.dumps(w))
    sp.write_text(json.dumps(s))
    monkeypatch.setattr(exporter, "create_engine", MagicMock())
    args = SimpleNamespace(
        workload=wp,
        database="postgresql://localhost/veriheal_phase3_replay_000000000000",
        from_db=False,
        frozen_snapshot=sp,
        warmup=True,
        dry_run=True,
    )
    exporter.execute(args)
    assert json.loads(capsys.readouterr().out) == {
        "covered": 1,
        "total": 2,
        "warmup_asks": 1,
        "missing_query_ids": ["b"],
    }
    assert not (tmp_path / "starting_cache.json").exists()


def test_duplicate_workload_id_rejected(data):
    w, snapshot = data
    w["query_ids"] = ["a", "a"]
    with pytest.raises(ValueError, match="workload query IDs"):
        exporter.missing_ids(w, snapshot)


def test_frozen_index_rejects_duplicates(tmp_path):
    path = tmp_path / "seed.jsonl"
    line = json.dumps({"git_sha": exporter.REPLAY, "query_id": "a", "response_id": None})
    path.write_text(line + "\n" + line + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        exporter.read_index(path, {"a"})
