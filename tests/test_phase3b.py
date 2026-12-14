"""Check real archived material when available. Never train on the held-out set."""

import hashlib
import json

import pytest

from scripts.index_rbi import OUT, SOURCE, cutoff, questions
from scripts.prepare_rbi import acquire
from veriheal.experiments import fingerprint, read_rows
from veriheal.ingestion.version_manager import valid_geometry


def test_cache_threshold_rejects_leakage():
    with pytest.raises(ValueError, match="calibration"):
        cutoff([{"split": "test"}])
    with pytest.raises(ValueError):
        cutoff([])


def test_real_cache_calibration_lock():
    path = OUT / "cache_lock.json"
    if not path.exists():
        pytest.skip("Run local Qwen calibration first")
    lock = json.loads(path.read_bytes())
    pairs = list(read_rows(OUT / "cache_pairs.jsonl"))
    assert lock["trace"] == fingerprint(pairs)
    assert lock["questions"] == fingerprint(questions("calibration"))
    assert len(pairs) == 2 * len(questions("calibration"))
    assert lock["tau_cache"] == cutoff(pairs)
    assert (
        all(p["score"] < lock["tau_cache"] for p in pairs if not p["positive"])
        if lock["tau_cache"] is not None
        else not any(
            p["score"] > max(n["score"] for n in pairs if not n["positive"])
            for p in pairs
            if p["positive"]
        )
    )


def test_rbi_snapshot_and_boxes():
    if not (OUT / "chunks.jsonl").exists():
        pytest.skip("Prepare the historical RBI document first")
    import pypdfium2 as pdf

    doc = pdf.PdfDocument(acquire())
    chunks = list(read_rows(OUT / "chunks.jsonl"))
    assert {p for c in chunks for p in c["page_numbers"]} == set(range(1, len(doc) + 1))
    for i, c in enumerate(chunks):
        assert valid_geometry(c["page_numbers"], c["bboxes"])
        assert c["chunk_index"] == i
        assert hashlib.sha256(c["raw_text"].encode()).hexdigest() == c["sha256"]
    assert doc.get_metadata_dict()["ModDate"].startswith("D:201710")
    assert SOURCE["issued"] == "2017-10-04"
    doc.close()


def test_continuous_quote_with_nonbreaking_hyphen():
    from veriheal.verification import quote_matches

    raw = "The in-principle approval requires a signed report."
    assert quote_matches("in‑principle approval", raw)
    assert not quote_matches("in‑principle ... signed report", raw)


def test_suite_contract():
    c = questions("calibration")
    t = questions("test")
    rows = c + t
    assert 120 <= len(rows) <= 150 and len(c) * 4 == len(rows)
    assert not {q["query_id"].rsplit("-", 1)[0] for q in c} & {
        q["query_id"].rsplit("-", 1)[0] for q in t
    }
    assert len({q["question"].casefold() for q in rows}) == len(rows)
    assert {q["tag"] for q in rows} == {"STABLE", "REMOVED", "EVOLVED", "ADDED"}
    assert all((q["v1_page"] is None) == (q["tag"] == "ADDED") for q in rows)
    assert all("paraphrase" not in q for q in t)
    assert all(q["question"] != q["paraphrase"] for q in c)


def test_empty_generation_queue_cannot_bypass_priority(tmp_path):
    from eval.phase3 import main
    from veriheal.generation import DailyLimit

    with pytest.raises(DailyLimit, match="Phase 2"):
        main("generate", tmp_path)
