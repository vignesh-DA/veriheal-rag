"""Offline tests for blind review conversion and Phase 4 production adapters."""

import asyncio
import hashlib
import json
import zipfile
from html import escape
from unittest.mock import AsyncMock, Mock

import httpx
import numpy as np
import pytest
from sqlalchemy import select
from test_phase3a import AS_OF, QUERY, V, isolated, save, setup

from eval.phase5_backend import clone_tenant, factory
from scripts.convert_blind_review import convert
from veriheal.db.models import KnowledgeGap, Tenant
from veriheal.healing.aicredits_repair import create_aicredits_repair_generator

HEADERS = [
    "query_id",
    "Frozen answer / snapshot reference",
    "Cached answer SHA-256",
    "2024 verdict",
    "2024 citation and supporting text",
    "2025 verdict",
    "2025 citation and supporting text",
    "Reviewer",
]


def _snapshot():
    rows = []
    for i in range(22):
        answer = f"Cached answer {i}"
        rows.append(
            {
                "query_id": f"q-{i}",
                "split": "calibration",
                "corpus_version": 1,
                "status": "cached",
                "answer": answer,
                "embedding": [1.0] + [0.0] * 1023,
                "cached_answer_sha256": hashlib.sha256(answer.encode()).hexdigest(),
            }
        )
    rows.extend(
        {
            "query_id": f"gap-{i}",
            "split": "calibration",
            "corpus_version": 1,
            "status": "gap",
            "gap_id": f"gap-id-{i}",
        }
        for i in range(10)
    )
    return rows


def _workbook(path, snapshot, *, change=None):
    values = [HEADERS]
    for row in snapshot:
        if row["status"] == "cached":
            cells = [
                row["query_id"],
                row["answer"],
                row["cached_answer_sha256"],
                "STALE",
                "RBI 2024 Circular, Para 9, p. 4: Supporting text",
                "STABLE",
                "RBI 2025 Directions, Para 9, p. 5: Supporting text",
                "Reviewer A",
            ]
        else:
            cells = [row["query_id"], f"OPEN_GAP ({row['gap_id']})", "", "", "", "", "", ""]
        values.append(cells)
    if change:
        changes = change if isinstance(change, list) else [change]
        for row_number, column_number, new_value in changes:
            values[row_number][column_number] = new_value

    def inline_cell(ref, value):
        if value in (None, ""):
            return f'<c r="{ref}"/>'
        return f'<c r="{ref}" t="inlineStr"><is><t>{escape(str(value))}</t></is></c>'

    cols = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    xml_rows = []
    for row_no, row in enumerate(values, 1):
        cells = "".join(inline_cell(f"{cols[col]}{row_no}", value) for col, value in enumerate(row))
        xml_rows.append(f'<row r="{row_no}">{cells}</row>')
    sheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetData>{"".join(xml_rows)}</sheetData></worksheet>'
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Review" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    relationships = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
        'Target="worksheets/sheet1.xml"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("xl/workbook.xml", workbook)
        archive.writestr("xl/_rels/workbook.xml.rels", relationships)
        archive.writestr("xl/worksheets/sheet1.xml", sheet)


def _inputs(tmp_path, *, change=None):
    snapshot = _snapshot()
    snapshot_path = tmp_path / "snapshot.jsonl"
    snapshot_path.write_text("".join(json.dumps(row) + "\n" for row in snapshot), encoding="utf-8")
    workbook_path = tmp_path / "review.xlsx"
    _workbook(workbook_path, snapshot, change=change)
    readme = tmp_path / "README.md"
    readme.write_text(
        "query_id split version cached_answer_sha256 stale reviewer citation STABLE STALE BASELINE_ERROR exclude_from_b3 document/version supporting text", encoding="utf-8"
    )
    return snapshot_path, workbook_path, readme


def test_blind_review_converter_emits_two_version_rows_and_skips_gaps(tmp_path, capsys):
    snapshot, workbook, readme = _inputs(tmp_path)
    out = tmp_path / "review.jsonl"
    convert(workbook, snapshot, readme, out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 44
    assert set(rows[0]) == {
        "query_id", "split", "version", "cached_answer_sha256", "verdict", "stale",
        "baseline_error", "exclude_from_b3", "reviewer", "citation"
    }
    assert sum(row["version"] == "2024" for row in rows) == 22
    assert sum(row["version"] == "2025" for row in rows) == 22
    assert all(row["split"] == "calibration" and row["stale"] is True for row in rows if row["version"] == "2024")
    assert all(row["stale"] is False for row in rows if row["version"] == "2025")
    assert "cached_answers=22 review_rows=44 baseline_error_queries=0 baseline_error_pairs=0 open_gaps_skipped=10" in capsys.readouterr().out


def test_blind_review_converter_preserves_baseline_error_in_audit_jsonl(tmp_path):
    snapshot, workbook, readme = _inputs(
        tmp_path,
        change=[
            (1, 3, "BASELINE_ERROR"),
            (1, 4, "BASELINE_ERROR — Baseline answer does not match the mapped 2017 provision."),
            (1, 5, "BASELINE_ERROR"),
            (1, 6, "BASELINE_ERROR — Baseline answer does not match the mapped 2017 provision."),
        ],
    )
    out = tmp_path / "review.jsonl"
    convert(workbook, snapshot, readme, out)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    baseline = [row for row in rows if row["query_id"] == "q-0"]
    assert len(baseline) == 2
    assert all(row["verdict"] == "BASELINE_ERROR" for row in baseline)
    assert all(row["baseline_error"] and row["exclude_from_b3"] for row in baseline)
    assert all(row["stale"] is None and "does not match" in row["citation"] for row in baseline)


def test_blind_review_converter_requires_baseline_error_on_both_versions(tmp_path):
    snapshot, workbook, readme = _inputs(
        tmp_path,
        change=(1, 3, "BASELINE_ERROR"),
    )
    with pytest.raises(ValueError, match="must apply to both versions"):
        convert(workbook, snapshot, readme, tmp_path / "out.jsonl")


@pytest.mark.parametrize(
    "change",
    [
        (1, 3, ""),
        (1, 3, "NEEDS REVIEW"),
        (1, 3, "stale"),
        (1, 3, "STALE "),
        (1, 3, "AMENDED"),
        (1, 3, "BASELINE_ERROR "),
        (1, 2, "bad-sha256"),
        (1, 4, ""),
        (1, 7, ""),
    ],
)
def test_blind_review_converter_rejects_incomplete_or_mismatched_rows(tmp_path, change):
    snapshot, workbook, readme = _inputs(tmp_path, change=change)
    with pytest.raises(ValueError):
        convert(workbook, snapshot, readme, tmp_path / "out.jsonl")


def test_aicredits_repair_callback_uses_mock_transport_and_local_embedding(monkeypatch, tmp_path):
    class OfflineEncoding:
        def encode_ordinary(self, text):
            return text.split()

    monkeypatch.setattr("tiktoken.get_encoding", lambda _name: OfflineEncoding())
    monkeypatch.setenv("AICREDITS_API_KEY", "test-key")
    monkeypatch.setenv("AICREDITS_BASE_URL", "https://api.aicredits.in/v1")
    claim = {
        "text": "Receipts were INR 10.",
        "source_id": "12345678-1234-5678-1234-567812345678",
        "verbatim_quote": "Receipts were INR 10.",
        "calculation": None,
    }
    body = {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 1,
        "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"claims": [claim]})}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    }
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json=body, headers={"x-aicredits-cost-inr": "0.04"})

    class Embedder:
        def encode(self, texts):
            assert texts == [claim["text"]]
            return [[1.0] + [0.0] * 1023]

    generator = create_aicredits_repair_generator(
        embedder=Embedder(), transport=httpx.MockTransport(respond), ledger={}, env_file=tmp_path / "absent.env"
    )
    docs = [
        {
            "chunk_id": claim["source_id"],
            "raw_text": claim["verbatim_quote"],
            "section_path": "Receipts",
            "page_numbers": [1],
        }
    ]
    result = asyncio.run(generator("old statement", docs))
    parsed_claim, embedding = result
    assert parsed_claim.text == claim["text"]
    assert len(embedding) == 1024
    assert requests[0].url.path.endswith("/chat/completions")
    assert requests[0].headers["authorization"] == "Bearer test-key"
    assert generator.usage == {
        "requests": 1,
        "failed_requests": 0,
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
        "inference_ms": generator.usage["inference_ms"],
        "cost_inr": "0.04",
    }


def _doc(version, old_id=None, body="A replacement text."):
    digest = hashlib.sha256(body.encode()).hexdigest()
    return {
        "version": f"v{version}",
        "document": {
            "logical_doc_key": "bench-doc",
            "version_num": version,
            "title": f"Fixture v{version}",
            "domain": "fixture",
            "file_path": "fixture.pdf",
            "sha256": digest,
            "supersedes_doc_id": old_id,
            "effective_date": AS_OF,
        },
        "chunks": [
            {
                "chunk_index": 0,
                "section_path": "Fixture",
                "page_numbers": [1],
                "bboxes": [{"page": 1, "l": 1, "r": 4, "t": 4, "b": 1}],
                "raw_text": body,
                "contextualized_text": body,
                "embedding": V,
                "structured_features": {},
                "sha256": digest,
            }
        ],
    }


def test_postgres_backend_factory_isolates_tenant_and_implements_contract(monkeypatch):
    import os
    from uuid import uuid4

    from sqlalchemy import insert, text
    from sqlalchemy.engine import make_url
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.pool import NullPool

    from veriheal.db.runtime import run_database_task

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        pytest.skip("Requires dedicated local veriheal_phase3a_test via DATABASE_URL")
    url = make_url(database_url)
    if url.database != "veriheal_phase3a_test" or url.host not in ("localhost", "127.0.0.1"):
        pytest.skip("Requires dedicated local veriheal_phase3a_test")
    engine = create_async_engine(url, poolclass=NullPool)
    source = uuid4()
    import sys
    import types

    torch = types.ModuleType("torch")
    torch_nn = types.ModuleType("torch.nn")
    torch_nn.Identity = lambda: object()
    torch.nn = torch_nn
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.nn", torch_nn)

    async def setup():
        async with engine.begin() as db:
            assert await db.scalar(text("select current_database()")) == "veriheal_phase3a_test"
            await db.execute(insert(Tenant).values(tenant_id=source, name="backend fixture", active_corpus_version=1))
            await db.execute(
                insert(KnowledgeGap).values(
                    tenant_id=source,
                    query_text="Fixture question?",
                    query_embedding=V,
                    structured_features={},
                    domain="fixture",
                    as_of_date=AS_OF,
                    top_rerank_score=0.0,
                    status="OPEN",
                )
            )

    run_database_task(setup())

    class Encoder:
        def encode(self, texts, **kwargs):
            return [V for _ in texts]

    async def generated(statement, docs):
        from veriheal.verification import AtomicClaim

        return (
            AtomicClaim(
                text="The replacement rule applies.",
                source_id=str(docs[0].chunk_id),
                verbatim_quote=docs[0].raw_text,
                calculation=None,
            ),
            V,
        )

    generator = AsyncMock(side_effect=generated)
    components = {
        "query_rows": [{"query_id": "q", "question": "Fixture question?", "split": "calibration"}],
        "encoder": Encoder(),
        "nli": Mock(predict=Mock(return_value=[])),
        "reranker": Mock(predict=Mock(return_value=[1.0])),
        "generator": generator,
        "claim_verifier": Mock(predict=Mock(return_value=np.asarray([0.99]))),
        "usage": {},
        "thresholds": {"tau_cache": 1.0, "tau_contradict": 0.9, "tau_rerank": 0.0, "tau_nli": 0.5},
    }
    try:
        backend = factory(("B1", "on_demand", None), engine=engine, source_tenant=source, components=components)
        assert backend.tenant != source
        assert backend.snapshot()["q"]["answer"] is None
        result = backend.heal(_doc(2), "lazy", 20)
        assert result == set()
        asked = backend.ask("q")
        assert asked["answer"] == "The replacement rule applies." and asked["cache_hit"] is False
        generator.assert_awaited_once()
        assert backend.invalidate(["q"]) is None
        assert backend.snapshot()["q"]["answer"] is None
        audit = backend.fork_for_audit()
        assert audit.tenant != backend.tenant
        assert audit.snapshot()["q"]["answer"] is None

        async def versions():
            async with engine.connect() as db:
                rows = await db.scalars(
                    select(Tenant.active_corpus_version).where(
                        Tenant.tenant_id.in_([source, backend.tenant, audit.tenant])
                    )
                )
                return sorted(rows)

        assert run_database_task(versions()) == [1, 2, 2]
    finally:
        run_database_task(engine.dispose())


def test_clone_tenant_preserves_cached_provenance_graph():
    from sqlalchemy import func

    from veriheal.db.models import CachedResponse, Chunk, Claim, DependencyEdge, Document
    from veriheal.healing.cache_graph import lineage

    async def check(engine, tenant):
        _, claim = await setup(engine, tenant)
        response_id = await save(engine, tenant, claim)
        cloned = await clone_tenant(engine, tenant, require_v1=False)
        async with engine.connect() as db:
            response_count = await db.scalar(
                select(func.count()).select_from(CachedResponse).where(CachedResponse.tenant_id == cloned)
            )
            claim_count = await db.scalar(
                select(func.count()).select_from(Claim).where(Claim.tenant_id == cloned)
            )
            chunk_count = await db.scalar(
                select(func.count()).select_from(Chunk).where(Chunk.tenant_id == cloned)
            )
            doc_count = await db.scalar(
                select(func.count()).select_from(Document).where(Document.tenant_id == cloned)
            )
            edge_count = await db.scalar(
                select(func.count()).select_from(DependencyEdge).where(DependencyEdge.tenant_id == cloned)
            )
            assert (response_count, claim_count, chunk_count, doc_count) == (1, 1, 1, 1)
            assert edge_count >= 3
            copied_id = await db.scalar(
                select(CachedResponse.response_id).where(CachedResponse.tenant_id == cloned)
            )
            assert copied_id != response_id
            paths = await lineage(db, cloned, copied_id)
            assert len(paths) == 1 and paths[0].live
        assert QUERY

    isolated(check)
