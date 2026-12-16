from types import SimpleNamespace as Row
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import pytest

from veriheal.healing import continuous, repair_worker


@pytest.mark.asyncio
async def test_triage_writes_identical_edges_and_updates(monkeypatch):
    tenant, doc_id, candidate = uuid4(), uuid4(), uuid4()
    chunk = Row(raw_text="fixture", chunk_id=uuid4())
    monkeypatch.setattr(continuous, "align", lambda *_: [Row(kind="INSERTED", before=None, after=chunk)])
    monkeypatch.setattr(continuous, "explicit", AsyncMock(return_value=[]))
    matches = [{"collection": "VALID", "id": candidate, "body": "fixture"}]
    monkeypatch.setattr(continuous, "reverse", AsyncMock(return_value=matches))
    scores = [{"entailment": 0, "neutral": 0, "contradiction": 1}]
    healing = continuous.Healing(Mock(predict=Mock(return_value=scores)), None, tau_contra=.9, tau_rerank=0)
    writes = []
    metrics = {}
    for telemetry in (None, metrics):
        db = AsyncMock()
        db.execute.return_value = MagicMock()
        db.execute.return_value.all.return_value = []
        db.scalar.return_value = candidate
        await healing(db, tenant, Row(doc_id=doc_id, domain="fixture"), None, 1, telemetry=telemetry)
        statements = [c.args[0].compile() for c in db.execute.await_args_list + db.scalar.await_args_list]
        writes.append([(str(s), s.params) for s in statements])
    assert writes[0] == writes[1]
    assert any("CONTRADICTS" in params.values() for _, params in writes[0])
    assert any("CONFLICT_FLAGGED" in params.values() for _, params in writes[0])
    assert metrics["candidates_retrieved"] == metrics["contradicted"] == 1
    assert metrics["supported"] == metrics["uncertain"] == 0
    assert all(metrics[k] >= 0 for k in ("healing_ms", "nli_triage_ms", "reverse_retrieval_ms"))


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["eager", "lazy"])
async def test_response_repair_accounting(monkeypatch, policy):
    monkeypatch.setattr(repair_worker, "fence", AsyncMock(return_value=2))
    rid = uuid4()
    pending = Row(response_id=rid)
    metrics = {}
    calls = []
    for telemetry in (None, metrics):
        engine = MagicMock()
        db = AsyncMock()
        engine.begin.return_value.__aenter__.return_value = db
        result = MagicMock()
        result.all.return_value = [pending]
        result.mappings.return_value.all.return_value = []
        db.execute.return_value = result
        db.scalars.return_value = MagicMock()
        await repair_worker.repair(engine, uuid4(), policy, None, None, .5, telemetry=telemetry)
        calls.append(db.execute.await_count)
    assert calls[0] == calls[1]
    assert metrics["repaired"] == int(policy == "eager")
    assert metrics["invalidated_only"] == int(policy == "lazy")
    assert metrics["repair_failed"] == 0 and metrics["repair_ms"] >= 0
