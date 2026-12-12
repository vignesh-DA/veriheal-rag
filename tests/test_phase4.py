"""Engineering tests with mocked generators. No network inference."""

import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy import select
from test_phase3a import AS_OF, QUERY, V, hit, isolated, save, setup

from eval.bench_healing import replay_publication
from veriheal.db.models import Chunk, Claim
from veriheal.healing.nli import contradiction
from veriheal.healing.repair_worker import on_cache_request, scheduled
from veriheal.ingestion.version_manager import stage
from veriheal.verification import AtomicClaim, Calculation


@pytest.mark.parametrize(("policy", "k"), [("lazy", 10), ("eager", 20), ("hybrid", 50)])
def test_mocked_publication_and_surgical_repair(policy, k):
    async def check(engine, t):
        old, c = await setup(engine, t)
        rid = await save(engine, t, c)
        body = "INR receipts were 10 and costs were 3."
        h = hashlib.sha256(body.encode()).hexdigest()
        did = await stage(
            engine,
            t,
            {
                "logical_doc_key": "test",
                "version_num": 2,
                "title": "Test amendment",
                "domain": "test",
                "file_path": "fixture",
                "sha256": h,
                "supersedes_doc_id": old,
                "effective_date": AS_OF,
            },
            [
                {
                    "chunk_index": 0,
                    "section_path": "test",
                    "page_numbers": [1],
                    "bboxes": [{"page": 1, "l": 1, "r": 3, "t": 4, "b": 2}],
                    "raw_text": body,
                    "contextualized_text": body,
                    "sha256": h,
                    "structured_features": {},
                    "embedding": V,
                }
            ],
        )
        async with engine.connect() as db:
            cid = await db.scalar(select(Chunk.chunk_id).where(Chunk.doc_id == did))
        fixed = AtomicClaim(
            text="The difference is INR 7.",
            verbatim_quote=body,
            source_id=str(cid),
            calculation=Calculation(expression="10-3", result="7"),
        )
        generator = AsyncMock(return_value=(fixed, V))
        nli = Mock()
        nli.predict.return_value = []
        invalidated, _ = await replay_publication(
            engine,
            t,
            did,
            2,
            policy=policy,
            k=k,
            response_ids={"fixture": rid},
            nli=nli,
            reranker=Mock(),
            thresholds={"tau_contradict": 0.9, "tau_rerank": 0, "tau_nli": 0.5},
            generate=generator,
            verifier=None,
        )
        assert invalidated == {"fixture"}
        async with engine.connect() as db:
            stale = (
                (
                    await db.execute(
                        select(Claim).where(Claim.response_id == rid, Claim.statement == c.text)
                    )
                )
                .mappings()
                .one()
            )
            assert stale.status == ("STALE" if policy == "lazy" else "RETIRED")
            assert stale.invalid_at
        if policy == "lazy":
            assert await hit(engine, t) is None
            generator.assert_not_awaited()
            assert await on_cache_request(
                engine,
                t,
                AS_OF,
                QUERY,
                V,
                tau_cache=1,
                generate=generator,
                verifier=None,
                tau_nli=0.5,
            )
        assert (await hit(engine, t))["answer"] == fixed.text
        generator.assert_awaited_once()
        async with engine.connect() as db:
            assert (
                await db.scalar(
                    select(Claim.repaired_from_claim_id).where(
                        Claim.statement == fixed.text, Claim.response_id == rid
                    )
                )
                == stale.claim_id
            )

    isolated(check)


def test_triage_and_policy():
    neutral = {"neutral": 0.9, "entailment": 0.09, "contradiction": 0.01}
    assert (
        contradiction(
            "Escrow transfers must settle by T+1.",
            "Escrow transfers must settle by T+3.",
            neutral,
            0.8,
        )
        == "numeric"
    )
    assert (
        contradiction("Lenders may not replace funds.", "Lenders may replace funds.", neutral, 0.8)
        == "polarity"
    )
    assert not contradiction("Fees must be disclosed.", "Lenders may replace funds.", neutral, 0.8)
    rows = [SimpleNamespace(response_id=i, hit_count=i) for i in range(10)]
    assert scheduled("hybrid", rows, high_risk={3}) == [3, 8, 9]
    assert len(scheduled("eager", rows)) == 10


def test_reverse_search_all_three_collections():
    from uuid import UUID, uuid4

    from sqlalchemy import func, insert, update

    from veriheal.db.models import KnowledgeGap
    from veriheal.healing.reverse_retrieval import reverse

    async def check(engine, t):
        _, c = await setup(engine, t)
        await save(engine, t, c)
        rid = await save(engine, t, c)
        async with engine.begin() as db:
            await db.execute(
                update(Claim)
                .where(Claim.response_id == rid)
                .values(status="STALE", invalid_at=func.clock_timestamp())
            )
            await db.execute(
                insert(KnowledgeGap).values(
                    gap_id=uuid4(),
                    tenant_id=t,
                    query_text=c.text,
                    query_embedding=V,
                    domain="test",
                    as_of_date=AS_OF,
                    structured_features={"units": ["INR"]},
                    status="OPEN",
                    top_rerank_score=0,
                )
            )
            chunk = (
                (await db.execute(select(Chunk).where(Chunk.chunk_id == UUID(c.source_id))))
                .mappings()
                .one()
            )
            matches = await reverse(db, t, "test", chunk)
            assert {r["collection"] for r in matches} == {"STALE", "OPEN", "VALID"}
            assert len(await reverse(db, t, "test", chunk, k=1)) == 1
            assert not await reverse(db, t, "other", chunk)

    isolated(check)
