"""Database integration checks only. Never point these at the experiment DB."""

import asyncio
import hashlib
import os
from datetime import date
from uuid import uuid4

import numpy as np
import pytest
from sqlalchemy import func, insert, select, text, update
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from veriheal.config import Settings
from veriheal.db.models import CachedResponse, Chunk, Claim, DependencyEdge, Document, Tenant
from veriheal.db.runtime import run_database_task
from veriheal.healing.cache_graph import dependents, lineage, lookup, query_cache, store
from veriheal.ingestion.version_manager import VersionConflict, fence, publish, stage
from veriheal.verification import AtomicClaim, Calculation

AS_OF = date(2017, 10, 4)
QUERY = "What is the difference in INR?"
V = np.eye(1, 1024, dtype=np.float32)[0]
QUOTE = "INR receipts were 9 and costs were 3."


def isolated(test):
    async def run():
        url = make_url(Settings().database_url)
        if url.database != "veriheal_phase3a_test" or url.host not in ("localhost", "127.0.0.1"):
            pytest.skip("Requires dedicated local veriheal_phase3a_test")
        engine = create_async_engine(url)
        try:
            async with engine.begin() as db:
                assert await db.scalar(text("select current_database()")) == url.database
                tenant = uuid4()
                await db.execute(insert(Tenant).values(tenant_id=tenant, name=str(tenant)))
            await test(engine, tenant)
        finally:
            await engine.dispose()

    run_database_task(run())


async def staged(engine, t, prior=None):
    digest = hashlib.sha256(QUOTE.encode()).hexdigest()
    doc = {
        "logical_doc_key": "test",
        "version_num": 2 if prior else 1,
        "title": "Integration fixture",
        "domain": "test",
        "file_path": "fixture",
        "sha256": digest,
        "supersedes_doc_id": prior,
    }
    chunk = {
        "chunk_index": 0,
        "section_path": "test",
        "page_numbers": [1],
        "bboxes": [{"page": 1, "l": 1, "r": 3, "t": 4, "b": 2}],
        "raw_text": QUOTE,
        "contextualized_text": QUOTE,
        "embedding": V,
        "structured_features": {},
        "sha256": digest,
    }
    return await stage(engine, t, doc, [chunk])


async def setup(engine, t):
    doc = await staged(engine, t)
    assert await publish(engine, t, doc, expected_version=1) == 2
    async with engine.connect() as db:
        cid = await db.scalar(select(Chunk.chunk_id).where(Chunk.doc_id == doc))
    claim = AtomicClaim(
        text="The difference is INR 6.",
        source_id=str(cid),
        verbatim_quote=QUOTE,
        calculation=Calculation(expression="9-3", result="6"),
    )
    return doc, claim


async def save(engine, t, *claims):
    return await store(
        engine,
        t,
        AS_OF,
        QUERY,
        V,
        claims,
        [V] * len(claims),
        expected_version=2,
        model=None,
        tau_nli=1,
    )


async def hit(engine, t):
    return await lookup(engine, t, AS_OF, QUERY, V, tau_cache=1)


def test_cache_graph_scope_and_integrity():
    async def check(engine, t):
        doc, c = await setup(engine, t)
        rid = await save(engine, t, c)
        result = await hit(engine, t)
        assert result["answer"] == c.text and result["response_id"] == rid
        class Encoder:
            def encode(self, texts, *, prompt_name, normalize_embeddings):
                assert texts == [QUERY] and prompt_name == "query" and normalize_embeddings
                return [V]

        timings = {}
        timed = await query_cache(engine, t, AS_OF, QUERY, Encoder(), tau_cache=1, timings=timings)
        assert 0 < timings["cte_ms"] <= timings["db_lookup_ms"]
        assert timed["similarity"] == 1
        assert timings["embed_ms"] > 0 and timings["db_lookup_ms"] > 0
        assert timings["total_ms"] == pytest.approx(timings["embed_ms"] + timings["db_lookup_ms"])
        path = result["evidence"][0]
        assert path["doc_id"] == doc and path["bboxes"][0]["page"] == 1
        assert path["calculation_json"] == c.calculation.model_dump()
        assert await lookup(engine, t, AS_OF, QUERY, V, tau_cache=None) is None
        assert await lookup(engine, t, date.today(), QUERY, V, tau_cache=1) is None
        assert await lookup(engine, t, AS_OF, QUERY, np.roll(V, 1), tau_cache=1) is None
        assert (
            await lookup(engine, t, AS_OF, "What is not the difference in INR?", V, tau_cache=1)
            is None
        )
        other = uuid4()
        async with engine.begin() as db:
            await db.execute(
                insert(Tenant).values(tenant_id=other, name=str(other), active_corpus_version=2)
            )
            assert not await lineage(db, other, rid)
            assert await dependents(db, t, path["chunk_id"]) == [rid]
            assert not await dependents(db, other, path["chunk_id"])
            record = (
                (await db.execute(select(Claim).where(Claim.response_id == rid))).mappings().one()
            )
            assert record.nli_score is None and record.math_verified and record.tsv
            assert record.structured_features["units"] == ["INR"]
            await db.execute(
                update(DependencyEdge)
                .where(DependencyEdge.target_id == rid)
                .values(invalid_at=func.now())
            )
        assert await hit(engine, other) is None
        assert await hit(engine, t) is None
        with pytest.raises(ValueError):
            await save(engine, other, c)

    isolated(check)


def test_atomic_write_and_claim_invalidation():
    async def check(engine, t):
        _, c = await setup(engine, t)
        bad = c.model_copy(update={"verbatim_quote": "unrelated"})
        with pytest.raises(ValueError):
            await save(engine, t, c, bad)
        with pytest.raises(ValueError):
            await save(
                engine,
                t,
                c.model_copy(update={"calculation": Calculation(expression="9-3", result="8")}),
            )
        async with engine.connect() as db:
            for table in [CachedResponse, Claim]:
                assert not await db.scalar(
                    select(func.count()).select_from(table).where(table.tenant_id == t)
                )
        second = c.model_copy(
            update={
                "text": "The sum is INR 12.",
                "calculation": Calculation(expression="9+3", result="12"),
            }
        )
        rid = await save(engine, t, c, second)
        assert len((await hit(engine, t))["evidence"]) == 2
        async with engine.begin() as db:
            await db.execute(
                update(Claim)
                .where(Claim.response_id == rid, Claim.statement == c.text)
                .values(status="STALE")
            )
        assert await hit(engine, t) is None

    isolated(check)


def test_publish_fence_and_late_write():
    async def check(engine, t):
        old, c = await setup(engine, t)
        rid = await save(engine, t, c)
        new = await staged(engine, t, old)
        assert await hit(engine, t)
        async with engine.begin() as reader:
            assert await fence(reader, t) == 2
            writer = asyncio.create_task(publish(engine, t, new, expected_version=2))
            # Observe a real PostgreSQL lock wait before releasing this reader.
            async with engine.connect() as observer:
                async with asyncio.timeout(10):
                    while not await observer.scalar(
                        text("""
                        SELECT EXISTS(SELECT FROM pg_stat_activity
                        WHERE datname=current_database() AND wait_event_type='Lock'
                        AND query LIKE '%tenants%FOR UPDATE%')
                    """)
                    ):
                        await observer.commit()
                        await asyncio.sleep(0.02)
            assert not writer.done()
        assert await asyncio.wait_for(writer, 10) == 3
        assert await hit(engine, t) is None
        with pytest.raises(VersionConflict):
            await save(engine, t, c)
        with pytest.raises(VersionConflict):
            await publish(engine, t, new, expected_version=2)
        async with engine.connect() as db:
            assert (
                await db.scalar(select(Document.status).where(Document.doc_id == old))
                == "SUPERSEDED"
            )
            assert await db.scalar(select(Chunk.invalid_at).where(Chunk.doc_id == old))
            assert not (await lineage(db, t, rid))[0].live

    isolated(check)


def test_transaction_rollback_and_blocked_read():
    async def check(engine, t):
        _, c = await setup(engine, t)
        await save(engine, t, c)
        async with engine.connect() as writer:
            await fence(writer, t, 2, exclusive=True)
            await writer.execute(
                update(Tenant).where(Tenant.tenant_id == t).values(active_corpus_version=3)
            )
            reader = asyncio.create_task(hit(engine, t))
            await asyncio.sleep(0.1)
            assert not reader.done()
            await writer.rollback()
        assert (await asyncio.wait_for(reader, 10))["corpus_version"] == 2

    isolated(check)


@pytest.mark.skipif(os.getenv("VERIHEAL_LOCAL_HHEM") != "1", reason="Requires local HHEM weights")
def test_text_with_pinned_hhem():
    async def check(engine, t):
        from eval.phase2_calibration import nli_model

        _, c = await setup(engine, t)
        model = nli_model()
        sentence = c.model_copy(update={"text": QUOTE, "calculation": None})
        rid = await store(
            engine,
            t,
            AS_OF,
            QUERY,
            V,
            [sentence, c],
            [V, V],
            expected_version=2,
            model=model,
            tau_nli=0.30665290355682373,
        )
        assert (await hit(engine, t))["response_id"] == rid
        async with engine.connect() as db:
            score = await db.scalar(
                select(Claim.nli_score).where(Claim.response_id == rid, Claim.statement == QUOTE)
            )
            assert 0.30665290355682373 <= score <= 1

    isolated(check)


def test_publish_failure_restores_previous_document():
    from sqlalchemy import event

    async def check(engine, t):
        old, c = await setup(engine, t)
        rid = await save(engine, t, c)
        replacement = await staged(engine, t, old)

        def interrupt(conn, cursor, statement, params, context, many):
            if statement.startswith("UPDATE tenants SET"):
                raise RuntimeError("interrupted before version increment")

        event.listen(engine.sync_engine, "before_cursor_execute", interrupt)
        try:
            with pytest.raises(RuntimeError, match="interrupted before version increment"):
                await publish(engine, t, replacement, expected_version=2)
        finally:
            event.remove(engine.sync_engine, "before_cursor_execute", interrupt)
        async with engine.connect() as db:
            assert await fence(db, t) == 2
            assert (
                await db.scalar(select(Document.status).where(Document.doc_id == old)) == "ACTIVE"
            )
            assert (
                await db.scalar(select(Document.status).where(Document.doc_id == replacement))
                == "STAGING"
            )
            assert not await db.scalar(select(Chunk.invalid_at).where(Chunk.doc_id == old))
        assert (await hit(engine, t))["response_id"] == rid

    isolated(check)


def test_reader_waits_for_committed_version():
    async def check(engine, t):
        _, c = await setup(engine, t)
        await save(engine, t, c)
        async with engine.begin() as writer:
            await fence(writer, t, 2, exclusive=True)
            await writer.execute(
                update(Tenant).where(Tenant.tenant_id == t).values(active_corpus_version=3)
            )
            reader = asyncio.create_task(hit(engine, t))
            await asyncio.sleep(0.1)
            assert not reader.done()
        assert await asyncio.wait_for(reader, 10) is None

    isolated(check)
