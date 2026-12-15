"""Cache verified atomic answers. All DB operations use the caller's async engine."""

import asyncio
import math
import time
from uuid import UUID, uuid4

from sqlalchemy import func, insert, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert

from veriheal.db.models import CachedResponse as Response
from veriheal.db.models import Chunk, Claim, DependencyEdge, Document
from veriheal.ingestion.features import extract_features
from veriheal.ingestion.version_manager import fence, valid_geometry, vector
from veriheal.verification import math_matches, quote_matches

# Only the three typed arcs are traversable. Historical queries retain retired paths.
_LINEAGE = text("""
WITH RECURSIVE walk(kind, node, claim_id, chunk_id, live) AS (
 SELECT 'RESPONSE'::text, response_id, NULL::uuid, NULL::uuid,
        status='VALID' AND invalid_at IS NULL
 FROM cached_responses WHERE tenant_id=:tenant AND response_id=:response
 UNION ALL
 SELECT e.source_type,e.source_id,
        CASE WHEN e.source_type='CLAIM' THEN e.source_id ELSE w.claim_id END,
        CASE WHEN e.source_type='CHUNK' THEN e.source_id ELSE w.chunk_id END,
        w.live AND e.invalid_at IS NULL
 FROM walk w JOIN dependency_edges e ON e.target_id=w.node AND e.target_type=w.kind
 WHERE e.tenant_id=:tenant AND (e.source_type,e.target_type,e.edge_type) IN
   (('CLAIM','RESPONSE','DERIVED_FROM'), ('CHUNK','CLAIM','SUPPORTS'),
    ('DOCUMENT','CHUNK','SUPPORTS'))
)
SELECT DISTINCT d.doc_id,d.logical_doc_key,d.version_num,d.sha256 AS document_sha256,
       c.chunk_id,c.page_numbers,c.bboxes,c.section_path,c.raw_text,
       a.claim_id,a.statement,a.verbatim_quote,a.calculation_json,a.response_id,
       w.live AND d.status='ACTIVE' AND c.invalid_at IS NULL
       AND a.status='VALID' AND a.invalid_at IS NULL AS live
FROM walk w JOIN documents d ON d.doc_id=w.node AND d.tenant_id=:tenant
JOIN chunks c ON c.chunk_id=w.chunk_id AND c.doc_id=d.doc_id AND c.tenant_id=d.tenant_id
JOIN claims a ON a.claim_id=w.claim_id AND a.response_id=:response AND a.tenant_id=d.tenant_id
WHERE w.kind='DOCUMENT' ORDER BY a.claim_id,c.chunk_id
""")


async def lineage(db, tenant, response):
    """Ordered historical evidence for one response, including inactive paths."""
    return (await db.execute(_LINEAGE, {"tenant": tenant, "response": response})).mappings().all()


async def dependents(db, tenant, chunk):
    """Find historical response IDs that depend on a particular source chunk."""
    return (
        await db.scalars(
            text("""
        SELECT DISTINCT r.response_id FROM dependency_edges s
        JOIN claims a ON a.claim_id=s.target_id AND a.tenant_id=s.tenant_id
        JOIN dependency_edges e ON e.source_id=a.claim_id AND e.tenant_id=a.tenant_id
        JOIN cached_responses r ON r.response_id=e.target_id AND r.tenant_id=e.tenant_id
                               AND r.response_id=a.response_id
        WHERE s.tenant_id=:tenant AND s.source_id=:chunk
          AND (s.source_type,s.target_type,s.edge_type)=('CHUNK','CLAIM','SUPPORTS')
          AND (e.source_type,e.target_type,e.edge_type)=('CLAIM','RESPONSE','DERIVED_FROM')
        ORDER BY r.response_id
    """),
            {"tenant": tenant, "chunk": chunk},
        )
    ).all()


def _edge(tenant, src, dst, kind, source, target):
    return {
        "tenant_id": tenant,
        "source_type": src,
        "target_type": dst,
        "edge_type": kind,
        "source_id": source,
        "target_id": target,
        "confidence": 1.0,
    }


async def store(
    engine,
    tenant,
    as_of,
    question,
    query_vector,
    claims,
    claim_vectors,
    *,
    expected_version,
    model,
    tau_nli,
    response_id=None,
):
    """Only called after the retrieval gate passes. Recheck evidence before commit."""
    if not question.strip() or not claims or not 0 <= tau_nli <= 1:
        raise ValueError("Missing answer or invalid threshold")
    if expected_version is None:
        raise ValueError("Retrieval version required")
    items = [
        (c.model_copy(deep=True), vector(v)) for c, v in zip(claims, claim_vectors, strict=True)
    ]
    pairs = [(c.verbatim_quote, c.text) for c, _ in items if c.calculation is None]
    scores = iter([])
    if pairs:
        values = await asyncio.to_thread(model.predict, pairs)
        values = values.reshape(-1).tolist()
        if len(values) != len(pairs) or any(not tau_nli <= x <= 1 for x in values):
            raise ValueError("Unsupported textual claim")
        scores = iter(values)
    rid = response_id or uuid4()
    async with engine.begin() as db:
        version = await fence(db, tenant, expected_version)
        await db.execute(
            insert(Response).values(
                tenant_id=tenant,
                response_id=rid,
                query_text=question,
                query_embedding=vector(query_vector),
                as_of_date=as_of,
                corpus_version=version,
                answer_text=" ".join(c.text for c, _ in items),
                status="VALID",
                hit_count=0,
            )
        )
        for c, embedding in items:
            cid = UUID(c.source_id)
            chunk = (
                (
                    await db.execute(
                        select(Chunk)
                        .join(Document, Document.doc_id == Chunk.doc_id)
                        .where(
                            Chunk.tenant_id == tenant,
                            Document.tenant_id == tenant,
                            Chunk.chunk_id == cid,
                            Document.status == "ACTIVE",
                            Chunk.invalid_at.is_(None),
                        )
                        .with_for_update(read=True)
                    )
                )
                .mappings()
                .one_or_none()
            )
            if (
                not chunk
                or not c.text.strip()
                or not quote_matches(c.verbatim_quote, chunk.raw_text)
                or not valid_geometry(chunk.page_numbers, chunk.bboxes)
            ):
                raise ValueError("Missing live source, quote or PDF location")
            calc = c.calculation
            if calc is not None and not math_matches(calc, c.verbatim_quote, c.text):
                raise ValueError("Invalid calculation")
            aid = uuid4()
            await db.execute(
                insert(Claim).values(
                    tenant_id=tenant,
                    claim_id=aid,
                    response_id=rid,
                    statement=c.text,
                    verbatim_quote=c.verbatim_quote,
                    claim_embedding=embedding,
                    structured_features=extract_features(c.text),
                    calculation_json=calc.model_dump() if calc else None,
                    math_verified=True if calc else None,
                    quote_exact_match=c.verbatim_quote in chunk.raw_text,
                    nli_score=None if calc else next(scores),
                    status="VALID",
                )
            )
            # Previously ingested documents may predate explicit document edges.
            await db.execute(
                pg_insert(DependencyEdge)
                .values(_edge(tenant, "DOCUMENT", "CHUNK", "SUPPORTS", chunk.doc_id, cid))
                .on_conflict_do_nothing()
            )
            await db.execute(
                insert(DependencyEdge),
                [
                    _edge(tenant, "CHUNK", "CLAIM", "SUPPORTS", cid, aid),
                    _edge(tenant, "CLAIM", "RESPONSE", "DERIVED_FROM", aid, rid),
                ],
            )
    return rid


async def lookup(engine, tenant, as_of, question, query_vector, *, tau_cache, timings=None, telemetry=None):
    """A missing calibration lock disables semantic hits. No generator call."""
    if tau_cache is None:
        if telemetry is not None:
            telemetry["cache_outcome"] = "miss"
        return None
    if not math.isfinite(tau_cache) or not -1 <= tau_cache <= 1 or not question.strip():
        raise ValueError("Invalid similarity cutoff or question")
    distance = Response.query_embedding.cosine_distance(vector(query_vector))
    async with engine.begin() as db:
        current = await fence(db, tenant)
        row = (
            await db.execute(
                select(
                    Response.response_id,
                    Response.query_text,
                    Response.answer_text,
                    distance.label("distance"),
                )
                .where(
                    Response.tenant_id == tenant,
                    Response.as_of_date == as_of,
                    Response.corpus_version == current,
                    Response.status == "VALID",
                    Response.invalid_at.is_(None),
                    distance <= 1 - tau_cache,
                )
                .order_by(distance, Response.response_id)
                .limit(1)
                .with_for_update()
            )
        ).one_or_none()
        if not row or extract_features(row.query_text) != extract_features(question):
            if telemetry is not None:
                telemetry["cache_outcome"] = "miss"
            return None
        children = (
            await db.execute(
                select(Claim.claim_id, Claim.status, Claim.invalid_at)
                .where(
                    Claim.tenant_id == tenant,
                    Claim.response_id == row.response_id,
                    Claim.status != "RETIRED",
                )
                .with_for_update(read=True)
            )
        ).all()
        if not children or any(c.status != "VALID" or c.invalid_at for c in children):
            if telemetry is not None:
                telemetry["cache_outcome"] = "stale"
            return None
        traversal_start = time.perf_counter()
        paths = [p for p in await lineage(db, tenant, row.response_id) if p.live]
        if timings is not None:
            timings["cte_ms"] = (time.perf_counter() - traversal_start) * 1000
        if (
            len(paths) != len(children)
            or {p.claim_id for p in paths} != {c.claim_id for c in children}
            or any(
                not p.live
                or not valid_geometry(p.page_numbers, p.bboxes)
                or not quote_matches(p.verbatim_quote, p.raw_text)
                for p in paths
            )
        ):
            if telemetry is not None:
                telemetry["cache_outcome"] = "stale"
            return None
        await db.execute(
            update(Response)
            .where(Response.tenant_id == tenant, Response.response_id == row.response_id)
            .values(hit_count=Response.hit_count + 1, last_hit_at=func.clock_timestamp())
        )
        if telemetry is not None:
            telemetry["cache_outcome"] = "hit"
        return {
            "response_id": row.response_id,
            "answer": row.answer_text,
            "corpus_version": current,
            "similarity": 1 - row.distance,
            "evidence": [dict(p) for p in paths],
        }


async def query_cache(engine, tenant, as_of, question, encoder, *, tau_cache, timings=None, telemetry=None):
    if timings is not None:
        timings.update(embed_ms=0.0, db_lookup_ms=0.0, total_ms=0.0, cte_ms=None)
    if tau_cache is None:
        if telemetry is not None:
            telemetry["cache_outcome"] = "miss"
        return None
    start = time.perf_counter()
    embeddings = await asyncio.to_thread(
        encoder.encode, [question], prompt_name="query", normalize_embeddings=True
    )
    encoded = time.perf_counter()
    hit = await lookup(engine, tenant, as_of, question, embeddings[0], tau_cache=tau_cache, timings=timings, telemetry=telemetry)
    if timings is not None:
        end = time.perf_counter()
        timings.update(embed_ms=(encoded - start) * 1000, db_lookup_ms=(end - encoded) * 1000,
                       total_ms=(end - start) * 1000)
    return hit
