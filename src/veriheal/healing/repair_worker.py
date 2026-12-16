"""Repair only invalid claims, recording replacement provenance."""

import asyncio
import math
import time
from uuid import uuid4

from sqlalchemy import func, insert, select, update

from veriheal.db.models import CachedResponse as Response
from veriheal.db.models import Chunk, Claim, DependencyEdge, Document, KnowledgeGap
from veriheal.healing.cache_graph import _edge, lineage
from veriheal.ingestion.features import extract_features
from veriheal.ingestion.version_manager import fence, valid_geometry, vector
from veriheal.verification import math_matches, quote_matches


def scheduled(policy, rows, requested=None, high_risk=()):
    if policy not in ("eager", "lazy", "hybrid"):
        raise ValueError("Unknown repair policy")
    if policy == "eager":
        return [r.response_id for r in rows]
    selected = {requested} if requested else set()
    if policy == "hybrid":
        selected.update(high_risk)
        selected.update(
            r.response_id
            for r in sorted(rows, key=lambda r: (-r.hit_count, r.response_id))[
                : math.ceil(len(rows) / 5)
            ]
        )
    return [r.response_id for r in rows if r.response_id in selected]


async def repair(
    engine, tenant, policy, generate, verifier, tau_nli, *, requested=None, high_risk=(), telemetry=None
):
    """generate(statement, active candidate rows) returns (AtomicClaim, embedding) or None."""
    repair_started = time.perf_counter()
    if telemetry is not None:
        telemetry.update(repaired=0, repair_failed=0, invalidated_only=0)
    async with engine.begin() as db:
        version = await fence(db, tenant)
        pending = (
            await db.execute(
                select(Response.response_id, Response.hit_count).where(
                    Response.tenant_id == tenant, Response.status == "NEEDS_REPAIR"
                )
            )
        ).all()
        selected = scheduled(policy, pending, requested, high_risk)
        if telemetry is not None:
            telemetry["invalidated_only"] = len(pending) - len(selected)
        for rid in selected:
            response = (
                (
                    await db.execute(
                        select(Response)
                        .where(
                            Response.tenant_id == tenant,
                            Response.response_id == rid,
                            Response.status == "NEEDS_REPAIR",
                        )
                        .with_for_update()
                    )
                )
                .mappings()
                .one_or_none()
            )
            if not response:
                continue
            stale = (
                (
                    await db.execute(
                        select(Claim)
                        .where(
                            Claim.response_id == rid,
                            Claim.tenant_id == tenant,
                            Claim.status == "STALE",
                        )
                        .order_by(Claim.claim_id)
                    )
                )
                .mappings()
                .all()
            )
            status = "VALID"
            for old in stale:
                docs = (
                    (
                        await db.execute(
                            select(Chunk)
                            .join(Document, Document.doc_id == Chunk.doc_id)
                            .join(DependencyEdge, DependencyEdge.source_id == Chunk.chunk_id)
                            .where(
                                DependencyEdge.tenant_id == tenant,
                                DependencyEdge.target_id == old.claim_id,
                                DependencyEdge.edge_type == "SUPERSEDES",
                                DependencyEdge.invalid_at.is_(None),
                                Chunk.invalid_at.is_(None),
                                Document.status == "ACTIVE",
                                Chunk.tenant_id == tenant,
                            )
                            .order_by(Chunk.chunk_id)
                        )
                    )
                    .mappings()
                    .all()
                )
                answer = await generate(old.statement, docs) if docs else None
                if answer is None:
                    if telemetry is not None:
                        telemetry["failure_stage"] = "generation" if docs else "retrieval"
                    status = "ABSTAINED"
                    continue
                claim, embedding = answer
                src = next((d for d in docs if str(d.chunk_id) == claim.source_id), None)
                if (
                    not src
                    or not valid_geometry(src.page_numbers, src.bboxes)
                    or not quote_matches(claim.verbatim_quote, src.raw_text)
                ):
                    if telemetry is not None:
                        telemetry["failure_stage"] = "verification"
                    status = "ABSTAINED"
                    continue
                calc = claim.calculation
                score = (
                    None
                    if calc
                    else float(
                        (
                            await asyncio.to_thread(
                                verifier.predict, [(claim.verbatim_quote, claim.text)]
                            )
                        )[0]
                    )
                )
                if (calc and not math_matches(calc, claim.verbatim_quote, claim.text)) or (
                    not calc and not tau_nli <= score <= 1
                ):
                    if telemetry is not None:
                        telemetry["failure_stage"] = "verification" if calc else "nli"
                    status = "ABSTAINED"
                    continue
                aid = uuid4()
                await db.execute(
                    insert(Claim).values(
                        claim_id=aid,
                        tenant_id=tenant,
                        response_id=rid,
                        statement=claim.text,
                        verbatim_quote=claim.verbatim_quote,
                        claim_embedding=vector(embedding),
                        structured_features=extract_features(claim.text),
                        calculation_json=calc.model_dump() if calc else None,
                        math_verified=True if calc else None,
                        nli_score=score,
                        quote_exact_match=claim.verbatim_quote in src.raw_text,
                        repaired_from_claim_id=old.claim_id,
                        status="VALID",
                    )
                )
                await db.execute(
                    insert(DependencyEdge),
                    [
                        _edge(tenant, "CHUNK", "CLAIM", "SUPPORTS", src.chunk_id, aid),
                        _edge(tenant, "CLAIM", "RESPONSE", "DERIVED_FROM", aid, rid),
                    ],
                )
                await db.execute(
                    update(Claim).where(Claim.claim_id == old.claim_id).values(status="RETIRED")
                )
            claims = (
                await db.scalars(
                    select(Claim.statement)
                    .where(
                        Claim.response_id == rid,
                        Claim.tenant_id == tenant,
                        Claim.status == "VALID",
                        Claim.invalid_at.is_(None),
                    )
                    .order_by(Claim.created_at, Claim.claim_id)
                )
            ).all()
            await db.execute(
                update(Response)
                .where(Response.response_id == rid, Response.tenant_id == tenant)
                .values(
                    status=status,
                    corpus_version=version,
                    answer_text=" ".join(claims) if status == "VALID" else "",
                    invalid_at=None if status == "VALID" else func.clock_timestamp(),
                )
            )
            if telemetry is not None:
                telemetry["repaired" if status == "VALID" else "repair_failed"] += 1
    if telemetry is not None:
        telemetry["repair_ms"] = (time.perf_counter() - repair_started) * 1000


async def recover_gap(engine, tenant, gap_id, answer):
    """answer uses the verified cache writer and returns the resulting response UUID."""
    async with engine.connect() as db:
        gap = (
            (
                await db.execute(
                    select(KnowledgeGap).where(
                        KnowledgeGap.tenant_id == tenant,
                        KnowledgeGap.gap_id == gap_id,
                        KnowledgeGap.status == "OPEN",
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
    if not gap or not gap.structured_features.get("replacement_chunks"):
        return False
    rid = await answer(gap)
    if rid is None:
        return False
    async with engine.begin() as db:
        version = await fence(db, tenant)
        row = (
            (
                await db.execute(
                    select(Response).where(
                        Response.tenant_id == tenant,
                        Response.response_id == rid,
                        Response.corpus_version == version,
                        Response.status == "VALID",
                        Response.invalid_at.is_(None),
                        Response.query_text == gap.query_text,
                    )
                )
            )
            .mappings()
            .one_or_none()
        )
        paths = await lineage(db, tenant, rid) if row else []
        if (
            not paths
            or not all(p.live for p in paths)
            or not any(
                str(p.chunk_id) in gap.structured_features["replacement_chunks"] for p in paths
            )
        ):
            return False
        return bool(
            (
                await db.execute(
                    update(KnowledgeGap)
                    .where(
                        KnowledgeGap.tenant_id == tenant,
                        KnowledgeGap.gap_id == gap_id,
                        KnowledgeGap.status == "OPEN",
                    )
                    .values(
                        status="RECOVERED",
                        recovered_response_id=rid,
                        resolved_at=func.clock_timestamp(),
                    )
                )
            ).rowcount
        )


async def on_cache_request(
    engine, tenant, as_of, question, embedding, *, tau_cache, generate, verifier, tau_nli, telemetry=None
):
    """On a cache miss, attempt lazy repair of the matching invalid response once."""
    from veriheal.healing.cache_graph import lookup
    from veriheal.ingestion.version_manager import vector

    if tau_cache is None:
        return None
    result = await lookup(engine, tenant, as_of, question, embedding, tau_cache=tau_cache)
    if result:
        return result
    async with engine.connect() as db:
        version = await fence(db, tenant)
        distance = Response.query_embedding.cosine_distance(vector(embedding))
        candidate = (
            await db.execute(
                select(Response.response_id, Response.query_text)
                .where(
                    Response.tenant_id == tenant,
                    Response.as_of_date == as_of,
                    Response.corpus_version == version,
                    Response.status == "NEEDS_REPAIR",
                    distance <= 1 - tau_cache,
                )
                .order_by(distance, Response.response_id)
                .limit(1)
            )
        ).one_or_none()
    if candidate and extract_features(candidate.query_text) == extract_features(question):
        repair_counts = {} if telemetry is not None else None
        await repair(
            engine, tenant, "lazy", generate, verifier, tau_nli, requested=candidate.response_id,
            telemetry=repair_counts,
        )
        if telemetry is not None:
            if "failure_stage" in repair_counts:
                telemetry["failure_stage"] = repair_counts["failure_stage"]
            telemetry["lazy_repair_triggered"] = bool(repair_counts["repaired"] + repair_counts["repair_failed"])
            telemetry["lazy_repair_succeeded"] = bool(repair_counts["repaired"])
        return await lookup(engine, tenant, as_of, question, embedding, tau_cache=tau_cache)
    return None
