"""Transactional change discovery and selective invalidation on corpus publication."""

import asyncio
import time

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert

from veriheal.db.models import CachedResponse as Response
from veriheal.db.models import Chunk, Claim, DependencyEdge, Document
from veriheal.healing.cache_graph import _edge
from veriheal.healing.diff_engine import align, explicit
from veriheal.healing.nli import contradiction
from veriheal.healing.reverse_retrieval import reverse


class Healing:
    def __init__(self, nli, reranker, *, tau_contra, tau_rerank, k=20, supersedes=()):
        self.nli = nli
        self.reranker = reranker
        self.tau_contra = tau_contra
        self.tau_rerank = tau_rerank
        self.k = k
        # Explicit authority reference for standalone amendments.
        self.supersedes = set(supersedes)

    async def __call__(self, db, tenant, doc, old, version, *, telemetry=None):
        started = time.perf_counter()
        if telemetry is not None:
            telemetry.update(candidates_retrieved=0, contradicted=0, supported=0, uncertain=0,
                             reverse_retrieval_ms=0.0, nli_triage_ms=0.0)
        async def chunks(did):
            return (
                (
                    await db.execute(
                        select(Chunk)
                        .where(Chunk.doc_id == did, Chunk.tenant_id == tenant)
                        .order_by(Chunk.chunk_index)
                    )
                )
                .mappings()
                .all()
            )

        changes = align(await chunks(old.doc_id) if old else [], await chunks(doc.doc_id))
        changed = {c.before.chunk_id: c for c in changes if c.before}
        affected = {}

        async def edge(source, target, target_type, kind, confidence):
            values = _edge(tenant, "CHUNK", target_type, kind, source, target)
            values["confidence"] = confidence
            await db.execute(insert(DependencyEdge).values(values).on_conflict_do_nothing())

        for c in changes:
            if c.kind == "UNCHANGED":
                # Move live support to matching evidence, keeping the old path as history.
                links = (
                    (
                        await db.execute(
                            select(DependencyEdge).where(
                                DependencyEdge.tenant_id == tenant,
                                DependencyEdge.source_id == c.before.chunk_id,
                                DependencyEdge.source_type == "CHUNK",
                                DependencyEdge.target_type == "CLAIM",
                                DependencyEdge.edge_type == "SUPPORTS",
                                DependencyEdge.invalid_at.is_(None),
                            )
                        )
                    )
                    .mappings()
                    .all()
                )
                for link in links:
                    await edge(
                        c.after.chunk_id, link.target_id, "CLAIM", "SUPPORTS", link.confidence
                    )
                    await db.execute(
                        update(DependencyEdge)
                        .where(DependencyEdge.edge_id == link.edge_id)
                        .values(invalid_at=func.clock_timestamp())
                    )
        for row in await explicit(db, tenant, changes):
            affected[row.claim_id] = "STALE"
            after = changed[row.root].after
            if after:
                await edge(after.chunk_id, row.claim_id, "CLAIM", "SUPERSEDES", 1.0)

        for c in changes:
            if c.kind not in ("INSERTED", "MODIFIED"):
                continue
            chunk = c.after
            reverse_started = time.perf_counter()
            matches = await reverse(db, tenant, doc.domain, chunk, self.k)
            if telemetry is not None:
                telemetry["candidates_retrieved"] += len(matches)
                telemetry["reverse_retrieval_ms"] += (time.perf_counter() - reverse_started) * 1000
            valid = [r for r in matches if r["collection"] == "VALID" and r["id"] not in affected]
            nli_started = time.perf_counter()
            scores = await asyncio.to_thread(
                self.nli.predict, [(chunk.raw_text, r["body"]) for r in valid]
            )
            if telemetry is not None:
                telemetry["nli_triage_ms"] += (time.perf_counter() - nli_started) * 1000
            for r, s in zip(valid, scores, strict=True):
                reason = contradiction(chunk.raw_text, r["body"], s, self.tau_contra)
                if reason:
                    if telemetry is not None:
                        telemetry["contradicted"] += 1
                    sources = (
                        await db.execute(
                            select(Document.doc_id, Document.effective_date)
                            .join(Chunk, Chunk.doc_id == Document.doc_id)
                            .join(DependencyEdge, DependencyEdge.source_id == Chunk.chunk_id)
                            .where(
                                DependencyEdge.tenant_id == tenant,
                                DependencyEdge.target_id == r["id"],
                                DependencyEdge.edge_type == "SUPPORTS",
                                DependencyEdge.invalid_at.is_(None),
                            )
                        )
                    ).all()
                    newer = bool(sources) and all(
                        src.doc_id in self.supersedes
                        and doc.effective_date
                        and src.effective_date
                        and doc.effective_date > src.effective_date
                        for src in sources
                    )
                    affected[r["id"]] = "STALE" if newer else "CONFLICT_FLAGGED"
                    await edge(
                        chunk.chunk_id,
                        r["id"],
                        "CLAIM",
                        "SUPERSEDES" if newer else "CONTRADICTS",
                        float(s["contradiction"]),
                    )
                elif telemetry is not None:
                    if s["entailment"] > max(s["neutral"], s["contradiction"]):
                        telemetry["supported"] += 1
                    else:
                        telemetry["uncertain"] += 1
            for r in matches:
                if r["collection"] == "STALE":
                    await edge(chunk.chunk_id, r["id"], "CLAIM", "SUPERSEDES", float(r["score"]))
                if r["collection"] == "OPEN":
                    from torch.nn import Identity

                    score = float(
                        (
                            await asyncio.to_thread(
                                self.reranker.predict,
                                [(r["body"], chunk.raw_text)],
                                activation_fn=Identity(),
                                apply_softmax=False,
                            )
                        )[0]
                    )
                    if score >= self.tau_rerank:
                        # Persist candidate IDs in the gap for independent verification on repair.
                        from veriheal.db.models import KnowledgeGap

                        features = dict(
                            await db.scalar(
                                select(KnowledgeGap.structured_features).where(
                                    KnowledgeGap.gap_id == r["id"], KnowledgeGap.tenant_id == tenant
                                )
                            )
                        )
                        features["replacement_chunks"] = sorted(
                            set(features.get("replacement_chunks", [])) | {str(chunk.chunk_id)}
                        )
                        await db.execute(
                            update(KnowledgeGap)
                            .where(KnowledgeGap.gap_id == r["id"], KnowledgeGap.tenant_id == tenant)
                            .values(structured_features=features)
                        )
        for aid, status in sorted(affected.items(), key=lambda item: item[1] == "CONFLICT_FLAGGED"):
            rid = await db.scalar(
                update(Claim)
                .where(Claim.tenant_id == tenant, Claim.claim_id == aid)
                .values(status=status, invalid_at=func.clock_timestamp())
                .returning(Claim.response_id)
            )
            await db.execute(
                update(Response)
                .where(Response.tenant_id == tenant, Response.response_id == rid)
                .values(
                    status="NEEDS_REPAIR" if status == "STALE" else status,
                    corpus_version=version + 1,
                    invalid_at=func.clock_timestamp(),
                )
            )
        await db.execute(
            update(Response)
            .where(
                Response.tenant_id == tenant,
                Response.corpus_version == version,
                Response.status == "VALID",
                Response.invalid_at.is_(None),
            )
            .values(corpus_version=version + 1)
        )
        if telemetry is not None:
            telemetry["healing_ms"] = (time.perf_counter() - started) * 1000
