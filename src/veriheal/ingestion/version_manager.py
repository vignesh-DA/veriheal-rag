"""Tenant locks serialize publication against cache reads and verified writes."""

from uuid import uuid4

import numpy as np
from sqlalchemy import func, insert, select, update

from veriheal.db.models import Chunk, DependencyEdge, Document, Tenant


class VersionConflict(ValueError):
    """Discard work based on a superseded corpus snapshot."""


async def fence(db, tenant, expected=None, *, exclusive=False):
    """Keep this transaction open through the cache operation or publication."""
    version = (
        await db.execute(
            select(Tenant.active_corpus_version)
            .where(Tenant.tenant_id == tenant)
            .with_for_update(read=not exclusive)
        )
    ).scalar_one()
    if expected is not None and version != expected:
        raise VersionConflict("Corpus advanced since retrieval")
    return version


def vector(values):
    arr = np.asarray(values, dtype=np.float32)
    if arr.shape != (1024,) or not np.isfinite(arr).all() or not 0 < np.linalg.norm(arr) < np.inf:
        raise ValueError("Expected a finite nonzero 1024-dimensional embedding")
    return arr


def valid_geometry(pages, boxes):
    if not pages or not boxes or not all(isinstance(p, int) and p > 0 for p in pages):
        return False
    return all(
        isinstance(b, dict)
        and all(
            isinstance(b.get(k), (int, float)) and np.isfinite(b[k]) for k in ("l", "t", "r", "b")
        )
        and b["l"] < b["r"]
        and b["t"] != b["b"]
        for b in boxes
    ) and {b.get("page") for b in boxes} == set(pages)


async def stage(engine, tenant, document, chunks):
    """Stage the entire parsed file. Active-document joins exclude staged chunks."""
    doc_id = uuid4()
    records = []
    for i, chunk in enumerate(chunks):
        if (
            chunk["chunk_index"] != i
            or not chunk["raw_text"].strip()
            or not valid_geometry(chunk["page_numbers"], chunk["bboxes"])
        ):
            raise ValueError("Incomplete chunk or missing PDF geometry")
        records.append(
            dict(
                chunk,
                tenant_id=tenant,
                doc_id=doc_id,
                chunk_id=uuid4(),
                invalid_at=None,
                embedding=vector(chunk["embedding"]),
            )
        )
    if not records:
        raise ValueError("Cannot stage an empty document")
    async with engine.begin() as db:
        await db.execute(
            insert(Document).values(
                dict(document, tenant_id=tenant, doc_id=doc_id, status="STAGING")
            )
        )
        await db.execute(insert(Chunk), records)
        await db.execute(
            insert(DependencyEdge),
            [
                {
                    "tenant_id": tenant,
                    "source_type": "DOCUMENT",
                    "source_id": doc_id,
                    "target_type": "CHUNK",
                    "target_id": r["chunk_id"],
                    "edge_type": "SUPPORTS",
                    "confidence": 1.0,
                }
                for r in records
            ],
        )
    return doc_id


async def publish(engine, tenant, doc_id, *, expected_version, healing=None):
    """Activate a fully staged document and advance the fence atomically."""
    if expected_version is None:
        raise VersionConflict("Expected version required")
    async with engine.begin() as db:
        version = await fence(db, tenant, expected_version, exclusive=True)
        doc = (
            (
                await db.execute(
                    select(Document)
                    .where(
                        Document.tenant_id == tenant,
                        Document.doc_id == doc_id,
                        Document.status == "STAGING",
                    )
                    .with_for_update()
                )
            )
            .mappings()
            .one_or_none()
        )
        if not doc or not await db.scalar(
            select(Chunk.chunk_id)
            .where(Chunk.tenant_id == tenant, Chunk.doc_id == doc_id, Chunk.invalid_at.is_(None))
            .limit(1)
        ):
            raise VersionConflict("Document is not staged or has no live chunks")
        old = (
            await db.execute(
                select(Document.doc_id, Document.version_num).where(
                    Document.tenant_id == tenant,
                    Document.logical_doc_key == doc.logical_doc_key,
                    Document.status == "ACTIVE",
                )
            )
        ).one_or_none()
        if doc.supersedes_doc_id != (old.doc_id if old else None) or (
            old and doc.version_num <= old.version_num
        ):
            raise VersionConflict("Invalid predecessor or document version")
        if healing is not None:
            await healing(db, tenant, doc, old, version)
        if old:
            await db.execute(
                update(Document)
                .where(Document.tenant_id == tenant, Document.doc_id == old.doc_id)
                .values(status="SUPERSEDED")
            )
            await db.execute(
                update(Chunk)
                .where(
                    Chunk.tenant_id == tenant,
                    Chunk.doc_id == old.doc_id,
                    Chunk.invalid_at.is_(None),
                )
                .values(invalid_at=func.clock_timestamp())
            )
            await db.execute(
                insert(DependencyEdge).values(
                    tenant_id=tenant,
                    source_type="DOCUMENT",
                    source_id=doc_id,
                    target_type="DOCUMENT",
                    target_id=old.doc_id,
                    edge_type="SUPERSEDES",
                    confidence=1.0,
                )
            )
        await db.execute(
            update(Document)
            .where(Document.tenant_id == tenant, Document.doc_id == doc_id)
            .values(status="ACTIVE")
        )
        await db.execute(
            update(Tenant)
            .where(Tenant.tenant_id == tenant)
            .values(active_corpus_version=version + 1, updated_at=func.clock_timestamp())
        )
        return version + 1
