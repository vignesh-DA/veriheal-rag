"""Seed the Phase 5 v1 corpus tenant deterministically from workload.json.

The CLI requires an independent v1 starting-cache export alongside the workload.
"""

import argparse
import asyncio
import json
import math
import os
import re
import struct
from datetime import date
from pathlib import Path
from uuid import uuid5

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from scripts.index_rbi import TENANT
from scripts.phase5_starting_cache import attach_cache
from veriheal.config import Settings
from veriheal.db.models import (
    CachedResponse,
    Chunk,
    Claim,
    DependencyEdge,
    Document,
    KnowledgeGap,
    Tenant,
)
from veriheal.ingestion.version_manager import valid_geometry
from veriheal.phase5_cli import configure_event_loop

REPLAY_DATABASE = re.compile(r"veriheal_phase3_replay_[0-9a-f]{12}")
HASH = re.compile(r"[0-9a-f]{64}")


def build_seed_payload(workload):
    """Validate only workload.base and return deterministic corpus rows."""
    base = workload.get("base")
    if not isinstance(base, dict) or base.get("version") != "2017":
        raise ValueError("Workload must contain its v1 2017 base corpus")
    document = base.get("document")
    chunks = base.get("chunks")
    if not isinstance(document, dict) or not isinstance(chunks, list) or not chunks:
        raise ValueError("The v1 base requires a document and non-empty chunk list")
    if document.get("version_num") != 1 or document.get("logical_doc_key") != "rbi-p2p":
        raise ValueError("Unexpected v1 document identity")
    if not HASH.fullmatch(str(document.get("sha256", ""))):
        raise ValueError("The v1 document needs a SHA-256 digest")
    required_document = ("title", "domain", "file_path", "effective_date")
    if any(not isinstance(document.get(key), str) or not document[key].strip() for key in required_document):
        raise ValueError("The v1 document metadata is incomplete")
    try:
        effective_date = date.fromisoformat(document["effective_date"])
    except ValueError as exc:
        raise ValueError("The v1 document effective_date must be ISO format") from exc

    doc_id = uuid5(TENANT, f"rbi-p2p:v1:{document['sha256']}")
    doc_row = {
        "doc_id": doc_id,
        "tenant_id": TENANT,
        "logical_doc_key": document["logical_doc_key"],
        "version_num": 1,
        "title": document["title"],
        "domain": document["domain"],
        "effective_date": effective_date,
        "supersedes_doc_id": None,
        "status": "ACTIVE",
        "file_path": document["file_path"],
        "sha256": document["sha256"],
    }
    ordered = sorted(chunks, key=lambda row: row.get("chunk_index", -1))
    if [row.get("chunk_index") for row in ordered] != list(range(len(ordered))):
        raise ValueError("V1 chunk indexes must be contiguous and zero-based")

    chunk_rows, edge_rows = [], []
    for source in ordered:
        required = (
            "section_path", "page_numbers", "bboxes", "raw_text", "contextualized_text",
            "embedding", "structured_features", "sha256",
        )
        if any(key not in source for key in required):
            raise ValueError("A v1 chunk is missing required corpus fields")
        if not isinstance(source["raw_text"], str) or not source["raw_text"].strip():
            raise ValueError("A v1 chunk must contain source text")
        if not isinstance(source["contextualized_text"], str) or not source["contextualized_text"].strip():
            raise ValueError("A v1 chunk must contain contextualized text")
        if not isinstance(source["section_path"], str):
            raise TypeError("A v1 chunk section_path must be text")
        if not isinstance(source["structured_features"], dict):
            raise TypeError("V1 chunk structured_features must be an object")
        if not HASH.fullmatch(str(source["sha256"])):
            raise ValueError("A v1 chunk needs a SHA-256 digest")
        embedding = source["embedding"]
        if (
            not isinstance(embedding, list)
            or len(embedding) != 1024
            or not all(math.isfinite(float(value)) for value in embedding)
            or not any(float(value) != 0 for value in embedding)
        ):
            raise ValueError("Each v1 chunk needs a finite nonzero 1024-dimensional embedding")
        if not valid_geometry(source["page_numbers"], source["bboxes"]):
            raise ValueError("Each v1 chunk needs valid PDF page geometry")

        index = source["chunk_index"]
        chunk_id = uuid5(doc_id, f"chunk:{index}:{source['sha256']}")
        chunk_rows.append(
            {
                "chunk_id": chunk_id,
                "tenant_id": TENANT,
                "doc_id": doc_id,
                "chunk_index": index,
                "section_path": source["section_path"],
                "page_numbers": source["page_numbers"],
                "bboxes": source["bboxes"],
                "raw_text": source["raw_text"],
                "contextualized_text": source["contextualized_text"],
                "embedding": embedding,
                "structured_features": source["structured_features"],
                "sha256": source["sha256"],
                "invalid_at": None,
            }
        )
        edge_rows.append(
            {
                "edge_id": uuid5(TENANT, f"supports:{doc_id}:{chunk_id}"),
                "tenant_id": TENANT,
                "source_type": "DOCUMENT",
                "source_id": doc_id,
                "target_type": "CHUNK",
                "target_id": chunk_id,
                "edge_type": "SUPPORTS",
                "confidence": 1.0,
                "invalid_at": None,
            }
        )
    return {
        "tenant": {"tenant_id": TENANT, "name": "RBI 2017", "active_corpus_version": 1},
        "document": doc_row,
        "chunks": chunk_rows,
        "edges": edge_rows,
    }


CACHE_TABLES = ((CachedResponse, "responses"), (Claim, "claims"), (KnowledgeGap, "gaps"),
                (DependencyEdge, "edges"))


def comparable(row):
    values = dict(row)
    for key in ("query_embedding", "claim_embedding"):
        if key in values:
            values[key] = struct.pack("!1024f", *values[key])
    return values


async def check_existing_cache(db, payload):
    for model, key in CACHE_TABLES:
        expected = payload[key]
        pk = next(iter(model.__table__.primary_key)).name
        columns = list(expected[0]) if expected else [pk]
        result = await db.execute(select(*(getattr(model, k) for k in columns)).where(model.tenant_id == TENANT))
        actual = {row[pk]: comparable(row) for row in result.mappings()}
        if actual != {row[pk]: comparable(row) for row in expected}:
            raise ValueError(f"Existing v1 {key} differs from starting cache; refusing overwrite")


async def seed_database(engine, payload):
    """Insert once; an existing non-identical tenant is a hard error, never overwritten."""
    async with engine.begin() as db:
        existing = await db.scalar(
            select(Tenant.active_corpus_version).where(Tenant.tenant_id == TENANT).with_for_update()
        )
        if existing is not None:
            doc = (
                await db.execute(
                    select(Document.doc_id, Document.sha256, Document.status).where(
                        Document.tenant_id == TENANT,
                        Document.logical_doc_key == "rbi-p2p",
                        Document.version_num == 1,
                    )
                )
            ).one_or_none()
            expected_chunks = {row["chunk_id"]: row["sha256"] for row in payload["chunks"]}
            actual_chunks = dict(
                (
                    await db.execute(
                        select(Chunk.chunk_id, Chunk.sha256).where(
                            Chunk.tenant_id == TENANT, Chunk.doc_id == payload["document"]["doc_id"]
                        )
                    )
                ).all()
            )
            if (
                existing != 1
                or not doc
                or doc.sha256 != payload["document"]["sha256"]
                or doc.status != "ACTIVE"
                or actual_chunks != expected_chunks
            ):
                raise ValueError("Existing v1 tenant differs from workload; refusing overwrite")
            await check_existing_cache(db, payload)
            return "already_seeded"

        await db.execute(insert(Tenant).values(payload["tenant"]))
        await db.execute(insert(Document).values(payload["document"]))
        await db.execute(insert(Chunk), payload["chunks"])
        for model, key in CACHE_TABLES:
            if payload[key]:
                await db.execute(insert(model), payload[key])
    return "seeded"


def database_url():
    value = os.getenv("VERIHEALBENCH_DATABASE_URL") or Settings().database_url
    url = make_url(value)
    if url.host not in ("localhost", "127.0.0.1") or not REPLAY_DATABASE.fullmatch(url.database or ""):
        raise RuntimeError("Set VERIHEALBENCH_DATABASE_URL to an isolated local veriheal_phase3_replay_<12 hex> database")
    return url


async def run(workload_path, *, starting_cache=None, dry_run=False):
    workload = json.loads(Path(workload_path).read_bytes())
    path = Path(starting_cache) if starting_cache else Path(workload_path).with_name("starting_cache.json")
    payload = attach_cache(build_seed_payload(workload), workload, json.loads(path.read_bytes()))
    summary = {
        "tenant_id": str(TENANT),
        "document_id": str(payload["document"]["doc_id"]),
        "document_sha256": payload["document"]["sha256"],
        "chunk_count": len(payload["chunks"]),
        "cache_rows_included": True,
        **{key: len(payload[key]) for key in ("responses", "claims", "gaps")},
        "dry_run": dry_run,
    }
    if dry_run:
        summary["status"] = "validated_only"
        return summary
    engine = create_async_engine(database_url())
    try:
        summary["status"] = await seed_database(engine, payload)
    finally:
        await engine.dispose()
    return summary


def main():
    configure_event_loop()
    parser = argparse.ArgumentParser()
    parser.add_argument("--workload", type=Path, default=Path("data/processed/phase5/test_run_646c76c/workload.json"))
    parser.add_argument("--starting-cache", type=Path, help="Defaults to starting_cache.json beside workload.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.workload, starting_cache=args.starting_cache, dry_run=args.dry_run)), sort_keys=True))


if __name__ == "__main__":
    main()
