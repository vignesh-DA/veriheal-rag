"""Isolated RBI v1 indexing and cache calibration. No held-out queries in this process."""

import json
import platform
import subprocess
import time
from datetime import date
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from filelock import FileLock
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from scripts.prepare_rbi import OUT, SOURCE, acquire
from veriheal.config import Settings
from veriheal.db.models import Chunk, Document, Tenant
from veriheal.db.runtime import run_database_task
from veriheal.experiments import Checkpoint, fingerprint, read_rows
from veriheal.ingestion.version_manager import publish, stage

TENANT = uuid5(NAMESPACE_URL, "urn:veriheal:rbi:2017")
MODEL = "Qwen/Qwen3-Embedding-0.6B"
REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
AS_OF = date.fromisoformat(SOURCE["issued"])


def url():
    u = make_url(Settings().database_url)
    if u.database != "veriheal_phase3" or u.host not in ("localhost", "127.0.0.1"):
        raise RuntimeError("Use isolated veriheal_phase3")
    return u


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def encoder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(MODEL, revision=REV, device="cpu", local_files_only=True)
    model.max_seq_length = 512
    return model


def questions(split):
    if split not in ("calibration", "test"):
        raise ValueError(split)
    rows = list(read_rows(Path(f"data/rbi_{split}.jsonl")))
    if (
        not rows
        or any(r["split"] != split for r in rows)
        or len({r["query_id"] for r in rows}) != len(rows)
    ):
        raise ValueError("Split integrity failure")
    return rows


def locked(path, record):
    if path.exists():
        if json.loads(path.read_bytes()) != record:
            raise ValueError(f"Conflicting lock {path}")
    else:
        with path.open("x", encoding="utf8") as f:
            json.dump(record, f, indent=2)


def encode(model, texts, *, query):
    prompt = model.prompts["query"] if query else ""
    if any(len(model.tokenizer(prompt + s)["input_ids"]) > 512 for s in texts):
        raise ValueError("Qwen input exceeds 512 tokens")
    kwargs = {"prompt_name": "query"} if query else {"prompt": ""}
    return model.encode(
        texts, batch_size=2, normalize_embeddings=True, show_progress_bar=False, **kwargs
    )


async def ingest(chunks):
    engine = create_async_engine(url())
    try:
        async with engine.begin() as db:
            await db.execute(
                insert(Tenant)
                .values(tenant_id=TENANT, name="RBI 2017", active_corpus_version=0)
                .on_conflict_do_nothing()
            )
            doc = (
                await db.execute(
                    select(Document.doc_id, Document.status, Document.sha256).where(
                        Document.tenant_id == TENANT, Document.version_num == 1
                    )
                )
            ).one_or_none()
        if not doc:
            did = await stage(
                engine,
                TENANT,
                {
                    "title": SOURCE["circular"],
                    "logical_doc_key": "rbi-p2p",
                    "version_num": 1,
                    "domain": "regulatory",
                    "file_path": SOURCE["path"],
                    "sha256": SOURCE["sha256"],
                    "effective_date": AS_OF,
                },
                chunks,
            )
        else:
            did = doc.doc_id
            if doc.sha256 != SOURCE["sha256"] or doc.status not in ("ACTIVE", "STAGING"):
                raise ValueError("Unexpected corpus")
        async with engine.connect() as db:
            hashes = (
                await db.scalars(
                    select(Chunk.sha256)
                    .where(Chunk.doc_id == did, Chunk.invalid_at.is_(None))
                    .order_by(Chunk.chunk_index)
                )
            ).all()
        if hashes != [r["sha256"] for r in chunks]:
            raise ValueError("Indexed chunks differ")
        if not doc or doc.status == "STAGING":
            await publish(engine, TENANT, did, expected_version=0)
        print("RBI v1 verified", len(hashes), flush=True)
    finally:
        await engine.dispose()


def cutoff(rows):
    if not rows or any(r["split"] != "calibration" or not np.isfinite(r["score"]) for r in rows):
        raise ValueError("Expected finite calibration pairs")
    negatives = [r["score"] for r in rows if not r["positive"]]
    positives = [r["score"] for r in rows if r["positive"]]
    if not positives or not negatives:
        raise ValueError("Need both classes")
    # Highest recall among observed positive thresholds with zero accepted negatives.
    safe = [s for s in positives if s > max(negatives)]
    return min(safe) if safe else None


def main():
    url()
    acquire()
    rows = questions("calibration")
    chunks = list(read_rows(OUT / "chunks.jsonl"))
    cfg = {
        "dataset": SOURCE["sha256"],
        "chunks": fingerprint(chunks),
        "model": MODEL,
        "revision": REV,
        "hardware": platform.processor(),
        "seed": 42,
        "device": "cpu",
        "split": "calibration",
        "questions": fingerprint(rows),
        "query_prompt": "query",
        "max_length": 512,
        "experiment": "E10",
    }
    vectors = Checkpoint(OUT / "doc_vectors.jsonl", cfg)
    pairs = Checkpoint(OUT / "cache_pairs.jsonl", cfg)
    model = None
    for i in range(0, len(chunks), 4):
        pending = [c for c in chunks[i : i + 4] if str(c["chunk_index"]) not in vectors.done]
        if pending:
            if model is None:
                model = encoder()
            vs = encode(model, [c["contextualized_text"] for c in pending], query=False)
            for c, v in zip(pending, vs, strict=True):
                vectors.save(
                    {"query_id": str(c["chunk_index"]), "vector": v.tolist(), "git_sha": revision()}
                )
            print("Documents", len(vectors.done), flush=True)
    for c in chunks:
        c["embedding"] = vectors.done[str(c["chunk_index"])]["vector"]
    run_database_task(ingest(chunks))
    for i in range(0, len(rows), 4):
        group = rows[i : i + 4]
        if len(group) != 4 or len({r["query_id"].rsplit("-", 1)[0] for r in group}) != 1:
            raise ValueError("Invalid contrast group")
        if all(r["query_id"] + suffix in pairs.done for r in group for suffix in ("+", "-")):
            continue
        if model is None:
            model = encoder()
        start = time.perf_counter()
        vs = encode(model, [r[k] for k in ("question", "paraphrase") for r in group], query=True)
        elapsed = (time.perf_counter() - start) * 1000
        for j, r in enumerate(group):
            for idx, suffix in [(j, "+"), (j ^ 2, "-")]:
                key = r["query_id"] + suffix
                if key not in pairs.done:
                    pairs.save(
                        {
                            "query_id": key,
                            "anchor": r["question"],
                            "candidate": group[idx]["paraphrase"],
                            "positive": j == idx,
                            "score": float(np.clip(vs[j] @ vs[4 + idx], -1, 1)),
                            "split": "calibration",
                            "batch_inference_latency_ms": elapsed,
                            "rate_limit_backoff_ms": 0,
                            "git_sha": revision(),
                        }
                    )
    trace = list(pairs.done.values())
    if len(trace) != 2 * len(rows):
        raise ValueError("Incomplete calibration")
    locked(
        OUT / "cache_lock.json",
        dict(
            **cfg,
            tau_cache=cutoff(trace),
            trace=fingerprint(trace),
            objective="Maximum recall at zero observed false positives",
            git_sha=trace[-1]["git_sha"],
        ),
    )
    print("Calibration saved", flush=True)


if __name__ == "__main__":
    with FileLock(str(OUT / "worker.lock"), timeout=0):
        main()
