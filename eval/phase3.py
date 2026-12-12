"""Phase 3 worker. Run each model in its own process on memory-constrained hosts."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid5

from dotenv import dotenv_values
from filelock import FileLock
from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import create_async_engine

from eval.phase2_calibration import HHEM, RERANK, nli_model
from scripts.index_rbi import (
    AS_OF,
    OUT,
    TENANT,
    cutoff,
    encode,
    encoder,
    locked,
    questions,
    revision,
    url,
)
from veriheal.db.models import CachedResponse, KnowledgeGap, Tenant
from veriheal.db.runtime import run_database_task
from veriheal.experiments import Checkpoint, fingerprint, read_rows
from veriheal.generation import MODEL, DailyLimit, generate, messages
from veriheal.healing.cache_graph import lineage, query_cache, store
from veriheal.hybrid import HybridRetriever
from veriheal.verification import AtomicClaim


def config(shared):
    if not (shared / "groq_budget.json").is_file():
        raise ValueError("Missing shared Groq ledger")
    lock = json.loads((shared / "phase2/thresholds.json").read_bytes())
    if lock["split"] != "calibration" or lock["hhem"] != HHEM or lock["reranker"] != RERANK:
        raise ValueError("Unexpected Phase 2 calibration")
    for key in ("nli", "retrieval"):
        if fingerprint(list(read_rows(shared / f"phase2/calibration_{key}.jsonl"))) != lock[key]:
            raise ValueError("Calibration fingerprint mismatch")
    cache = json.loads((OUT / "cache_lock.json").read_bytes())
    pairs = list(read_rows(OUT / "cache_pairs.jsonl"))
    if (
        cache["trace"] != fingerprint(pairs)
        or cache["tau_cache"] != cutoff(pairs)
        or cache["questions"] != fingerprint(questions("calibration"))
    ):
        raise ValueError("Invalid cache lock")
    return {
        "cache": cache,
        "thresholds": lock,
        "generator": MODEL,
        "temperature": 0,
        "reranker": "BAAI/bge-reranker-v2-m3",
        "verifier": "vectara/hallucination_evaluation_model",
        "corpus_version": 1,
        "experiment": "E11",
    }


def gap(db, q, v, score, reason):
    with db.begin() as conn:
        conn.execute(
            insert(KnowledgeGap)
            .values(
                gap_id=uuid5(TENANT, q["query_id"]),
                tenant_id=TENANT,
                query_text=q["question"],
                query_embedding=v,
                structured_features={"query_id": q["query_id"], "reason": reason},
                domain="regulatory",
                as_of_date=AS_OF,
                top_rerank_score=score,
                status="OPEN",
            )
            .on_conflict_do_nothing()
        )


def event(task, status):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "runs.jsonl").open("a", encoding="utf8") as f:
        f.write(
            json.dumps(
                {
                    "task": task,
                    "status": status,
                    "git_sha": revision(),
                    "timestamp": datetime.now(UTC).isoformat(),
                }
            )
            + "\n"
        )


def phase2_ready(shared):
    base = shared / "phase2"

    def keys(name):
        path = base / (name + ".jsonl")
        if not path.is_file():
            return set()
        # Read only complete checkpoints. Another process may be appending.
        with path.open("rb") as stream:
            records = [json.loads(line) for line in stream if line.endswith(b"\n")]
        ids = {r["query_id"] for r in records}
        if len(ids) != len(records) or len({r["run_id"] for r in records}) > 1:
            raise ValueError("Mixed or duplicate Phase 2 traces")
        if name.startswith("predictions") and any(
            not isinstance(r.get("claims"), list) or "usage" not in r for r in records
        ):
            raise ValueError("Malformed Phase 2 predictions")
        return ids

    # The prediction files can finish long before scoring and the final tests.
    brain = shared.parent.parent / "brain.md"
    if not brain.is_file() or "- [x] **Phase 2:**" not in brain.read_text(encoding="utf8"):
        return False
    if not (base / "ablation.json").is_file():
        return False
    expected = keys("dense_test")
    return (
        len(expected) == 258
        and keys("predictions_naive") == expected
        and keys("predictions_hybrid") == expected
        and all(keys("test_" + s) == expected for s in ("naive", "hybrid", "gate", "verified"))
    )


def main(task, shared):
    if task == "generate" and not phase2_ready(shared):
        raise DailyLimit("Waiting for Phase 2 generation")
    cfg = config(shared)
    rows = questions("calibration") + questions("test")
    if len({q["query_id"] for q in rows}) != len(rows):
        raise ValueError("Overlapping IDs")
    cfg["suite"] = fingerprint(rows)
    locked(OUT / "seed_config.json", cfg)
    db = create_engine(url())
    with db.connect() as conn:
        if conn.scalar(select(Tenant.active_corpus_version).where(Tenant.tenant_id == TENANT)) != 1:
            raise RuntimeError("RBI v1 required")
    names = ["queries", "rank", "generate", "claims", "seed", "probe"]
    logs = {n: Checkpoint(OUT / (n + ".jsonl"), dict(**cfg, task=n)) for n in names}
    if task == "report":
        from eval.phase3_report import report

        return report(rows, logs, cfg)
    pending = [q for q in rows if q["query_id"] not in logs[task].done]
    if not pending:
        return
    for prior in names[: names.index(task)]:
        if set(logs[prior].done) != {q["query_id"] for q in rows}:
            raise ValueError(f"Finish {prior} first")
    if task in ("queries", "claims", "probe"):
        model = encoder()
    if task == "rank":
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(cfg["reranker"], revision=RERANK, device="cpu", local_files_only=True)
        model.max_length = 512
    if task == "generate" and not os.getenv("GROQ_API_KEY"):
        key = dotenv_values(shared.parent.parent / ".env").get("GROQ_API_KEY")
        if key:
            os.environ["GROQ_API_KEY"] = key
    if task == "seed":
        model = nli_model()
    sha = revision()

    async def process():
        engine = create_async_engine(url())
        try:
            for q in pending:
                k = q["query_id"]
                row = {"query_id": k, "split": q["split"], "git_sha": sha}
                v = logs["queries"].done.get(k, {}).get("vector")
                rank = logs["rank"].done.get(k, {})
                response = logs["generate"].done.get(k, {})
                start = time.perf_counter()
                if task == "queries":
                    row["vector"] = encode(model, [q["question"]], query=True)[0].tolist()
                elif task == "rank":
                    retriever = HybridRetriever(
                        database=db,
                        query_vector=v,
                        reranker=model,
                        tenant=str(TENANT),
                        scope="rbi-p2p",
                    )
                    docs = retriever.invoke(q["question"])
                    if not docs:
                        raise RuntimeError("Missing RBI evidence")
                    row.update(
                        score=docs[0].metadata["rerank_score"],
                        docs=[
                            {
                                "id": d.metadata["id"],
                                "text": d.page_content,
                                "pages": d.metadata["pages"],
                                "score": d.metadata["rerank_score"],
                            }
                            for d in docs
                        ],
                    )
                elif task == "generate":
                    if rank["score"] < cfg["thresholds"]["tau_rerank"]:
                        gap(db, q, v, rank["score"], "gate")
                        row.update(
                            status="abstained",
                            claims=[],
                            inference_latency_ms=0,
                            rate_limit_backoff_ms=0,
                        )
                    else:
                        prompt, selected, size = messages(q["question"], rank["docs"], atomic=True)
                        answer, usage, seconds, _ = generate(prompt, size, shared, atomic=True)
                        row.update(
                            status="generated" if answer.claims else "insufficient",
                            claims=answer.model_dump()["claims"],
                            selected=[d["id"] for d in selected],
                            inference_latency_ms=seconds * 1000,
                            rate_limit_backoff_ms=usage["rate_limit_backoff_ms"],
                            usage=usage,
                        )
                elif task == "claims":
                    texts = [c["text"] for c in response["claims"]]
                    row["vectors"] = encode(model, texts, query=False).tolist() if texts else []
                elif task == "seed":
                    rid = uuid5(TENANT, logs["seed"].run_id + k)
                    reason = response["status"]
                    claims = [AtomicClaim(**c) for c in response["claims"]]
                    if claims:
                        try:
                            if not all(c.source_id in response["selected"] for c in claims):
                                raise ValueError("Citation outside prompt")
                            async with engine.connect() as conn:
                                existing = await conn.scalar(
                                    select(CachedResponse.response_id).where(
                                        CachedResponse.tenant_id == TENANT,
                                        CachedResponse.response_id == rid,
                                    )
                                )
                            if not existing:
                                await store(
                                    engine,
                                    TENANT,
                                    AS_OF,
                                    q["question"],
                                    v,
                                    claims,
                                    logs["claims"].done[k]["vectors"],
                                    expected_version=1,
                                    model=model,
                                    tau_nli=cfg["thresholds"]["tau_nli"],
                                    response_id=rid,
                                )
                            reason = "cached"
                        except ValueError as exc:
                            if str(exc) not in {
                                "Citation outside prompt",
                                "Unsupported textual claim",
                                "Invalid calculation",
                                "Missing live source, quote or PDF location",
                            }:
                                raise
                            reason = str(exc)
                    if reason != "cached":
                        gap(db, q, v, rank["score"], reason)
                    row.update(status=reason, response_id=str(rid) if reason == "cached" else None)
                elif task == "probe":
                    rid = logs["seed"].done[k]["response_id"]
                    hit = await query_cache(
                        engine,
                        TENANT,
                        AS_OF,
                        q["question"],
                        model,
                        tau_cache=cfg["cache"]["tau_cache"],
                    )
                    row["inference_latency_ms"] = (time.perf_counter() - start) * 1000
                    row["rate_limit_backoff_ms"] = 0
                    row.update(expected=rid, returned=str(hit["response_id"]) if hit else None)
                    if rid:
                        async with engine.connect() as conn:
                            t = time.perf_counter()
                            paths = await lineage(conn, TENANT, UUID(rid))
                            row["cte_ms"] = (time.perf_counter() - t) * 1000
                            if len(paths) != len(response["claims"]) or not all(
                                p.live and p.bboxes for p in paths
                            ):
                                raise RuntimeError("Incomplete lineage")
                            row["paths"] = json.loads(
                                json.dumps([dict(p) for p in paths], default=str)
                            )
                row["elapsed_ms"] = (time.perf_counter() - start) * 1000
                logs[task].save(row)
                print(task, k, flush=True)
        finally:
            await engine.dispose()

    run_database_task(process())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared-data", type=Path, required=True)
    parser.add_argument(
        "--task",
        choices=["queries", "rank", "generate", "claims", "seed", "probe", "report", "all"],
        required=True,
    )
    opts = parser.parse_args()
    if opts.task == "all":
        for stage in ["queries", "rank", "generate", "claims", "seed", "probe", "report"]:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eval.phase3",
                    "--task",
                    stage,
                    "--shared-data",
                    str(opts.shared_data),
                ],
                check=False,
            )
            if result.returncode:
                raise SystemExit(result.returncode)
    else:
        with FileLock(str(OUT / "worker.lock"), timeout=0):
            event(opts.task, "started")
            try:
                main(opts.task, opts.shared_data.resolve())
            except DailyLimit as exc:
                reason = (
                    "Phase2Pending"
                    if str(exc) == "Waiting for Phase 2 generation"
                    else "DailyLimit"
                )
                print(reason, flush=True)
                event(opts.task, reason)
                raise SystemExit(75) from None
            except Exception as exc:
                event(opts.task, type(exc).__name__)
                raise
            event(opts.task, "completed")
