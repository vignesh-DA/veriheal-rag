"""Phase 3 worker. Run each model in its own process on memory-constrained hosts."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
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
from veriheal.generation import (
    MODEL,
    DailyLimit,
    InvalidGeneration,
    generate_aicredits,
    messages,
)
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


def event(task, status, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "runs.jsonl").open("a", encoding="utf8") as f:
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

    def trace(name):
        path = base / (name + ".jsonl")
        if not path.is_file():
            return []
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
        return records

    # The prediction files can finish long before scoring and the final tests.
    brain = shared.parent.parent / "brain.md"
    if not brain.is_file() or "- [x] **Phase 2:**" not in brain.read_text(encoding="utf8"):
        return False
    ablation_path = base / "ablation.json"
    failures_path = base / "strict_failures_2048.jsonl"
    if not ablation_path.is_file() or not failures_path.is_file():
        return False
    expected_rows = trace("dense_test")
    expected = {r["query_id"] for r in expected_rows}
    if len(expected) != 258:
        return False

    failures = [json.loads(line) for line in failures_path.read_text(encoding="utf8").splitlines()]
    failure_ids = {stage: set() for stage in ("naive", "hybrid")}
    for row in failures:
        stage = row.get("stage")
        query_id = row.get("failed_query")
        if (
            stage not in failure_ids
            or row.get("error") != "json_validate_failed"
            or row.get("query_id") != f"{stage}:{query_id}"
            or query_id not in expected
            or query_id in failure_ids[stage]
        ):
            return False
        failure_ids[stage].add(query_id)
    if any(len(ids) != 2 for ids in failure_ids.values()) or len(failures) != 4:
        return False

    ablation = json.loads(ablation_path.read_text(encoding="utf8"))
    if not isinstance(ablation, list):
        return False
    reports = {r.get("stage"): r for r in ablation if isinstance(r, dict)}
    for stage in ("naive", "hybrid"):
        report = reports.get(stage, {})
        if (
            report.get("queries") != 258
            or report.get("schema_failures") != 2
            or set(report.get("schema_failure_ids", [])) != failure_ids[stage]
            or report.get("schema_failure_rate") != 2 / 258
        ):
            return False

    valid_ids = {}
    for stage in ("naive", "hybrid"):
        rows = trace("predictions_" + stage)
        valid_ids[stage] = {r["query_id"] for r in rows}
        if (
            valid_ids[stage] & failure_ids[stage]
            or valid_ids[stage] | failure_ids[stage] != expected
            or len(valid_ids[stage]) != 256
        ):
            return False

    expected_scores = {
        "naive": valid_ids["naive"],
        "hybrid": valid_ids["hybrid"],
        "gate": valid_ids["hybrid"],
        "verified": valid_ids["hybrid"],
    }
    return all(
        {r["query_id"] for r in trace("test_" + stage)} == ids
        for stage, ids in expected_scores.items()
    )


def main(task, shared, *, replay=False):
    sha = revision()
    out = OUT / "replays" / sha if replay else OUT
    if replay and task not in {"claims", "seed", "probe", "report"}:
        raise ValueError("Replay accepts local downstream stages only")
    if task == "generate" and not phase2_ready(shared):
        raise DailyLimit("Waiting for Phase 2 generation")
    cfg = config(shared)
    rows = questions("calibration") + questions("test")
    if len({q["query_id"] for q in rows}) != len(rows):
        raise ValueError("Overlapping IDs")
    cfg["suite"] = fingerprint(rows)
    locked(OUT / "seed_config.json", cfg)
    database = url()
    if replay:
        database = database.set(database="veriheal_phase3_replay_" + sha[:12])
    db = create_engine(database)
    with db.connect() as conn:
        if conn.scalar(select(Tenant.active_corpus_version).where(Tenant.tenant_id == TENANT)) != 1:
            raise RuntimeError("RBI v1 required")
    names = ["queries", "rank", "generate", "claims", "seed", "probe"]
    logs = {}
    if replay:
        hashes = {}
        for name in names[:3]:
            path = OUT / (name + ".jsonl")
            records = list(read_rows(path))
            run_id = fingerprint(dict(**cfg, task=name))
            by_id = {r["query_id"]: r for r in records}
            if (len(by_id) != len(records) or any(r["run_id"] != run_id for r in records)
                    or set(by_id) != {q["query_id"] for q in rows}):
                raise ValueError(f"Invalid replay input: {name}")
            logs[name] = SimpleNamespace(done=by_id, path=path)
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        cfg = dict(cfg, replay_commit=sha, input_sha256=hashes)
    for name in names:
        if name not in logs:
            logs[name] = Checkpoint(out / (name + ".jsonl"), dict(**cfg, task=name))
    if task == "report":
        from eval.phase3_report import report

        return report(rows, logs, cfg, out=out)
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
    if task == "generate":
        credentials = dotenv_values(shared.parent.parent / ".env")
        aicredits_key = os.getenv("AICREDITS_API_KEY") or credentials.get("AICREDITS_API_KEY")
        aicredits_url = os.getenv("AICREDITS_BASE_URL") or credentials.get("AICREDITS_BASE_URL")
        if aicredits_url != "https://api.aicredits.in/v1":
            raise ValueError("Unexpected AiCredits endpoint")
        if not aicredits_key:
            raise RuntimeError("AICREDITS_API_KEY is required")
    if task == "seed":
        model = nli_model()

    async def process():
        engine = create_async_engine(database)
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
                    row["provider"] = "aicredits"
                    if rank["score"] < cfg["thresholds"]["tau_rerank"]:
                        gap(db, q, v, rank["score"], "gate")
                        row.update(
                            status="abstained",
                            claims=[],
                            inference_latency_ms=0,
                            rate_limit_backoff_ms=0,
                        )
                    else:
                        prompt, selected, _size = messages(q["question"], rank["docs"], atomic=True)
                        try:
                            answer, usage, seconds, _ = generate_aicredits(
                                prompt,
                                api_key=aicredits_key,
                                base_url=aicredits_url,
                            )
                            row.update(
                                status="generated" if answer.claims else "insufficient",
                                claims=answer.model_dump()["claims"],
                                selected=[d["id"] for d in selected],
                                inference_latency_ms=seconds * 1000,
                                rate_limit_backoff_ms=usage["rate_limit_backoff_ms"],
                                usage=usage,
                            )
                        except InvalidGeneration as exc:
                            row.update(
                                status="json_validate_failed",
                                claims=[],
                                selected=[d["id"] for d in selected],
                                inference_latency_ms=exc.elapsed * 1000,
                                rate_limit_backoff_ms=exc.usage.get(
                                    "rate_limit_backoff_ms", 0.0
                                ),
                                usage=exc.usage,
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
                    timings = {}
                    hit = await query_cache(
                        engine,
                        TENANT,
                        AS_OF,
                        q["question"],
                        model,
                        tau_cache=cfg["cache"]["tau_cache"], timings=timings,
                    )
                    row.update(timings, similarity=hit["similarity"] if hit else None)
                    row["inference_latency_ms"] = timings["total_ms"]
                    row["rate_limit_backoff_ms"] = 0
                    row.update(expected=rid, returned=str(hit["response_id"]) if hit else None)
                    if rid:
                        async with engine.connect() as conn:
                            t = time.perf_counter()
                            paths = await lineage(conn, TENANT, UUID(rid))
                            row["audit_cte_ms"] = (time.perf_counter() - t) * 1000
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
    parser.add_argument("--replay", action="store_true")
    opts = parser.parse_args()
    if opts.replay and opts.task not in {"claims", "seed", "probe", "report"}:
        parser.error("--replay supports only claims, seed, probe and report")
    out = OUT / "replays" / revision() if opts.replay else OUT
    out.mkdir(parents=True, exist_ok=True)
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
        with FileLock(str(out / "worker.lock"), timeout=0):
            event(opts.task, "started", out)
            try:
                main(opts.task, opts.shared_data.resolve(), replay=opts.replay)
            except DailyLimit as exc:
                reason = (
                    "Phase2Pending"
                    if str(exc) == "Waiting for Phase 2 generation"
                    else "DailyLimit"
                )
                print(reason, flush=True)
                event(opts.task, reason, out)
                raise SystemExit(75) from None
            except Exception as exc:
                event(opts.task, type(exc).__name__, out)
                raise
            event(opts.task, "completed", out)
