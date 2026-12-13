"""Four paired stages on the locked FinanceBench and CUAD test questions."""

import asyncio
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
from filelock import FileLock
from sqlalchemy import create_engine, select

from eval.phase2_calibration import DATA, OUT, nli_model, questions, retrieve
from scripts.ingest_corpus import TENANT
from scripts.ingest_cuad import CUAD
from veriheal.abstention import gate as abstain
from veriheal.config import Settings
from veriheal.db.models import Chunk, Document
from veriheal.experiments import Checkpoint, fingerprint
from veriheal.generation import ATOMIC_MAX_OUTPUT, InvalidGeneration, generate, messages
from veriheal.verification import AtomicClaim, math_matches, quote_matches, verify

STAGES = ("naive", "hybrid", "gate", "verified")
LOG = logging.getLogger(__name__)


def dense_results(qs, winner):
    from sentence_transformers import SentenceTransformer

    trace = Checkpoint(
        OUT / "dense_test.jsonl", {"queries": fingerprint(qs), "winner": winner, "prompt": "query"}
    )
    if len(trace.done) == len(qs):
        return trace.done
    encoder = SentenceTransformer(winner["model"], revision=winner["revision"], device="cpu")
    encoder.max_seq_length = 512
    engine = create_engine(Settings().database_url)
    for q in qs:
        if q["query_id"] in trace.done:
            continue
        start = time.perf_counter()
        vec = encoder.encode(q["question"], prompt_name="query", normalize_embeddings=True)
        scope = q["doc"]
        stmt = (
            select(
                Chunk.chunk_id,
                Chunk.raw_text,
                Document.logical_doc_key,
                Chunk.page_numbers,
                Chunk.embedding.cosine_distance(vec),
            )
            .join(Document, Document.doc_id == Chunk.doc_id)
            .where(
                Chunk.tenant_id == (CUAD if scope else TENANT),
                Document.status == "ACTIVE",
                Chunk.invalid_at.is_(None),
            )
        )
        if scope:
            stmt = stmt.where(Document.logical_doc_key == scope)
        with engine.connect() as db:
            hits = db.execute(stmt.order_by(Chunk.embedding.cosine_distance(vec)).limit(5)).all()
        if not hits:
            raise ValueError("Empty index")
        trace.save(
            {
                "query_id": q["query_id"],
                "vector": vec.tolist(),
                "score": 1.0 - float(hits[0][-1]),
                "docs": [
                    {"id": str(i), "text": t, "doc": d, "pages": p}
                    for i, t, d, p, _distance in hits
                ],
                "retrieval_ms": (time.perf_counter() - start) * 1000,
            }
        )
    return trace.done


def correct_citation(q, source):
    if q["domain"] == "finance":
        return source["doc"] == q["document"] and bool(
            set(source["pages"]) & {e["evidence_page_num"] + 1 for e in q["gold"]}
        )
    return source["doc"] == q["doc"] and any(
        " ".join(a["text"].split()) in " ".join(source["text"].split()) for a in q["answers"]
    )


def run(*, allow_schema_failures=False):
    with FileLock(str(OUT / "ablation.lock"), timeout=0):
        if allow_schema_failures:
            report_saved()
        else:
            evaluate()


def prediction(q, evidence, cache):
    k = q["query_id"]
    if k not in cache.done:
        prompt, selected, estimated = messages(q["question"], evidence["docs"], atomic=True)
        try:
            answer, usage, seconds, _ = generate(prompt, estimated, DATA, atomic=True, provider="aicredits")
        except Exception as error:
            LOG.error("Generation failed for %s (%s)", k, type(error).__name__)
            raise
        cache.save(
            {
                "query_id": k,
                "max_completion_tokens": ATOMIC_MAX_OUTPUT,
                "provider": "aicredits",
                "claims": answer.model_dump()["claims"],
                "usage": usage,
                "selected": [d["id"] for d in selected],
                "inference_latency_ms": 1000 * seconds,
            }
        )
    return cache.done[k]


def log_prefetch_failure(future):
    error = future.exception()
    if error is not None:
        LOG.error("Naive generation paused during reranking (%s)", type(error).__name__)


def evaluate():
    thresholds = json.loads((OUT / "thresholds.json").read_text())
    qs = questions("test")
    winner = json.loads((DATA / "embedding.json").read_text())["winner"]
    dense = dense_results(qs, winner)
    cfg = {
        "questions": fingerprint(qs),
        "dense": fingerprint(dense),
        "thresholds": thresholds,
        "generator": "openai/gpt-oss-120b",
        "schema": "atomic-v2",
        "query_prompt": "query",
    }
    naive = Checkpoint(OUT / "predictions_naive.jsonl", dict(**cfg, stage="naive"))

    failures = Checkpoint(
        OUT / f"strict_failures_{ATOMIC_MAX_OUTPUT}.jsonl",
        {**cfg, "max_completion_tokens": ATOMIC_MAX_OUTPUT},
    )
    deferred = {(r["stage"], r["failed_query"]) for r in failures.done.values()}

    def defer(stage, key):
        failures.save(
            {
                "query_id": stage + ":" + key,
                "stage": stage,
                "failed_query": key,
                "error": "json_validate_failed",
            }
        )
        deferred.add((stage, key))

    def prefetch_naive():
        for q in qs:
            if ("naive", q["query_id"]) in deferred:
                continue
            try:
                prediction(q, dense[q["query_id"]], naive)
            except InvalidGeneration:
                defer("naive", q["query_id"])

    # Use the daily request window while the local CPU ranks the same locked questions.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(prefetch_naive)
        pending.add_done_callback(log_prefetch_failure)
        ranked = {r["query_id"]: r for r in retrieve("test")}
        pending.result()
    cfg["ranked"] = fingerprint(ranked)
    model = nli_model()
    engine = create_engine(Settings().database_url)
    stages = {
        stage: Checkpoint(OUT / f"test_{stage}.jsonl", dict(**cfg, stage=stage)) for stage in STAGES
    }
    generations = {
        "naive": naive,
        "hybrid": Checkpoint(OUT / "predictions_hybrid.jsonl", dict(**cfg, stage="hybrid")),
    }
    for q in qs:
        k = q["query_id"]
        for stage, trace in stages.items():
            source_stage = "naive" if stage == "naive" else "hybrid"
            if (source_stage, k) in deferred:
                continue
            if k in trace.done:
                continue
            evidence = dense[k] if stage == "naive" else ranked[k]
            confidence = evidence["score"]
            gate = stage in ("gate", "verified") and abstain(
                k,
                q["question"],
                CUAD if q["doc"] else TENANT,
                q["domain"],
                dense[k]["vector"],
                confidence,
                thresholds["tau_rerank"],
                engine,
            )
            latency = evidence["retrieval_ms"]
            inference = backoff = 0.0
            if gate:
                claims = []
            elif stage in ("gate", "verified"):
                previous = stages["hybrid"].done[k]
                claims = [AtomicClaim(**c) for c in previous["claims"]]
                inference = previous["inference_latency_ms"]
                backoff = previous["rate_limit_backoff_ms"]
            else:
                cache = generations[stage]
                try:
                    response = prediction(q, evidence, cache)
                except InvalidGeneration:
                    defer(stage, k)
                    continue
                claims = [AtomicClaim(**c) for c in response["claims"]]
                inference = response["inference_latency_ms"]
                backoff = response["usage"]["rate_limit_backoff_ms"]
            prediction_stage = "naive" if stage == "naive" else "hybrid"
            visible = generations[prediction_stage].done.get(k, {}).get("selected", [])
            sources = {d["id"]: d for d in evidence["docs"] if d["id"] in visible}
            if stage == "verified" and claims:
                start = time.perf_counter()
                checks = asyncio.run(
                    verify(
                        claims,
                        {i: d["text"] for i, d in sources.items()},
                        model,
                        thresholds["tau_nli"],
                    )
                )
                if not all(checks):
                    claims = []
                latency += (time.perf_counter() - start) * 1000
            # Score independently against full cited evidence for comparability across stages.
            unsupported = correct = math_pass = calcs = 0
            numeric_disagreements = []
            table_candidates = []
            for c in claims:
                src = sources.get(c.source_id)
                hhem_supported = bool(src and model.predict([(src["text"], c.text)]).item() >= 0.5)
                if c.calculation is not None:
                    supported = bool(
                        src
                        and quote_matches(c.verbatim_quote, src["text"])
                        and math_matches(c.calculation, c.verbatim_quote, c.text)
                    )
                    if supported and not hhem_supported:
                        numeric_disagreements.append(c.model_dump())
                else:
                    supported = hhem_supported
                if (
                    not hhem_supported
                    and c.calculation is None
                    and src
                    and "|" in src["text"]
                    and re.search(r"\d", c.text)
                    and quote_matches(c.verbatim_quote, src["text"])
                ):
                    table_candidates.append(c.model_dump())
                unsupported += int(not supported)
                correct += int(bool(src and correct_citation(q, src)))
                if c.calculation:
                    calcs += 1
                    math_pass += int(math_matches(c.calculation, c.verbatim_quote, c.text))
            trace.save(
                {
                    "query_id": k,
                    "split": "test",
                    "domain": q["domain"],
                    "answerable": bool(q["answers"]),
                    "provider": None if gate else generations[prediction_stage].done[k].get(
                        "provider", "groq"
                    ),
                    "status": "answered" if claims else "abstained",
                    "claims": [c.model_dump() for c in claims],
                    "unsupported": unsupported,
                    "arithmetic_hhem_disagreements": numeric_disagreements,
                    "table_reading_review": table_candidates,
                    "query_prompt": "query",
                    "correct_citations": correct,
                    "calcs": calcs,
                    "math_pass": math_pass,
                    "confidence": confidence,
                    "rerank_score": confidence if stage != "naive" else None,
                    "gate": gate,
                    "inference_latency_ms": inference,
                    "rate_limit_backoff_ms": backoff,
                    "system_ms": latency + inference,
                }
            )
    if deferred:
        raise InvalidGeneration(f"Pending strict-output failures: {sorted(deferred)}")
    report(stages)


def report_saved():
    from types import SimpleNamespace

    def load(name, config=None):
        rows = [json.loads(line) for line in (OUT / f"{name}.jsonl").read_bytes().splitlines()]
        indexed = {r["query_id"]: r for r in rows}
        if len(rows) != len(indexed) or (config and any(
            r["run_id"] != fingerprint(config) for r in rows
        )):
            raise ValueError(f"Invalid checkpoint identity or duplicate IDs in {name}")
        return indexed

    qs = questions("test")
    locked = {q["query_id"] for q in qs}
    if len(locked) != len(qs):
        raise ValueError("Duplicate locked query IDs")
    cfg = {"questions": fingerprint(qs), "dense": fingerprint(load("dense_test")),
               "thresholds": json.loads((OUT / "thresholds.json").read_text()),
               "generator": "openai/gpt-oss-120b", "schema": "atomic-v2", "query_prompt": "query"}
    naive = load("predictions_naive", dict(cfg, stage="naive"))
    failures = load(f"strict_failures_{ATOMIC_MAX_OUTPUT}", dict(cfg, max_completion_tokens=ATOMIC_MAX_OUTPUT))
    cfg["ranked"] = fingerprint(load("test_retrieval"))
    hybrid = load("predictions_hybrid", dict(cfg, stage="hybrid"))
    paired = naive.keys() & hybrid.keys()
    stages, primary, sensitivity, missing = {}, {}, {}, {}
    for stage in STAGES:
        source = "naive" if stage == "naive" else "hybrid"
        predictions = naive if source == "naive" else hybrid
        absent = locked - predictions.keys()
        logged = {r["failed_query"] for r in failures.values()
                  if r["stage"] == source and r["error"] == "json_validate_failed"}
        rows = load(f"test_{stage}", dict(cfg, stage=stage))
        if set(rows) != set(predictions) or set(rows) - locked or absent != logged:
            raise ValueError(f"Incomplete or unmatched failure evidence for {stage}")
        missing[source] = sorted(absent)
        stages[stage] = SimpleNamespace(done=rows)
        sensitivity[stage] = {k:v for k,v in rows.items() if k in paired}
        primary[stage] = dict(rows)
        for q in qs:
            if q["query_id"] in absent:
                primary[stage][q["query_id"]] = {"schema_failure": True, "claims": [],
                    "answerable": bool(q["answers"]), "unsupported": 0, "correct_citations": 0,
                    "calcs": 0, "math_pass": 0}
    report(stages, missing, primary)
    report(stages, missing, sensitivity, suffix="_paired_valid")


def report(stages, failures_by_stage=None, rows_by_stage=None, suffix=""):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    table = []
    for name, trace in stages.items():
        rows = list((rows_by_stage or {}).get(name, trace.done).values())
        answered = [r for r in rows if r["claims"]]
        n = sum(len(r["claims"]) for r in rows)
        label_rows = [r for r in rows if not r.get("schema_failure")]
        tp = sum(not r["answerable"] and not r["claims"] for r in label_rows)
        fp = sum(r["answerable"] and not r["claims"] for r in label_rows)
        fn = sum(bool(r["claims"]) and not r["answerable"] for r in label_rows)
        calc = sum(r["calcs"] for r in rows)
        table.append(
            {
                "stage": name,
                "queries": len(rows),
                "schema_failures": sum(bool(r.get("schema_failure")) for r in rows),
                "schema_failure_ids": (failures_by_stage or {}).get(
                    "naive" if name == "naive" else "hybrid", []
                ),
                "schema_failure_rate": sum(bool(r.get("schema_failure")) for r in rows) / len(rows),
                "decision_accuracy": sum(bool(r["claims"]) == r["answerable"] for r in label_rows) / len(rows),
                "coverage": len(answered) / len(rows),
                "unsupported_pct": 100 * sum(r["unsupported"] for r in rows) / n if n else None,
                "citation_precision": sum(r["correct_citations"] for r in rows) / n if n else None,
                "abstention_f1": 2 * tp / (2 * tp + fp + fn),
                "math_accuracy": sum(r["math_pass"] for r in rows) / calc if calc else None,
                "p95_ms": float(np.percentile([r["system_ms"] for r in label_rows], 95)),
                "p95_inference_latency_ms": float(
                    np.percentile([r["inference_latency_ms"] for r in label_rows], 95)
                ),
            }
        )
        ordered = sorted(answered, key=lambda r: -r["confidence"])
        if ordered:
            risk = np.cumsum([bool(r["unsupported"]) for r in ordered]) / np.arange(
                1, len(ordered) + 1
            )
            ax.step(np.arange(1, len(ordered) + 1) / len(rows), risk, label=name)
    ax.set(
        xlabel="Coverage (fraction of all test questions)",
        ylabel="Answered questions with unsupported claims (fraction)",
    )
    ax.legend()
    fig.savefig(OUT / f"risk_coverage{suffix}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"risk_coverage{suffix}.pdf", bbox_inches="tight")
    plt.close(fig)
    target = OUT / f"ablation{suffix}.json"
    target.write_text(json.dumps(table, indent=2))
