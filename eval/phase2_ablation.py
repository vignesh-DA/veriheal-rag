"""Four paired stages on the locked FinanceBench and CUAD test questions."""

import asyncio
import json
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
from veriheal.generation import generate, messages
from veriheal.verification import AtomicClaim, math_matches, quote_matches, verify

STAGES = ("naive", "hybrid", "gate", "verified")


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


def run():
    with FileLock(str(OUT / "ablation.lock"), timeout=0):
        evaluate()


def prediction(q, evidence, cache):
    k = q["query_id"]
    if k not in cache.done:
        prompt, selected, estimated = messages(q["question"], evidence["docs"], atomic=True)
        answer, usage, seconds, _ = generate(prompt, estimated, DATA, atomic=True)
        cache.save(
            {
                "query_id": k,
                "claims": answer.model_dump()["claims"],
                "usage": usage,
                "selected": [d["id"] for d in selected],
                "inference_latency_ms": 1000 * seconds,
            }
        )
    return cache.done[k]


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

    def prefetch_naive():
        for q in qs:
            prediction(q, dense[q["query_id"]], naive)

    # Use the daily request window while the local CPU ranks the same locked questions.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(prefetch_naive)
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
                response = prediction(q, evidence, cache)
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
    report(stages)


def report(stages):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    table = []
    for name, trace in stages.items():
        rows = list(trace.done.values())
        answered = [r for r in rows if r["claims"]]
        n = sum(len(r["claims"]) for r in rows)
        tp = sum(not r["answerable"] and not r["claims"] for r in rows)
        fp = sum(r["answerable"] and not r["claims"] for r in rows)
        fn = sum(bool(r["claims"]) and not r["answerable"] for r in rows)
        calc = sum(r["calcs"] for r in rows)
        table.append(
            {
                "stage": name,
                "queries": len(rows),
                "coverage": len(answered) / len(rows),
                "unsupported_pct": 100 * sum(r["unsupported"] for r in rows) / n if n else None,
                "citation_precision": sum(r["correct_citations"] for r in rows) / n if n else None,
                "abstention_f1": 2 * tp / (2 * tp + fp + fn),
                "math_accuracy": sum(r["math_pass"] for r in rows) / calc if calc else None,
                "p95_ms": float(np.percentile([r["system_ms"] for r in rows], 95)),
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
    fig.savefig(OUT / "risk_coverage.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    (OUT / "ablation.json").write_text(json.dumps(table, indent=2))
