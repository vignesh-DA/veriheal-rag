"""Phase 1 dense top-five retrieval and single-pass generation, followed by independent scoring."""

import argparse
import json
import logging
import subprocess
import time
from pathlib import Path

import numpy as np
from filelock import FileLock
from sqlalchemy import select

from eval.calibration import embed_queries
from scripts.ingest_corpus import ROOT, TENANT
from veriheal.db.models import Chunk, Document
from veriheal.db.runtime import run_database_task
from veriheal.db.session import engine
from veriheal.experiments import Checkpoint, fingerprint, read_rows
from veriheal.generation import MODEL, DailyLimit, generate, messages


async def predict(trace, winner, questions):
    from sentence_transformers import SentenceTransformer

    pending = [r for r in questions if r["financebench_id"] not in trace.done]
    if not pending:
        return
    model = SentenceTransformer(winner["model"], revision=winner["revision"], device="cpu")
    model.max_seq_length = 512
    for row in pending:
        started = time.perf_counter()
        vec = embed_queries(model, [row["question"]], winner["model"])[0]
        stmt = (
            select(
                Chunk.chunk_id,
                Chunk.contextualized_text,
                Chunk.page_numbers,
                Document.logical_doc_key,
            )
            .join(Document, Document.doc_id == Chunk.doc_id)
            .where(
                Chunk.tenant_id == TENANT, Chunk.invalid_at.is_(None), Document.status == "ACTIVE"
            )
            .order_by(Chunk.embedding.cosine_distance(vec))
            .limit(5)
        )
        async with engine.connect() as db:
            sources = [
                {"id": str(cid), "text": text, "pages": pages, "doc": doc}
                for cid, text, pages, doc in (await db.execute(stmt)).all()
            ]
        if not sources:
            raise ValueError("No indexed evidence; run ingestion before evaluation")
        prompt, selected, estimated = messages(row["question"], sources)
        retrieval_ms = 1000 * (time.perf_counter() - started)
        answer, usage, seconds, remaining = generate(prompt, estimated, ROOT)
        trace.save(
            {
                "query_id": row["financebench_id"],
                "split": "test",
                "status": "answered" if answer.claims else "abstained",
                "claims": answer.model_dump()["claims"],
                "evidence": selected,
                "prompt_tokens": usage["input_tokens"],
                "completion_tokens": usage["output_tokens"],
                "inference_latency_ms": seconds * 1000,
                "rate_limit_backoff_ms": usage["rate_limit_backoff_ms"],
                "stage_latency_ms": {"retrieval": retrieval_ms, "generation": seconds * 1000},
                "remaining_daily_requests": remaining,
            }
        )
        if remaining == "0" and row is not pending[-1]:
            raise DailyLimit("Provider daily quota exhausted; saved last response.")
    await engine.dispose()


def score(predictions, outputs, questions, config):
    import torch
    from transformers import AutoModelForSequenceClassification

    verifier = AutoModelForSequenceClassification.from_pretrained(
        config["verifier"], revision=config["verifier_revision"], trust_remote_code=True
    ).eval()
    for row in questions:
        qid = row["financebench_id"]
        if qid in outputs.done:
            continue
        pred = predictions.done[qid]
        gold = {(row["doc_name"], e["evidence_page_num"] + 1) for e in row["evidence"]}
        source = {s["id"]: s for s in pred["evidence"]}
        supported = citations = correct = 0
        for claim in pred["claims"]:
            ids = list(dict.fromkeys(claim["sources"]))
            citations += len(ids)
            correct += sum(
                i in source and any((source[i]["doc"], p) in gold for p in source[i]["pages"])
                for i in ids
            )
            premise = "\n".join(source[i]["text"] for i in ids if i in source)
            if premise and all(i in source for i in ids):
                with torch.inference_mode():
                    supported += int(
                        float(verifier.predict([(premise, claim["text"])]).item()) >= 0.5
                    )
        outputs.save(
            {
                **config,
                **{k: v for k, v in pred.items() if k != "run_id"},
                "baseline_name": "naive",
                "corpus_version": 1,
                "cache_hit": False,
                "query_class": "static",
                "top_rerank_score": None,
                "invalidation_source": "none",
                "claims_verified": supported,
                "claims_rejected": len(pred["claims"]) - supported,
                "citations": citations,
                "correct_citations": correct,
            }
        )
    rows = list(outputs.done.values())
    claims = sum(len(r["claims"]) for r in rows)
    citations = sum(r["citations"] for r in rows)
    metrics = {
        "queries": len(rows),
        "claims": claims,
        "citations": citations,
        "unsupported_claim_rate_pct": 100 * sum(r["claims_rejected"] for r in rows) / claims
        if claims
        else None,
        "citation_precision": sum(r["correct_citations"] for r in rows) / citations
        if citations
        else None,
        "abstention_f1": None,
        "gold_unanswerable_count": 0,
        "abstentions": sum(r["status"] == "abstained" for r in rows),
        "p95_latency_ms": float(
            np.percentile([sum(r["stage_latency_ms"].values()) for r in rows], 95)
        ),
    }
    print(json.dumps(metrics, indent=2))
    outputs.path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))


def run():
    from huggingface_hub import model_info

    winner = json.loads((ROOT / "embedding.json").read_text())["winner"]
    questions = [r for r in read_rows(ROOT / "eval_set.jsonl") if r["split"] == "test"]
    config = {
        "generator": MODEL,
        "temperature": 0,
        "embedding": winner,
        "dataset": fingerprint(json.loads(Path("data/corpus_manifest.json").read_text())),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    raw = Checkpoint(ROOT / "traces/phase1_predictions.jsonl", config)
    run_database_task(predict(raw, winner, questions))
    config["verifier"] = "vectara/hallucination_evaluation_model"
    config["verifier_revision"] = model_info(config["verifier"]).sha
    trace = Checkpoint(ROOT / "traces/phase1_naive_test.jsonl", config)
    score(raw, trace, questions, config)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["naive", "all"], required=True)
    parser.add_argument("--allow-schema-failures", action="store_true")
    args = parser.parse_args()
    if args.stage == "all":
        from eval.phase2_ablation import run as ablation

        try:
            ablation(allow_schema_failures=args.allow_schema_failures)
        except DailyLimit as exc:
            logging.getLogger(__name__).warning("Groq daily quota reached: %s", exc)
            raise SystemExit(75) from None
        from eval.phase2_calibration import OUT, milestone

        for stage in ("naive", "hybrid", "gate", "verified"):
            rows = list(read_rows(OUT / f"test_{stage}.jsonl"))
            candidates = [r["query_id"] for r in rows if r["table_reading_review"]]
            arithmetic = sum(len(r["arithmetic_hhem_disagreements"]) for r in rows)
            milestone(
                f"- {stage} scored {len(rows)} locked test queries. Deterministic arithmetic accepted {arithmetic} claims flagged by the independent HHEM audit. Table-reading cases for manual review ({len(candidates)}): {', '.join(candidates) or 'none'}."
            )
        milestone(
            "- Four-stage risk–coverage plot generated from the locked test traces at data/processed/phase2/risk_coverage.png."
        )
        raise SystemExit(0)
    try:
        with FileLock(str(ROOT / "baseline.lock"), timeout=0):
            run()
    except DailyLimit as exc:
        raise SystemExit(str(exc))
