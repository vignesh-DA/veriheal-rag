"""Calibration-only, resumable operating point selection."""

import gc
import json
import math
import time
from pathlib import Path

from filelock import FileLock
from sqlalchemy import create_engine

from scripts.ingest_corpus import ROOT as DATA
from scripts.ingest_corpus import TENANT
from scripts.ingest_cuad import CUAD
from scripts.prepare_cuad import ROOT
from veriheal.config import Settings
from veriheal.experiments import Checkpoint, fingerprint, read_rows
from veriheal.hybrid import HybridRetriever

OUT = Path("data/processed/phase2")
RERANK = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
HHEM = "de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8"


def questions(split):
    finance = [
        {
            "query_id": r["financebench_id"],
            "question": r["question"],
            "doc": "",
            "split": split,
            "answers": [r["answer"]],
            "gold": r["evidence"],
            "domain": "finance",
            "document": r["doc_name"],
        }
        for r in read_rows(DATA / "eval_set.jsonl")
        if r["split"] == split
    ]
    return finance + [
        dict(r, domain="legal") for r in read_rows(ROOT / "questions.jsonl") if r["split"] == split
    ]


def operating_point(rows, field):
    labels = [bool(r["positive"]) for r in rows]
    if set(labels) != {False, True}:
        raise ValueError("Both calibration classes required")
    values = sorted({r[field] for r in rows})
    if not all(map(math.isfinite, values)):
        raise ValueError("Nonfinite calibration score")

    def quality(t):
        correct = sum((r[field] >= t) == y for r, y in zip(rows, labels, strict=True) if y) / sum(
            labels
        )
        specificity = sum(
            (r[field] >= t) == y for r, y in zip(rows, labels, strict=True) if not y
        ) / labels.count(False)
        return (correct + specificity) / 2, t

    return max(values + [math.nextafter(values[-1], math.inf)], key=quality)


def retrieve(split):
    from sentence_transformers import CrossEncoder, SentenceTransformer

    rows = questions(split)
    winner = json.loads((DATA / "embedding.json").read_text())["winner"]
    trace = Checkpoint(
        OUT / f"{split}_retrieval.jsonl",
        {
            "queries": fingerprint(rows),
            "winner": winner,
            "rerank": RERANK,
            "query_prompt": "query",
            "rrf": 60,
            "depth": 40,
        },
    )
    pending = [q for q in rows if q["query_id"] not in trace.done]
    if pending:
        vectors = Checkpoint(
            OUT / f"{split}_query_vectors.jsonl",
            {"queries": fingerprint(rows), "encoder": winner["revision"], "query_prompt": "query"},
        )
        missing = [q for q in pending if q["query_id"] not in vectors.done]
        if missing:
            enc = SentenceTransformer(winner["model"], revision=winner["revision"], device="cpu")
            enc.max_seq_length = 512
            for q in missing:
                start = time.perf_counter()
                vector = enc.encode(q["question"], prompt_name="query", normalize_embeddings=True)
                vectors.save(
                    {
                        "query_id": q["query_id"],
                        "vector": vector.tolist(),
                        "encoding_ms": 1000 * (time.perf_counter() - start),
                    }
                )
            del enc
            gc.collect()
        ranker = CrossEncoder("BAAI/bge-reranker-v2-m3", revision=RERANK, device="cpu")
        ranker.max_length = 512
        db = create_engine(Settings().database_url)
        for q in pending:
            t = time.perf_counter()
            retriever = HybridRetriever(
                database=db,
                query_vector=vectors.done[q["query_id"]]["vector"],
                reranker=ranker,
                tenant=str(CUAD if q["doc"] else TENANT),
                scope=q["doc"],
            )
            docs = retriever.invoke(q["question"])
            if not docs:
                raise RuntimeError("No active evidence for " + q["query_id"])
            trace.save(
                {
                    "query_id": q["query_id"],
                    "split": split,
                    "positive": bool(q["answers"]),
                    "score": docs[0].metadata["rerank_score"],
                    "docs": [dict(**d.metadata, text=d.page_content) for d in docs],
                    "retrieval_ms": vectors.done[q["query_id"]]["encoding_ms"]
                    + 1000 * (time.perf_counter() - t),
                }
            )
    return list(trace.done.values())


def nli_model():
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        "vectara/hallucination_evaluation_model", revision=HHEM, trust_remote_code=True
    ).eval()


def calibrate():
    with FileLock(str(OUT / "sweep.lock"), timeout=0):
        results = retrieve("calibration")
        tau = operating_point(results, "score")
        labels = json.loads(Path("eval/nli_calibration_pairs.json").read_text(encoding="utf8"))
        questions_by_id = {q["query_id"]: q for q in questions("calibration")}
        pairs = []
        for label in labels:
            q = questions_by_id[label["query_id"]]
            quote = (
                q["gold"][0]["evidence_text"]
                if q["domain"] == "finance"
                else q["answers"][0]["text"]
            )
            for positive, claim in ((True, label["entailed"]), (False, label["contradicted"])):
                pairs.append(
                    {
                        "query_id": q["query_id"] + str(positive),
                        "quote": quote,
                        "claim": claim,
                        "positive": positive,
                    }
                )
        scores = Checkpoint(
            OUT / "calibration_nli.jsonl", {"pairs": fingerprint(pairs), "revision": HHEM}
        )
        model = nli_model()
        for p in pairs:
            if p["query_id"] not in scores.done:
                scores.save(
                    dict(**p, score=float(model.predict([(p["quote"], p["claim"])]).item()))
                )
        lock = {
            "tau_rerank": tau,
            "tau_nli": operating_point(list(scores.done.values()), "score"),
            "split": "calibration",
            "retrieval": fingerprint(results),
            "nli": fingerprint(list(scores.done.values())),
            "objective": "balanced accuracy; highest threshold on ties",
            "reranker": RERANK,
            "hhem": HHEM,
        }
        path = OUT / "thresholds.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(lock, indent=2))
        tmp.replace(path)
        print(lock, flush=True)
