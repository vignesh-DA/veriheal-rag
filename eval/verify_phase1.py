"""Verify Phase 1 artifacts against the locked manifest and live database."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sqlalchemy import create_engine, text

from scripts.ingest_corpus import ROOT, TENANT
from veriheal.config import Settings
from veriheal.experiments import fingerprint, read_rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_queries(path, expected, split):
    rows = list(read_rows(path))
    require(len(rows) == len(expected), f"Unexpected query count in {path}")
    require({r["query_id"] for r in rows} == expected, f"Query IDs differ in {path}")
    require(all(r["split"] == split for r in rows), f"Incorrect split in {path}")
    require(len({r["run_id"] for r in rows}) == 1, f"Multiple runs in {path}")
    return rows


def verify():
    manifest = json.loads(Path("data/corpus_manifest.json").read_text())
    embedding = json.loads((ROOT / "embedding.json").read_text())
    traces = ROOT / "traces"
    tests = {q for q, split in manifest["splits"].items() if split == "test"}
    calibration = set(manifest["splits"]) - tests
    for candidate in embedding["candidates"]:
        path = traces / (candidate["model"].split("/")[-1] + "_calibration.jsonl")
        rows = verify_queries(path, calibration, "calibration")
        require(all(r["manifest"] == fingerprint(manifest) for r in rows), "Manifest mismatch")
        for key in ("recall5", "recall20", "ndcg10", "latency_ms"):
            require(math.isclose(np.mean([r[key] for r in rows]), candidate[key]), key)

    counts = {}
    for doc in manifest["documents"]:
        require(
            hashlib.sha256(Path(doc["path"]).read_bytes()).hexdigest() == doc["sha256"],
            f"Changed PDF: {doc['logical_doc_key']}",
        )
        n = 0
        for r in read_rows(ROOT / "chunks" / (doc["sha256"] + ".jsonl")):
            require(r["chunk_index"] == n and r["raw_text"].strip(), "Incomplete chunk")
            n += 1
        require(n > 0, "Empty document")
        counts[doc["sha256"]] = n
    with create_engine(Settings().database_url).connect() as db:
        indexed = dict(
            db.execute(
                text("""
            SELECT d.sha256, count(c.chunk_id) FROM documents d
            LEFT JOIN chunks c ON c.doc_id=d.doc_id AND c.tenant_id=d.tenant_id
            WHERE d.tenant_id=:tenant AND d.status='ACTIVE'
            GROUP BY d.sha256
        """),
                {"tenant": TENANT},
            ).all()
        )
    require(indexed == counts, "Indexed documents or chunk counts differ from parsed PDFs")
    rows = verify_queries(traces / "phase1_naive_test.jsonl", tests, "test")
    metrics = json.loads((traces / "phase1_naive_test.metrics.json").read_text())
    require(
        all(
            r["dataset"] == fingerprint(manifest)
            and r["embedding"] == embedding["winner"]
            and r["generator"] == "openai/gpt-oss-120b"
            and r["prompt_tokens"] < 4500
            for r in rows
        ),
        "Baseline configuration or token cap mismatch",
    )
    claims = sum(len(r["claims"]) for r in rows)
    citations = sum(r["citations"] for r in rows)
    expected = {
        "queries": len(rows),
        "claims": claims,
        "citations": citations,
        "unsupported_claim_rate_pct": 100 * sum(r["claims_rejected"] for r in rows) / claims
        if claims
        else None,
        "citation_precision": sum(r["correct_citations"] for r in rows) / citations
        if citations
        else None,
        "p95_latency_ms": float(
            np.percentile([sum(r["stage_latency_ms"].values()) for r in rows], 95)
        ),
        "abstentions": sum(r["status"] == "abstained" for r in rows),
        "gold_unanswerable_count": 0,
        "abstention_f1": None,
    }
    require(metrics == expected, "Baseline metrics differ from the raw traces")
    return {
        "documents": len(counts),
        "chunks": sum(counts.values()),
        "metrics": metrics,
        "embedding": embedding["winner"],
        "git_sha": rows[0]["git_sha"],
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, allow_nan=False))
