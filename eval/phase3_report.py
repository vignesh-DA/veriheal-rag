"""Produce Phase 3 evidence only from complete real traces, including failed gates."""

import csv
import io
import json
from pathlib import Path

import numpy as np

from scripts.index_rbi import locked
from scripts.prepare_rbi import OUT


def save(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Artifact conflict: {path.name}")
    else:
        with path.open("xb") as f:
            f.write(payload)


def report(rows, logs, cfg):
    ids = {q["query_id"] for q in rows}
    for log in logs.values():
        if set(log.done) != ids or any(
            log.done[q["query_id"]]["split"] != q["split"] for q in rows
        ):
            raise ValueError("Incomplete or mismatched experiment")
    probes = logs["probe"].done
    cached = [r for r in probes.values() if r["expected"]]
    if any(
        not r.get("paths")
        or any(
            str(p["response_id"]) != r["expected"] or not p["live"] or not p["bboxes"]
            for p in r["paths"]
        )
        for r in cached
    ):
        raise ValueError("Incomplete or inactive lineage")
    for k, r in probes.items():
        if logs["seed"].done[k]["response_id"] != r["expected"]:
            raise ValueError("Inconsistent cache probe")
    held = [r for r in probes.values() if r["split"] == "test"]
    hits = [r for r in held if r["returned"] and r["returned"] == r["expected"]]
    wrong = sum(bool(r["returned"]) and r["returned"] != r["expected"] for r in probes.values())

    def pct(values, q):
        return float(np.percentile(values, q)) if values else None

    times = [r["inference_latency_ms"] for r in hits]
    traversal = [r["cte_ms"] for r in held if r["expected"]]
    metrics = {
        "test_queries": len(held),
        "test_exact_replay_hits": len(hits),
        "test_hit_p50_ms": pct(times, 50),
        "test_hit_p95_ms": pct(times, 95),
        "test_recursive_cte_p50_ms": pct(traversal, 50),
        "test_recursive_cte_p95_ms": pct(traversal, 95),
        "all_cached": len(cached),
        "all_open_gaps": len(rows) - len(cached),
        "all_wrong_response_ids": wrong,
    }
    gate = (
        len(cached) >= 100
        and len(cached) < len(rows)
        and not wrong
        and bool(times)
        and max(times) < 100
        and all(r["returned"] == r["expected"] for r in cached)
    )
    record = {
        "config": cfg,
        "metrics": metrics,
        "gate": gate,
        "commits": sorted({r["git_sha"] for log in logs.values() for r in log.done.values()}),
        "traces": {k: log.path.as_posix() for k, log in logs.items()},
    }
    locked(OUT / "summary.json", record)
    root = Path("paper_artifacts")
    data = [["Experiment", "Metric", "Value"]] + [
        ["E11", k, str(v) if v is not None else "Undefined"] for k, v in metrics.items()
    ]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(data)
    save(root / "tables/t3_cache_and_provenance.csv", buf.getvalue().encode())
    md = [
        "# RBI v1 cache and provenance",
        "",
        "Exact replay of seeded questions. Hit latency includes query encoding and database lookup. The recursive traversal is also timed independently. Cross-version retention requires Phase 4. See E11 in the experiment register for settings.",
        "",
    ]
    md += ["| " + " | ".join(row) + " |" for row in [data[0], ["---", "---", "---"], *data[1:]]]
    save(root / "tables/t3_cache_and_provenance.md", ("\n".join(md) + "\n").encode())
    if cached:
        sample = min(cached, key=lambda r: r["query_id"])
        key = sample["query_id"]
        example = {
            "experiment": "E11",
            "probe": sample,
            "query": next(q["question"] for q in rows if q["query_id"] == key),
            "answer": logs["generate"].done[key]["claims"],
        }
        save(
            root / "examples/phase3_provenance_graph.json",
            (json.dumps(example, indent=2) + "\n").encode(),
        )
    if not gate:
        raise RuntimeError("Phase 3 acceptance criteria failed. Negative results preserved.")
