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


def report(rows, logs, cfg, *, out=OUT):
    ids = {q["query_id"] for q in rows}
    for log in logs.values():
        if set(log.done) != ids or any(
            log.done[q["query_id"]]["split"] != q["split"] for q in rows
        ):
            raise ValueError("Incomplete or mismatched experiment")
    probes = logs["probe"].done
    if any("db_lookup_ms" not in row for row in probes.values()):
        raise ValueError("Legacy probes have no component timings. Use --replay with fresh outputs.")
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
    traversal = [r["audit_cte_ms"] for r in held if r["expected"]]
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
    for split in ("calibration", "test"):
        group = [r for r in probes.values() if r["split"] == split]
        seeds = [r for r in group if r["expected"]]
        gaps = [r for r in group if not r["expected"]]
        exact = sum(r["expected"] == r["returned"] for r in seeds)
        false_hits = sum(bool(r["returned"]) for r in gaps)
        for metric, value in {
            "cached": len(seeds), "cached_exact_hits": exact,
            "cached_exact_replay_accuracy": exact / len(seeds) if seeds else None,
            "open_gaps": len(gaps), "open_gap_false_hits": false_hits,
            "open_gap_false_hit_rate": false_hits / len(gaps) if gaps else None,
        }.items():
            metrics[f"{split}_{metric}"] = value
    for component in ("embed_ms", "db_lookup_ms", "cte_ms", "total_ms"):
        for quantile in (50, 95):
            metrics[f"test_hit_{component}_p{quantile}"] = pct([r[component] for r in hits], quantile)
    gate = (
        0 < len(cached) < len(rows)
        and not wrong
        and bool(times)
        and max(r["db_lookup_ms"] for r in hits) < 100
        and all(r["returned"] == r["expected"] for r in cached)
    )
    record = {
        "config": cfg,
        "metrics": metrics,
        "gate": gate,
        "commits": sorted({r["git_sha"] for log in logs.values() for r in log.done.values()}),
        "traces": {k: log.path.as_posix() for k, log in logs.items()},
    }
    if "replay_commit" in cfg:
        derived = {r["git_sha"] for name in ("claims", "seed", "probe")
                   for r in logs[name].done.values()}
        if derived != {cfg["replay_commit"]}:
            raise ValueError("Downstream traces span multiple code revisions")
        record["input_commits"] = sorted({
            r["git_sha"] for name in ("queries", "rank", "generate") for r in logs[name].done.values()
        })
        record["commits"] = sorted(derived)
    locked(out / "summary.json", record)
    root = Path("paper_artifacts")
    if "replay_commit" in cfg:
        root = root / "phase3" / cfg["replay_commit"]
    data = [["Experiment", "Metric", "Value"]] + [
        ["E11", k, str(v) if v is not None else "Undefined"] for k, v in metrics.items()
    ]
    if "replay_commit" in cfg:
        data.insert(1, ["E11", "replay_commit", cfg["replay_commit"]])
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(data)
    save(root / "tables/t3_cache_and_provenance.csv", buf.getvalue().encode())
    md = [
        "# RBI v1 cache and provenance",
        "",
        "Exact replay of seeded questions. Hit latency includes query encoding and database lookup. db_lookup_ms includes the live lineage CTE. cte_ms measures that nested traversal. The independent audit traversal is timed after the lookup. Cross-version retention requires Phase 4. See E11 in the experiment register for settings.",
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
