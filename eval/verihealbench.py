"""Paired longitudinal replay. Backends own independent initialized cache/database snapshots."""

import argparse
import hashlib
import json
import math
import random
import time
from importlib import import_module
from pathlib import Path

from veriheal.experiments import fingerprint

MAX_B3_THRESHOLD = math.nextafter(1.0, math.inf)


def cosine(a, b):
    if len(a) != len(b) or not a or not all(math.isfinite(x) for x in [*a, *b]):
        raise ValueError("Invalid embeddings")
    n = math.sqrt(sum(x * x for x in a) * sum(x * x for x in b))
    if not n:
        raise ValueError("Zero vector")
    return min(1.0, max(-1.0, sum(x * y for x, y in zip(a, b, strict=True)) / n))


def conditions():
    return [(b, "on_demand", None) for b in ("B1", "B2", "B3", "B4")] + [
        ("VeriHeal", policy, k) for policy in ("eager", "lazy", "hybrid") for k in (10, 20, 50)
    ]


def verify_b3_lock(metadata):
    path = Path(metadata["b3_lock"])
    record = json.loads(path.read_bytes())
    rows = [json.loads(line) for line in (path.parent / "scores.jsonl").read_bytes().splitlines()]
    threshold = metadata["thresholds"]["b3_cosine"]
    if (
        record["split"] != "calibration"
        or not rows
        or record["trace"] != fingerprint(rows)
        or record["b3_cosine"] != threshold
        or not math.isfinite(threshold)
        or not -1 <= threshold <= MAX_B3_THRESHOLD
        or hashlib.sha256(path.read_bytes()).hexdigest() != metadata["b3_lock_sha256"]
    ):
        raise ValueError("B3 threshold differs from its calibration lock")


def evaluate(workload, gold, factory, root, metadata):
    """factory(condition) returns a fresh backend. It never receives scorer labels.

    snapshot() returns ID -> {answer, embedding} for each live cached response. activate(update) changes evidence only.
    invalidate(ids) soft-invalidates. verify(id) uses updated evidence and returns a verdict.
    heal(update,policy,k) executes the Phase 4 engine and returns all invalidated IDs.
    ask(id) returns an answer or None, a cache_hit flag and its measured latency/backoff.
    fork_for_audit() isolates all audit mutations and preserves the current usage ledger.
    usage() includes cumulative tokens, compute_ms and retrieval_nli_ms, including updates.
    Gold accepted/obsolete arrays must cover reviewed output variants, including abstentions.
    """
    root = Path(root)
    if not metadata.get("mocked") and not metadata.get("gold_review"):
        raise ValueError("Independent reviewed gold required for research runs")
    required = {
        "experiment",
        "dataset",
        "split",
        "seed",
        "models",
        "thresholds",
        "git_sha",
        "hardware",
        "mocked",
    }
    if not required <= metadata.keys() or metadata["split"] != "test":
        raise ValueError("Missing run provenance or incorrect split")
    if not -1 <= metadata["thresholds"]["b3_cosine"] <= MAX_B3_THRESHOLD:
        raise ValueError("Missing locked B3 threshold")
    if not metadata["mocked"]:
        verify_b3_lock(metadata)
    ids = workload["query_ids"]
    if workload["requests_per_update"] < 1:
        raise ValueError("Empty traffic")
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Invalid query IDs")
    root.mkdir(parents=True, exist_ok=True)
    lock = {"metadata": metadata, "workload": fingerprint(workload), "gold": fingerprint(gold)}
    manifest = root / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != lock:
            raise ValueError("Conflicting run")
    else:
        with manifest.open("x") as f:
            json.dump(lock, f)
    rng = random.Random(metadata["seed"])
    order = sorted(ids)
    rng.shuffle(order)
    stages = []
    for update in workload["updates"]:
        traffic = rng.choices(
            order,
            weights=[1 / i for i in range(1, len(order) + 1)],
            k=workload["requests_per_update"],
        )
        stages.append((update, traffic))
    if not stages:
        raise ValueError("No updates")
    for condition in conditions():
        system, policy, k = condition
        name = f"{system}-{policy}-{k}"
        completed = root / (name + ".jsonl")
        digest = completed.with_suffix(".sha256")
        if completed.exists():
            with completed.open() as f:
                records = [json.loads(line) for line in f]
            if len(records) != len(stages) * (1 + len(ids) + workload["requests_per_update"]):
                raise ValueError("Incomplete completed trace")
            if (
                digest.exists()
                and digest.read_text().strip() != hashlib.sha256(completed.read_bytes()).hexdigest()
            ):
                raise ValueError("Trace checksum mismatch")
            if not digest.exists():
                with digest.open("x") as f:
                    f.write(hashlib.sha256(completed.read_bytes()).hexdigest())
            continue
        # Each failed attempt stays on disk. Replay whole conditions from an identical v1 snapshot.
        attempt = root / (name + f".{time.time_ns()}.attempt")
        with attempt.open("x", encoding="utf8") as trace:

            def emit(row, condition=condition):
                trace.write(json.dumps(dict(condition=condition, **row)) + "\n")
                trace.flush()

            try:
                backend = factory(condition)
                for update, traffic in stages:
                    version = update["version"]
                    before = backend.snapshot()
                    usage = dict(backend.usage())
                    if system == "VeriHeal":
                        changed = set(backend.heal(update, policy, k))
                    else:
                        backend.activate(update)
                        if system == "B1":
                            changed = set()
                        elif system == "B2":
                            changed = set(before)
                        elif system == "B3":
                            changed = {
                                q
                                for q, r in before.items()
                                if any(
                                    cosine(r["embedding"], v) >= metadata["thresholds"]["b3_cosine"]
                                    for v in update["changed_vectors"]
                                )
                            }
                        else:
                            changed = {q for q in before if not backend.verify(q)}
                        backend.invalidate(changed)
                    expected = gold[version]
                    if set(expected) != set(ids):
                        raise ValueError("Incomplete gold")
                    emit(
                        {
                            "kind": "update",
                            "version": version,
                            "invalidated": sorted(changed),
                            "unreviewed_cached": sorted(
                                q
                                for q, r in before.items()
                                if r["answer"] is not None
                                and r["answer"] not in expected[q]["accepted"]
                                and r["answer"] not in expected[q]["obsolete"]
                                and r["answer"] not in expected[q].get("other_incorrect", [])
                            ),
                            "stale": sorted(
                                q
                                for q, record in before.items()
                                if record["answer"] in expected[q]["obsolete"]
                                and record["answer"] not in expected[q]["accepted"]
                            ),
                            "subtle": sorted(q for q in before if expected[q].get("subtle")),
                        }
                    )
                    # Score the traffic first. Evaluate all questions on the resulting snapshot afterward.
                    for kind, sequence in (("traffic", traffic), ("audit", ids)):
                        reader = backend if kind == "traffic" else backend.fork_for_audit()
                        for q in sequence:
                            start = time.perf_counter()
                            result = reader.ask(q)
                            answer = result["answer"]
                            label = expected[q]
                            valid = answer in label["accepted"]
                            emit(
                                {
                                    "kind": kind,
                                    "version": version,
                                    "query_id": q,
                                    "answer": answer,
                                    "correct": valid,
                                    "reviewed": answer is None
                                    or valid
                                    or answer in label["obsolete"]
                                    or answer in label.get("other_incorrect", []),
                                    "stale_served": answer is not None
                                    and not valid
                                    and answer in label["obsolete"],
                                    "answered": answer is not None,
                                    "tag": label["tag"],
                                    "hit": result["cache_hit"],
                                    "latency_ms": (time.perf_counter() - start) * 1000,
                                    "inference_latency_ms": result["inference_latency_ms"],
                                    "rate_limit_backoff_ms": result["rate_limit_backoff_ms"],
                                    "usage": {
                                        key: value - usage[key]
                                        for key, value in reader.usage().items()
                                    },
                                }
                            )
            except Exception as exc:
                emit({"kind": "failure", "error": type(exc).__name__})
                raise
        attempt.rename(completed)
        with digest.open("x") as f:
            f.write(hashlib.sha256(completed.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("workload", "gold", "metadata", "backend", "out"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    module, adapter = args.backend.split(":")
    evaluate(
        *(json.loads(Path(f).read_bytes()) for f in (args.workload, args.gold)),
        getattr(import_module(module), adapter),
        args.out,
        json.loads(Path(args.metadata).read_bytes()),
    )
