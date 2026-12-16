"""Build paired longitudinal tables and figures from completed replay traces."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
import numpy as np

from eval.verihealbench import conditions

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def ratio(a, b):
    return a / b if b else None


def report(run, out):
    run, out = Path(run), Path(out)
    meta = json.loads((run / "manifest.json").read_bytes())["metadata"]
    if meta["mocked"] and "paper_artifacts" in {part.casefold() for part in out.resolve().parts}:
        raise ValueError("Fixture traces cannot produce paper artifacts")
    rows = []
    digests = {}
    healing_rows = []
    failure_rows = []
    for system, policy, k in conditions():
        path = run / f"{system}-{policy}-{k}.jsonl"
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != path.with_suffix(".sha256").read_text().strip()
        ):
            raise ValueError("Trace checksum mismatch")
        digests[path.name] = path.with_suffix(".sha256").read_text().strip()
        trace = [
            json.loads(line)
            for line in (run / f"{system}-{policy}-{k}.jsonl").read_text().splitlines()
        ]
        traffic = [r for r in trace if r["kind"] == "traffic"]
        audit = [r for r in trace if r["kind"] == "audit"]
        updates = [r for r in trace if r["kind"] == "update"]
        if not meta["mocked"] and (
            any(u["unreviewed_cached"] for u in updates)
            or any(not r["reviewed"] for r in traffic + audit)
        ):
            raise ValueError("Independent adjudication required for unmatched answer variants")
        if system == "VeriHeal":
            summary = {"policy": policy, "k": k}
            for field in (
                "candidates_retrieved", "contradicted", "supported", "uncertain",
                "repaired", "repair_failed", "invalidated_only", "reverse_retrieval_ms",
                "nli_triage_ms", "repair_ms", "healing_ms",
            ):
                values = [u.get("telemetry", {}).get(field) for u in updates]
                summary[field] = sum(values) if values and None not in values else None
            repaired, failed = summary["repaired"], summary["repair_failed"]
            summary["repair_success_rate"] = (
                ratio(repaired, repaired + failed) if repaired is not None and failed is not None else None
            )
            healing_rows.append(summary)
        failures = {}
        for row in traffic + audit:
            if row["correct"] and row["answered"]:
                continue
            outcome = "abstained" if not row["answered"] else (
                "stale" if row["stale_served"] else "incorrect"
            )
            stage = row.get("telemetry", {}).get("failure_stage") or "unattributed"
            key = row["kind"], outcome, stage
            failures[key] = failures.get(key, 0) + 1
        for (kind, outcome, stage), count in sorted(failures.items()):
            failure_rows.append({"system": system, "policy": policy, "k": k, "kind": kind,
                                     "outcome": outcome, "failure_stage": stage, "count": count})
        ends = {r["version"]: r["usage"] for r in traffic}
        if len(ends) != len(updates):
            raise ValueError("Missing or duplicate version")
        hits = [r["latency_ms"] - r["rate_limit_backoff_ms"] for r in traffic if r["hit"]]
        missed = sum(len(set(u["stale"]) - set(u["invalidated"])) for u in updates)
        row = {
            "system": system,
            "policy": policy,
            "k": k,
            "stale_per_request": ratio(sum(r["stale_served"] for r in traffic), len(traffic)),
            "stale_per_answer": ratio(
                sum(r["stale_served"] for r in traffic), sum(r["answered"] for r in traffic)
            ),
            "audit_exact_accuracy": ratio(sum(r["correct"] for r in audit), len(audit)),
            "traffic_p95_ms": float(
                np.percentile([r["latency_ms"] - r["rate_limit_backoff_ms"] for r in traffic], 95)
            ),
            "missed_invalidations": missed,
            "fni": ratio(missed, sum(len(u["stale"]) for u in updates)),
            "hit_p50_ms": float(np.percentile(hits, 50)) if hits else None,
            "hit_p95_ms": float(np.percentile(hits, 95)) if hits else None,
        }
        for key in ("tokens", "compute_ms", "retrieval_nli_ms"):
            row[key] = sum(u[key] for u in ends.values())
        rows.append(row)
    reference = next(r for r in rows if r["system"] == "B4")
    for r in rows:
        for key in ("tokens", "compute_ms"):
            r[key + "_savings_pct"] = ratio(100 * (reference[key] - r[key]), reference[key])
    policies = [r for r in rows if r["k"] == 20]
    tables, figs = out / "tables", out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    for name, group in (
        (
            "t5_verihealbench_main",
            [r for r in rows if r["k"] is None or (r["policy"] == "hybrid" and r["k"] == 20)],
        ),
        ("t5b_repair_policies", policies),
        ("t4_self_healing", healing_rows),
        ("error_propagation_audit", failure_rows),
    ):
        keys = list(group[0]) if group else [
            "system", "policy", "k", "kind", "outcome", "failure_stage", "count"
        ]
        with (tables / (name + ".csv")).open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, keys)
            writer.writeheader()
            for entry in group:
                writer.writerow({key: ("N/A" if value is None else value)
                                 for key, value in entry.items()} if name == "t4_self_healing" else entry)
        with (tables / (name + ".md")).open("x", encoding="utf8") as f:
            f.write("| " + " | ".join(keys) + " |\n| " + " | ".join(["---"] * len(keys)) + " |\n")
            for r in group:
                f.write(
                    "| " + " | ".join(str(r[x]) if r[x] is not None else "—" for x in keys) + " |\n"
                )
    for name, group, x, ys in (
        ("fig3_repair_policies", policies, "policy", ("traffic_p95_ms", "tokens")),
        (
            "fig4_topk_sensitivity",
            [r for r in rows if r["policy"] == "hybrid"],
            "k",
            ("missed_invalidations", "retrieval_nli_ms"),
        ),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), layout="constrained")
        for ax, y in zip(axes, ys, strict=True):
            ax.plot([str(r[x]) for r in group], [r[y] for r in group], marker="o")
            ax.set(xlabel=x, ylabel=y.replace("_", " "))
        for ext in ("png", "pdf"):
            with (figs / (name + "." + ext)).open("xb") as f:
                fig.savefig(f, format=ext, dpi=300)
        plt.close(fig)
    with (out / "phase5_provenance.json").open("x") as f:
        json.dump(
            {**json.loads((run / "manifest.json").read_bytes()), "trace_sha256": digests},
            f,
            indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    report(args.run, args.out)
