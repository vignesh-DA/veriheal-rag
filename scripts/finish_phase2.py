"""Resume Phase 2 processing and record measured results after all four stages finish."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from filelock import FileLock

OUT = Path("data/processed/phase2")


def run(*args):
    subprocess.run(args, check=True)


def main():
    python = sys.executable
    os.environ.update(
        HF_HOME=str(Path(".cache/huggingface").resolve()),
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        PYTHONUNBUFFERED="1",
    )
    compose = ["wsl", "-d", "Ubuntu", "-u", "root", "--", "docker", "compose"]
    run(*compose, "up", "-d", "--wait", "postgres")
    keep = subprocess.Popen(
        [*compose, "logs", "-f", "--tail", "0", "postgres"], stdout=subprocess.DEVNULL
    )
    try:
        run(python, "-m", "scripts.ingest_cuad")
        run(python, "-m", "eval.calibration", "--task", "abstention_sweep")
        while True:
            result = subprocess.run(
                [python, "-m", "eval.run_static_ablation", "--stage", "all"],
                capture_output=True,
                check=False,
            )
            if result.returncode == 0:
                break
            if b"DailyLimit:" not in result.stderr:
                sys.stderr.buffer.write(result.stderr[-8000:])
                result.check_returncode()
            print("Daily quota reached. Resuming from saved queries in one hour.", flush=True)
            time.sleep(3600)
        run(python, "-m", "pytest", "-q")
        run(python, "-m", "ruff", "check", "src", "scripts", "tests", "eval")
        rows = json.loads((OUT / "ablation.json").read_text())
        from eval.phase2_ablation import STAGES
        from eval.phase2_calibration import questions
        from veriheal.experiments import read_rows

        expected = {q["query_id"] for q in questions("test")}
        if len(expected) != 258 or [r["stage"] for r in rows] != list(STAGES):
            raise ValueError("Incomplete ablation")
        for r in rows:
            trace = list(read_rows(OUT / f"test_{r['stage']}.jsonl"))
            if (
                len(trace) != len(expected)
                or {x["query_id"] for x in trace} != expected
                or any(x["split"] != "test" for x in trace)
            ):
                raise ValueError("Invalid test trace")
        lock = json.loads((OUT / "thresholds.json").read_text())
        brain = Path("brain.md")
        s = brain.read_text(encoding="utf8")
        begin = s.index("| Stage |", s.index("### Table 1"))
        end = s.index("### Table 2", begin)

        def fmt(x):
            return "Undefined" if x is None else f"{x:.4f}"

        table = [
            "| Stage | Unsupported claims (%) | Citation precision | Abstention F1 | Math accuracy (%) | P95 system latency (ms) | Trace |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            vals = [
                r["unsupported_pct"],
                r["citation_precision"],
                r["abstention_f1"],
                None if r["math_accuracy"] is None else 100 * r["math_accuracy"],
                r["p95_ms"],
            ]
            table.append(
                "| "
                + " | ".join(
                    [r["stage"], *map(fmt, vals), f"data/processed/phase2/test_{r['stage']}.jsonl"]
                )
                + " |"
            )
        summary = f"Locked calibration thresholds: reranker {lock['tau_rerank']}, NLI {lock['tau_nli']}. Risk-coverage figure: data/processed/phase2/risk_coverage.png."
        updated = s[:begin] + "\n".join(table) + "\n\n" + summary + "\n\n" + s[end:]
        tmp = brain.with_suffix(".md.tmp")
        updated = updated.replace("- [ ] **Phase 2:**", "- [x] **Phase 2:**", 1)
        updated = updated.replace(
            "CUAD indexing and the checkpointed evaluation are in progress.",
            "All four Phase 2 stages verified.",
        )
        tmp.write_text(updated, encoding="utf8")
        tmp.replace(brain)
    finally:
        keep.terminate()
        keep.wait()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "driver.lock"), timeout=0):
        main()
