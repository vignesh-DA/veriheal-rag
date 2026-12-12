"""Resume this checkout's Phase 1 CPU run and publish verified results when requested."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed"
STATUS = OUTPUT / "phase1_status.json"
REPO = "https://github.com/vignesh-DA/veriheal-rag.git"


def status(stage, **details):
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(
            {"stage": stage, "updated": datetime.now(UTC).isoformat(), **details}, indent=2
        ),
        encoding="utf8",
    )
    tmp.replace(STATUS)
    print(stage, flush=True)


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def run(*args):
    subprocess.run(args, check=True)


def complete(publish, calibration_zip=None):
    python = sys.executable
    code_sha = git("rev-parse", "HEAD")
    os.environ.update(
        HF_HOME=str(ROOT / ".cache/huggingface"),
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        PYTHONUNBUFFERED="1",
    )
    if calibration_zip:
        status("Checking Colab results", code_sha=code_sha)
        run(python, "-m", "scripts.colab_calibration", "--results", calibration_zip)
    else:
        status("Parsing filings", code_sha=code_sha)
        run(python, "-m", "scripts.parse_corpus")
        status("Comparing embeddings", code_sha=code_sha)
        run(python, "-m", "eval.calibration", "--task", "embedding_check")
    compose = ["wsl", "-d", "Ubuntu", "-u", "root", "--", "docker", "compose"]
    run(*compose, "up", "-d", "--wait", "postgres", "api")
    # Keep this WSL instance alive during Windows-side ingestion and evaluation.
    keepalive = subprocess.Popen(
        [*compose, "logs", "-f", "--tail", "0", "postgres"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        status("Indexing filings", code_sha=code_sha)
        run(python, "-m", "scripts.ingest_corpus")
        while True:
            status("Evaluating locked baseline", code_sha=code_sha)
            result = subprocess.run(
                [python, "-m", "eval.run_static_ablation", "--stage", "naive"],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
            )
            print(result.stdout, flush=True)
            if result.returncode == 0:
                break
            if "daily quota" not in result.stdout.lower():
                result.check_returncode()
            status("Waiting for daily Groq quota", code_sha=code_sha)
            time.sleep(3600)
        status("Verifying traces, database and tests", code_sha=code_sha)
        run(python, "-m", "pytest", "-q")
        run(python, "-m", "ruff", "check", "src", "scripts", "tests", "eval", "migrations")
        if git("rev-parse", "HEAD") != code_sha:
            raise RuntimeError("Checkout revision changed during evaluation")
        run(python, "-m", "scripts.record_phase1")
    finally:
        keepalive.terminate()
        keepalive.wait()
    if publish:
        if git("remote", "get-url", "--push", "origin") != REPO:
            raise RuntimeError("Repository push URL changed")
        files = [
            "brain.md",
            "data/processed/embedding.json",
            *[
                "data/processed/traces/" + name
                for name in (
                    "bge-m3_calibration.jsonl",
                    "Qwen3-Embedding-0.6B_calibration.jsonl",
                    "phase1_naive_test.jsonl",
                    "phase1_naive_test.metrics.json",
                )
            ],
        ]
        status("Publishing verified results", code_sha=code_sha)
        run("git", "add", "-f", "--", *files)
        run("git", "diff", "--cached", "--check", "--", *files)
        run(
            "git",
            "commit",
            "--only",
            "-m",
            "add phase 1 results",
            "--",
            *files,
        )
        run("git", "push", "origin", "HEAD:main")
        head = git("rev-parse", "HEAD")
        if git("ls-remote", "origin", "refs/heads/main").split()[0] != head:
            raise RuntimeError("Remote ref verification failed")
        status("Phase 1 verified and pushed", commit=head)
    else:
        status("Phase 1 verified locally", code_sha=code_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--calibration-zip")
    args = parser.parse_args()
    os.chdir(ROOT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUTPUT / "phase1_driver.lock"), timeout=0):
        try:
            complete(args.publish, args.calibration_zip)
        except Exception as exc:
            status("Stopped", error=type(exc).__name__, context=str(exc)[:350])
            raise
