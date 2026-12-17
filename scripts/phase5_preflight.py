"""Read-only operator preflight; never initialize a generation backend."""
import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import psycopg
from alembic.config import Config
from alembic.script import ScriptDirectory

from eval.verihealbench import verify_b3_lock
from scripts.seed_phase5_v1 import database_url
from scripts.seed_phase5_v1 import run as validate_seed
from scripts.verify_release_artifacts import ROOT, verify_files, verify_tokenizer
from veriheal.phase5_cli import configure_event_loop


def check_database():
    url = database_url()
    with psycopg.connect(host=url.host, port=url.port or 5432, user=url.username,
                         password=url.password, dbname=url.database, connect_timeout=3,
                         options="-c default_transaction_read_only=on -c statement_timeout=3000") as db:
        revisions = {r[0] for r in db.execute("select version_num from alembic_version")}
    heads = ScriptDirectory.from_config(Config(str(ROOT / "alembic.ini"))).get_heads()
    if revisions != set(heads):
        raise ValueError("Replay database is not at Alembic head")


def check_review(path, metadata):
    info = json.loads(metadata.read_bytes())
    if (info.get("gold_review") is not True or info.get("gold_review_schema") != "verihealbench-v1"
            or info.get("mocked") is not False or info.get("split") != "test"
            or info.get("gold_sha256") != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError("Reviewed gold provenance mismatch")
    verify_b3_lock(info)


def preflight(run_dir, cap):
    if cap < 0:
        raise ValueError("Use a nonnegative call cap")
    workload = run_dir / "workload.json"
    gold = run_dir / "gold.json"
    meta = run_dir / "reviewed_metadata.json"
    cache = run_dir / "starting_cache.json"
    errors = []

    def check(name, fn, hint):
        try:
            fn()
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, psycopg.Error, subprocess.SubprocessError) as exc:
            # Driver errors can contain DSNs; validation errors can contain held-out content.
            errors.append(f"{name}: {type(exc).__name__}. {hint}")
        else:
            print(f"OK {name}")

    check("frozen artifacts", lambda: verify_files(ROOT), "Run python -m scripts.verify_release_artifacts")
    check("tokenizer", verify_tokenizer, "Set TIKTOKEN_CACHE_DIR to the populated o200k_base cache")
    check("database", check_database, "Check VERIHEALBENCH_DATABASE_URL and run alembic upgrade head on the isolated DB")
    check("starting cache", lambda: asyncio.run(validate_seed(workload, starting_cache=cache, dry_run=True)),
          f"Prepare {cache} and run python -m scripts.seed_phase5_v1 --workload \"{workload}\" --dry-run")
    check("review", lambda: check_review(gold, meta),
          "Complete the workbook and run python -m scripts.convert_test_gold as in docs/RELEASE_RUNBOOK.md")
    if all(p.is_file() for p in (workload, gold, meta)):
        check("budget dry-run", lambda: subprocess.run([
            sys.executable, "-m", "eval.verihealbench", "--dry-run", "--max-api-calls", str(cap),
            "--workload", str(workload), "--gold", str(gold), "--metadata", str(meta),
            "--backend", "eval.phase5_backend:factory", "--out", str(run_dir / "evaluation"),
        ], check=True, stderr=subprocess.DEVNULL), "Check the workload, reviewed metadata and converted gold schema")
    else:
        errors.append("Budget dry-run pending: supply workload.json, gold.json and reviewed_metadata.json")
    for error in errors:
        print(error)
    return not errors


if __name__ == "__main__":
    configure_event_loop()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--max-api-calls", type=int, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if preflight(args.run_dir, args.max_api_calls) else 1)
