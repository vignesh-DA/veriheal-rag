"""Export v1 answers to be reviewed before B3 calibration, from one read-only snapshot."""

import argparse
import hashlib
import json
from pathlib import Path
from uuid import uuid5

from sqlalchemy import create_engine, select, text

from scripts.index_rbi import TENANT, questions, url
from veriheal.db.models import CachedResponse, KnowledgeGap, Tenant
from veriheal.experiments import fingerprint


def export(out):
    config = json.loads(Path("data/processed/phase3/seed_config.json").read_bytes())
    seed_run = fingerprint({**config, "task": "seed"})
    engine = create_engine(url(), isolation_level="REPEATABLE READ")
    records = []
    try:
        with engine.begin() as db:
            db.execute(text("SET TRANSACTION READ ONLY"))
            if (
                db.scalar(select(Tenant.active_corpus_version).where(Tenant.tenant_id == TENANT))
                != 1
            ):
                raise ValueError("A v1 snapshot is required")
            for q in questions("calibration"):
                key = q["query_id"]
                rid = uuid5(TENANT, seed_run + key)
                row = db.execute(
                    select(CachedResponse.answer_text, CachedResponse.query_embedding).where(
                        CachedResponse.response_id == rid,
                        CachedResponse.tenant_id == TENANT,
                        CachedResponse.corpus_version == 1,
                        CachedResponse.status == "VALID",
                        CachedResponse.invalid_at.is_(None),
                    )
                ).one_or_none()
                rec = {
                    "query_id": key,
                    "split": "calibration",
                    "corpus_version": 1,
                    "seed_run": seed_run,
                }
                if row:
                    rec.update(
                        status="cached",
                        response_id=str(rid),
                        answer=row.answer_text,
                        embedding=list(map(float, row.query_embedding)),
                        cached_answer_sha256=hashlib.sha256(row.answer_text.encode()).hexdigest(),
                    )
                else:
                    gap = db.scalar(
                        select(KnowledgeGap.gap_id).where(
                            KnowledgeGap.tenant_id == TENANT,
                            KnowledgeGap.gap_id == uuid5(TENANT, key),
                        )
                    )
                    if gap is None:
                        raise ValueError("Seed incomplete at " + key)
                    rec.update(status="gap", gap_id=str(gap))
                records.append(rec)
    finally:
        engine.dispose()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf8") as f:
        for row in records:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args().out)
