"""Export an exact v1 seed. The frozen seed index supplies IDs; PostgreSQL supplies payloads."""

import argparse
import json
import os
from pathlib import Path
from uuid import uuid5

from filelock import FileLock
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from scripts.index_rbi import AS_OF, TENANT
from scripts.phase5_starting_cache import attach_cache
from scripts.seed_phase5_v1 import REPLAY_DATABASE, build_seed_payload, database_url
from veriheal.phase5_cli import configure_event_loop

REPLAY = "f580c80aa724d846cf4c8949686b09f9dd9894d4"
INDEX = Path("data/processed/phase3/replays") / REPLAY / "seed.jsonl"
GROUPS = ("responses", "claims", "gaps")


def read_index(path, ids):
    index = {}
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["query_id"]
            if key in ids:
                if key in index or row["git_sha"] != REPLAY:
                    raise ValueError("Invalid or duplicate frozen seed ID")
                index[key] = row["response_id"]
    return index


def empty(workload):
    return {
        "schema": "veriheal-starting-cache-v1",
        "document_sha256": workload["base"]["document"]["sha256"],
        "responses": [],
        "claims": [],
        "gaps": [],
    }


def missing_ids(workload, snapshot):
    ids = workload["query_ids"]
    questions = workload["queries"]
    if (
        len(ids) != len(set(ids))
        or len(ids) != len(questions)
        or set(ids) != {q["query_id"] for q in questions}
    ):
        raise ValueError("Invalid workload query IDs")
    seen = {r["query_id"] for group in ("responses", "gaps") for r in snapshot[group]}
    if not seen <= set(ids):
        raise ValueError("Unexpected snapshot query ID")
    subset = dict(
        workload, queries=[q for q in questions if q["query_id"] in seen], query_ids=sorted(seen)
    )
    attach_cache(build_seed_payload(workload), subset, snapshot)
    return [key for key in ids if key not in seen]


def rows(db, sql, **params):
    return db.execute(text(sql), params).mappings().all()


def read_db(engine, tenant, workload, index=None, *, audit_only=False):
    """Hold one read-only MVCC snapshot, checking both endpoints of every support path."""
    snapshot = empty(workload)
    with engine.connect().execution_options(isolation_level="REPEATABLE READ") as db:
        db.execute(text("SET TRANSACTION READ ONLY"))
        docs = rows(
            db,
            """select d.doc_id, d.sha256 from documents d join tenants t using(tenant_id)
            where tenant_id=:tenant and t.active_corpus_version=1 and d.status='ACTIVE'
            and d.version_num=1 and d.logical_doc_key='rbi-p2p'""",
            tenant=tenant,
        )
        if len(docs) != 1 or docs[0].sha256 != snapshot["document_sha256"]:
            raise ValueError("Expected single active v1 document with workload digest")
        doc = docs[0].doc_id
        chunks = rows(
            db,
            """select chunk_index, sha256 from chunks where tenant_id=:tenant
            and doc_id=:doc and invalid_at is null order by chunk_index""",
            tenant=tenant,
            doc=doc,
        )
        expected = sorted((c["chunk_index"], c["sha256"]) for c in workload["base"]["chunks"])
        if [(c.chunk_index, c.sha256) for c in chunks] != expected:
            raise ValueError("V1 chunk manifest mismatch")

        if audit_only:
            from scripts.phase5_cache_audit import audit_ids

            return audit_ids(db, workload, doc, index)

        for query in workload["queries"]:
            key = query["query_id"]
            if index is not None and key not in index:
                continue
            params = {"tenant": tenant, "q": query["question"], "date": AS_OF}
            responses = rows(
                db,
                """select response_id, answer_text, query_embedding::text as vec,
                hit_count,last_hit_at from cached_responses where tenant_id=:tenant and query_text=:q
                and as_of_date=:date and corpus_version=1 and status='VALID' and invalid_at is null""",
                **params,
            )
            gaps = rows(
                db,
                """select gap_id, query_embedding::text as vec, structured_features,top_rerank_score
                from knowledge_gaps where tenant_id=:tenant and query_text=:q and as_of_date=:date
                and status='OPEN' and resolved_at is null""",
                **params,
            )
            if len(responses) + len(gaps) > 1:
                raise ValueError(f"Duplicate records for {key}")
            if not responses and not gaps:
                continue
            record = (responses or gaps)[0]
            common = {
                "query_id": key,
                "as_of_date": AS_OF.isoformat(),
                "query_embedding": json.loads(record.vec),
            }
            if gaps:
                if index is not None and (
                    index[key] is not None or record.gap_id != uuid5(tenant, key)
                ):
                    raise ValueError(f"Frozen gap identity mismatch: {key}")
                snapshot["gaps"].append(
                    dict(
                        common,
                        structured_features=record.structured_features,
                        top_rerank_score=record.top_rerank_score,
                    )
                )
                continue
            if index is not None and str(record.response_id) != index[key]:
                raise ValueError(f"Frozen response identity mismatch: {key}")
            claims = rows(
                db,
                """select c.claim_id,c.statement,c.verbatim_quote,c.claim_embedding::text as vec,
                c.structured_features,c.calculation_json,c.math_verified,c.quote_exact_match,c.nli_score,
                k.chunk_index, d.edge_id as derived from claims c
                left join dependency_edges s on s.tenant_id=c.tenant_id and s.target_id=c.claim_id
                and (s.source_type,s.target_type,s.edge_type)=('CHUNK','CLAIM','SUPPORTS') and s.invalid_at is null
                left join chunks k on k.tenant_id=c.tenant_id and k.chunk_id=s.source_id
                and k.doc_id=:doc and k.invalid_at is null
                left join dependency_edges d on d.tenant_id=c.tenant_id and d.source_id=c.claim_id
                and d.target_id=c.response_id and d.invalid_at is null
                and (d.source_type,d.target_type,d.edge_type)=('CLAIM','RESPONSE','DERIVED_FROM')
                where c.tenant_id=:tenant and c.response_id=:rid and c.status='VALID' and c.invalid_at is null
                order by c.claim_id""",
                tenant=tenant,
                rid=record.response_id,
                doc=doc,
            )
            if len({c.claim_id for c in claims}) != len(claims) or any(
                c.chunk_index is None or c.derived is None for c in claims
            ):
                raise ValueError(f"Incomplete v1 provenance: {key}")
            snapshot["responses"].append(
                dict(
                    common,
                    answer_text=record.answer_text,
                    hit_count=record.hit_count,
                    last_hit_at=record.last_hit_at.isoformat(),
                )
            )
            for i, claim in enumerate(claims):
                fields = dict(claim)
                for name in ("claim_id", "derived", "vec"):
                    del fields[name]
                snapshot["claims"].append(
                    dict(fields, query_id=key, claim_index=i, claim_embedding=json.loads(claim.vec))
                )
    return snapshot


def write_export(path, payload):
    """Publish complete bytes without replacing an existing different snapshot."""
    import tempfile

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(payload)
        finally:
            tmp.close()
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if path.read_bytes() != payload:
                raise ValueError(f"Different snapshot already exists at {path}") from None
    finally:
        temp.unlink()


def execute(args):
    workload = json.loads(args.workload.read_bytes())
    build_seed_payload(workload)
    ids = workload["query_ids"]
    if (
        len(set(ids)) != len(ids)
        or len(workload["queries"]) != len(ids)
        or {q["query_id"] for q in workload["queries"]} != set(ids)
    ):
        raise ValueError("Invalid workload query IDs")
    if args.frozen_snapshot and not args.warmup:
        snapshot = json.loads(args.frozen_snapshot.read_bytes())
        missing = missing_ids(workload, snapshot)
        if missing:
            raise ValueError(f"Missing query IDs: {missing}")
        if not args.dry_run:
            publish(args, workload, snapshot)
        return
    if getattr(args, "db_env_file", None):
        from veriheal.config import Settings

        url = make_url(Settings(_env_file=args.db_env_file).database_url).set(
            host="127.0.0.1", port=5432, database="veriheal_phase3_replay_" + REPLAY[:12]
        )
    else:
        url = database_url() if args.database is None else make_url(args.database)
    if url.host not in ("localhost", "127.0.0.1") or not REPLAY_DATABASE.fullmatch(
        url.database or ""
    ):
        raise ValueError("Expected an isolated local replay database")
    engine = create_engine(url, hide_parameters=True)
    try:
        index = (
            None
            if args.from_db or args.frozen_snapshot
            else read_index(args.seed_index, set(workload["query_ids"]))
        )
        if args.dry_run and not args.frozen_snapshot:
            missing = read_db(engine, TENANT, workload, index, audit_only=True)
        elif args.frozen_snapshot:
            snapshot = json.loads(args.frozen_snapshot.read_bytes())
            missing = missing_ids(workload, snapshot)
        else:
            snapshot = read_db(engine, TENANT, workload, index)
            missing = missing_ids(workload, snapshot)
        print(
            json.dumps(
                {
                    "total": len(workload["query_ids"]),
                    "covered": len(workload["query_ids"]) - len(missing),
                    "warmup_asks": len(missing),
                    "missing_query_ids": missing,
                }
            )
        )
        if args.dry_run:
            return
        if missing and not args.warmup:
            raise ValueError("Incomplete frozen v1 snapshot")
        out = args.out or args.workload.with_name("starting_cache.json")
        if missing:
            from scripts.phase5_v1_warmup import warmup

            if args.max_api_calls is None or args.max_api_calls < 1:
                raise ValueError("A positive --max-api-calls is required before warm-up")
            out.parent.mkdir(parents=True, exist_ok=True)
            with FileLock(str(out) + ".warmup.lock", timeout=0):
                warmup(url, workload, snapshot, missing, out, args.max_api_calls)
        publish(args, workload, snapshot)
    finally:
        engine.dispose()


def publish(args, workload, snapshot):
    attach_cache(build_seed_payload(workload), workload, snapshot)
    payload = (json.dumps(snapshot, sort_keys=True, allow_nan=False) + "\n").encode()
    out = args.out or args.workload.with_name("starting_cache.json")
    for path in [out, *(directory / "starting_cache.json" for directory in args.copy_to)]:
        write_export(path, payload)


def main():
    configure_event_loop()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("from-db", "from-frozen", "warmup"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument(
        "--database", help="Local replay URL (prefer VERIHEALBENCH_DATABASE_URL in the environment)"
    )
    parser.add_argument(
        "--db-env-file", type=Path, help="Local connection credentials for the pinned replay DB"
    )
    parser.add_argument("--seed-index", type=Path, default=INDEX)
    parser.add_argument(
        "--frozen-snapshot", type=Path, help="Use an existing portable contract export"
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-api-calls", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--copy-to", type=Path, action="append", default=[])
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
