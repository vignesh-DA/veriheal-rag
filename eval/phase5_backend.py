"""PostgreSQL-backed VeriHealBench adapter with tenant-isolated fresh runs."""

import asyncio
import json
import os
import re
import time
from datetime import date
from decimal import Decimal
from uuid import uuid4

import numpy as np
from sqlalchemy import func, insert, select, update
from sqlalchemy.ext.asyncio import create_async_engine

from eval.bench_healing import replay_publication
from scripts.index_rbi import AS_OF, TENANT, questions
from veriheal.config import Settings
from veriheal.db.models import (
    CachedResponse,
    Chunk,
    Claim,
    DependencyEdge,
    Document,
    KnowledgeGap,
)
from veriheal.db.models import Tenant as TenantModel
from veriheal.db.runtime import run_database_task
from veriheal.healing.aicredits_repair import QwenClaimEncoder, create_aicredits_repair_generator
from veriheal.healing.cache_graph import store
from veriheal.healing.repair_worker import on_cache_request, recover_gap
from veriheal.ingestion.version_manager import fence, publish, stage, valid_geometry, vector
from veriheal.verification import quote_matches

MODELS = None
_ENGINES = {}


def _model_rows(model, tenant):
    async def fetch(engine):
        columns = [column for column in model.__table__.columns if column.computed is None]
        statement = select(*columns).where(model.tenant_id == tenant)
        async with engine.connect() as db:
            result = await db.execute(statement)
            return [dict(row._mapping) for row in result]

    return fetch


async def clone_tenant(engine, source_tenant, *, destination_tenant=None, require_v1=True):
    """Copy one complete tenant graph with remapped UUIDs; the source rows are read-only."""
    destination_tenant = destination_tenant or uuid4()
    models = (Document, Chunk, CachedResponse, Claim, KnowledgeGap, DependencyEdge)
    async with engine.begin() as db:
        source = (
            await db.execute(
                select(TenantModel.active_corpus_version).where(
                    TenantModel.tenant_id == source_tenant
                )
            )
        ).scalar_one_or_none()
        if source is None or (require_v1 and source != 1):
            raise ValueError("VeriHealBench requires an existing v1 source tenant")
        copied = {}
        for model in models:
            cols = [column for column in model.__table__.columns if column.computed is None]
            result = await db.execute(select(*cols).where(model.tenant_id == source_tenant))
            copied[model] = [dict(row._mapping) for row in result]
        await db.execute(
            insert(TenantModel).values(
                tenant_id=destination_tenant, name=f"VeriHealBench {destination_tenant}",
                active_corpus_version=source,
            )
        )
        id_maps = {
            model: {row[model.__table__.primary_key.columns.keys()[0]]: uuid4() for row in rows}
            for model, rows in copied.items()
        }
        type_maps = {
            "DOCUMENT": id_maps[Document],
            "CHUNK": id_maps[Chunk],
            "RESPONSE": id_maps[CachedResponse],
            "CLAIM": id_maps[Claim],
            "GAP": id_maps[KnowledgeGap],
        }
        order = (Document, Chunk, CachedResponse, Claim, KnowledgeGap, DependencyEdge)
        for model in order:
            values = []
            source_rows = copied[model]
            if model is Document:
                source_rows = sorted(source_rows, key=lambda row: row["version_num"])
            for original in source_rows:
                row = dict(original)
                row[model.__table__.primary_key.columns.keys()[0]] = id_maps[model][
                    row[model.__table__.primary_key.columns.keys()[0]]
                ]
                row["tenant_id"] = destination_tenant
                if model is Document and row.get("supersedes_doc_id"):
                    row["supersedes_doc_id"] = type_maps["DOCUMENT"][row["supersedes_doc_id"]]
                elif model is Chunk:
                    row["doc_id"] = type_maps["DOCUMENT"][row["doc_id"]]
                elif model is CachedResponse:
                    pass
                elif model is Claim:
                    row["response_id"] = type_maps["RESPONSE"][row["response_id"]]
                    if row.get("repaired_from_claim_id"):
                        row["repaired_from_claim_id"] = type_maps["CLAIM"][row["repaired_from_claim_id"]]
                elif model is KnowledgeGap:
                    if row.get("recovered_response_id"):
                        row["recovered_response_id"] = type_maps["RESPONSE"][row["recovered_response_id"]]
                    features = dict(row.get("structured_features") or {})
                    features["replacement_chunks"] = [
                        str(type_maps["CHUNK"][value])
                        for value in features.get("replacement_chunks", [])
                        if value in type_maps["CHUNK"]
                    ]
                    row["structured_features"] = features
                elif model is DependencyEdge:
                    row["source_id"] = type_maps[row["source_type"]][row["source_id"]]
                    row["target_id"] = type_maps[row["target_type"]][row["target_id"]]
                values.append(row)
            if values:
                await db.execute(insert(model), values)
    return destination_tenant


class Backend:
    def __init__(
        self, engine, tenant, *, query_rows, encoder, nli, reranker, generator,
        thresholds, claim_verifier=None, usage=None, owns_engine=False,
    ):
        self.engine = engine
        self.tenant = tenant
        self.query_rows = {row["query_id"]: row for row in query_rows}
        self.query_to_response = {}
        self.encoder = encoder
        self.nli = nli
        self.reranker = reranker
        self.generator = generator
        self.claim_verifier = claim_verifier
        self.thresholds = thresholds
        self._usage = usage if usage is not None else getattr(generator, "usage", {})
        self.owns_engine = owns_engine
        self.as_of = AS_OF
        self._refresh_mapping()

    def _refresh_mapping(self):
        async def load():
            async with self.engine.connect() as db:
                records = (
                    await db.execute(
                        select(CachedResponse.response_id, CachedResponse.query_text).where(
                            CachedResponse.tenant_id == self.tenant
                        )
                    )
                ).all()
            by_question = {row["question"]: key for key, row in self.query_rows.items()}
            result = {}
            for response_id, text in records:
                if text in by_question:
                    result[by_question[text]] = response_id
            return result

        self.query_to_response = run_database_task(load())

    def _response_ids(self):
        return dict(self.query_to_response)

    def snapshot(self):
        async def read():
            async with self.engine.connect() as db:
                response_rows = (
                    await db.execute(
                        select(
                            CachedResponse.response_id,
                            CachedResponse.query_text,
                            CachedResponse.answer_text,
                            CachedResponse.query_embedding,
                            CachedResponse.status,
                            CachedResponse.invalid_at,
                        ).where(CachedResponse.tenant_id == self.tenant)
                    )
                ).all()
                gap_rows = (
                    await db.execute(
                        select(KnowledgeGap.query_text, KnowledgeGap.query_embedding).where(
                            KnowledgeGap.tenant_id == self.tenant,
                            KnowledgeGap.status == "OPEN",
                        )
                    )
                ).all()
            by_question = {row["question"]: key for key, row in self.query_rows.items()}
            result = {}
            for row in response_rows:
                key = by_question.get(row.query_text)
                if key:
                    result[key] = {
                        "answer": row.answer_text if row.status == "VALID" and row.invalid_at is None else None,
                        "embedding": np.asarray(row.query_embedding, dtype=np.float32).tolist(),
                    }
            for row in gap_rows:
                key = by_question.get(row.query_text)
                if key and key not in result:
                    result[key] = {"answer": None, "embedding": np.asarray(row.query_embedding, dtype=np.float32).tolist()}
            return result

        return run_database_task(read())

    def activate(self, update_record):
        async def apply():
            doc, chunks = _update_payload(update_record)
            async with self.engine.connect() as db:
                expected = await db.scalar(
                    select(TenantModel.active_corpus_version).where(TenantModel.tenant_id == self.tenant)
                )
            staged = await stage(self.engine, self.tenant, doc, chunks)
            await publish(self.engine, self.tenant, staged, expected_version=expected)
            return staged

        self._active_update = update_record
        self._staged_doc = run_database_task(apply())
        return self._staged_doc

    def invalidate(self, ids):
        response_ids = [self.query_to_response[key] for key in ids if key in self.query_to_response]
        if not response_ids:
            return

        async def apply():
            async with self.engine.begin() as db:
                await db.execute(
                    update(Claim)
                    .where(
                        Claim.tenant_id == self.tenant,
                        Claim.response_id.in_(response_ids),
                        Claim.status == "VALID",
                        Claim.invalid_at.is_(None),
                    )
                    .values(status="STALE", invalid_at=func.clock_timestamp())
                )
                await db.execute(
                    update(CachedResponse)
                    .where(CachedResponse.tenant_id == self.tenant, CachedResponse.response_id.in_(response_ids))
                    .values(status="NEEDS_REPAIR", invalid_at=func.clock_timestamp())
                )

        run_database_task(apply())

    def verify(self, query_id):
        response_id = self.query_to_response.get(query_id)
        if response_id is None:
            return False

        async def check():
            async with self.engine.connect() as db:
                claims = (
                    await db.execute(
                        select(Claim.claim_id, Claim.statement, Claim.claim_embedding).where(
                            Claim.tenant_id == self.tenant,
                            Claim.response_id == response_id,
                            Claim.status == "VALID",
                            Claim.invalid_at.is_(None),
                        )
                    )
                ).all()
                for claim in claims:
                    distance = Chunk.embedding.cosine_distance(vector(claim.claim_embedding))
                    rows = (
                        await db.execute(
                            select(Chunk.raw_text)
                            .join(Document, Document.doc_id == Chunk.doc_id)
                            .where(
                                Chunk.tenant_id == self.tenant,
                                Chunk.invalid_at.is_(None),
                                Document.tenant_id == self.tenant,
                                Document.status == "ACTIVE",
                            )
                            .order_by(distance, Chunk.chunk_id)
                            .limit(20)
                        )
                    ).all()
                    if not rows:
                        return False
                    scores = await asyncio.to_thread(
                        self.nli.predict, [(source.raw_text, claim.statement) for source in rows]
                    )
                    if any(
                        s["contradiction"] >= self.thresholds["tau_contradict"]
                        and s["contradiction"] > max(s["neutral"], s["entailment"])
                        for s in scores
                    ):
                        return False
                    if not any(s["entailment"] > s["contradiction"] for s in scores):
                        return False
                return bool(claims)

        return run_database_task(check())

    def heal(self, update_record, policy, k, *, telemetry=None):
        self.last_heal_telemetry = {} if telemetry is None else telemetry

        async def apply():
            doc, chunks = _update_payload(update_record)
            async with self.engine.connect() as db:
                expected = await db.scalar(
                    select(TenantModel.active_corpus_version).where(TenantModel.tenant_id == self.tenant)
                )
            staged = await stage(self.engine, self.tenant, doc, chunks)
            response_ids = self._response_ids()
            changed, _ = await replay_publication(
                self.engine,
                self.tenant,
                staged,
                expected,
                policy=policy,
                k=k,
                response_ids=response_ids,
                nli=self.nli,
                reranker=self.reranker,
                thresholds=self.thresholds,
                generate=self.generator,
                verifier=self.nli,
                supersedes=update_record.get("supersedes", ()),
                high_risk=update_record.get("high_risk", ()),
                telemetry=self.last_heal_telemetry,
            )
            return changed

        self._active_update = update_record
        return run_database_task(apply())

    async def _recover_open_gap(self, question, *, telemetry=None):
        if self.claim_verifier is None:
            return False
        async with self.engine.connect() as db:
            gap = (
                await db.execute(
                    select(KnowledgeGap).where(
                        KnowledgeGap.tenant_id == self.tenant,
                        KnowledgeGap.query_text == question,
                        KnowledgeGap.status == "OPEN",
                    )
                )
            ).mappings().one_or_none()
        if not gap or not gap.structured_features.get("replacement_chunks"):
            return False

        async def answer(current_gap):
            chunk_ids = [current_gap.structured_features["replacement_chunks"]]
            async with self.engine.connect() as db:
                docs = (
                    await db.execute(
                        select(Chunk)
                        .join(Document, Document.doc_id == Chunk.doc_id)
                        .where(
                            Chunk.tenant_id == self.tenant,
                            Chunk.chunk_id.in_(chunk_ids[0]),
                            Chunk.invalid_at.is_(None),
                            Document.tenant_id == self.tenant,
                            Document.status == "ACTIVE",
                        )
                        .order_by(Chunk.chunk_id)
                    )
                ).mappings().all()
            if telemetry is not None:
                telemetry["gap_recovery_triggered"] = True
                telemetry["failure_stage"] = "generation" if docs else "retrieval"
            generated = await self.generator(current_gap.query_text, docs) if docs else None
            if generated is None:
                return None
            if telemetry is not None:
                telemetry["failure_stage"] = "verification"
            claim, claim_vector = generated
            source = next((doc for doc in docs if str(doc.chunk_id) == claim.source_id), None)
            if (
                source is None
                or not valid_geometry(source.page_numbers, source.bboxes)
                or not quote_matches(claim.verbatim_quote, source.raw_text)
            ):
                return None
            async with self.engine.connect() as db:
                expected_version = await fence(db, self.tenant)
            return await store(
                self.engine,
                self.tenant,
                current_gap.as_of_date,
                current_gap.query_text,
                current_gap.query_embedding,
                [claim],
                [claim_vector],
                expected_version=expected_version,
                model=self.claim_verifier,
                tau_nli=self.thresholds["tau_nli"],
            )

        gap_id = gap.gap_id
        return await recover_gap(self.engine, self.tenant, gap_id, answer)

    def ask(self, query_id):
        if query_id not in self.query_rows:
            raise KeyError(query_id)
        row = self.query_rows[query_id]
        before = self.usage()
        timings = {}
        telemetry = {
            "lazy_repair_triggered": False, "lazy_repair_succeeded": False,
            "gap_recovery_triggered": False, "gap_recovery_succeeded": False,
        }
        start = time.perf_counter()
        from veriheal.healing.cache_graph import query_cache

        result = run_database_task(
            query_cache(
                self.engine,
                self.tenant,
                self.as_of,
                row["question"],
                self.encoder,
                tau_cache=self.thresholds["tau_cache"],
                timings=timings,
                telemetry=telemetry,
            )
        )
        hit = result is not None
        if result is None:
            query_vector = self.encoder.encode(
                [row["question"]], prompt_name="query", normalize_embeddings=True
            )[0]
            recovered = run_database_task(self._recover_open_gap(row["question"], telemetry=telemetry))
            telemetry["gap_recovery_succeeded"] = bool(recovered)
            if recovered:
                self._refresh_mapping()
                result = run_database_task(
                    query_cache(
                        self.engine, self.tenant, self.as_of, row["question"], self.encoder,
                        tau_cache=self.thresholds["tau_cache"],
                    )
                )
            else:
                result = run_database_task(
                    on_cache_request(
                        self.engine,
                        self.tenant,
                        self.as_of,
                        row["question"],
                        query_vector,
                        tau_cache=self.thresholds["tau_cache"],
                        generate=self.generator,
                        verifier=self.nli,
                        tau_nli=self.thresholds["tau_nli"],
                        telemetry=telemetry,
                    )
                )
        elapsed = (time.perf_counter() - start) * 1000
        telemetry.update(
            cache_hit=hit,
            abstained=result is None,
            failure_stage=telemetry.get("failure_stage", "unknown") if result is None else None,
            cache_lookup_timings=timings,
        )
        after = self.usage()
        return {
            "answer": result["answer"] if result else None,
            "cache_hit": hit,
            "inference_latency_ms": after["compute_ms"] - before["compute_ms"],
            "rate_limit_backoff_ms": 0.0,
            "elapsed_ms": elapsed,
            "telemetry": telemetry,
        }

    def fork_for_audit(self):
        tenant = run_database_task(clone_tenant(self.engine, self.tenant, require_v1=False))
        return Backend(
            self.engine, tenant, query_rows=list(self.query_rows.values()), encoder=self.encoder,
            nli=self.nli, reranker=self.reranker, generator=self.generator,
            thresholds=self.thresholds, claim_verifier=self.claim_verifier, usage=self._usage,
        )

    def usage(self):
        ledger = self._usage or {}
        return {
            "tokens": int(ledger.get("total_tokens", 0)),
            "compute_ms": float(ledger.get("inference_ms", 0.0)),
            "retrieval_nli_ms": float(ledger.get("retrieval_nli_ms", 0.0)),
            "cost_inr": float(Decimal(str(ledger.get("cost_inr", "0")))),
        }


def _update_payload(update_record):
    document = dict(update_record.get("document") or {})
    chunks = [dict(row) for row in update_record.get("chunks", [])]
    version = update_record.get("version")
    if not document or not chunks or version is None:
        raise ValueError("Update needs version, document and replacement chunks")
    document.setdefault("version_num", int(str(version).lstrip("vV")))
    if isinstance(document.get("effective_date"), str):
        document["effective_date"] = date.fromisoformat(document["effective_date"])
    for chunk in chunks:
        if "embedding" not in chunk or len(chunk["embedding"]) != 1024:
            raise ValueError("Each replacement chunk needs its pinned 1024-dimensional vector")
    return document, chunks


def _production(engine, env_file=".env"):
    from sentence_transformers import CrossEncoder

    cache_path = __import__("pathlib").Path("data/processed/phase3/cache_lock.json")
    cache_lock = json.loads(cache_path.read_bytes())
    phase2_path = __import__("pathlib").Path("data/processed/phase2/thresholds.json")
    if phase2_path.exists():
        p2 = json.loads(phase2_path.read_bytes())
        tau_rerank, tau_nli = p2["tau_rerank"], p2["tau_nli"]
    else:
        tau_rerank = os.getenv("VERIHEAL_TAU_RERANK")
        tau_nli = os.getenv("VERIHEAL_TAU_NLI")
    tau_contradict = os.getenv("VERIHEAL_TAU_CONTRADICT")
    if tau_rerank is None or tau_nli is None or tau_contradict is None:
        raise RuntimeError("Locked Phase 2 and reviewed Phase 4 thresholds are required")
    from transformers import AutoModelForSequenceClassification

    from eval.phase2_calibration import HHEM
    from veriheal.healing.nli import Deberta

    encoder = QwenClaimEncoder(device="cpu")
    claim_verifier = AutoModelForSequenceClassification.from_pretrained(
        "vectara/hallucination_evaluation_model", revision=HHEM,
        trust_remote_code=True, local_files_only=True,
    ).eval()
    nli = Deberta(cache_dir=os.getenv("HF_HOME"))
    reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        revision="953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        device="cpu",
        local_files_only=True,
    )
    reranker.max_length = 512
    ledger = {}
    generator = create_aicredits_repair_generator(embedder=encoder, ledger=ledger, env_file=env_file)
    query_rows = questions("calibration") + questions("test")
    return {
        "query_rows": query_rows,
        "encoder": encoder,
        "nli": nli,
        "reranker": reranker,
        "generator": generator,
        "claim_verifier": claim_verifier,
        "usage": ledger,
        "thresholds": {
            "tau_cache": float(cache_lock["tau_cache"]),
            "tau_contradict": float(tau_contradict),
            "tau_rerank": float(tau_rerank),
            "tau_nli": float(tau_nli),
        },
    }


def factory(condition, *, engine=None, source_tenant=None, components=None):
    """Create a new tenant-isolated PostgreSQL backend for one benchmark condition."""
    owns_engine = engine is None
    if engine is None:
        from sqlalchemy.engine import make_url

        env_file = os.getenv("VERIHEAL_ENV_FILE", ".env")
        url = make_url(os.getenv("VERIHEALBENCH_DATABASE_URL") or Settings(_env_file=env_file).database_url)
        if url.host not in ("localhost", "127.0.0.1") or not re.fullmatch(
            r"veriheal_phase3(?:_replay_[0-9a-f]{12})?", url.database or ""
        ):
            raise RuntimeError("Use an isolated local Phase 3 PostgreSQL database")
        key = url.render_as_string(hide_password=False)
        if key not in _ENGINES:
            _ENGINES[key] = create_async_engine(url)
        engine = _ENGINES[key]
    if components is None:
        components = _production(engine, os.getenv("VERIHEAL_ENV_FILE", ".env"))
    if source_tenant is None:
        source_tenant = TENANT
    tenant = run_database_task(clone_tenant(engine, source_tenant))
    return Backend(
        engine,
        tenant,
        query_rows=components["query_rows"],
        encoder=components["encoder"],
        nli=components["nli"],
        reranker=components["reranker"],
        generator=components["generator"],
        thresholds=components["thresholds"],
        claim_verifier=components.get("claim_verifier"),
        usage=components.get("usage"),
        owns_engine=owns_engine,
    )

