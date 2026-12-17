"""Cold v1 ask path for IDs absent from a frozen seed; preserve an exact record per question."""

import asyncio
import json
import os
from contextlib import nullcontext
from datetime import UTC, datetime

from dotenv import dotenv_values
from sqlalchemy import create_engine, text

from eval.phase2_calibration import RERANK, nli_model
from eval.verihealbench import ApiCallBudget
from scripts.export_phase5_starting_cache import GROUPS, empty, missing_ids, write_export
from scripts.index_rbi import AS_OF, TENANT, encode, encoder
from veriheal.generation import InvalidGeneration, generate_aicredits, messages
from veriheal.hybrid import HybridRetriever
from veriheal.ingestion.features import extract_features
from veriheal.verification import verify


class V1Reader:
    """Give HybridRetriever the same read-only transaction used to check the corpus."""

    def __init__(self, connection):
        self.connection = connection

    def connect(self):
        return nullcontext(self.connection)


class Scores:
    def __init__(self, verifier):
        self.model = verifier
        self.values = []

    def predict(self, pairs):
        result = self.model.predict(pairs)
        self.values = result.reshape(-1).tolist()
        return result


class Warmup:
    def __init__(self, db, workload, budget):
        from sentence_transformers import CrossEncoder

        self.db = V1Reader(db)
        self.budget = budget
        self.workload = workload
        doc = workload["base"]["document"]
        source = db.execute(
            text("""select d.doc_id,d.sha256 from documents d join tenants t using(tenant_id)
            where tenant_id=:t and t.active_corpus_version=1 and d.status='ACTIVE'
            and d.logical_doc_key='rbi-p2p' and version_num=1"""),
            {"t": TENANT},
        ).one()
        if source.sha256 != doc["sha256"]:
            raise ValueError("Warm-up corpus mismatch")
        chunks = db.execute(
            text("""select chunk_id,chunk_index,sha256 from chunks
            where tenant_id=:t and doc_id=:doc and invalid_at is null order by chunk_index"""),
            {"t": TENANT, "doc": source.doc_id},
        ).all()
        if [(c.chunk_index, c.sha256) for c in chunks] != sorted(
            (c["chunk_index"], c["sha256"]) for c in workload["base"]["chunks"]
        ):
            raise ValueError("Warm-up chunk manifest mismatch")
        self.indices = {str(c.chunk_id): c.chunk_index for c in chunks}
        from pathlib import Path

        locks = Path("paper_artifacts/locks")
        self.tau = {
            k: json.loads((locks / f"{k}.json").read_bytes())["value"]
            for k in ("tau_rerank", "tau_nli")
        }
        self.encoder = encoder()
        self.reranker = CrossEncoder(
            "BAAI/bge-reranker-v2-m3", revision=RERANK, device="cpu", local_files_only=True
        )
        self.reranker.max_length = 512
        self.verifier = nli_model()
        config = dotenv_values(os.environ.get("VERIHEAL_ENV_FILE", ".env"))
        self.key = os.environ.get("AICREDITS_API_KEY") or config.get("AICREDITS_API_KEY")
        self.url = os.environ.get("AICREDITS_BASE_URL") or config.get("AICREDITS_BASE_URL")

    def ask(self, key, question):
        # Phase 3's cold-answer path. A semantic cache hit for a different ID
        # cannot provide an exact starting record for this question.
        vec = encode(self.encoder, [question], query=True)[0].tolist()
        docs = HybridRetriever(
            database=self.db,
            query_vector=vec,
            reranker=self.reranker,
            tenant=str(TENANT),
            scope="rbi-p2p",
        ).invoke(question)
        if not docs:
            raise RuntimeError("Missing v1 evidence")
        evidence = [
            {
                "id": d.metadata["id"],
                "text": d.page_content,
                "pages": d.metadata["pages"],
                "score": d.metadata["rerank_score"],
            }
            for d in docs
        ]
        score = evidence[0]["score"]
        result = empty(self.workload)
        common = {"query_id": key, "as_of_date": AS_OF.isoformat(), "query_embedding": vec}

        def gap(reason):
            result["gaps"].append(
                dict(
                    common,
                    structured_features={"query_id": key, "reason": reason},
                    top_rerank_score=score,
                )
            )
            return result

        if score < self.tau["tau_rerank"]:
            return gap("gate")
        prompt, selected, _ = messages(question, evidence, atomic=True)
        try:
            answer, _, _, _ = generate_aicredits(
                prompt, api_key=self.key, base_url=self.url, before_request=self.budget.consume
            )
        except InvalidGeneration:
            return gap("json_validate_failed")
        if not answer.claims:
            return gap("insufficient")
        sources = {d["id"]: d["text"] for d in selected}
        model = Scores(self.verifier)
        if not all(asyncio.run(verify(answer.claims, sources, model, self.tau["tau_nli"]))):
            return gap("verification")
        vectors = encode(self.encoder, [c.text for c in answer.claims], query=False)
        scores = iter(model.values)
        for i, (claim, vector) in enumerate(zip(answer.claims, vectors, strict=True)):
            calc = claim.calculation
            result["claims"].append(
                {
                    "query_id": key,
                    "claim_index": i,
                    "chunk_index": self.indices[claim.source_id],
                    "statement": claim.text,
                    "verbatim_quote": claim.verbatim_quote,
                    "claim_embedding": vector.tolist(),
                    "structured_features": extract_features(claim.text),
                    "calculation_json": calc.model_dump() if calc else None,
                    "math_verified": True if calc else None,
                    "nli_score": None if calc else next(scores),
                    "quote_exact_match": claim.verbatim_quote in sources[claim.source_id],
                }
            )
        result["responses"].append(
            dict(
                common,
                answer_text=" ".join(c.text for c in answer.claims),
                hit_count=0,
                last_hit_at=datetime.now(UTC).isoformat(),
            )
        )
        return result


def warmup(url, workload, snapshot, missing, out, cap):
    import hashlib

    os.environ["HF_HUB_OFFLINE"] = "1"
    fingerprint = hashlib.sha256(
        json.dumps(workload["queries"], sort_keys=True).encode()
    ).hexdigest()
    checkpoints = out.parent / f".warmup-{snapshot['document_sha256']}-{fingerprint}"
    checkpoints.mkdir(exist_ok=True)
    budget = ApiCallBudget(cap, checkpoints / "budget.json")
    engine = create_engine(url)
    questions = {q["query_id"]: q for q in workload["queries"]}
    try:
        with engine.connect().execution_options(isolation_level="REPEATABLE READ") as db:
            db.execute(text("SET TRANSACTION READ ONLY"))
            runner = None
            for key in missing:
                path = checkpoints / (hashlib.sha256(key.encode()).hexdigest() + ".json")
                if path.exists():
                    part = json.loads(path.read_bytes())
                else:
                    if runner is None:
                        runner = Warmup(db, workload, budget)
                    part = runner.ask(key, questions[key]["question"])
                single = dict(workload, query_ids=[key], queries=[questions[key]])
                if missing_ids(single, part):
                    raise ValueError("Warm-up failed to produce a complete record")
                write_export(
                    path, (json.dumps(part, sort_keys=True, allow_nan=False) + "\n").encode()
                )
                for group in GROUPS:
                    snapshot[group].extend(part[group])
    finally:
        engine.dispose()
