"""Build a repair callback that uses pinned AiCredits generation and local Qwen embeddings."""

import asyncio
import logging
import os
from decimal import Decimal, InvalidOperation
from functools import cached_property
from pathlib import Path

import numpy as np
from dotenv import dotenv_values

from veriheal.generation import ApiCallBudgetExceeded, generate_aicredits, messages
from veriheal.ingestion.version_manager import vector
from veriheal.verification import AtomicClaim, AtomicClaimsResponse

MODEL = "Qwen/Qwen3-Embedding-0.6B"
REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
BASE_URL = "https://api.aicredits.in/v1"
LOG = logging.getLogger(__name__)


class QwenClaimEncoder:
    """Lazy, CPU-first local encoder. Sentence Transformers honors offline cache only."""

    def __init__(self, *, device="cpu", cache_folder=None):
        self.device = device
        self.cache_folder = cache_folder

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            MODEL,
            revision=REVISION,
            device=self.device,
            local_files_only=True,
            cache_folder=self.cache_folder,
        )

    def encode(self, texts, *, prompt_name=None, normalize_embeddings=True):
        kwargs = {"prompt_name": "query"} if prompt_name == "query" else {"prompt": ""}
        vectors = self.model.encode(
            texts, normalize_embeddings=normalize_embeddings, show_progress_bar=False, **kwargs
        )
        return np.asarray(vectors, dtype=np.float32)


def _account(ledger, provider_usage, inference_ms=0.0, *, failed=False):
    ledger["requests"] = ledger.get("requests", 0) + 1
    ledger["failed_requests"] = ledger.get("failed_requests", 0) + int(failed)
    ledger["input_tokens"] = ledger.get("input_tokens", 0) + int(provider_usage.get("input_tokens", 0))
    ledger["output_tokens"] = ledger.get("output_tokens", 0) + int(provider_usage.get("output_tokens", 0))
    ledger["total_tokens"] = ledger.get("total_tokens", 0) + int(provider_usage.get("total_tokens", 0))
    ledger["inference_ms"] = ledger.get("inference_ms", 0.0) + float(inference_ms)
    old_cost = Decimal(str(ledger.get("cost_inr", "0")))
    raw_cost = provider_usage.get("cost_inr")
    try:
        next_cost = old_cost + (Decimal(str(raw_cost)) if raw_cost not in (None, "") else Decimal(0))
    except InvalidOperation:
        LOG.warning("Ignoring malformed AiCredits cost metadata")
        next_cost = old_cost
    ledger["cost_inr"] = str(next_cost)


def _evidence(statement, docs):
    evidence = []
    for doc in docs:
        chunk_id = doc.get("chunk_id")
        raw_text = doc.get("raw_text")
        if chunk_id is None or not isinstance(raw_text, str) or not raw_text.strip():
            continue
        evidence.append(
            {
                "source_id": str(chunk_id),
                "raw_text": raw_text,
                "section_path": doc.get("section_path", ""),
                "page_numbers": list(doc.get("page_numbers") or []),
            }
        )
    return evidence


def create_aicredits_repair_generator(*, embedder=None, transport=None, ledger=None, env_file=".env"):
    """Return the exact async ``generate(old.statement, docs)`` callback repair_worker expects."""
    usage = ledger if ledger is not None else {}
    encoder = embedder if embedder is not None else QwenClaimEncoder()
    credentials = dotenv_values(env_file) if Path(env_file).is_file() else {}
    api_key = os.getenv("AICREDITS_API_KEY") or credentials.get("AICREDITS_API_KEY")
    base_url = os.getenv("AICREDITS_BASE_URL") or credentials.get("AICREDITS_BASE_URL")
    if base_url != BASE_URL:
        raise ValueError("Unexpected AiCredits endpoint")
    if not api_key:
        raise RuntimeError("AICREDITS_API_KEY is required")

    async def generate(statement, docs):
        candidates = _evidence(statement, docs)
        if not statement.strip() or not candidates:
            return None
        try:
            prompt, selected, _ = messages(statement, candidates, atomic=True)
            if not selected:
                return None
            started = asyncio.get_running_loop().time()
            parsed, provider_usage, _, _ = await asyncio.to_thread(
                generate_aicredits,
                prompt,
                api_key=api_key,
                base_url=base_url,
                transport=transport,
                before_request=getattr(generate, "api_call_guard", None),
            )
            elapsed_ms = (asyncio.get_running_loop().time() - started) * 1000
            _account(usage, provider_usage, elapsed_ms)
            if not isinstance(parsed, AtomicClaimsResponse) or len(parsed.claims) != 1:
                return None
            claim = parsed.claims[0]
            if claim.source_id not in {row["source_id"] for row in selected}:
                return None
            embedding = await asyncio.to_thread(encoder.encode, [claim.text])
            if len(embedding) != 1:
                return None
            return AtomicClaim(**claim.model_dump()), vector(embedding[0])
        except ApiCallBudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - repair failures must become abstentions
            provider_usage = getattr(exc, "usage", {}) or {}
            elapsed_ms = (asyncio.get_running_loop().time() - started) * 1000 if "started" in locals() else 0.0
            _account(usage, provider_usage, elapsed_ms, failed=True)
            LOG.warning("Repair generation abstained after %s", type(exc).__name__)
            return None

    generate.usage = usage
    return generate

