"""VeriHealBench adapter for the Phase 4 publication and repair workers."""

import time
from functools import partial
from typing import Any

from sqlalchemy import select

from veriheal.db.models import CachedResponse
from veriheal.healing.continuous import Healing
from veriheal.healing.repair_worker import repair
from veriheal.ingestion.version_manager import publish


async def replay_publication(
    engine,
    tenant,
    staged_doc,
    version,
    *,
    policy,
    k,
    response_ids,
    nli,
    reranker,
    thresholds,
    generate,
    verifier,
    supersedes=(),
    high_risk=(),
    telemetry: dict[str, Any] | None = None,
):
    """Return experiment query IDs invalidated by publication, before selective repair."""
    table = CachedResponse
    active = select(table.response_id).where(
        table.tenant_id == tenant,
        table.response_id.in_(response_ids.values()),
        table.status == "VALID",
        table.invalid_at.is_(None),
    )
    async with engine.connect() as db:
        before = set((await db.scalars(active)).all())
    healing = Healing(
        nli,
        reranker,
        tau_contra=thresholds["tau_contradict"],
        tau_rerank=thresholds["tau_rerank"],
        k=k,
        supersedes=supersedes,
    )
    started = time.perf_counter()
    await publish(engine, tenant, staged_doc, expected_version=version, healing=partial(healing, telemetry=telemetry))
    publication_ms = (time.perf_counter() - started) * 1000
    async with engine.connect() as db:
        retired = before - set((await db.scalars(active)).all())
    await repair(
        engine, tenant, policy, generate, verifier, thresholds["tau_nli"], high_risk=high_risk, telemetry=telemetry
    )
    if telemetry is not None:
        telemetry["publication_ms"] = publication_ms
    return {q for q, rid in response_ids.items() if rid in retired}, publication_ms
