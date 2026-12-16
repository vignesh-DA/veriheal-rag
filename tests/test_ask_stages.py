import asyncio
from unittest.mock import MagicMock

import pytest

from eval import phase5_backend as module
from veriheal.healing import cache_graph


@pytest.mark.parametrize("path", ["hit", "miss", "gap", "lazy", "abstained"])
def test_ask_keeps_recovery_paths_distinct(monkeypatch, path):
    backend = MagicMock()
    backend.query_rows = {"q": {"question": "fixture"}}
    backend.usage.return_value = {"compute_ms": 0}
    answer = {"answer": "fixture"}

    async def lookup(*args, telemetry=None, **kwargs):
        if telemetry is not None:
            telemetry["cache_outcome"] = "stale" if path == "lazy" else (
                "hit" if path == "hit" else "miss"
            )
        return answer if path == "hit" or telemetry is None else None

    async def recover(question, *, telemetry):
        telemetry["gap_recovery_triggered"] = path in {"gap", "abstained"}
        if path == "abstained":
            telemetry["failure_stage"] = "verification"
        return path == "gap"

    async def lazy(*args, telemetry, **kwargs):
        telemetry["lazy_repair_triggered"] = telemetry["lazy_repair_succeeded"] = path == "lazy"
        return answer if path == "lazy" else None

    backend._recover_open_gap = recover
    monkeypatch.setattr(module, "run_database_task", asyncio.run)
    monkeypatch.setattr(cache_graph, "query_cache", lookup)
    monkeypatch.setattr(module, "on_cache_request", lazy)
    result = module.Backend.ask(backend, "q")
    metrics = result["telemetry"]
    assert metrics["cache_hit"] == (path == "hit")
    assert metrics["gap_recovery_succeeded"] == (path == "gap")
    assert metrics["lazy_repair_succeeded"] == (path == "lazy")
    assert metrics["abstained"] == (path in {"miss", "abstained"})
    assert metrics["failure_stage"] == {"miss": "unknown", "abstained": "verification"}.get(path)
