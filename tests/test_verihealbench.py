"""Offline contract test for replay pairing, checkpointing and paper exports."""

import json
from copy import deepcopy
from unittest.mock import Mock

import httpx
import pytest

from eval.verihealbench import ApiCallBudget, conditions, evaluate, validate_inputs
from eval.verihealbench_report import report
from veriheal.generation import ApiCallBudgetExceeded, generate_aicredits


class FixtureCache:
    def __init__(self, condition):
        self.cache = {"q": "old"}
        self.generation = Mock(return_value="new")
        self.calls = 0

    def snapshot(self):
        return {q: {"embedding": [1, 0], "answer": self.cache[q]} for q in self.cache}

    def activate(self, update):
        self.version = update["version"]

    def invalidate(self, ids):
        for q in ids:
            self.cache.pop(q, None)

    def verify(self, q):
        return self.cache[q] == "new"

    def heal(self, update, policy, k):
        self.activate(update)
        self.invalidate(["q"])
        return ["q"]

    def fork_for_audit(self):
        return deepcopy(self)

    def usage(self):
        return {"tokens": self.calls, "compute_ms": self.calls, "retrieval_nli_ms": 0}

    def ask(self, q):
        hit = q in self.cache
        if not hit:
            self.cache[q] = self.generation(q)
            self.calls += 1
        return {
            "answer": self.cache[q],
            "cache_hit": hit,
            "inference_latency_ms": 0,
            "rate_limit_backoff_ms": 0,
        }


@pytest.mark.parametrize("instrumented", [True, False])
def test_paired_replay_and_report(tmp_path, instrumented):
    class Instrumented(FixtureCache):
        def heal(self, update, policy, k):
            self.last_heal_telemetry = {"candidates_retrieved": 3, "repaired": 0, "repair_failed": 0}
            return super().heal(update, policy, k)

        def ask(self, q):
            result = super().ask(q)
            return dict(result, telemetry={"cache_hit": result["cache_hit"]})

    run = tmp_path / "traces"
    w = {
        "query_ids": ["q"],
        "updates": [{
            "version": "v2", "document": {"id": "fixture"},
            "chunks": [{"embedding": [0.0] * 1024}], "changed_vectors": [[1, 0]],
        }],
        "requests_per_update": 2,
    }
    gold = {
        "v2": {"q": {"stale": True, "accepted": ["new"], "obsolete": ["old"], "tag": "changed"}}
    }
    meta = {
        "experiment": "engineering",
        "dataset": "fixture",
        "models": ["mock"],
        "split": "test",
        "seed": 42,
        "thresholds": {"b3_cosine": 1},
        "git_sha": "fixture",
        "hardware": "fixture",
        "mocked": True,
    }
    evaluate(w, gold, Instrumented if instrumented else FixtureCache, run, meta)
    factory = Mock(side_effect=AssertionError("unexpected replay"))
    evaluate(w, gold, factory, run, meta)
    for system, policy, k in conditions():
        rows = [
            json.loads(s) for s in (run / f"{system}-{policy}-{k}.jsonl").read_text().splitlines()
        ]
        assert [r["kind"] for r in rows] == ["update", "traffic", "traffic", "audit"]
        assert rows[0].get("telemetry") == (
            {"candidates_retrieved": 3, "repaired": 0, "repair_failed": 0} if instrumented and system == "VeriHeal" else None
        )
        for row in rows[1:]:
            assert row.get("telemetry") == ({"cache_hit": row["hit"]} if instrumented else None)
        assert rows[1]["stale_served"] == (system == "B1")
    with pytest.raises(ValueError, match="Fixture"):
        report(run, tmp_path / "paper_artifacts")
    report(run, tmp_path / "fixture_outputs")
    assert len(list((tmp_path / "fixture_outputs" / "figures").iterdir())) == 4
    import csv

    with (tmp_path / "fixture_outputs" / "tables" / "t5_verihealbench_main.csv").open() as f:
        table = list(csv.DictReader(f))
    tables = tmp_path / "fixture_outputs" / "tables"
    with (tables / "t4_self_healing.csv").open() as f:
        healing = list(csv.DictReader(f))
    assert len(healing) == 9
    assert all(r["candidates_retrieved"] == ("3" if instrumented else "N/A") for r in healing)
    assert all(r["repair_success_rate"] == "N/A" for r in healing)
    with (tables / "error_propagation_audit.csv").open() as f:
        failures = list(csv.DictReader(f))
    assert {r["outcome"] for r in failures} == {"stale"}
    assert {r["failure_stage"] for r in failures} == {"unattributed"}
    assert all(path.stat().st_size for path in (tmp_path / "fixture_outputs").rglob("*") if path.is_file())
    assert len(table) == 5
    assert [r["fni"] for r in table] == ["1.0", "0.0", "0.0", "0.0", "0.0"]


def test_b3_only_invalidates_similar_records_and_preserves_failed_attempt(tmp_path):
    class TwoQuestions(FixtureCache):
        def __init__(self, condition):
            super().__init__(condition)
            self.cache["stable"] = "same"

        def snapshot(self):
            entries = super().snapshot()
            if "stable" in entries:
                entries["stable"]["embedding"] = [0, 1]
            return entries

        def verify(self, q):
            return q == "stable" or super().verify(q)

    workload = {
        "query_ids": ["q", "stable"],
        "updates": [{
            "version": "v2", "document": {"id": "fixture"},
            "chunks": [{"embedding": [0.0] * 1024}], "changed_vectors": [[1, 0]],
        }],
        "requests_per_update": 3,
    }
    gold = {
        "v2": {
            "q": {"accepted": ["new"], "obsolete": ["old"], "tag": "changed"},
            "stable": {"accepted": ["same"], "obsolete": [], "tag": "stable"},
        }
    }
    meta = {
        "experiment": "engineering",
        "dataset": "fixture",
        "models": ["mock"],
        "split": "test",
        "seed": 42,
        "thresholds": {"b3_cosine": 0.9},
        "git_sha": "fixture",
        "hardware": "fixture",
        "mocked": True,
    }
    with pytest.raises(RuntimeError, match="setup failed"):
        evaluate(workload, gold, Mock(side_effect=RuntimeError("setup failed")), tmp_path, meta)
    evaluate(workload, gold, TwoQuestions, tmp_path, meta)
    assert len(list(tmp_path.glob("*.attempt"))) == 1
    sequences = []
    for system, policy, k in conditions():
        path = tmp_path / f"{system}-{policy}-{k}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        sequences.append([r["query_id"] for r in rows if r["kind"] == "traffic"])
        if system in ("B3", "B4"):
            assert rows[0]["invalidated"] == ["q"]
        if system == "B2":
            assert rows[0]["invalidated"] == ["q", "stable"]
    assert all(s == sequences[0] for s in sequences)
    path = tmp_path / "B1-on_demand-None.jsonl"
    path.write_bytes(path.read_bytes().replace(b'"old"', b'"bad"'))
    with pytest.raises(ValueError, match="checksum"):
        evaluate(workload, gold, TwoQuestions, tmp_path, meta)


def test_api_call_budget_is_global_persistent_and_hard_capped(tmp_path):
    class GuardedGenerator:
        def __init__(self):
            self.api_call_guard = None

        def __call__(self, _query):
            self.api_call_guard()
            return "new"

    class GuardedCache(FixtureCache):
        def __init__(self, condition):
            super().__init__(condition)
            self.generator = GuardedGenerator()

        def ask(self, query_id):
            hit = query_id in self.cache
            if not hit:
                self.cache[query_id] = self.generator(query_id)
            return {
                "answer": self.cache[query_id], "cache_hit": hit,
                "inference_latency_ms": 0, "rate_limit_backoff_ms": 0,
            }

    workload = {
        "query_ids": ["q"], "requests_per_update": 1,
        "updates": [{
            "version": "v2", "document": {"id": "fixture"},
            "chunks": [{"embedding": [0.0] * 1024}], "changed_vectors": [[1, 0]],
        }],
    }
    gold = {"v2": {"q": {"accepted": ["new"], "obsolete": ["old"], "tag": "fixture"}}}
    metadata = {
        "experiment": "fixture", "dataset": "fixture", "split": "test", "seed": 42,
        "models": ["mock"], "thresholds": {"b3_cosine": 0.5}, "git_sha": "fixture",
        "hardware": "fixture", "mocked": True,
    }
    plan = validate_inputs(workload, gold, metadata)
    assert plan["conditions"] == 13 and plan["live_api_calls"] == "not executed; data-dependent"

    with pytest.raises(RuntimeError, match="max API call budget"):
        evaluate(workload, gold, GuardedCache, tmp_path, metadata, max_api_calls=1)
    summary = json.loads((tmp_path / "api_call_summary.json").read_text())
    assert summary == {
        "api_calls_attempted": 1, "max_api_calls": 1,
        "remaining_api_calls": 0, "status": "limit_reached",
    }
    assert list(tmp_path.glob("B3-*.attempt"))

    with pytest.raises(ValueError, match="differs"):
        ApiCallBudget(2, tmp_path / "api_call_summary.json")


def test_api_budget_stops_before_json_retry_http_attempt():
    requests = []
    guard_calls = 0

    def respond(request):
        requests.append(request)
        return httpx.Response(
            400,
            json={"error": {"code": "json_validate_failed", "message": "fixture failure"}},
        )

    def before_request():
        nonlocal guard_calls
        guard_calls += 1
        if guard_calls > 1:
            raise ApiCallBudgetExceeded("fixture cap")

    with pytest.raises(ApiCallBudgetExceeded, match="fixture cap"):
        generate_aicredits(
            [("system", "static"), ("human", "fixture")],
            api_key="test-key",
            base_url="https://api.aicredits.in/v1",
            transport=httpx.MockTransport(respond),
            before_request=before_request,
        )
    assert len(requests) == 1
    assert guard_calls == 2
