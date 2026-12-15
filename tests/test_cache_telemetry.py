"""Offline checks for optional cache lookup telemetry."""

import asyncio

from veriheal.healing.cache_graph import lookup, query_cache


def test_lookup_without_cache_threshold_is_backward_compatible():
    telemetry = {}
    result = asyncio.run(lookup(None, None, None, "q", [], tau_cache=None, telemetry=telemetry))
    assert result is None
    assert telemetry["cache_outcome"] == "miss"
    assert asyncio.run(lookup(None, None, None, "q", [], tau_cache=None)) is None


def test_query_cache_without_threshold_reports_miss_without_encoding():
    class Encoder:
        def encode(self, *args, **kwargs):
            raise AssertionError("must not encode when threshold is absent")

    telemetry = {}
    result = asyncio.run(query_cache(None, None, None, "q", Encoder(), tau_cache=None, telemetry=telemetry))
    assert result is None
    assert telemetry == {"cache_outcome": "miss"}
