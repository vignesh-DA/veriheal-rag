import json

import httpx
import pytest

from veriheal.generation import InvalidGeneration, generate, messages
from veriheal.verification import Calculation, math_matches, quote_matches


def test_grounded_decimal():
    claim = "The result is 4.00."
    for expr in ("2+2", "2*2", "(2+2)"):
        assert math_matches(Calculation(expression=expr, result="4"), "Value 2.", claim)
    for expr in ("3+1", "2**2", "abs(2)", "[2][0]", "2/0", "__import__('os')"):
        assert not math_matches(Calculation(expression=expr, result="4"), "Value 2.", claim)
    assert not math_matches(
        Calculation(expression="2+2", result="4"), "Value 2.", "The result is 9."
    )


def test_verbatim_boundaries():
    assert quote_matches("Total “A”   −10", 'Total "A" -10')
    assert not quote_matches("Revenue grew", "Revenue never grew")
    assert not quote_matches("  ", "quoted")


def test_aicredits_atomic_route(monkeypatch, tmp_path):
    monkeypatch.setenv("AICREDITS_API_KEY", "test")
    monkeypatch.setenv("AICREDITS_BASE_URL", "https://api.aicredits.in/v1")
    prompt, _, estimated = messages("Which clause?", [], atomic=True)

    def respond(req):
        body = json.loads(req.content)
        assert str(req.url) == "https://api.aicredits.in/v1/chat/completions"
        assert "provider" not in body
        assert body["temperature"] == 0 and body["max_completion_tokens"] == 2048
        assert body["response_format"]["json_schema"]["strict"] and "tools" not in body
        assert body["messages"][0] == {"role": "system", "content": prompt[0][1]}
        return httpx.Response(200, headers={"x-aicredits-provider": "groq"}, json={
            "id": "unit", "model": body["model"], "created": 1, "object": "chat.completion",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": '{"claims":[]}'}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        })

    answer, usage, _, _ = generate(prompt, estimated, tmp_path, atomic=True,
                                   provider="aicredits", transport=httpx.MockTransport(respond))
    assert not answer.claims and usage["provider"] == "aicredits"
    assert usage["upstream"] == "groq" and usage["http_status"] == 200
    assert not (tmp_path / "groq_budget.json").exists()
    assert not quote_matches("10.5 million", "105 million")


def test_groq_strict_response(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    attempts = []

    def respond(req):
        body = json.loads(req.content)
        assert req.extensions["timeout"]["read"] == 60
        assert "tools" not in body and body["response_format"]["json_schema"]["strict"]
        assert body["temperature"] == 0 and body["messages"][0]["role"] == "system"
        assert body.get("max_completion_tokens", body.get("max_tokens")) == 2048
        attempts.append(body)
        if len(attempts) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {"message": "Failed to validate JSON", "code": "json_validate_failed"}
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "unit",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"claims":[]}'},
                    }
                ],
                "usage": {
                    "prompt_tokens": 50,
                    "completion_tokens": 4,
                    "total_tokens": 54,
                    "prompt_tokens_details": {"cached_tokens": 20},
                },
            },
        )

    prompt, _, estimated = messages("Which clause?", [], atomic=True)
    with pytest.raises(InvalidGeneration):
        generate(prompt, estimated, tmp_path, atomic=True, transport=httpx.MockTransport(respond))
    assert len(attempts) == 1
    answer, usage, seconds, _ = generate(
        prompt, estimated, tmp_path, atomic=True, transport=httpx.MockTransport(respond)
    )
    assert not answer.claims and seconds >= 0 and usage["rate_limit_backoff_ms"] == 0
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    reservations = json.loads((tmp_path / "groq_budget.json").read_text())
    assert len(reservations) == 2 and reservations[-1][1] == 34


@pytest.mark.parametrize("reject_first", [False, True])
def test_paired_ablation_resume(monkeypatch, tmp_path, reject_first):
    import numpy as np

    from eval import phase2_ablation as runner
    from veriheal.verification import AtomicClaim, AtomicClaimsResponse

    root = tmp_path
    (root / "embedding.json").write_text('{"winner":{}}')
    (root / "thresholds.json").write_text('{"tau_rerank":1,"tau_nli":0.5}')
    monkeypatch.setattr(runner, "OUT", root)
    monkeypatch.setattr(runner, "DATA", root)
    qs = [
        {
            "query_id": k,
            "doc": "contract",
            "question": k,
            "domain": "legal",
            "answers": [{"text": "Revenue"}] if k == "high" else [],
        }
        for k in ("high", "low")
    ]
    docs = [{"id": "one", "text": "Revenue rose.", "doc": "contract", "pages": []}]
    hits = {
        k: {"query_id": k, "score": score, "vector": [1], "retrieval_ms": 2, "docs": docs}
        for k, score in (("high", 2), ("low", 0))
    }
    monkeypatch.setattr(runner, "questions", lambda split: qs if split == "test" else [])
    monkeypatch.setattr(runner, "dense_results", lambda *args: hits)
    monkeypatch.setattr(runner, "retrieve", lambda split: list(hits.values()))
    monkeypatch.setattr(runner, "create_engine", lambda *args: None)
    monkeypatch.setattr(runner, "abstain", lambda *args: args[0] == "low")

    class Verifier:
        def predict(self, pairs):
            return np.full(len(pairs), 0.75)

    monkeypatch.setattr(runner, "nli_model", Verifier)
    calls = []

    def generate(*args, **kwargs):
        calls.append(1)
        if reject_first and len(calls) == 1:
            raise InvalidGeneration("json_validate_failed")
        c = AtomicClaim(
            text="Revenue rose.", verbatim_quote="Revenue rose.", source_id="one", calculation=None
        )
        return AtomicClaimsResponse(claims=[c]), {"rate_limit_backoff_ms": 90000}, 1, None

    monkeypatch.setattr(runner, "generate", generate)
    if reject_first:
        for _ in range(2):
            with pytest.raises(InvalidGeneration, match="Pending strict-output"):
                runner.run()
        assert len(calls) == 4
        assert not (root / "ablation.json").exists()
        return
    runner.run()
    runner.run()
    assert len(calls) == 4
    rows = [json.loads(r) for r in (root / "test_verified.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["answered", "abstained"]
    assert rows[0]["system_ms"] < 90000 and rows[1]["inference_latency_ms"] == 0
    assert (root / "risk_coverage.png").is_file()
    assert (root / "risk_coverage.pdf").read_bytes().startswith(b"%PDF")
    summary = json.loads((root / "ablation.json").read_text())
    assert all("p95_inference_latency_ms" in row for row in summary)


async def test_arithmetic_route_and_mixed_batch():
    import numpy as np

    from veriheal.verification import AtomicClaim, verify

    quote = "Sales were 9 and costs were 3."

    def claim(text, calc=None, source="s"):
        return AtomicClaim(text=text, source_id=source, verbatim_quote=quote, calculation=calc)

    good = claim("The difference was 6.", Calculation(expression="9-3", result="6"))
    bad = claim("The difference was 7.", Calculation(expression="9-3", result="7"))
    ungrounded = good.model_copy(update={"source_id": "missing"})
    plain = claim("Sales were 9.")

    class RejectingNLI:
        def predict(self, pairs):
            assert pairs == [(quote, plain.text)]
            return np.array([0.0])

    assert await verify([good, bad, ungrounded, plain], {"s": quote}, RejectingNLI(), 0.5) == [
        True,
        False,
        False,
        False,
    ]
    assert await verify([good], {"s": quote}, None, 0.5) == [True]


def test_december_budget_cutover():
    from datetime import datetime

    from veriheal.generation import daily_request_cap

    before = datetime.fromisoformat("2026-12-13T23:59:59+05:30")
    cutoff = datetime.fromisoformat("2026-12-14T00:00:00+05:30")
    assert daily_request_cap(None, before) == 1000
    assert daily_request_cap(400, before) == 400
    assert daily_request_cap(1000, cutoff) == 100
