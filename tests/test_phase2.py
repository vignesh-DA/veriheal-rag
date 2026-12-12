import json

import httpx

from veriheal.generation import generate, messages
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
    assert not quote_matches("10.5 million", "105 million")


def test_groq_strict_response(monkeypatch, tmp_path):
    monkeypatch.setenv("GROQ_API_KEY", "test")

    def respond(req):
        body = json.loads(req.content)
        assert "tools" not in body and body["response_format"]["json_schema"]["strict"]
        assert body["temperature"] == 0 and body["messages"][0]["role"] == "system"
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
    answer, usage, seconds, _ = generate(
        prompt, estimated, tmp_path, atomic=True, transport=httpx.MockTransport(respond)
    )
    assert not answer.claims and seconds >= 0 and usage["rate_limit_backoff_ms"] == 0
    assert json.loads((tmp_path / "groq_budget.json").read_text())[0][1] == 34


def test_paired_ablation_resume(monkeypatch, tmp_path):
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
        c = AtomicClaim(
            text="Revenue rose.", verbatim_quote="Revenue rose.", source_id="one", calculation=None
        )
        return AtomicClaimsResponse(claims=[c]), {"rate_limit_backoff_ms": 90000}, 1, None

    monkeypatch.setattr(runner, "generate", generate)
    runner.run()
    runner.run()
    assert len(calls) == 4
    rows = [json.loads(r) for r in (root / "test_verified.jsonl").read_text().splitlines()]
    assert [r["status"] for r in rows] == ["answered", "abstained"]
    assert rows[0]["system_ms"] < 90000 and rows[1]["inference_latency_ms"] == 0
    assert (root / "risk_coverage.png").is_file()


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
