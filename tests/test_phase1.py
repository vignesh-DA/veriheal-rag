import json

import pytest
from sqlalchemy import create_engine, inspect, text

from scripts.download_datasets import select_questions
from veriheal.config import Settings
from veriheal.experiments import Checkpoint
from veriheal.generation import DailyLimit, reserve
from veriheal.ingestion.features import extract_features


def test_checkpoint_recovers_complete_rows(tmp_path):
    path = tmp_path / "results.jsonl"
    log = Checkpoint(path, {"model": "a"})
    log.save({"query_id": "q"})
    with path.open("ab") as f:
        f.write(b'{"query')
    assert set(Checkpoint(path, {"model": "a"}).done) == {"q"}
    with pytest.raises(ValueError):
        Checkpoint(path, {"model": "b"})


def test_budget_persists_after_restart(tmp_path):
    path = tmp_path / "budget.json"
    assert reserve(path, 4400) == 0
    assert reserve(path, 4400) > 0
    now = json.loads(path.read_text())[0][0]
    path.write_text(json.dumps([[now - 61, 1]] * 100))
    with pytest.raises(DailyLimit):
        reserve(path, 2)


def test_document_split_reproducible():
    rows = [{"doc_name": f"D{i}_10K"} for i in range(50)]
    data = select_questions(rows)
    assert data == select_questions(rows)
    groups = [{r["doc_name"] for r in data if r["split"] == s} for s in ("calibration", "test")]
    assert [len(s) for s in groups] == [7, 21]
    assert groups[0].isdisjoint(groups[1])


def test_financial_features():
    features = extract_features("ACME did not invest USD 15.25 million.")
    assert "15.25" in features["numbers"]
    assert "not" in features["negation"]
    assert "ACME" in features["entities"]


@pytest.mark.skipif(not __import__("os").getenv("DATABASE_URL"), reason="requires live DATABASE_URL")
def test_live_schema():
    engine = create_engine(Settings().database_url)
    with engine.connect() as db:
        assert db.scalar(text("SELECT version_num FROM alembic_version")) == "002"
        assert (
            db.scalar(text("SELECT extversion FROM pg_extension WHERE extname='vector'")) == "1.0.0"
        )
        assert set(inspect(db).get_table_names()) >= {
            "tenants",
            "documents",
            "chunks",
            "claims",
            "cached_responses",
            "knowledge_gaps",
            "dependency_edges",
        }
        indexes = db.scalars(
            text("SELECT indexdef FROM pg_indexes WHERE schemaname='public'")
        ).all()
        assert sum(" USING hnsw " in s for s in indexes) == 4
        assert sum(" USING gin " in s for s in indexes) == 6
    engine.dispose()


def test_groq_strict_schema_and_headers(tmp_path, monkeypatch):
    import httpx

    from veriheal.generation import MODEL, generate

    monkeypatch.setenv("GROQ_API_KEY", "test-only")

    def respond(request):
        body = json.loads(request.content)
        assert body["model"] == MODEL and body["temperature"] == 0
        assert "tools" not in body
        assert body["response_format"]["json_schema"]["strict"] is True
        return httpx.Response(
            200,
            headers={"x-ratelimit-remaining-requests": "17"},
            json={
                "id": "unit",
                "object": "chat.completion",
                "created": 1,
                "model": MODEL,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"claims":[]}'},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105},
            },
        )

    answer, usage, _, remaining = generate(
        [("system", "test"), ("human", "test")],
        100,
        tmp_path,
        transport=httpx.MockTransport(respond),
    )
    assert answer.claims == []
    assert remaining == "17" and usage["input_tokens"] == 100
