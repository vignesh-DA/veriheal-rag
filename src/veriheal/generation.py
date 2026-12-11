"""Free-tier generation with durable conservative reservation of request and token budgets."""

import json
import os
import time
from pathlib import Path

import httpx
import openai
import tiktoken
from dotenv import dotenv_values
from filelock import FileLock
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

MODEL = "openai/gpt-oss-120b"
MAX_OUTPUT = 1200
SYSTEM = (
    "Answer the financial question using only the supplied filing excerpts. "
    "Return each factual statement with the source IDs supporting it. "
    "If the evidence is insufficient, return an empty claims list."
)


class Statement(BaseModel):
    text: str
    sources: list[str]


class Answer(BaseModel):
    claims: list[Statement]


class DailyLimit(Exception):
    pass


def messages(question, evidence):
    encoder = tiktoken.get_encoding("o200k_harmony")

    # Count the schema and reserve 256 tokens for chat framing.
    def size(payload):
        return 256 + sum(
            len(encoder.encode_ordinary(t))
            for t in [SYSTEM, Answer.model_json_schema().__str__(), payload]
        )

    selected = []
    for source in evidence:
        candidate = json.dumps(
            {"question": question, "evidence": selected + [source]}, ensure_ascii=False
        )
        if size(candidate) < 4500:
            selected.append(source)
    payload = json.dumps({"question": question, "evidence": selected}, ensure_ascii=False)
    count = size(payload)
    if count >= 4500:
        raise ValueError("Question exceeds prompt budget")
    return [("system", SYSTEM), ("human", payload)], selected, count


def reserve(path, tokens):
    now = time.time()
    previous = json.loads(path.read_text()) if path.exists() else []
    day = [r for r in previous if now - r[0] < 86400]
    minute = [r for r in day if now - r[0] < 60]
    if len(day) >= 100 or sum(r[1] for r in day) + tokens > 200000:
        raise DailyLimit("Daily quota reserved; resume from the saved trace.")
    if len(minute) >= 10 or sum(r[1] for r in minute) + tokens > 8000:
        return max(0.1, 60 - (now - minute[0][0]))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(day + [[now, tokens]]))
    tmp.replace(path)
    return 0


def generate(prompt, estimated, state_dir, *, transport=None):
    key = os.getenv("GROQ_API_KEY") or dotenv_values(".env").get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is required")
    headers = {}

    def capture_limits(response):
        headers.clear()
        headers.update(response.headers)

    with httpx.Client(transport=transport, event_hooks={"response": [capture_limits]}) as http:
        return _generate(prompt, estimated, state_dir, key, http, headers)


def _generate(prompt, estimated, state_dir, key, http, headers):
    client = ChatOpenAI(
        model=MODEL,
        temperature=0,
        api_key=key,
        base_url="https://api.groq.com/openai/v1",
        max_retries=0,
        timeout=90,
        max_completion_tokens=MAX_OUTPUT,
        http_client=http,
        use_responses_api=False,
    ).with_structured_output(Answer, method="json_schema", strict=True, include_raw=True)
    path = Path(state_dir) / "groq_budget.json"
    with FileLock(str(path) + ".lock"):
        for attempt in range(7):
            while wait := reserve(path, estimated + MAX_OUTPUT):
                time.sleep(wait)
            try:
                started = time.perf_counter()
                response = client.invoke(prompt)
                elapsed = time.perf_counter() - started
            except openai.RateLimitError as e:
                if (
                    headers.get("x-ratelimit-remaining-requests") == "0"
                    or "per day" in str(e).lower()
                ):
                    raise DailyLimit("Provider daily quota exhausted") from e
                time.sleep(max(float(headers.get("retry-after", 0)), 2**attempt))
                continue
            raw = response["raw"]
            if int(headers.get("x-ratelimit-remaining-tokens", 8000)) < estimated + MAX_OUTPUT:
                time.sleep(60)
            if response["parsing_error"] or response["parsed"] is None:
                raise ValueError("Invalid strict JSON response") from response["parsing_error"]
            return (
                response["parsed"],
                raw.usage_metadata,
                elapsed,
                headers.get("x-ratelimit-remaining-requests"),
            )
    raise RuntimeError("Groq retry limit reached")
