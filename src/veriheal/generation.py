"""Free-tier generation with durable conservative reservation of request and token budgets."""

import json
import logging
import os
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from email.utils import parsedate_to_datetime
from pathlib import Path

import groq
import httpx
import openai
import tiktoken
from dotenv import dotenv_values
from filelock import FileLock
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ValidationError

from veriheal.verification import AtomicClaimsResponse

MODEL = "openai/gpt-oss-120b"
MAX_OUTPUT = 1200
ATOMIC_MAX_OUTPUT = 2048
HTTP_TIMEOUT = 60
LOG = logging.getLogger(__name__)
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


class InvalidGeneration(RuntimeError):
    """AiCredits returned invalid structured output after the one allowed retry."""

    def __init__(self, message, *, usage=None, elapsed=0.0):
        super().__init__(message)
        self.usage = usage or {}
        self.elapsed = elapsed


class ApiCallBudgetExceeded(RuntimeError):
    """Raised before an AiCredits HTTP attempt would exceed the run-wide cap."""


ATOMIC_SYSTEM = (
    "Answer only from the supplied evidence. Return one atomic factual proposition per claim, "
    "one source_id and one continuous verbatim_quote from its raw text. For derived numbers "
    "include a calculation with a plain decimal expression using + - * / and parentheses "
    "and the decimal result stated in the claim. All operands must occur in the quote. "
    "Otherwise use null for calculation. Return empty claims if evidence is insufficient."
)


def messages(question, evidence, *, atomic=False):
    system = ATOMIC_SYSTEM if atomic else SYSTEM
    schema = AtomicClaimsResponse if atomic else Answer
    encoder = tiktoken.get_encoding("o200k_harmony")

    # Count the schema and reserve 256 tokens for chat framing.
    def size(payload):
        return 256 + sum(
            len(encoder.encode_ordinary(t))
            for t in [system, schema.model_json_schema().__str__(), payload]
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
    return [("system", system), ("human", payload)], selected, count


def daily_request_cap(provider_limit=None, now=None):
    india = timezone(timedelta(hours=5, minutes=30))
    today = (now or datetime.now(india)).astimezone(india).date().isoformat()
    planned = 1000 if "2026-12-12" <= today < "2026-12-14" else 100
    return min(planned, provider_limit) if provider_limit is not None else planned


def reserve(path, tokens, request_cap=100):
    now = time.time()
    previous = json.loads(path.read_text()) if path.exists() else []
    day = [r for r in previous if now - r[0] < 86400]
    minute = [r for r in day if now - r[0] < 60]
    if len(day) >= request_cap or sum(r[1] for r in day) + tokens > 200000:
        raise DailyLimit("Daily quota reserved; resume from the saved trace.")
    if len(minute) >= 10 or sum(r[1] for r in minute) + tokens > 8000:
        return max(0.1, 60 - (now - minute[0][0]))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(day + [[now, tokens]]))
    tmp.replace(path)
    return 0


def generate(prompt, estimated, state_dir, *, transport=None, atomic=False, provider="groq"):
    if provider == "aicredits" and atomic:
        settings = dotenv_values(".env")
        api_key = os.getenv("AICREDITS_API_KEY") or settings.get("AICREDITS_API_KEY")
        base_url = os.getenv("AICREDITS_BASE_URL") or settings.get("AICREDITS_BASE_URL")
        return generate_aicredits(
            prompt, api_key=api_key, base_url=base_url, transport=transport
        )
    if provider != "groq":
        raise ValueError("Unsupported generation provider")
    key = os.getenv("GROQ_API_KEY") or dotenv_values(".env").get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is required")
    headers = {}

    def capture_limits(response):
        headers.clear()
        headers.update(response.headers)

    with httpx.Client(
        transport=transport, timeout=HTTP_TIMEOUT, event_hooks={"response": [capture_limits]}
    ) as http:
        return _generate(prompt, estimated, state_dir, key, http, headers, atomic)


def generate_aicredits(prompt, *, api_key, base_url, transport=None, before_request=None):
    """Generate one strict atomic answer via the Phase 3 AiCredits route."""
    if base_url != "https://api.aicredits.in/v1":
        raise ValueError("Unexpected AiCredits endpoint")
    if not api_key:
        raise RuntimeError("AICREDITS_API_KEY is required")

    with httpx.Client(transport=transport, timeout=HTTP_TIMEOUT) as http:
        client = openai.OpenAI(
            base_url=base_url,
            api_key=api_key,
            http_client=http,
            timeout=HTTP_TIMEOUT,
            max_retries=0,
        )
        elapsed = 0.0
        attempts_usage = []
        last_headers = {}
        for attempt in range(2):
            if before_request is not None:
                before_request()
            started = time.perf_counter()
            try:
                raw = client.chat.completions.with_raw_response.parse(
                    model=MODEL,
                    temperature=0,
                    max_completion_tokens=2048,
                    messages=[
                        {"role": "user" if role == "human" else role, "content": content}
                        for role, content in prompt
                    ],
                    response_format=AtomicClaimsResponse,
                )
                last_headers = raw.headers
                body = raw.http_response.json()
                raw_usage = body.get("usage") or {}
                attempts_usage.append(
                    {
                        "input_tokens": raw_usage.get("prompt_tokens", 0),
                        "output_tokens": raw_usage.get("completion_tokens", 0),
                        "total_tokens": raw_usage.get("total_tokens", 0),
                        "cost_inr": raw.headers.get("x-aicredits-cost-inr"),
                    }
                )
                completion = raw.parse()
                choice = completion.choices[0]
                if raw.status_code != 200:
                    raise RuntimeError("AiCredits response did not confirm HTTP 200")
                if completion.model not in (MODEL, MODEL.split("/")[-1]):
                    raise ValueError("Unexpected AiCredits response model")
                if choice.finish_reason == "stop" and choice.message.parsed is not None:
                    elapsed += time.perf_counter() - started
                    costs = []
                    for record in attempts_usage:
                        if record["cost_inr"] is not None:
                            try:
                                costs.append(Decimal(record["cost_inr"]))
                            except InvalidOperation:
                                pass
                    result_usage = {
                        "provider": "aicredits",
                        "upstream": last_headers.get("x-aicredits-provider", "").lower(),
                        "http_status": raw.status_code,
                        "input_tokens": sum(r["input_tokens"] for r in attempts_usage),
                        "output_tokens": sum(r["output_tokens"] for r in attempts_usage),
                        "total_tokens": sum(r["total_tokens"] for r in attempts_usage),
                        "rate_limit_backoff_ms": 0.0,
                        "request_id": last_headers.get("x-request-id"),
                        "response_model": completion.model,
                        "cost_inr": str(sum(costs, Decimal(0))) if costs else None,
                    }
                    return choice.message.parsed, result_usage, elapsed, None
            except openai.BadRequestError as exc:
                last_headers = exc.response.headers
                body = exc.body if isinstance(exc.body, dict) else {}
                details = body.get("error", body)
                if not isinstance(details, dict) or details.get("code") != "json_validate_failed":
                    raise
            except (openai.LengthFinishReasonError, ValidationError):
                pass
            finally:
                elapsed += time.perf_counter() - started

        costs = []
        for record in attempts_usage:
            if record["cost_inr"] is not None:
                try:
                    costs.append(Decimal(record["cost_inr"]))
                except InvalidOperation:
                    pass
        failure_usage = {
            "provider": "aicredits",
            "upstream": last_headers.get("x-aicredits-provider", "").lower(),
            "http_status": 200 if attempts_usage else None,
            "input_tokens": sum(r["input_tokens"] for r in attempts_usage),
            "output_tokens": sum(r["output_tokens"] for r in attempts_usage),
            "total_tokens": sum(r["total_tokens"] for r in attempts_usage),
            "rate_limit_backoff_ms": 0.0,
            "request_id": last_headers.get("x-request-id"),
            "response_model": MODEL,
            "cost_inr": str(sum(costs, Decimal(0))) if costs else None,
        }
        raise InvalidGeneration(
            "AiCredits strict JSON failed after one retry", usage=failure_usage, elapsed=elapsed
        )


def retry_after_seconds(value):
    if not value:
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return 0.0


def _generate(prompt, estimated, state_dir, key, http, headers, atomic):
    output_limit = ATOMIC_MAX_OUTPUT if atomic else MAX_OUTPUT
    if atomic:
        groq_model = ChatGroq(
            model=MODEL,
            temperature=0,
            api_key=key,
            max_retries=0,
            timeout=HTTP_TIMEOUT,
            max_tokens=output_limit,
            http_client=http,
        )
        # ChatGroq converts zero to epsilon at construction. Keep the wire value pinned.
        groq_model.temperature = 0.0
        client = groq_model.with_structured_output(
            AtomicClaimsResponse, method="json_schema", strict=True, include_raw=True
        )
    else:
        client = ChatOpenAI(
            model=MODEL,
            temperature=0,
            api_key=key,
            base_url="https://api.groq.com/openai/v1",
            max_retries=0,
            timeout=HTTP_TIMEOUT,
            max_completion_tokens=MAX_OUTPUT,
            http_client=http,
            use_responses_api=False,
        ).with_structured_output(Answer, method="json_schema", strict=True, include_raw=True)
    path = Path(state_dir) / "groq_budget.json"
    backoff_ms = 0.0

    def pause(seconds, reason):
        nonlocal backoff_ms
        LOG.warning("Groq waiting %.1fs (%s)", seconds, reason)
        start = time.perf_counter()
        time.sleep(seconds)
        backoff_ms += (time.perf_counter() - start) * 1000

    with FileLock(str(path) + ".lock"):
        limits_path = Path(state_dir) / "groq_limits.json"
        prior = json.loads(limits_path.read_text()) if limits_path.exists() else {}
        provider_limit = prior.get("requests_per_day")
        invalid_responses = 0
        for attempt in range(7):
            while wait := reserve(path, estimated + output_limit, daily_request_cap(provider_limit)):
                pause(wait, "local minute budget")
            try:
                headers.clear()
                LOG.info("Groq request attempt %d/7, HTTP timeout %ds", attempt + 1, HTTP_TIMEOUT)
                started = time.perf_counter()
                response = client.invoke(prompt)
                elapsed = time.perf_counter() - started
            except (openai.RateLimitError, groq.RateLimitError) as e:
                if (
                    headers.get("x-ratelimit-remaining-requests") == "0"
                    or "per day" in str(e).lower()
                ):
                    raise DailyLimit("Provider daily quota exhausted") from e
                retry_after = retry_after_seconds(headers.get("retry-after"))
                if attempt == 6:
                    LOG.error("Groq returned HTTP 429 on the final attempt")
                    raise
                pause(max(retry_after, 2**attempt), f"HTTP 429, Retry-After {retry_after:.1f}s")
                continue
            except (openai.APITimeoutError, groq.APITimeoutError):
                LOG.warning("Groq request timed out after the %ds HTTP limit", HTTP_TIMEOUT)
                if attempt == 6:
                    raise
                pause(2**attempt, "HTTP timeout retry")
                continue
            except (openai.BadRequestError, groq.BadRequestError) as error:
                body = error.body if isinstance(error.body, dict) else {}
                details = body.get("error", body)
                if not isinstance(details, dict) or details.get("code") != "json_validate_failed":
                    raise
                if atomic:
                    LOG.warning("Groq rejected generated JSON; deferring after one attempt")
                    raise InvalidGeneration("json_validate_failed") from error
                invalid_responses += 1
                LOG.warning("Groq rejected generated JSON (%d/3)", invalid_responses)
                if invalid_responses >= 3 or attempt == 6:
                    raise RuntimeError("Groq repeatedly rejected its strict JSON output") from error
                continue
            raw = response["raw"]
            usage = raw.usage_metadata or {}
            if "input_tokens" in usage and "output_tokens" in usage:
                cached = min(
                    usage["input_tokens"],
                    max(0, (usage.get("input_token_details") or {}).get("cache_read", 0)),
                )
                charged = usage["input_tokens"] + usage["output_tokens"] - cached
                ledger = json.loads(path.read_text())
                ledger[-1][1] = charged
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(ledger))
                tmp.replace(path)
            if headers.get("x-ratelimit-limit-requests", "").isdigit():
                provider_limit = int(headers["x-ratelimit-limit-requests"])
                tmp = limits_path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(
                        {
                            "requests_per_day": provider_limit,
                            "remaining": headers.get("x-ratelimit-remaining-requests"),
                            "observed": time.time(),
                        }
                    )
                )
                tmp.replace(limits_path)
            if int(headers.get("x-ratelimit-remaining-tokens", 8000)) < estimated + output_limit:
                pause(60, "provider minute token budget")
            if response["parsing_error"] or response["parsed"] is None:
                raise ValueError("Invalid strict JSON response") from response["parsing_error"]
            return (
                response["parsed"],
                {**raw.usage_metadata, "rate_limit_backoff_ms": backoff_ms},
                elapsed,
                headers.get("x-ratelimit-remaining-requests"),
            )
    raise RuntimeError("Groq retry limit reached")
