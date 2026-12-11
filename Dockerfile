FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.18 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY src src
RUN uv sync --frozen --no-dev
COPY alembic.ini .
COPY migrations migrations
CMD ["/bin/sh", "-ec", ".venv/bin/alembic upgrade head && exec .venv/bin/uvicorn veriheal.api:app --host 0.0.0.0 --port 8000"]
