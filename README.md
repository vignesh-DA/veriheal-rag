# VeriHeal

VeriHeal tracks regulatory and financial answers back to versioned document passages.

| Phase | Deliverable |
|---|---|
| 1 | FinanceBench baseline and embedding calibration |
| 2 | Static hybrid retrieval, abstention and evidence verification |
| 3 | RBI cache replay and provenance graph; frozen negative acceptance result |
| 4 | Versioned publication, contradiction triage and selective repair |
| 5 | VeriHealBench paired replay, blind review tooling and trace-based reports; held-out evaluation pending |

Read the [experiment index](experimental_log.md), [architecture decisions](docs/ADR.md) and [starting-cache contract](docs/phase5-starting-cache.md).

## Run locally

Install Python 3.12 with uv and start PostgreSQL and the health API.

```sh
uv sync --extra ingestion --frozen
docker compose up --build -d
uv run pytest -q
uv run ruff check src scripts eval migrations tests
```

Compose waits for PostgreSQL health, runs `alembic upgrade head` in the API container and starts Uvicorn after migration succeeds. The API serves `/health` on port 8000. PostgreSQL listens on localhost port 5432. On this laptop Docker runs inside Ubuntu WSL. Run the Compose commands there. The parser and evaluation drivers run in the Python 3.12 project environment.

## Reproduce Phase 1

Use the repository root for each command. Provide the Groq Free Tier key in the ignored `.env` file under `GROQ_API_KEY`. Only generation requires the key.

```sh
uv run python -m scripts.download_datasets
uv run python -m scripts.parse_corpus
uv run python -m eval.calibration --task embedding_check
uv run python -m scripts.ingest_corpus
uv run python -m eval.run_static_ablation --stage naive
```

The corpus manifest fixes the upstream Git revision, SHA-256 for each PDF, and split membership. The parser checks each checksum and saves original page numbers and Docling bounding boxes. Eight-page windows bound memory and allow recovery after an interruption. A table or heading spanning a window boundary can lose context. The index includes all selected filings. Only calibration labels participate in model selection. The comparison ranks models by Recall@5, Recall@20, NDCG@10, then query latency. Recall uses distinct gold evidence pages. NDCG uses binary chunk relevance from gold page overlap.

Generation uses the five nearest chunks by cosine distance, subject to the token budget. The timing trace includes query embedding, retrieval and the model request. Quota waits are excluded. The scorer measures citation precision by gold document and page overlap and estimates unsupported claims with HHEM at a fixed 0.5 cutoff on the cited passages. This automated measure depends on the verifier. The public subset supplies answerable questions, so abstention F1 is undefined when there are zero positive cases. The summary also records how often the generator abstained.

Evaluation checkpoints and the budget ledger are under `data/processed/`. Resume with the same code revision, corpus, and model configuration. Checkpoints distinguish each model and each completed query. The final test trace is `data/processed/traces/phase1_naive_test.jsonl`. Keep raw outputs and their metrics together when recording an experiment.

### GPU calibration

After parsing, run `uv run python -m scripts.colab_calibration`. Open the generated `data/processed/phase1_calibration_colab.ipynb` in a Colab GPU session and run all cells. The notebook includes the filing chunks and calibration questions. It needs no Groq credentials. If interrupted, rerun the last cell on the same runtime. Download `/content/veriheal_calibration.zip` into `data/processed/` before disconnecting.

On the same Git revision, run `uv run python -m scripts.colab_calibration --results data/processed/veriheal_calibration.zip` to check the traces and import the winning vectors. Continue from ingestion above. Keep each experiment in a separate checkout to avoid mixing checkpoints.
