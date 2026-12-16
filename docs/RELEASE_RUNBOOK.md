# Release runbook

Use PowerShell 7.3+ and the feature worktree. Stop on any failed command. Keep credentials in the local environment. Budget approval and independent review precede live generation.

## Preserve local work and inspect main

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$main = 'E:\ProVault\VeriHeal'
$feature = 'C:\Users\DELL\.codex\worktrees\phase3a\VeriHeal'
git -C $main status --short
git -C $main clean -nd
# If dirty, inspect locally and preserve tracked and nonignored untracked work.
if (git -C $main status --porcelain) { git -C $main stash push -u -m "Before VeriHeal release" }
Set-Location $feature
$py = Join-Path $feature '.venv\Scripts\python.exe'
$env:HF_HUB_OFFLINE = '1'
$env:TIKTOKEN_CACHE_DIR = Join-Path $main '.tiktoken_cache'
& $py -m scripts.verify_release_artifacts
```

## Start PostgreSQL and verify Phase 4

Use the Docker context owning the local Compose stack. Where the CLI is in WSL, prefix Docker commands with `wsl -d Ubuntu --` from the checkout. Compose starts the API after PostgreSQL is healthy and the API entrypoint migrates its own database. Migrate each isolated test/replay database separately. Supply local DSNs with URI-encoded credentials via the session environment.

```powershell
docker compose up -d --build --wait
docker compose ps
# For a new installation, create the dedicated DB once. Reuse it if it already exists.
$dbs = docker compose exec -T postgres psql -U veriheal -d postgres -Atc 'SELECT datname FROM pg_database'
if ($dbs -notcontains 'veriheal_phase3a_test') { docker compose exec -T postgres createdb -U veriheal veriheal_phase3a_test }
if (!$env:VERIHEAL_TEST_DATABASE_URL) { throw 'Set VERIHEAL_TEST_DATABASE_URL to local postgresql+psycopg://.../veriheal_phase3a_test' }
$env:DATABASE_URL = $env:VERIHEAL_TEST_DATABASE_URL
& $py -m alembic upgrade head
& $py -m pytest -q -rs tests/test_phase4.py tests/test_phase5_components.py::test_postgres_backend_factory_isolates_tenant_and_implements_contract
```

Require the PostgreSQL-backed test to pass. A skip leaves the DB gate open.

## Independent review and workload

Complete 192 judgments across 96 queries and two versions using only the dated source documents. Resolve flagged statutory pointers, save and close Excel, then back up the reviewed workbook. Run in a new output directory per attempt.

```powershell
$sheet = Join-Path $feature 'data/review/phase5_test/RBI_test_gold_review_v2.xlsx'
Start-Process -FilePath $sheet -Wait
$stamp = Get-Date -Format yyyyMMdd_HHmmss
$backup = "D:\Downloads\VeriHeal_review_backups\$stamp"
New-Item -ItemType Directory $backup | Out-Null
Copy-Item -LiteralPath $sheet -Destination $backup
$run = Join-Path $feature "data/processed/phase5/release_$stamp"
$traffic = [int](Read-Host 'Approved traffic requests per update')
$cap = [int](Read-Host 'Approved maximum total live API attempts')
if ($traffic -lt 1 -or $cap -lt 1) { throw 'Positive traffic and call budgets required for live evaluation' }
$p2 = Join-Path $main 'data/processed/phase2/thresholds.json'
& $py -m scripts.build_phase5_workload --out $run --phase2-thresholds $p2 --requests-per-update $traffic
& $py -m scripts.convert_test_gold --workbook $sheet --out "$run/gold.json" --metadata-in "$run/run_metadata.json" --metadata-out "$run/reviewed_metadata.json"
```

The scorer accepts one version-keyed JSON object. The converter records its byte digest in the reviewed metadata.

## Seed and preflight

Supply a trusted starting-cache export for the exact workload and v1 document. Never derive it from later amendments or reviewer judgments. Use a dedicated local database named `veriheal_phase3_replay_<12 hex>` for this release. Provision it with the same Compose role before migration. [Starting-cache contract](phase5-starting-cache.md)

```powershell
if (!$env:VERIHEAL_STARTING_CACHE) { throw 'Set VERIHEAL_STARTING_CACHE to the verified starting_cache.json export' }
Copy-Item -LiteralPath $env:VERIHEAL_STARTING_CACHE -Destination "$run/starting_cache.json"
if (!$env:VERIHEALBENCH_DATABASE_URL) { throw 'Set VERIHEALBENCH_DATABASE_URL to the isolated replay database' }
& $py -c "from scripts.seed_phase5_v1 import database_url; database_url()"
$env:DATABASE_URL = $env:VERIHEALBENCH_DATABASE_URL
& $py -m alembic upgrade head
foreach ($key in 'tau_rerank','tau_nli','tau_contradict') {
  $lock = Get-Content -Raw "paper_artifacts/locks/$key.json" | ConvertFrom-Json
  [Environment]::SetEnvironmentVariable("VERIHEAL_$($key.ToUpperInvariant())", $lock.value.ToString('R',[cultureinfo]::InvariantCulture))
}
& $py -m scripts.seed_phase5_v1 --workload "$run/workload.json" --dry-run
& $py -m scripts.seed_phase5_v1 --workload "$run/workload.json"
& $py -m scripts.phase5_preflight --run-dir $run --max-api-calls $cap
```

## Paid run and paper outputs

Run only with approved AiCredits credentials, traffic and cap. Keep the original attempt directory, ledger and failure traces if the cap or another gate stops the run. Review recorded usage before authorizing a new attempt.

```powershell
& $py -m eval.verihealbench --workload "$run/workload.json" --metadata "$run/reviewed_metadata.json" --gold "$run/gold.json" --backend eval.phase5_backend:factory --out "$run/evaluation" --max-api-calls $cap
& $py -m eval.verihealbench_report --run "$run/evaluation" --out "$run/paper_artifacts"
Get-ChildItem "$run/paper_artifacts" -Recurse -File | Select-Object FullName
Start-Process notepad.exe -ArgumentList 'paper/draft.md' -Wait
```

Verify every reported cell against the run manifest and raw traces. Fill T4, T5, T5b, Top-K sensitivity and the error audit. Record missing telemetry explicitly. Archive the verified outputs under the paper artifact protocol and review their provenance before merging.

## Browser and merge

```powershell
Push-Location frontend
npm.cmd test
npm.cmd run build
npm.cmd run preview -- --host 127.0.0.1
# Open the printed localhost URL, check citations, PDF and replay; stop with Ctrl+C.
Pop-Location
& $py -m scripts.verify_release_artifacts
.venv\Scripts\ruff.exe check --no-cache src/ eval/ scripts/ tests/
& $py -m pytest -q -p no:cacheprovider --basetemp=.pytest_tmp --tb=line
git status --short
git -C $main fetch origin
git -C $main switch main
git -C $main pull --ff-only origin main
git -C $main merge --no-ff origin/feat/phase3-4-self-healing
git -C $main push origin main
```

Before the merge, commit and push the reviewed paper and release artifacts on the feature branch, confirm CI passes, and obtain release approval. Keep the main-worktree stash until its owner has reviewed it.
