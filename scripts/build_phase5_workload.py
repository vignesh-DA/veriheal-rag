"""Package label-free RBI v1/v2/v3 inputs and locked Phase 5 metadata."""

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
from pathlib import Path

QWEN_MODEL = "Qwen/Qwen3-Embedding-0.6B"
QWEN_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
EXPECTED = {
    "tau_cache": 0.6469484567642212,
    "tau_rerank": -2.146930694580078,
    "tau_nli": 0.30665290355682373,
    "tau_contradict": 0.83837890625,
    "b3_cosine": 0.5969185460672756,
}


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf8").splitlines() if line]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_vectors(vectors, *, count):
    if len(vectors) != count:
        raise ValueError("Vector/chunk count mismatch")
    for row in vectors:
        if len(row) != 1024 or not all(math.isfinite(float(value)) for value in row):
            raise ValueError("Expected finite pinned 1024-dimensional embeddings")


def attach_cached_vectors(chunks_path, cache_dir):
    chunks = read_jsonl(chunks_path)
    chunks.sort(key=lambda row: row["chunk_index"])
    if [row["chunk_index"] for row in chunks] != list(range(len(chunks))):
        raise ValueError(f"Non-contiguous chunk indexes in {chunks_path}")
    vectors = []
    for start in range(0, len(chunks), 2):
        cache = Path(cache_dir) / f"qwen-{QWEN_REVISION}-{start}.json"
        saved = json.loads(cache.read_bytes())
        expected_texts = [row["contextualized_text"] for row in chunks[start : start + 2]]
        if saved.get("inputs") != expected_texts:
            raise ValueError(f"Embedding cache input mismatch: {cache}")
        vectors.extend(saved.get("vectors", []))
    validate_vectors(vectors, count=len(chunks))
    result = []
    for chunk, embedding in zip(chunks, vectors, strict=True):
        result.append({**chunk, "embedding": embedding})
    return result


def _document(version, manifest):
    version_num = 2 if version == "v2" else 3
    return {
        "logical_doc_key": "rbi-p2p",
        "version_num": version_num,
        "title": manifest["circular"],
        "domain": "regulatory",
        "file_path": manifest["path"],
        "sha256": manifest["sha256"],
        "effective_date": manifest["issued"],
    }


def build_workload(root, *, requests_per_update=1, expected_query_count=96):
    root = Path(root)
    test_rows = read_jsonl(root / "data/rbi_test.jsonl")
    # Deliberately whitelist query metadata; comparison/tag fields are never loaded into the workload.
    queries = [
        {
            "query_id": row["query_id"],
            "question": row["question"],
            "section": row["section"],
            "v1_page": row["v1_page"],
            "split": "test",
        }
        for row in test_rows
    ]
    if (
        len(queries) != expected_query_count
        or len({row["query_id"] for row in queries}) != expected_query_count
    ):
        raise ValueError(f"Expected {expected_query_count} unique RBI test queries")

    v1_manifest = json.loads((root / "data/rbi_v1_manifest.json").read_bytes())
    if sha256(root / v1_manifest["path"]) != v1_manifest["sha256"]:
        raise ValueError("RBI v1 source PDF hash differs from manifest")
    v1_chunks = read_jsonl(root / "data/processed/phase3/chunks.jsonl")
    v1_vectors = {
        row["query_id"]: row["vector"]
        for row in read_jsonl(root / "data/processed/phase3/doc_vectors.jsonl")
    }
    v1_chunks.sort(key=lambda row: row["chunk_index"])
    chunk_indexes = {str(row["chunk_index"]) for row in v1_chunks}
    if len(v1_vectors) != len(v1_chunks) or chunk_indexes != set(v1_vectors):
        raise ValueError("RBI v1 chunk/vector indexes differ")
    v1_embeddings = [v1_vectors[str(row["chunk_index"])] for row in v1_chunks]
    validate_vectors(v1_embeddings, count=len(v1_chunks))
    base = {
        "version": "2017",
        "document": {
            "logical_doc_key": "rbi-p2p",
            "version_num": 1,
            "title": v1_manifest["circular"],
            "domain": "regulatory",
            "file_path": v1_manifest["path"],
            "sha256": v1_manifest["sha256"],
            "effective_date": v1_manifest["issued"],
        },
        "chunks": [
            {**row, "embedding": vector}
            for row, vector in zip(v1_chunks, v1_embeddings, strict=True)
        ],
    }

    amendments = json.loads((root / "data/rbi_amendments.json").read_bytes())
    updates = []
    for version, year in (("v2", "2024"), ("v3-p2p", "2025")):
        manifest = next(row for row in amendments if row["version"] == version)
        if sha256(root / manifest["path"]) != manifest["sha256"]:
            raise ValueError(f"Source PDF hash differs from manifest: {version}")
        chunks_dir = root / "data/processed/phase5/b3_chunks" / manifest["sha256"]
        chunks = attach_cached_vectors(chunks_dir / "chunks.jsonl", chunks_dir)
        updates.append(
            {
                "version": year,
                "document": _document(version, manifest),
                "chunks": chunks,
                "changed_vectors": [row["embedding"] for row in chunks],
                "source_sha256": manifest["sha256"],
                "embedding_model": QWEN_MODEL,
                "embedding_revision": QWEN_REVISION,
            }
        )
    return {
        "query_ids": [row["query_id"] for row in queries],
        "queries": queries,
        "requests_per_update": requests_per_update,
        "base": base,
        "updates": updates,
        "base_note": "The production backend still requires the matching local v1 PostgreSQL tenant.",
    }


def build_metadata(root, phase2_thresholds):
    root = Path(root)
    phase2_path = Path(phase2_thresholds)
    p2 = json.loads(phase2_path.read_bytes())
    if p2.get("split") != "calibration":
        raise ValueError("Phase 2 thresholds must be calibration-locked")
    for key in ("tau_rerank", "tau_nli"):
        if p2.get(key) != EXPECTED[key]:
            raise ValueError(f"Frozen Phase 2 value mismatch: {key}")

    cache_path = root / "data/processed/phase3/cache_lock.json"
    e12_path = root / "data/processed/phase4/E12/lock.json"
    b3_path = root / "data/processed/phase5/E14_b3_null_fpr/lock.json"
    cache, e12, b3 = [json.loads(path.read_bytes()) for path in (cache_path, e12_path, b3_path)]
    if cache.get("split") != "calibration" or e12.get("split") != "calibration" or b3.get("split") != "calibration":
        raise ValueError("All threshold locks must be calibration-only")
    thresholds = {
        "tau_cache": cache["tau_cache"],
        "tau_rerank": p2["tau_rerank"],
        "tau_nli": p2["tau_nli"],
        "tau_contradict": e12["tau_contradict"],
        "b3_cosine": b3["b3_cosine"],
    }
    for key, expected in EXPECTED.items():
        if thresholds[key] != expected:
            raise ValueError(f"Frozen threshold mismatch: {key}")
    if b3.get("experiment") != "E14":
        raise ValueError("Expected the E14 B3 lock")
    return {
        "experiment": "phase5-heldout-preflight",
        "dataset": json.loads((root / "data/rbi_v1_manifest.json").read_bytes())["sha256"],
        "split": "test",
        "seed": 42,
        "models": {
            "embedding": f"{QWEN_MODEL}@{QWEN_REVISION}",
            "reranker": "BAAI/bge-reranker-v2-m3@953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
            "claim_verifier": "vectara/hallucination_evaluation_model@de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8",
            "contradiction": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
            "generator": "openai/gpt-oss-120b via AiCredits",
        },
        "thresholds": thresholds,
        "threshold_sources": {
            "phase2": "VERIHEAL_PHASE2_THRESHOLDS or data/processed/phase2/thresholds.json",
            "phase3": "data/processed/phase3/cache_lock.json",
            "phase4": "data/processed/phase4/E12/lock.json",
            "b3": "data/processed/phase5/E14_b3_null_fpr/lock.json",
        },
        "b3_lock": b3_path.as_posix(),
        "b3_lock_sha256": sha256(b3_path),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        "hardware": platform.processor() or platform.machine(),
        "mocked": False,
        "gold_review": False,
        "phase2_thresholds_fingerprint": hashlib.sha256(phase2_path.read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, default=Path("data/processed/phase5/test_run"))
    parser.add_argument(
        "--phase2-thresholds",
        type=Path,
        default=Path(os.getenv("VERIHEAL_PHASE2_THRESHOLDS", "data/processed/phase2/thresholds.json")),
    )
    parser.add_argument("--requests-per-update", type=int, default=1)
    args = parser.parse_args()
    if args.requests_per_update < 1:
        parser.error("--requests-per-update must be positive")
    workload = build_workload(args.root, requests_per_update=args.requests_per_update)
    metadata = build_metadata(args.root, args.phase2_thresholds)
    output = args.out if args.out.is_absolute() else args.root / args.out
    output.mkdir(parents=True, exist_ok=True)
    for name, value in (("workload.json", workload), ("run_metadata.json", metadata)):
        target = output / name
        payload = (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        if target.exists() and target.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different artifact: {target}")
        if not target.exists():
            target.write_bytes(payload)
    print(json.dumps({"workload": str(output / "workload.json"), "metadata": str(output / "run_metadata.json"), "queries": len(workload["query_ids"]), "updates": len(workload["updates"]), "base_chunks": len(workload["base"]["chunks"]), "update_chunks": [len(update["chunks"]) for update in workload["updates"]]}, sort_keys=True))


if __name__ == "__main__":
    main()
