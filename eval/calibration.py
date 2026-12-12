"""Select the embedding model using only the calibration questions and gold pages."""

import argparse
import gc
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
from filelock import FileLock
from huggingface_hub import model_info
from sentence_transformers import SentenceTransformer

from veriheal.experiments import Checkpoint, fingerprint, read_rows

MODELS = ("BAAI/bge-m3", "Qwen/Qwen3-Embedding-0.6B")
ROOT = Path("data/processed")


def scores(hits, positive_pages, relevant_chunks):
    seen = set()
    gain = 0
    recalls = []
    for rank, pages in enumerate(hits, 1):
        new = (positive_pages & pages) - seen
        if (positive_pages & pages) and rank <= 10:
            gain += 1 / math.log2(rank + 1)
        seen.update(new)
        recalls.append(len(seen) / len(positive_pages))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, relevant_chunks)))
    return {
        "recall5": recalls[min(5, len(recalls)) - 1],
        "recall20": recalls[-1],
        "ndcg10": gain / ideal if ideal else 0.0,
    }


def embed_queries(model, texts, name):
    options = {"prompt_name": "query"} if name.startswith("Qwen/") else {}
    return model.encode(texts, normalize_embeddings=True, batch_size=2, **options)


def run(gpu=None):
    manifest = json.loads(Path("data/corpus_manifest.json").read_text())
    questions = [r for r in read_rows(ROOT / "eval_set.jsonl") if r["split"] == "calibration"]
    docs = sorted(manifest["documents"], key=lambda d: d["logical_doc_key"])
    if not questions:
        raise ValueError("Empty calibration set")
    results = []
    sha = (
        gpu["git_sha"]
        if gpu
        else subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    )
    for name in MODELS:
        rev = gpu["revisions"][name] if gpu else model_info(name).sha
        print(f"Loading {name} @ {rev}", flush=True)
        model = SentenceTransformer(name, revision=rev, device="cuda" if gpu else "cpu")
        if gpu:
            model.float()
        model.max_seq_length = 512
        config = {
            "model": name,
            "revision": rev,
            "manifest": fingerprint(manifest),
            "split": "calibration",
            "git_sha": sha,
            "max_length": 512,
            "query_prompt": "query" if name.startswith("Qwen/") else None,
        }
        if gpu:
            config.update(device=gpu["device"], precision="float32", inputs=gpu["inputs"])
        trace = Checkpoint(ROOT / "traces" / (name.split("/")[-1] + "_calibration.jsonl"), config)
        matrices, metadata = [], []
        for number, doc in enumerate(docs, 1):
            rows = list(read_rows(ROOT / "chunks" / (doc["sha256"] + ".jsonl")))
            folder = ROOT / "vectors" / rev
            folder.mkdir(exist_ok=True, parents=True)
            file = folder / (doc["sha256"] + ".npy")
            if not file.exists():
                vecs = model.encode(
                    [r["contextualized_text"] for r in rows],
                    batch_size=16 if gpu else 2,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                tmp = file.with_suffix(".part")
                with tmp.open("wb") as stream:
                    np.save(stream, vecs)
                tmp.replace(file)
            matrices.append(np.load(file, mmap_mode="r"))
            print(f"{name} {number}/{len(docs)} {doc['logical_doc_key']}", flush=True)
            metadata.extend(
                [{(doc["logical_doc_key"], p) for p in r["page_numbers"]} for r in rows]
            )
        for row in questions:
            qid = row["financebench_id"]
            if qid in trace.done:
                continue
            start = time.perf_counter()
            vector = embed_queries(model, [row["question"]], name)[0]
            distances = np.concatenate([mat @ vector for mat in matrices])
            top = np.argsort(-distances, kind="stable")[:20]
            gold = {(row["doc_name"], e["evidence_page_num"] + 1) for e in row["evidence"]}
            trace.save(
                {
                    **config,
                    "query_id": qid,
                    **scores(
                        [metadata[i] for i in top],
                        gold,
                        sum(bool(gold & pages) for pages in metadata),
                    ),
                    "latency_ms": 1000 * (time.perf_counter() - start),
                }
            )
        results.append(
            {
                **config,
                "dimension": int(model.get_sentence_embedding_dimension()),
                **{
                    key: float(np.mean([r[key] for r in trace.done.values()]))
                    for key in ("recall5", "recall20", "ndcg10", "latency_ms")
                },
            }
        )
        print(results[-1], flush=True)
        del model, matrices
        gc.collect()
    winner = max(
        results, key=lambda r: (r["recall5"], r["recall20"], r["ndcg10"], -r["latency_ms"])
    )
    (ROOT / "embedding.json").write_text(
        json.dumps({"winner": winner, "candidates": results}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["embedding_check", "abstention_sweep"])
    args = parser.parse_args()
    if args.task == "abstention_sweep":
        from eval.phase2_calibration import OUT, calibrate

        OUT.mkdir(parents=True, exist_ok=True)
        calibrate()
        raise SystemExit(0)
    with FileLock(str(ROOT / "calibration.lock"), timeout=0):
        run()
