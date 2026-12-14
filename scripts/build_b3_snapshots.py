"""Build calibration replay inputs using every chunk of each dated RBI update."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts import prepare_rbi
from scripts.index_rbi import MODEL, REV, encode, encoder
from scripts.ingest_amendments import immutable

ROOT = Path("data/review/phase5_calibration/snapshots")
SEED = ROOT / "f580c80aa724d846cf4c8949686b09f9dd9894d4.jsonl"


def main():
    frozen = SEED.read_bytes()
    rows = [json.loads(line) for line in frozen.splitlines()]
    assert len(rows) == len({r["query_id"] for r in rows}) == 32
    assert all(r["split"] == "calibration" for r in rows)
    assert sum(r["status"] == "gap" and bool(r["gap_id"]) for r in rows) == 10
    docs = json.loads(Path("data/rbi_amendments.json").read_bytes())
    output = []
    model = encoder()
    print("Pinned encoder loaded offline", flush=True)
    for name, year in [("v2", "2024"), ("v3-p2p", "2025")]:
        doc = next(d for d in docs if d["version"] == name)
        path = Path(doc["path"])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == doc["sha256"]
        dest = Path("data/processed/phase5/b3_chunks") / doc["sha256"]
        prepare_rbi.parse_document(path, doc["circular"], dest, omit_empty_boxes=True)
        chunks = [json.loads(line) for line in (dest / "chunks.jsonl").read_bytes().splitlines()]
        vectors = []
        for i in range(0, len(chunks), 2):
            batch = [c["contextualized_text"] for c in chunks[i:i + 2]]
            batch_path = dest / f"qwen-{REV}-{i}.json"
            if not batch_path.exists():
                values = encode(model, batch, query=False).tolist()
                immutable(batch_path, json.dumps({"inputs": batch, "vectors": values}).encode())
            saved = json.loads(batch_path.read_bytes())
            assert saved["inputs"] == batch
            vectors.extend(saved["vectors"])
            print(name, len(vectors), "/", len(chunks), flush=True)
        assert np.shape(vectors) == (len(chunks), 1024) and chunks
        tol = max(1e-5, torch.finfo(next(model.parameters()).dtype).eps)
        norms = np.linalg.norm(vectors, axis=1)
        assert np.allclose(norms, 1, rtol=0, atol=tol), (norms.min(), norms.max(), tol)
        for row in rows:
            fields = {"changed_vectors": vectors} if row["status"] == "cached" else {}
            output.append(dict(row, version=year, model=MODEL, revision=REV,
                               source_sha256=doc["sha256"], **fields))
        print(name, len(vectors), "normalized 1024-dim chunks", flush=True)
    payload = b"".join((json.dumps(r) + "\n").encode() for r in output)
    assert SEED.read_bytes() == frozen
    immutable(Path("data/processed/phase5/f580c80_v2024_v2025.jsonl"), payload)
    packed = gzip.compress(payload, mtime=0)
    assert gzip.decompress(packed) == payload
    immutable(ROOT / "f580c80_v2024_v2025.jsonl.gz", packed)


if __name__ == "__main__":
    main()

