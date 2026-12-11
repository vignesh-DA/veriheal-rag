"""Download a reproducible, document-disjoint FinanceBench subset."""

import hashlib
import json
import random
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

REV = "cc39aeb4afdf33909ee1412188bf89035950c2eb"
BASE = f"https://raw.githubusercontent.com/patronus-ai/financebench/{REV}"
SEED = 42
DATA = Path("data")


def select_questions(rows):
    counts = Counter(r["doc_name"] for r in rows if re.search(r"_(10K|10Q)$", r["doc_name"]))
    rng = random.Random(SEED)
    for _ in range(100000):
        docs = rng.sample(sorted(counts), 28)
        n = sum(counts[d] for d in docs)
        if sum(counts[d] for d in docs[:7]) * 4 == n:
            return [
                {**r, "split": "calibration" if r["doc_name"] in docs[:7] else "test"}
                for r in rows
                if r["doc_name"] in docs
            ]
    raise ValueError("Could not form a document-disjoint 25/75 split")


def fetch(doc):
    path = DATA / "raw" / "financebench" / f"{doc}.pdf"
    url = f"{BASE}/pdfs/{quote(path.name)}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with urlopen(url, timeout=120) as response:
            content = response.read()
        if not content.startswith(b"%PDF-"):
            raise ValueError(f"Invalid PDF for {doc}")
        tmp = path.with_suffix(".part")
        tmp.write_bytes(content)
        tmp.replace(path)
    return {
        "logical_doc_key": doc,
        "path": path.as_posix(),
        "url": url,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def main():
    with urlopen(f"{BASE}/data/financebench_open_source.jsonl", timeout=60) as response:
        rows = select_questions([json.loads(line) for line in response])
    docs = sorted({r["doc_name"] for r in rows})
    with ThreadPoolExecutor(3) as pool:
        files = list(pool.map(fetch, docs))
    out = DATA / "processed"
    out.mkdir(exist_ok=True)
    (out / "eval_set.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf8"
    )
    manifest = {
        "revision": REV,
        "seed": SEED,
        "documents": files,
        "splits": {r["financebench_id"]: r["split"] for r in rows},
    }
    path = DATA / "corpus_manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise RuntimeError("Existing manifest differs from pinned inputs")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    print(len(files), "verified PDFs", Counter(r["split"] for r in rows))


if __name__ == "__main__":
    main()
