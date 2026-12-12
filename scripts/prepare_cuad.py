"""Prepare a document-disjoint CUAD evaluation set from the official release."""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

ROOT = Path("data/processed/cuad")
ARCHIVE = Path("data/raw/cuad.zip")


SOURCE = "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae"


def prepare():
    if not ARCHIVE.exists():
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        tmp = ARCHIVE.with_suffix(".partial")
        urlretrieve("https://raw.githubusercontent.com/TheAtticusProject/cuad/main/data.zip", tmp)
        with ZipFile(tmp) as z:
            if hashlib.sha256(z.read("CUADv1.json")).hexdigest() != SOURCE:
                raise ValueError("Unexpected CUAD revision")
        tmp.replace(ARCHIVE)
    with ZipFile(ARCHIVE) as z:
        raw = z.read("CUADv1.json")
    if hashlib.sha256(raw).hexdigest() != SOURCE:
        raise ValueError("CUAD checksum mismatch")
    docs = json.loads(raw)["data"]
    rng = random.Random(42)
    rng.shuffle(docs)
    rows = []
    root_docs = ROOT / "documents"
    root_docs.mkdir(parents=True, exist_ok=True)
    for split, contracts, positive, negative in (
        ("calibration", docs[:8], 38, 37),
        ("test", docs[8:32], 112, 113),
    ):
        pool = []
        for doc in contracts:
            (para,) = doc["paragraphs"]
            name = hashlib.sha256(para["context"].encode()).hexdigest()
            (root_docs / (name + ".txt")).write_bytes(para["context"].encode())
            for q in para["qas"]:
                if q["is_impossible"] == bool(q["answers"]):
                    raise ValueError(q["id"])
                pool.append(
                    {
                        "query_id": q["id"],
                        "doc": name,
                        "question": q["question"],
                        "category": q["id"].split("__")[-1],
                        "answers": q["answers"],
                        "split": split,
                    }
                )
        categories = {r["category"] for r in pool if r["answers"]}
        rows.extend(rng.sample([r for r in pool if r["answers"]], positive))
        negatives = [r for r in pool if not r["answers"] and r["category"] in categories]
        # Favor absent clauses whose terminology occurs in the target contract.
        vocab = {
            d: Counter(
                re.findall("[a-z]+", (root_docs / (d + ".txt")).read_text(encoding="utf8").lower())
            )
            for d in {r["doc"] for r in negatives}
        }
        stop = {
            "this",
            "that",
            "which",
            "with",
            "contract",
            "agreement",
            "party",
            "parties",
            "under",
            "provision",
            "provisions",
            "there",
            "does",
            "what",
            "such",
            "right",
            "any",
            "requires",
        }

        def similarity(r, stop=stop, vocab=vocab):
            words = (
                set(re.findall("[a-z]{4,}", r["question"].partition("Details:")[2].lower())) - stop
            )
            return sum(w in vocab[r["doc"]] for w in words) / max(1, len(words))

        # Seeded tie ordering independent of positive sampling.
        ties = random.Random(42)
        ties.shuffle(negatives)
        ranked = sorted(negatives, key=similarity, reverse=True)[:negative]
        for r in ranked:
            r["lexical_overlap"] = similarity(r)
        rows.extend(ranked)
        # Keep the positive draw reproducible across splits.
        rng.sample(negatives, negative)
    assert len({r["query_id"] for r in rows}) == 300
    assert not {r["doc"] for r in rows[:75]} & {r["doc"] for r in rows[75:]}
    path = ROOT / "questions.jsonl"
    path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    print(
        "CUAD source",
        hashlib.sha256(raw).hexdigest(),
        "split",
        hashlib.sha256(path.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    prepare()
