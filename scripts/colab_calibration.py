"""Build a standalone Colab notebook or validate and import its results."""

import argparse
import base64
import hashlib
import io
import json
import math
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from filelock import FileLock

from veriheal.experiments import fingerprint, read_rows

ROOT = Path("data/processed")
REVS = {
    "BAAI/bge-m3": "5617a9f61b028005a4858fdac845db406aefb181",
    "Qwen/Qwen3-Embedding-0.6B": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
}
MANIFEST = Path("data/corpus_manifest.json")
OUTPUT = ROOT / "phase1_calibration_colab.ipynb"


def inputs():
    manifest = json.loads(MANIFEST.read_text())
    data = {str(MANIFEST.as_posix()): MANIFEST.read_bytes()}
    questions = []
    for row in read_rows(ROOT / "eval_set.jsonl"):
        if row["split"] == "calibration":
            q = {k: row[k] for k in ("financebench_id", "doc_name", "question", "split")}
            q["evidence"] = [{"evidence_page_num": e["evidence_page_num"]} for e in row["evidence"]]
            questions.append(q)
    ids = {q["financebench_id"] for q in questions}
    if not ids or ids != {k for k, v in manifest["splits"].items() if v == "calibration"}:
        raise ValueError("Calibration split mismatch")

    def lines(rows):
        return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()

    data["data/processed/eval_set.jsonl"] = lines(questions)
    counts = {}
    for doc in manifest["documents"]:
        digest = doc["sha256"]
        path = ROOT / "chunks" / (digest + ".jsonl")
        rows = []
        for i, r in enumerate(read_rows(path)):
            if r["chunk_index"] != i or not r["contextualized_text"].strip():
                raise ValueError(path)
            rows.append({k: r[k] for k in ("contextualized_text", "page_numbers")})
        if not rows:
            raise ValueError(path)
        counts[digest] = len(rows)
        data[path.as_posix()] = lines(rows)
    data["calibration.py"] = Path("eval/calibration.py").read_bytes()
    data["veriheal/experiments.py"] = Path("src/veriheal/experiments.py").read_bytes()
    data["veriheal/__init__.py"] = b""
    config = {
        "revisions": REVS,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "inputs": fingerprint({k: hashlib.sha256(v).hexdigest() for k, v in data.items()}),
    }
    data["config.json"] = json.dumps(config).encode()
    return data, config, counts, ids


def build():
    data, config, counts, ids = inputs()
    stream = io.BytesIO()
    with ZipFile(stream, "w", ZIP_DEFLATED) as z:
        for name, value in data.items():
            z.writestr(name, value)
    buf = stream.getvalue()
    cells = []

    def cell(src, hidden=False):
        cells.append(
            {
                "cell_type": "code",
                "execution_count": None,
                "outputs": [],
                "id": f"step-{len(cells)}",
                "metadata": {"jupyter": {"source_hidden": hidden}},
                "source": src.splitlines(True),
            }
        )

    cell(
        """import sys, subprocess, base64, io, hashlib, zipfile
from pathlib import Path
import torch
assert torch.cuda.is_available(), 'Choose a Colab GPU runtime, then Run All again.'
print(torch.cuda.get_device_name(0), flush=True)
root = Path('/content/veriheal_cal_@ID@')
root.mkdir(exist_ok=True)
print('Installing embedding libraries...', flush=True)
subprocess.check_call([sys.executable,'-m','pip','install','-q','--disable-pip-version-check',
    'sentence-transformers==6.3.0','transformers==5.27.1','huggingface-hub==2.7.0'])
print('Ready')""".replace("@ID@", fingerprint(config)[:16])
    )
    encoded = base64.b64encode(buf).decode()
    payload = chr(10).join(encoded[i : i + 2048] for i in range(0, len(encoded), 2048))
    cell(
        "# Embedded public filing text and calibration inputs. Run without editing.\n"
        "bundle = base64.b64decode('''\n" + payload + "\n''')\n"
        f"assert hashlib.sha256(bundle).hexdigest() == '{hashlib.sha256(buf).hexdigest()}'\n"
        "with zipfile.ZipFile(io.BytesIO(bundle)) as z: z.extractall(root)\n"
        f"print('Ready: {len(counts)} filings, {sum(counts.values())} chunks, {len(ids)} calibration questions')",
        True,
    )
    cell("""# Rerun this cell to resume on the same runtime.
runner = '''
import json, torch, zipfile, os
from pathlib import Path
from filelock import FileLock
from calibration import run, ROOT
with FileLock(str(ROOT / "calibration.lock"), timeout=0):
    config = json.loads(Path("config.json").read_text())
    config["device"] = torch.cuda.get_device_name(0)
    run(config)
    result = json.loads((ROOT / "embedding.json").read_text())
    files = [ROOT / "embedding.json", *sorted((ROOT / "traces").glob("*_calibration.jsonl")),
             *sorted((ROOT / "vectors" / result["winner"]["revision"]).glob("*.npy"))]
    assert len(files) == 3 + len(json.loads(Path("data/corpus_manifest.json").read_text())["documents"])
    out = Path("/content/veriheal_calibration.zip")
    tmp = out.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w") as z:
        for f in files:
            z.write(f, f.relative_to(ROOT).as_posix())
    os.replace(tmp, out)
    print("DONE — winner", result["winner"]["model"], flush=True)
    print("Download", out, "before disconnecting.", flush=True)
'''
with subprocess.Popen([sys.executable,'-u','-c',runner],cwd=root,stdout=subprocess.PIPE,
                      stderr=subprocess.STDOUT,text=True) as job:
    for line in job.stdout:
        print(line,end='',flush=True)
    if job.wait():
        raise RuntimeError('See output above. Resume on this runtime after resolving the error.')""")
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "cells": cells,
    }
    OUTPUT.write_text(json.dumps(notebook), encoding="utf8")
    print(OUTPUT, OUTPUT.stat().st_size, len(counts), sum(counts.values()), len(ids))


def load_results(path):
    _, config, counts, ids = inputs()
    manifest = fingerprint(json.loads(MANIFEST.read_text()))
    with ZipFile(path) as z, tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp)

        def read(name, limit=2_000_000):
            if z.getinfo(name).file_size > limit:
                raise ValueError(name)
            content = z.read(name)
            target = stage / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            return content

        result = json.loads(read("embedding.json"))
        candidates = result["candidates"]
        if [r["model"] for r in candidates] != list(REVS):
            raise ValueError("Wrong candidates")
        keys = ("recall5", "recall20", "ndcg10", "latency_ms")
        for c in candidates:
            name = c["model"]
            expected = {
                "model": name,
                "revision": REVS[name],
                "manifest": manifest,
                "split": "calibration",
                "git_sha": config["git_sha"],
                "max_length": 512,
                "device": c["device"],
                "precision": "float32",
                "inputs": config["inputs"],
            }
            trace = "traces/" + name.split("/")[-1] + "_calibration.jsonl"
            rows = [json.loads(line) for line in read(trace).splitlines()]
            if (
                len(rows) != len(ids)
                or {r["query_id"] for r in rows} != ids
                or c["dimension"] != 1024
            ):
                raise ValueError(trace)
            for r in [c, *rows]:
                if any(r[k] != v for k, v in expected.items()):
                    raise ValueError("Calibration inputs or revision changed")
            if any(r["run_id"] != fingerprint(expected) for r in rows):
                raise ValueError(trace)
            for k in keys:
                vals = [r[k] for r in rows]
                if not all(
                    math.isfinite(x) and x >= 0 and (k == "latency_ms" or x <= 1.000001)
                    for x in vals
                ) or not math.isclose(np.mean(vals), c[k]):
                    raise ValueError(k)
        winner = max(
            candidates, key=lambda c: (c["recall5"], c["recall20"], c["ndcg10"], -c["latency_ms"])
        )
        if winner != result["winner"] or len(z.infolist()) != len(counts) + 3:
            raise ValueError("Invalid result bundle")
        for digest, n in counts.items():
            name = f"vectors/{winner['revision']}/{digest}.npy"
            arr = np.load(io.BytesIO(read(name, n * 4096 + 4096)), allow_pickle=False)
            if (
                arr.shape != (n, 1024)
                or arr.dtype != np.float32
                or not np.allclose(np.linalg.norm(arr, axis=1), 1, atol=1e-4)
            ):
                raise ValueError(name)
        files = sorted(
            (p for p in stage.rglob("*") if p.is_file()),
            key=lambda p: p.name == "embedding.json",
        )
        for f in files:
            dest = ROOT / f.relative_to(stage)
            if dest.exists() and dest.read_bytes() != f.read_bytes():
                raise ValueError(f"Refusing to overwrite {dest}")
        for f in files:
            dest = ROOT / f.relative_to(stage)
            dest.parent.mkdir(exist_ok=True, parents=True)
            if not dest.exists():
                f.replace(dest)
        print("Verified", winner["model"], len(counts), "filings")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.results:
        with FileLock(str(ROOT / "calibration.lock"), timeout=0):
            load_results(args.results)
    else:
        build()
