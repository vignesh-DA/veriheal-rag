"""Package remaining public CUAD passages for a free Colab T4 and validate returned vectors."""

import argparse
import base64
import hashlib
import io
import json
import zlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sqlalchemy import create_engine, select

from scripts.ingest_cuad import CUAD, ROOT, passages, write_document
from veriheal.config import Settings
from veriheal.db.models import Document

OUT = Path("data/processed/phase2")
PLAN = OUT / "cuad_gpu_plan.json"
NOTEBOOK = OUT / "cuad_t4.ipynb"
REV = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def prepare(engine):
    with engine.connect() as db:
        done = set(db.scalars(select(Document.sha256).where(Document.tenant_id == CUAD)))
    texts = {
        p.stem: [s for _, _, s in passages(p)]
        for p in sorted((ROOT / "documents").glob("*.txt"))
        if p.stem not in done
    }
    payload = json.dumps(texts, ensure_ascii=False).encode()
    digest = hashlib.sha256(payload).hexdigest()
    plan = {"inputs": digest, "revision": REV, "counts": {k: len(v) for k, v in texts.items()}}
    PLAN.write_text(json.dumps(plan, indent=2))
    data = base64.b64encode(zlib.compress(payload)).decode()
    cells = []

    def cell(s, hidden=False):
        cells.append(
            {
                "cell_type": "code",
                "id": f"step-{len(cells)}",
                "outputs": [],
                "execution_count": None,
                "metadata": {"jupyter": {"source_hidden": hidden}},
                "source": s.splitlines(True),
            }
        )

    cell("""import torch, subprocess, sys
from pathlib import Path
assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0), 'Select a free Colab T4 GPU.'
print(torch.cuda.get_device_name(0), flush=True)
subprocess.check_call([sys.executable,'-m','pip','install','-q','sentence-transformers==6.3.0','transformers==5.27.1','huggingface-hub==2.7.0'])""")
    cell(
        "import zlib,base64,hashlib,json\nraw=zlib.decompress(base64.b64decode('''\n"
        + "\n".join(data[i : i + 2048] for i in range(0, len(data), 2048))
        + "\n'''))\n"
        + f"assert hashlib.sha256(raw).hexdigest()=={digest!r}\ntexts=json.loads(raw);plan={plan!r}\nprint(len(texts),'contracts')",
        True,
    )
    cell("""from sentence_transformers import SentenceTransformer
import numpy as np, zipfile, os
root=Path('/content/cuad_'+plan['inputs'][:16])
root.mkdir(exist_ok=True)
model=SentenceTransformer('Qwen/Qwen3-Embedding-0.6B', revision=plan['revision'],device='cuda')
model.float()
model.max_seq_length=512
for n,(doc,rows) in enumerate(texts.items(),1):
    f=root/(doc+'.npy')
    if not f.exists():
        arr=model.encode(rows,prompt='',batch_size=16,normalize_embeddings=True,show_progress_bar=False)
        with f.with_suffix('.tmp').open('wb') as out: np.save(out,arr.astype(np.float32))
        os.replace(f.with_suffix('.tmp'),f)
    print(n,'/',len(texts),doc[:12],flush=True)
archive=Path('/content/veriheal_cuad_vectors.zip')
with zipfile.ZipFile(archive.with_suffix('.part'),'w') as z:
    for doc in texts: z.write(root/(doc+'.npy'),doc+'.npy')
    z.writestr('plan.json',json.dumps(plan))
os.replace(archive.with_suffix('.part'),archive)
print('DONE',archive,flush=True)""")
    NOTEBOOK.write_text(
        json.dumps(
            {
                "nbformat": 4,
                "nbformat_minor": 5,
                "metadata": {
                    "accelerator": "GPU",
                    "kernelspec": {
                        "language": "python",
                        "name": "python3",
                        "display_name": "Python 3",
                    },
                },
                "cells": cells,
            }
        ),
        encoding="utf8",
    )
    print(len(texts), "contracts", sum(plan["counts"].values()), "chunks", NOTEBOOK)


def import_vectors(engine, path):
    plan = json.loads(PLAN.read_text())
    texts = {
        k: [s for _, _, s in passages(ROOT / "documents" / (k + ".txt"))] for k in plan["counts"]
    }
    if hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest() != plan["inputs"]:
        raise ValueError("Local inputs changed")
    with ZipFile(path) as z:
        names = {k + ".npy" for k in texts} | {"plan.json"}
        if (
            set(z.namelist()) != names
            or len(z.namelist()) != len(names)
            or json.loads(z.read("plan.json")) != plan
        ):
            raise ValueError("Wrong GPU export")

        def matrix(k):
            f = k + ".npy"
            if z.getinfo(f).file_size > len(texts[k]) * 4096 + 4096:
                raise ValueError(f)
            arr = np.load(io.BytesIO(z.read(f)), allow_pickle=False)
            if (
                arr.dtype != np.float32
                or arr.shape != (len(texts[k]), 1024)
                or not np.allclose(np.linalg.norm(arr, axis=1), 1, atol=1e-4)
            ):
                raise ValueError(f)
            return arr

        for k in texts:
            matrix(k)
        for k in reversed(texts):
            a = matrix(k)
            if write_document(
                engine,
                ROOT / "documents" / (k + ".txt"),
                lambda i, s, arr=a: arr[i],
                "Tesla T4 float32",
            ):
                print("Imported", k, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--import-zip", type=Path)
    args = parser.parse_args()
    engine = create_engine(Settings().database_url)
    if args.import_zip:
        import_vectors(engine, args.import_zip)
    else:
        prepare(engine)
