import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

import numpy as np
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from veriheal.db.models import Chunk, Document, Tenant
from veriheal.db.runtime import run_database_task
from veriheal.db.session import engine
from veriheal.experiments import read_rows

TENANT = uuid5(NAMESPACE_URL, "urn:veriheal:financebench")
ROOT = Path("data/processed")


async def ingest():
    winner = json.loads((ROOT / "embedding.json").read_text())["winner"]
    if winner["dimension"] != 1024:
        raise ValueError("Selected dimension is incompatible with migration 001")
    manifest = json.loads(Path("data/corpus_manifest.json").read_text())
    async with engine.begin() as db:
        await db.execute(
            insert(Tenant).values(tenant_id=TENANT, name="FinanceBench").on_conflict_do_nothing()
        )
    for doc in manifest["documents"]:
        doc_id = uuid5(TENANT, doc["sha256"])
        async with engine.begin() as db:
            if await db.scalar(select(Document.doc_id).where(Document.doc_id == doc_id)):
                continue
            rows = list(read_rows(ROOT / "chunks" / (doc["sha256"] + ".jsonl")))
            vectors = np.load(
                ROOT / "vectors" / winner["revision"] / (doc["sha256"] + ".npy"), mmap_mode="r"
            )
            await db.execute(
                insert(Document).values(
                    doc_id=doc_id,
                    tenant_id=TENANT,
                    logical_doc_key=doc["logical_doc_key"],
                    version_num=1,
                    title=doc["logical_doc_key"],
                    domain="finance",
                    status="ACTIVE",
                    file_path=doc["path"],
                    sha256=doc["sha256"],
                )
            )
            batch = []
            for row, vector in zip(rows, vectors, strict=True):
                batch.append(
                    {
                        **row,
                        "tenant_id": TENANT,
                        "doc_id": doc_id,
                        "chunk_id": uuid5(doc_id, str(row["chunk_index"])),
                        "embedding": vector,
                    }
                )
                if len(batch) == 32:
                    await db.execute(insert(Chunk), batch)
                    batch.clear()
            if batch:
                await db.execute(insert(Chunk), batch)
    await engine.dispose()


if __name__ == "__main__":
    run_database_task(ingest())
