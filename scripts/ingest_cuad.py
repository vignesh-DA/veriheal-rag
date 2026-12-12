"""Index full CUAD contract contexts, independent of gold answer boundaries."""

import hashlib
import json
import re
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import create_engine, select
from sqlalchemy.dialects.postgresql import insert

from scripts.prepare_cuad import ROOT
from veriheal.config import Settings
from veriheal.db.models import Chunk, Document, Tenant

CUAD = uuid5(NAMESPACE_URL, "urn:veriheal:cuad")


def ingest():
    from sentence_transformers import SentenceTransformer

    from scripts.ingest_corpus import ROOT as DATA

    winner = json.loads((DATA / "embedding.json").read_text())["winner"]
    encoder = SentenceTransformer(winner["model"], revision=winner["revision"], device="cpu")
    encoder.max_seq_length = 512
    engine = create_engine(Settings().database_url)
    with engine.begin() as db:
        db.execute(insert(Tenant).values(tenant_id=CUAD, name="CUAD").on_conflict_do_nothing())
    for number, path in enumerate(sorted((ROOT / "documents").glob("*.txt")), 1):
        doc = uuid5(CUAD, path.stem)
        with engine.begin() as db:
            if db.scalar(select(Document.doc_id).where(Document.doc_id == doc)):
                continue
            raw = path.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == path.stem
            context = raw.decode()
            words = list(re.finditer(r"\S+", context))
            db.execute(
                insert(Document).values(
                    doc_id=doc,
                    tenant_id=CUAD,
                    logical_doc_key=path.stem,
                    version_num=1,
                    title=path.stem,
                    domain="legal",
                    status="ACTIVE",
                    file_path=str(path),
                    sha256=path.stem,
                )
            )
            for i, start in enumerate(range(0, len(words), 160)):
                a, b = words[start].start(), words[min(start + 199, len(words) - 1)].end()
                passage = context[a:b]
                v = encoder.encode(passage, normalize_embeddings=True)
                db.execute(
                    insert(Chunk).values(
                        chunk_id=uuid5(doc, str(i)),
                        tenant_id=CUAD,
                        doc_id=doc,
                        chunk_index=i,
                        section_path="",
                        page_numbers=[],
                        bboxes=[],
                        raw_text=passage,
                        contextualized_text=passage,
                        embedding=v,
                        structured_features={"start": a, "end": b},
                        sha256=hashlib.sha256(passage.encode()).hexdigest(),
                    )
                )
        print("Indexed CUAD contract", number, flush=True)


if __name__ == "__main__":
    ingest()
