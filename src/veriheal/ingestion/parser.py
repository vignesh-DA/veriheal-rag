import hashlib
from pathlib import Path

from veriheal.ingestion.features import extract_features


def parse_pdf(path, converter, chunker, page_range):
    result = converter.convert(Path(path), page_range=page_range)
    if result.status.value != "success":
        raise ValueError(f"Incomplete conversion of {path}: {result.status}")
    for index, chunk in enumerate(chunker.chunk(dl_doc=result.document)):
        boxes = []
        for item in chunk.meta.doc_items:
            for prov in item.prov:
                boxes.append({"page": prov.page_no, **prov.bbox.model_dump(mode="json")})
        yield {
            "chunk_index": index,
            "section_path": " / ".join(chunk.meta.headings or []),
            "page_numbers": sorted({b["page"] for b in boxes}),
            "bboxes": boxes,
            "raw_text": chunk.text,
            "contextualized_text": chunker.contextualize(chunk),
            "sha256": hashlib.sha256(chunk.text.encode()).hexdigest(),
            "structured_features": extract_features(chunk.text),
        }
