"""Acquire and parse the pinned, historical RBI document without replacing source files."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from veriheal.ingestion.parser import parse_pdf
from veriheal.ingestion.version_manager import valid_geometry

OUT = Path("data/processed/phase3")
SOURCE = json.loads(Path("data/rbi_v1_manifest.json").read_bytes())


def acquire():
    path = Path(SOURCE["path"])
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(SOURCE["source"], timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SOURCE["sha256"]:
        raise ValueError("RBI snapshot checksum mismatch")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as f:
            f.write(raw)
    return path


def parse_document(path, circular, out, *, omit_empty_boxes=False):
    import pypdfium2 as pdf
    from docling.chunking import HybridChunker
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    doc = pdf.PdfDocument(path)
    pages = len(doc)
    if circular not in "".join(doc[0].get_textpage().get_text_bounded().split()):
        raise ValueError("Incorrect title page")
    out.mkdir(exist_ok=True, parents=True)
    opts = PdfPipelineOptions(
        do_ocr=False,
        do_table_structure=True,
        layout_batch_size=1,
        table_batch_size=1,
        ocr_batch_size=1,
        queue_max_size=1,
        max_pages_in_flight=1,
    )
    opts.accelerator_options.num_threads = 2
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )
    chunker = HybridChunker()
    chunks = []
    for first in range(1, pages + 1, 4):
        last = min(first + 3, pages)
        part = out / f"rbi-{first}-{last}.json"
        if not part.exists():
            rows = list(parse_pdf(path, converter, chunker, (first, last)))
            if {i for r in rows for i in r["page_numbers"]} != set(range(first, last + 1)):
                raise ValueError(f"Missing pages in batch {first}")
            with part.open("x", encoding="utf8") as f:
                json.dump(rows, f)
        for row in json.loads(part.read_bytes()):
            if omit_empty_boxes:
                row["bboxes"] = [b for b in row["bboxes"] if b["l"] != b["r"] and b["t"] != b["b"]]
            if not valid_geometry(row["page_numbers"], row["bboxes"]):
                raise ValueError(f"Invalid geometry at {first}")
            chunks.append(dict(row, chunk_index=len(chunks)))
        print("Parsed through page", last, flush=True)
    if {i for r in chunks for i in r["page_numbers"]} != set(range(1, pages + 1)):
        raise ValueError("Incomplete coverage")
    payload = b"".join((json.dumps(r) + "\n").encode() for r in chunks)
    target = out / "chunks.jsonl"
    if target.exists():
        if target.read_bytes() != payload:
            raise ValueError("Conflicting chunk output")
    else:
        with target.open("xb") as f:
            f.write(payload)
    print("Verified", pages, "pages", len(chunks), "chunks")


def main():
    parse_document(acquire(), SOURCE["circular"], OUT)


if __name__ == "__main__":
    main()
