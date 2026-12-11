"""Convert pinned PDFs to one atomic JSONL file per document."""

import hashlib
import json
import os
from pathlib import Path

import pypdfium2 as pdfium
from docling.chunking import HybridChunker
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from veriheal.ingestion.parser import parse_pdf


def main():
    manifest = json.loads(Path("data/corpus_manifest.json").read_text())
    out = Path("data/processed/chunks")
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
    for doc in manifest["documents"]:
        path = Path(doc["path"])
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != doc["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")
        target = out / f"{digest}.jsonl"
        if target.exists():
            continue
        parts = out / digest
        parts.mkdir(exist_ok=True)
        with pdfium.PdfDocument(path) as pdf:
            pages = len(pdf)
        tmp = target.with_suffix(".part")
        count = 0
        with tmp.open("w", encoding="utf8") as stream:
            for first in range(1, pages + 1, 8):
                last = min(pages, first + 7)
                part = parts / f"{first}-{last}.jsonl"
                if not part.exists():
                    scratch = part.with_suffix(".part")
                    with scratch.open("w", encoding="utf8") as batch:
                        for row in parse_pdf(path, converter, chunker, (first, last)):
                            if any(p < first or p > last for p in row["page_numbers"]):
                                raise ValueError("Docling returned an unexpected page number")
                            batch.write(json.dumps(row) + "\n")
                    scratch.replace(part)
                    print(path.name, f"pages {first}-{last}/{pages}", flush=True)
                with part.open(encoding="utf8") as batch:
                    for line in batch:
                        row = json.loads(line)
                        row["chunk_index"] = count
                        stream.write(json.dumps(row) + "\n")
                        count += 1
        if not count:
            raise ValueError(f"No chunks for {path}")
        os.replace(tmp, target)
        print(path.name, count, flush=True)


if __name__ == "__main__":
    main()
