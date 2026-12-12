"""Validate GPU exports and import untouched documents atomically."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pypdfium2 as pdfium


def import_chunks(archive, output=Path("data/processed/chunks")):
    manifest = json.loads(Path("data/corpus_manifest.json").read_text())
    with ZipFile(archive) as source:
        for doc in manifest["documents"]:
            digest = doc["sha256"]
            target = output / f"{digest}.jsonl"
            if (
                target.name not in source.namelist()
                or target.exists()
                or (output / digest).exists()
            ):
                continue
            if hashlib.sha256(Path(doc["path"]).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected local PDF for {target.name}")
            with pdfium.PdfDocument(doc["path"]) as pdf:
                pages = len(pdf)
            content = source.read(target.name)
            if not content.strip():
                raise ValueError("Empty GPU export")
            for index, line in enumerate(content.splitlines()):
                row = json.loads(line)
                if (
                    row["chunk_index"] != index
                    or hashlib.sha256(row["raw_text"].encode()).hexdigest() != row["sha256"]
                    or not row["contextualized_text"].strip()
                    or not isinstance(row["structured_features"], dict)
                    or not isinstance(row["section_path"], str)
                    or not row["bboxes"]
                    or sorted({b["page"] for b in row["bboxes"]}) != row["page_numbers"]
                    or any(p < 1 or p > pages for p in row["page_numbers"])
                ):
                    raise ValueError(f"Invalid chunk {index} in {target.name}")
            tmp = target.with_suffix(".gpu")
            tmp.write_bytes(content)
            try:
                if not (output / digest).exists() and not target.exists():
                    tmp.rename(target)
                    print("Imported", doc["logical_doc_key"])
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    import_chunks(parser.parse_args().archive)
