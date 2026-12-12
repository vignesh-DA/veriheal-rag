"""Archive dated RBI PDFs and build immutable page-addressable text evidence."""

import hashlib
import json
import re
from pathlib import Path

import pypdfium2 as pdf
import requests

DOCS = [
    ("v2", "2024-08-16", "RBI/2024-25/63", "CIRCULARREVIEWMD0EF8079DFF124A3E9B223F4AAEE6D8A5.pdf"),
    ("v3-p2p", "2025-11-28", "RBI/DOR/2025-26/370", "370MD60843CF99DE6468CA026BF367311796E.PDF"),
    ("v3-digital", "2025-05-08", "RBI/2025-26/36", "36NT8C402BE7C2A349E0BFFF3C526668CD7A.PDF"),
]


def immutable(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflicting artifact {path}")
    else:
        with path.open("xb") as f:
            f.write(data)


def main():
    manifest = []
    for version, date, identifier, file in DOCS:
        url = {
            "v2": "https://www.caalley.com/rbi24/" + file,
            "v3-p2p": "https://rbidocs.rbi.org.in/rdocs/notification/PDFs/" + file,
            "v3-digital": "https://www.fidcindia.org.in/wp-content/uploads/2025/05/RBI-DIGITAL-LENDING-DIRECTIONS-08-05-25.pdf",
        }[version]
        path = Path(f"data/raw/rbi/{version}.pdf")
        if path.exists():
            raw = path.read_bytes()
        else:
            r = requests.get(url, timeout=50)
            r.raise_for_status()
            raw = r.content
        doc = pdf.PdfDocument(raw)
        rows = []
        for i, page in enumerate(doc):
            body = page.get_textpage().get_text_bounded().strip()
            rows.append({"version": version, "page": i + 1, "text": body})
        if identifier.lower() not in re.sub(r"\s+", "", rows[0]["text"]).lower():
            raise ValueError(f"Wrong PDF for {identifier}")
        immutable(path, raw)
        dest = Path(f"data/processed/phase4/{version}.pages.jsonl")
        payload = b"".join((json.dumps(r) + "\n").encode() for r in rows)
        immutable(dest, payload)
        manifest.append(
            {
                "version": version,
                "issued": date,
                "circular": identifier,
                "url": url,
                "path": path.as_posix(),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "pages": len(rows),
                "evidence": dest.as_posix(),
                "evidence_sha256": hashlib.sha256(payload).hexdigest(),
                "textless_pages": [r["page"] for r in rows if not r["text"]],
            }
        )
        doc.close()
        print(version, len(rows), "pages", flush=True)
    immutable(Path("data/rbi_amendments.json"), (json.dumps(manifest, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
