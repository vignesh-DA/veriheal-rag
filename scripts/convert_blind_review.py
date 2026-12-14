"""Validate a completed RBI blind-review workbook and emit calibration JSONL labels."""

import argparse
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
REVIEW_FIELDS = {
    "2024 verdict",
    "2024 citation and supporting text",
    "2025 verdict",
    "2025 citation and supporting text",
    "Reviewer",
}
TRUE_LABELS = {"STALE"}
FALSE_LABEL = "STABLE"
BASELINE_ERROR = "BASELINE_ERROR"


def _column(reference):
    match = re.match(r"[A-Z]+", reference or "")
    if not match:
        raise ValueError("Invalid workbook cell reference")
    value = 0
    for char in match.group():
        value = value * 26 + ord(char) - ord("A") + 1
    return value


def _cell_text(cell, shared):
    if cell is None:
        return None
    if cell.get("t") == "s":
        value = cell.find("m:v", NS)
        return shared[int(value.text)] if value is not None else ""
    if cell.get("t") == "inlineStr":
        return "".join(part.text or "" for part in cell.findall(".//m:t", NS))
    value = cell.find("m:v", NS)
    return value.text if value is not None else None


def _read_sheet(path):
    try:
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Workbook ZIP integrity check failed")
            workbook = ET.fromstring(archive.read("xl/workbook.xml"))
            relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            targets = {row.get("Id"): row.get("Target") for row in relationships}
            sheet = workbook.find("m:sheets/m:sheet", NS)
            if sheet is None:
                raise ValueError("Workbook has no worksheet")
            target = targets.get(sheet.get(f"{{{NS['r']}}}id"))
            if not target:
                raise ValueError("Workbook worksheet relationship is missing")
            target = target.lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            shared = []
            if "xl/sharedStrings.xml" in archive.namelist():
                strings = ET.fromstring(archive.read("xl/sharedStrings.xml"))
                shared = [
                    "".join(part.text or "" for part in si.findall(".//m:t", NS))
                    for si in strings.findall("m:si", NS)
                ]
            root = ET.fromstring(archive.read(target))
    except (OSError, KeyError, zipfile.BadZipFile, ET.ParseError) as exc:
        raise ValueError("Could not read RBI review workbook") from exc

    rows = root.findall(".//m:sheetData/m:row", NS)
    header = None
    header_row = None
    for row in rows:
        values = {
            _column(cell.get("r")): _cell_text(cell, shared)
            for cell in row.findall("m:c", NS)
        }
        if "Frozen answer / snapshot reference" in values.values():
            header = {str(value).strip(): col for col, value in values.items() if value is not None}
            header_row = int(row.get("r"))
            break
    if header is None:
        raise ValueError("Review worksheet is missing the snapshot header")
    needed = REVIEW_FIELDS | {
        "Frozen answer / snapshot reference",
        "Cached answer SHA-256",
    }
    if not needed <= header.keys():
        raise ValueError("Review worksheet columns do not match the README")
    query_column = next(
        (header[name] for name in ("query_id", "Query ID", "Question ID") if name in header),
        1,
    )
    records = {}
    for row in rows:
        row_number = int(row.get("r"))
        if row_number <= header_row:
            continue
        cells = { _column(cell.get("r")): cell for cell in row.findall("m:c", NS) }
        query_id = _cell_text(cells.get(query_column), shared)
        if query_id is None or not str(query_id).strip():
            continue
        if str(query_id) in records:
            raise ValueError("Duplicate query_id in review workbook")
        records[str(query_id)] = {
            field: _cell_text(cells.get(column), shared)
            for field, column in header.items()
            if field in needed
        }
    return records


def _citation(value, query_id, version):
    if value is None or not str(value).strip():
        raise ValueError(f"{query_id} {version}: blank citation and supporting text")
    # The README treats citation as one reviewer-supplied field. Preserve it verbatim;
    # eval.b3_calibration validates that citation is present and does not reinterpret it.
    return str(value).strip()


def convert(review, snapshots, readme, out):
    required_readme_terms = (
        "query_id", "split", "version", "cached_answer_sha256", "stale", "reviewer",
        "citation", "STABLE", "STALE", "BASELINE_ERROR", "exclude_from_b3",
        "document/version", "supporting text",
    )
    instructions = readme.read_text(encoding="utf-8")
    if any(term not in instructions for term in required_readme_terms):
        raise ValueError("Review README does not describe the expected JSONL schema")

    snapshot_rows = [
        json.loads(line)
        for line in snapshots.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len({row.get("query_id") for row in snapshot_rows}) != len(snapshot_rows):
        raise ValueError("Duplicate query_id in calibration snapshot")
    snapshot_by_id = {row["query_id"]: row for row in snapshot_rows}
    cached = {key: row for key, row in snapshot_by_id.items() if row.get("status") == "cached"}
    gaps = {key: row for key, row in snapshot_by_id.items() if row.get("status") == "gap"}
    if len(cached) != 22 or len(gaps) != 10 or len(snapshot_rows) != 32:
        raise ValueError("Expected the frozen 22-answer / 10-open-gap calibration snapshot")

    review_rows = _read_sheet(review)
    if set(review_rows) != set(snapshot_by_id):
        raise ValueError("Workbook query IDs do not match the calibration snapshot")

    output_rows = []
    baseline_error_ids = set()
    for query_id, row in snapshot_by_id.items():
        if row.get("split") != "calibration":
            raise ValueError("Snapshot contains a non-calibration row")
        cells = review_rows[query_id]
        reference = cells["Frozen answer / snapshot reference"]
        digest = cells["Cached answer SHA-256"]
        if row["status"] == "gap":
            if reference != f"OPEN_GAP ({row['gap_id']})" or digest not in (None, ""):
                raise ValueError(f"{query_id}: open-gap snapshot reference mismatch")
            if any(cells.get(field) not in (None, "") for field in REVIEW_FIELDS):
                raise ValueError(f"{query_id}: open-gap review labels must remain blank")
            continue

        embedding = row.get("embedding")
        if (
            not isinstance(embedding, list)
            or len(embedding) != 1024
            or any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in embedding)
            or not any(value != 0 for value in embedding)
        ):
            raise ValueError(f"{query_id}: cached snapshot embedding is invalid")
        expected_hash = hashlib.sha256(row["answer"].encode("utf-8")).hexdigest()
        if reference != row["answer"] or digest != expected_hash:
            raise ValueError(f"{query_id}: cached answer or SHA-256 differs from snapshot")
        reviewer = cells.get("Reviewer")
        if reviewer is None or not str(reviewer).strip():
            raise ValueError(f"{query_id}: blank reviewer")
        verdicts = {version: cells.get(f"{version} verdict") for version in ("2024", "2025")}
        if any(v is None or not isinstance(v, str) or not v for v in verdicts.values()):
            raise ValueError(f"{query_id}: blank verdict")
        if any(v not in TRUE_LABELS | {FALSE_LABEL, BASELINE_ERROR} for v in verdicts.values()):
            raise ValueError(f"{query_id}: invalid verdict")
        is_baseline_error = BASELINE_ERROR in verdicts.values()
        if is_baseline_error and set(verdicts.values()) != {BASELINE_ERROR}:
            raise ValueError(f"{query_id}: BASELINE_ERROR must apply to both versions")
        if is_baseline_error:
            baseline_error_ids.add(query_id)
        for version in ("2024", "2025"):
            verdict = verdicts[version]
            citation = _citation(cells.get(f"{version} citation and supporting text"), query_id, version)
            if is_baseline_error and "baseline_error" not in citation.lower():
                raise ValueError(f"{query_id} {version}: baseline-error reason missing from citation/notes")
            output_rows.append(
                {
                    "query_id": query_id,
                    "split": "calibration",
                    "version": version,
                    "cached_answer_sha256": expected_hash,
                    "verdict": verdict,
                    "stale": None if is_baseline_error else verdict in TRUE_LABELS,
                    "baseline_error": is_baseline_error,
                    "exclude_from_b3": is_baseline_error,
                    "reviewer": str(reviewer).strip(),
                    "citation": citation,
                }
            )

    if len(cached) != 22 or len(output_rows) != 44:
        raise ValueError("Expected two audit rows for each of the 22 cached answers")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="\n") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"cached_answers={len(cached)} review_rows={len(output_rows)} "
        f"baseline_error_queries={len(baseline_error_ids)} "
        f"baseline_error_pairs={2 * len(baseline_error_ids)} open_gaps_skipped={len(gaps)}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, default=Path("data/review/phase5_calibration/RBI_blind_review.xlsx"))
    parser.add_argument("--snapshots", type=Path, default=Path("data/review/phase5_calibration/snapshots/f580c80aa724d846cf4c8949686b09f9dd9894d4.jsonl"))
    parser.add_argument("--readme", type=Path, default=Path("data/review/phase5_calibration/README.md"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    convert(args.review, args.snapshots, args.readme, args.out)


if __name__ == "__main__":
    main()
