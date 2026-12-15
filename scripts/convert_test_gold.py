"""Validate an independently completed RBI test-review workbook and export VeriHealBench gold."""

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from scripts.build_test_gold_review import HEADERS, SHEET_NAME

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "p": "http://schemas.openxmlformats.org/package/2006/relationships",
}


def _column(reference):
    letters = re.match(r"[A-Z]+", reference or "")
    if not letters:
        raise ValueError("Invalid workbook cell reference")
    value = 0
    for char in letters.group():
        value = value * 26 + ord(char) - ord("A") + 1
    return value


def _read_rows(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Workbook ZIP integrity check failed")
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {row.get("Id"): row.get("Target") for row in relationships}
        sheet = next(
            (row for row in workbook.findall("m:sheets/m:sheet", NS) if row.get("name") == SHEET_NAME),
            None,
        )
        if sheet is None:
            raise ValueError(f"Workbook is missing sheet {SHEET_NAME!r}")
        target = targets.get(sheet.get(f"{{{NS['r']}}}id"))
        if not target:
            raise ValueError("Workbook sheet relationship is missing")
        target = target.lstrip("/")
        if not target.startswith("xl/"):
            target = "xl/" + target
        names = set(archive.namelist())
        shared = []
        if "xl/sharedStrings.xml" in names:
            shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            shared = [
                "".join(part.text or "" for part in item.findall(".//m:t", NS))
                for item in shared_root.findall("m:si", NS)
            ]
        root = ET.fromstring(archive.read(target))

    rows = []
    for row in root.findall(".//m:sheetData/m:row", NS):
        values = {}
        for cell in row.findall("m:c", NS):
            kind = cell.get("t")
            if kind == "inlineStr":
                value = "".join(part.text or "" for part in cell.findall(".//m:t", NS))
            else:
                node = cell.find("m:v", NS)
                value = node.text if node is not None else ""
                if kind == "s" and value:
                    value = shared[int(value)]
            values[_column(cell.get("r"))] = value
        rows.append([values.get(index, "") for index in range(1, len(HEADERS) + 1)])
    return rows


def _text(value, query_id, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{query_id}: missing {field}")
    return value.strip()


def _answers(value, query_id, field, *, allow_empty):
    if not isinstance(value, str):
        raise TypeError(f"{query_id}: {field} must be a JSON string array")
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{query_id}: {field} must be a JSON string array") from exc
    if not isinstance(parsed, list) or any(not isinstance(item, str) or not item.strip() for item in parsed):
        raise ValueError(f"{query_id}: {field} must be a JSON string array")
    if not allow_empty and not parsed:
        raise ValueError(f"{query_id}: {field} cannot be empty")
    return [item.strip() for item in parsed]


def _boolean(value, query_id, field):
    normalized = str(value).strip().lower()
    if normalized not in {"true", "false"}:
        raise ValueError(f"{query_id}: {field} must be explicitly true or false")
    return normalized == "true"


def _query_ids(path):
    ids = []
    with Path(path).open(encoding="utf8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                query_id = row.get("query_id")
                if not isinstance(query_id, str) or not query_id.strip():
                    raise ValueError("Query metadata contains a missing query_id")
                ids.append(query_id)
    if len(ids) != len(set(ids)):
        raise ValueError("Query metadata contains duplicate query IDs")
    return set(ids)


def convert_test_gold(workbook_path, output_path, *, queries_path=None, expected_count=96):
    rows = _read_rows(workbook_path)
    if not rows or rows[0] != list(HEADERS):
        raise ValueError("Workbook columns do not match the strict RBI test-gold schema")
    result = {"2024": {}, "2025": {}}
    seen = set()
    for values in rows[1:]:
        query_id = values[0].strip() if isinstance(values[0], str) else ""
        if not query_id:
            if any(value not in (None, "") for value in values):
                raise ValueError("Non-empty review data row has no query ID")
            continue
        if query_id in seen:
            raise ValueError("Duplicate query_id in review workbook")
        seen.add(query_id)
        for index, name in ((1, "Question"), (2, "2017 paragraph reference"), (3, "2024 paragraph reference"), (4, "2025 paragraph reference")):
            _text(values[index], query_id, name)
        for version, start in (("2024", 5), ("2025", 12)):
            accepted = _answers(values[start], query_id, f"{version} accepted", allow_empty=False)
            obsolete = _answers(values[start + 1], query_id, f"{version} obsolete", allow_empty=True)
            other = _answers(values[start + 2], query_id, f"{version} other incorrect", allow_empty=True)
            if set(accepted) & set(obsolete):
                raise ValueError(f"{query_id}: {version} answer appears in accepted and obsolete")
            citation = _text(values[start + 5], query_id, f"{version} citation")
            _text(values[start + 6], query_id, f"{version} reviewer")
            label = {
                "accepted": accepted,
                "obsolete": obsolete,
                "tag": _text(values[start + 3], query_id, f"{version} tag"),
                "subtle": _boolean(values[start + 4], query_id, f"{version} subtle"),
            }
            if other:
                label["other_incorrect"] = other
            # Citations and reviewer names are validated above; the harness gold schema only consumes these fields.
            _ = citation
            result[version][query_id] = label
    if len(seen) != expected_count:
        raise ValueError(f"Expected {expected_count} reviewed query rows")
    if queries_path is not None and seen != _query_ids(queries_path):
        raise ValueError("Review workbook IDs must exactly match the test query metadata")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite gold file: {destination}")
    payload = (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    destination.write_bytes(payload)
    return {"query_count": len(seen), "versioned_records": 2 * len(seen), "gold_sha256": hashlib.sha256(payload).hexdigest()}


def write_reviewed_metadata(metadata_in, metadata_out, gold_path, workbook_path):
    metadata = json.loads(Path(metadata_in).read_bytes())
    if metadata.get("split") != "test" or metadata.get("mocked") is not False:
        raise ValueError("Expected non-mocked held-out test metadata")
    metadata["gold_review"] = True
    metadata["gold_sha256"] = hashlib.sha256(Path(gold_path).read_bytes()).hexdigest()
    metadata["gold_workbook_sha256"] = hashlib.sha256(Path(workbook_path).read_bytes()).hexdigest()
    metadata["gold_review_schema"] = "verihealbench-v1"
    destination = Path(metadata_out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite metadata: {destination}")
    destination.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=Path("data/rbi_test.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--metadata-in", type=Path, required=True)
    parser.add_argument("--metadata-out", type=Path, required=True)
    args = parser.parse_args()
    summary = convert_test_gold(args.workbook, args.out, queries_path=args.queries)
    write_reviewed_metadata(args.metadata_in, args.metadata_out, args.out, args.workbook)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
