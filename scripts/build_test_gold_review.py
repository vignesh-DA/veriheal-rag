"""Create a blank, blind review workbook from RBI query metadata and a paragraph crosswalk."""

import argparse
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
CONTENT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
ET.register_namespace("", MAIN_NS)
ET.register_namespace("r", REL_NS)

HEADERS = (
    "Query ID",
    "Question",
    "2017 paragraph reference",
    "2024 paragraph reference",
    "2025 paragraph reference",
    "2024 accepted answers (JSON array)",
    "2024 obsolete answers (JSON array)",
    "2024 other incorrect answers (JSON array)",
    "2024 tag",
    "2024 subtle (true/false)",
    "2024 citation and supporting text",
    "2024 reviewer",
    "2025 accepted answers (JSON array)",
    "2025 obsolete answers (JSON array)",
    "2025 other incorrect answers (JSON array)",
    "2025 tag",
    "2025 subtle (true/false)",
    "2025 citation and supporting text",
    "2025 reviewer",
)
SHEET_NAME = "Blind test review"


def _jsonl(path):
    with Path(path).open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _column_name(index):
    name = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        name = chr(65 + remainder) + name
    return name


def _write_xlsx(path, rows):
    worksheet = ET.Element(f"{{{MAIN_NS}}}worksheet")
    views = ET.SubElement(worksheet, f"{{{MAIN_NS}}}sheetViews")
    ET.SubElement(views, f"{{{MAIN_NS}}}sheetView", {"workbookViewId": "0"})
    sheet_data = ET.SubElement(worksheet, f"{{{MAIN_NS}}}sheetData")
    for row_number, values in enumerate(rows, 1):
        row = ET.SubElement(sheet_data, f"{{{MAIN_NS}}}row", {"r": str(row_number)})
        for column, value in enumerate(values, 1):
            if value is None or value == "":
                continue
            ref = f"{_column_name(column)}{row_number}"
            cell = ET.SubElement(row, f"{{{MAIN_NS}}}c", {"r": ref, "t": "inlineStr"})
            inline = ET.SubElement(cell, f"{{{MAIN_NS}}}is")
            text = ET.SubElement(inline, f"{{{MAIN_NS}}}t", {"{http://www.w3.org/XML/1998/namespace}space": "preserve"})
            text.text = str(value)

    workbook = ET.Element(f"{{{MAIN_NS}}}workbook")
    sheets = ET.SubElement(workbook, f"{{{MAIN_NS}}}sheets")
    ET.SubElement(
        sheets,
        f"{{{MAIN_NS}}}sheet",
        {"name": SHEET_NAME, "sheetId": "1", f"{{{REL_NS}}}id": "rId1"},
    )
    relationships = ET.Element(f"{{{PKG_REL_NS}}}Relationships")
    ET.SubElement(
        relationships,
        f"{{{PKG_REL_NS}}}Relationship",
        {
            "Id": "rId1",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet",
            "Target": "worksheets/sheet1.xml",
        },
    )
    root_rels = ET.Element(f"{{{PKG_REL_NS}}}Relationships")
    ET.SubElement(
        root_rels,
        f"{{{PKG_REL_NS}}}Relationship",
        {
            "Id": "rId1",
            "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument",
            "Target": "xl/workbook.xml",
        },
    )
    content_types = ET.Element(f"{{{CONTENT_NS}}}Types")
    ET.SubElement(content_types, f"{{{CONTENT_NS}}}Default", {"Extension": "rels", "ContentType": "application/vnd.openxmlformats-package.relationships+xml"})
    ET.SubElement(content_types, f"{{{CONTENT_NS}}}Default", {"Extension": "xml", "ContentType": "application/xml"})
    ET.SubElement(content_types, f"{{{CONTENT_NS}}}Override", {"PartName": "/xl/workbook.xml", "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"})
    ET.SubElement(content_types, f"{{{CONTENT_NS}}}Override", {"PartName": "/xl/worksheets/sheet1.xml", "ContentType": "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"})
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", ET.tostring(content_types, encoding="utf-8", xml_declaration=True))
        archive.writestr("_rels/.rels", ET.tostring(root_rels, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/workbook.xml", ET.tostring(workbook, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/_rels/workbook.xml.rels", ET.tostring(relationships, encoding="utf-8", xml_declaration=True))
        archive.writestr("xl/worksheets/sheet1.xml", ET.tostring(worksheet, encoding="utf-8", xml_declaration=True))


def build_review_workbook(queries_path, crosswalk_path, output_path, *, expected_count=96):
    # Access only the query metadata fields; comparison and label fields are not used.
    queries = []
    for row in _jsonl(queries_path):
        queries.append(
            {
                "query_id": row["query_id"],
                "question": row["question"],
                "section": row["section"],
                "v1_page": row.get("v1_page", row.get("page", "N/A")),
            }
        )
    query_ids = [row["query_id"] for row in queries]
    if len(query_ids) != expected_count or len(set(query_ids)) != expected_count:
        raise ValueError(f"Expected {expected_count} unique RBI test queries")

    crosswalk_rows = _jsonl(crosswalk_path)
    required = {"query_id", "v2_reference", "v3_reference"}
    crosswalk = {}
    for row in crosswalk_rows:
        if set(row) != required:
            raise ValueError("Crosswalk schema must be query_id, v2_reference, v3_reference")
        if row["query_id"] in crosswalk:
            raise ValueError("Duplicate query_id in paragraph crosswalk")
        if any(not isinstance(row[key], str) or not row[key].strip() for key in required - {"query_id"}):
            raise ValueError(f"Blank versioned paragraph reference for {row['query_id']}")
        crosswalk[row["query_id"]] = row
    if set(crosswalk) != set(query_ids):
        raise ValueError("Crosswalk query IDs must exactly match the query metadata")

    rows = [list(HEADERS)]
    for query in queries:
        refs = crosswalk[query["query_id"]]
        rows.append(
            [
                query["query_id"],
                query["question"],
                f"Para {query['section']}, p. {query['v1_page']}",
                refs["v2_reference"],
                refs["v3_reference"],
            ]
            + [None] * (len(HEADERS) - 5)
        )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite review workbook: {target}")
    _write_xlsx(target, rows)
    return len(queries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=Path, default=Path("data/rbi_test.jsonl"))
    parser.add_argument("--crosswalk", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/review/phase5_test/RBI_test_gold_review.xlsx"))
    args = parser.parse_args()
    count = build_review_workbook(args.queries, args.crosswalk, args.out)
    print(json.dumps({"query_rows": count, "versions_per_query": 2, "review_fields": "blank"}))


if __name__ == "__main__":
    main()
