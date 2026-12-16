"""Synthetic, offline checks for the RBI held-out review workbook and converter."""

import hashlib
import json
import zipfile

import pytest

from scripts.build_test_gold_review import HEADERS, _write_xlsx, build_review_workbook
from scripts.convert_test_gold import convert_test_gold, write_reviewed_metadata


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


def _inputs(tmp_path, count=2):
    queries = tmp_path / "queries.jsonl"
    crosswalk = tmp_path / "crosswalk.jsonl"
    query_rows = [
        {
            "query_id": f"fixture-{i}",
            "question": f"Synthetic question {i}?",
            "section": "Para 7(1)",
            "v1_page": 4,
            "comparison": "DO NOT USE: synthetic fixture field",
            "tag": "DO NOT USE: synthetic fixture field",
        }
        for i in range(count)
    ]
    crosswalk_rows = [
        {
            "query_id": f"fixture-{i}",
            "v2_reference": "RBI Aug 2024 circular, Para 3, p. 2",
            "v3_reference": "RBI Nov 2025 Directions, Para 8, p. 4",
        }
        for i in range(count)
    ]
    _jsonl(queries, query_rows)
    _jsonl(crosswalk, crosswalk_rows)
    return queries, crosswalk, query_rows


def _completed_rows(query_rows):
    rows = [list(HEADERS)]
    for query in query_rows:
        values = [
            query["query_id"], query["question"], "Para 7(1), p. 4",
            "RBI Aug 2024 circular, Para 3, p. 2",
            "RBI Nov 2025 Directions, Para 8, p. 4",
            '["accepted answer"]', '["obsolete answer"]', '[]', "changed", "true",
            'RBI Aug 2024 circular, p. 2 — "Synthetic support."', "Independent Reviewer",
            '["accepted answer"]', '["obsolete answer"]', '[]', "changed", "false",
            'RBI Nov 2025 Directions, p. 4 — "Synthetic support."', "Independent Reviewer",
        ]
        rows.append(values)
    return rows


def test_workbook_builder_creates_blank_review_fields_and_uses_crosswalk_only(tmp_path):
    queries, crosswalk, query_rows = _inputs(tmp_path)
    output = tmp_path / "RBI_test_gold_review.xlsx"
    assert build_review_workbook(queries, crosswalk, output, expected_count=2) == 2
    with zipfile.ZipFile(output) as archive:
        assert archive.testzip() is None
        xml = archive.read("xl/worksheets/sheet1.xml").decode()
    assert "Synthetic question" in xml
    assert "DO NOT USE" not in xml
    assert "Independent Reviewer" not in xml
    assert len(query_rows) == 2


@pytest.mark.parametrize(("page_key", "page_value", "expected"), [
    ("v1_page", 4, "Para Para 7(1), p. 4"),
    ("page", 5, "Para Para 7(1), p. 5"),
    (None, None, "Para Para 7(1), p. N/A"),
])
def test_builder_supports_page_fallbacks(tmp_path, page_key, page_value, expected):
    queries, crosswalk, query_rows = _inputs(tmp_path, count=1)
    row = query_rows[0]
    row.pop("v1_page")
    if page_key:
        row[page_key] = page_value
    _jsonl(queries, [row])
    output = tmp_path / "fallback.xlsx"
    build_review_workbook(queries, crosswalk, output, expected_count=1)
    with zipfile.ZipFile(output) as archive:
        xml = archive.read("xl/worksheets/sheet1.xml").decode()
    assert expected in xml


@pytest.mark.parametrize("bad_crosswalk", [
    [{"query_id": "fixture-0", "v2_reference": "v2", "v3_reference": "v3"}],
    [
        {"query_id": "fixture-0", "v2_reference": "", "v3_reference": "v3"},
        {"query_id": "fixture-1", "v2_reference": "v2", "v3_reference": "v3"},
    ],
])
def test_workbook_builder_rejects_incomplete_crosswalk(tmp_path, bad_crosswalk):
    queries, crosswalk, _ = _inputs(tmp_path)
    _jsonl(crosswalk, bad_crosswalk)
    with pytest.raises(ValueError):
        build_review_workbook(queries, crosswalk, tmp_path / "review.xlsx", expected_count=2)


def test_converter_exports_exact_gold_schema_and_reviewed_metadata(tmp_path):
    workbook = tmp_path / "completed.xlsx"
    _write_xlsx(workbook, _completed_rows(_inputs(tmp_path)[2]))
    output = tmp_path / "gold.json"
    summary = convert_test_gold(workbook, output, expected_count=2)
    gold = json.loads(output.read_bytes())
    assert set(gold) == {"2024", "2025"}
    assert set(gold["2024"]["fixture-0"]) == {"accepted", "obsolete", "tag", "subtle"}
    assert "other_incorrect" not in gold["2024"]["fixture-0"]
    assert summary["versioned_records"] == 4

    metadata_in = tmp_path / "run_metadata.json"
    metadata_out = tmp_path / "reviewed_metadata.json"
    original = {
        "experiment": "fixture", "dataset": "fixture", "split": "test", "seed": 42,
        "models": {"embedding": "fixture"}, "thresholds": {"b3_cosine": 0.5969185460672756},
        "git_sha": "fixture", "hardware": "fixture", "mocked": False, "gold_review": False,
    }
    metadata_in.write_text(json.dumps(original), encoding="utf8")
    write_reviewed_metadata(metadata_in, metadata_out, output, workbook)
    metadata = json.loads(metadata_out.read_bytes())
    assert metadata["gold_review"] is True
    assert metadata["thresholds"] == original["thresholds"]
    assert metadata["gold_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()


def test_converter_requires_workbook_ids_to_match_query_metadata(tmp_path):
    queries, _, query_rows = _inputs(tmp_path)
    rows = _completed_rows(query_rows)
    rows[1][0] = "another-fixture-id"
    workbook = tmp_path / "mismatched.xlsx"
    _write_xlsx(workbook, rows)
    with pytest.raises(ValueError, match="exactly match"):
        convert_test_gold(
            workbook,
            tmp_path / "mismatched_gold.json",
            queries_path=queries,
            expected_count=2,
        )


@pytest.mark.parametrize("column,value", [
    (5, ""),
    (6, "not-json"),
    (8, ""),
    (9, "maybe"),
    (10, ""),
    (11, ""),
    (17, ""),
    (18, ""),
])
def test_converter_rejects_missing_or_invalid_review_fields(tmp_path, column, value):
    rows = _completed_rows(_inputs(tmp_path)[2])
    rows[1][column] = value
    workbook = tmp_path / "invalid.xlsx"
    _write_xlsx(workbook, rows)
    with pytest.raises(ValueError):
        convert_test_gold(workbook, tmp_path / "gold.json", expected_count=2)


def test_converter_rejects_duplicate_ids_and_wrong_row_count(tmp_path):
    rows = _completed_rows(_inputs(tmp_path)[2])
    rows[2][0] = rows[1][0]
    workbook = tmp_path / "duplicate.xlsx"
    _write_xlsx(workbook, rows)
    with pytest.raises(ValueError, match="Duplicate"):
        convert_test_gold(workbook, tmp_path / "duplicate_gold.json", expected_count=2)

    rows = _completed_rows(_inputs(tmp_path)[2][:1])
    _write_xlsx(workbook, rows)
    with pytest.raises(ValueError, match="Expected"):
        convert_test_gold(workbook, tmp_path / "short_gold.json", expected_count=2)


def test_crosswalk_uses_statutory_headings_and_flags_unresolved_pointers():
    from scripts.build_test_crosswalk import annex_index, references

    annex = annex_index({7: "(iii) Para 8(4) - pricing policy"})
    v2, v3 = references("8(4)", "fees?", annex, {35: 11})
    assert "II(iii), p. 7" in v2 and "Para 35, p. 11" in v3
    v2, v3 = references("7", "ambiguous question", annex, {25: 9, 26: 10})
    assert v2.startswith("VERIFY_IN_REVIEW:")
    assert v3.startswith("VERIFY_IN_REVIEW:")
    assert references("8(4)", "fees?", {}, {})[1].startswith("VERIFY_IN_REVIEW:")
