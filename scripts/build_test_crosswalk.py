"""Build a blind RBI paragraph crosswalk from query metadata and local PDF text."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUERY_PATH = ROOT / "data/rbi_test.jsonl"
V2_PATH = ROOT / "data/processed/phase4/v2.pages.jsonl"
V3_PATH = ROOT / "data/processed/phase4/v3-p2p.pages.jsonl"
OUTPUT_PATH = ROOT / "data/review/phase5_test/test_crosswalk.jsonl"


def read_pages(path):
    pages = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        pages[row["page"]] = row["text"]
    return pages


# Candidate paragraphs are statutory pointers, never staleness judgments.
V3 = {
    "5(1)": (11, 12, 13), "5(2)(i)": (14, 79, 80),
    "6(1)": (22,), "6(1)(iv),(vii)": (22,), "6(1)(vi)-(x)": (22,),
    "7": (25, 26, 27, 28, 29, 30), "7(2)": (26,),
    "8(1),(3)": (32, 34), "8(4)": (35,), "8(5)": (36,), "9": (37, 38),
    "11(1)": (40,), "11(1)-(3)": (40, 42, 43), "12(2)": (46,),
    "16(1)": (67,), "16(2)-(3)": (68,), "16(4)-(5)": (69,), "16(6)": (70,),
    "17": (74, 75), "10": (39,), "6(1),11,12": (22, 44, 50),
}
# Narrow a composite reference only on a distinctive topic.
TOPICS = {
    "6(1)(iv)": ("guarantee", "credit risk", "credit enhancement"),
    "6(1)(vii)": ("cross-sell", "insurance"), "6(1)(xii)": ("replace", "replacement"),
    "6(1)(xi)": ("deploy",), "11(4)": ("name", "brand"), "12(6)": ("disclaimer", "caveat"),
    "8(1)(iii)": ("policy",), "8(3)": ("disburs", "released", "signatures"),
    "11(1)(i)(a)": ("borrower identity", "borrower information"),
    "11(1)(iii)(d)": ("monthly portfolio", "non-performing"),
    "7(2)": ("lender's aggregate",),
}
V3_TOPICS = {
    11: ("legal form",), 12: ("which certificate",), 25: ("leverage",),
    27: ("one borrower owe across",), 28: ("single lender",), 29: ("maturity",),
    32: ("policy",), 34: ("disburs", "released", "signatures"),
    37: ("operates", "minimum", "trust", "cash transaction"),
    38: ("holding period", "t plus", "remain", "t+1"),
    43: ("annualized",), 44: ("name", "brand"), 50: ("disclaimer", "caveat"),
    75: ("quarterly statement",), 22: ("replace", "deploy"),
}


def annex_index(pages):
    items = {}
    for page, text in pages.items():
        for item, clause in re.findall(r"(?m)^([a-i])\.\s+(\d+(?:\([a-z0-9]+\))*)\s", text):
            items[clause] = f"Annex I({item}), p. {page}"
        for item, clause in re.findall(r"(?m)^\(([ivx]+)\) Para (\d+(?:\([a-z0-9]+\))*)", text):
            items[clause] = f"Annex II({item}), p. {page}"
    return items


def choose(candidates, topics, question):
    if len(candidates) == 1:
        return candidates[0]
    matches = [c for c in candidates if any(term in question.casefold() for term in topics.get(c, ()))]
    return matches[0] if len(matches) == 1 else None


def references(section, question, annex, headings):
    roots = {re.match(r"\d+", part)[0] for part in section.split(",") if re.match(r"\d+", part)}
    related = [c for c in annex if re.match(r"\d+", c)[0] in roots]
    if section in annex:
        clause = section
    else:
        matches = [c for c in related if any(term in question.casefold() for term in TOPICS.get(c, ()))]
        clause = matches[0] if len(matches) == 1 else None
    if clause:
        v2 = f"RBI Aug 2024 Circular, {annex[clause]} (MD para {clause})"
    elif related or len(annex) != 15:
        v2 = "VERIFY_IN_REVIEW: " + (", ".join(related) or "incomplete annex index")
    else:
        v2 = f"Underlying MD para {section}; no direct replacement in this circular."
    candidates = V3.get(section, ())
    chosen = choose(candidates, V3_TOPICS, question)
    v3 = (
        f"RBI Directions, 2025, Para {chosen}, p. {headings[chosen]}"
        if chosen in headings and chosen is not None
        else "VERIFY_IN_REVIEW: " + (", ".join(map(str, candidates)) or section)
    )
    return v2, v3


def main():
    annex = annex_index(read_pages(V2_PATH))
    headings = {int(num): page for page, text in read_pages(V3_PATH).items()
                for num in re.findall(r"(?m)^(\d+)\. [A-Za-z]", text)}
    rows = []
    with QUERY_PATH.open(encoding="utf8") as stream:
        for line in stream:
            query = json.loads(line)
            v2, v3 = references(query["section"], query["question"], annex, headings)
            rows.append({"query_id": query["query_id"], "v2_reference": v2, "v3_reference": v3})
    if len(rows) != 96 or len({r["query_id"] for r in rows}) != 96:
        raise ValueError("Expected exactly 96 distinct query IDs")
    OUTPUT_PATH.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    for key in ("v2_reference", "v3_reference"):
        flagged = sum(r[key].startswith("VERIFY_IN_REVIEW:") for r in rows)
        print(f"{key}: matched={len(rows)-flagged} verify_in_review={flagged}")


if __name__ == "__main__":
    main()
