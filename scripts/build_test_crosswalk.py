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


def page_for_paragraph(pages, paragraph):
    pattern = re.compile(rf"(?m)^\s*{re.escape(str(paragraph))}[.)]?\s")
    for page, text in pages.items():
        if pattern.search(text):
            return page
    return None


def main():
    rows = []
    for line in QUERY_PATH.read_text(encoding="utf-8").splitlines():
        source = json.loads(line)
        rows.append({key: source.get(key) for key in ("query_id", "section", "page", "v1_page", "question")})

    read_pages(V2_PATH)
    v3_pages = read_pages(V3_PATH)
    # Paragraph mapping is expressed by the statutory clause named by each question.
    # v2 references identify the corresponding Annex item when one amended the 2017 clause.
    amendments = {
        "6(1)(iv)": ("I(a)", 3), "6(1)(vii)": ("I(b)", 3),
        "7(2)": ("I(c)", 3), "8(1)(iii)": ("I(d)", 3),
        "8(3)": ("I(e)", 4), "9": ("I(f)", 4),
        "11(1)(i)(a)": ("I(g)", 5), "11(1)(iii)(d)": ("I(h)", 5),
        "12(2)": ("I(i)", 5),
    }
    v3_sections = {
        "5(1)": (11, 12, 13), "5(2)(i)": (14, 15, 16, 17, 18, 19),
        "6(1)": (22,), "6(1)(iv),(vii)": (22,), "6(1)(vi)-(x)": (22,),
        "7": (25, 26, 27, 28, 29, 30), "7(2)": (26,),
        "8(1),(3)": (32, 34), "8(4)": (35,), "8(5)": (36,),
        "9": (37, 38), "11(1)": (40,), "11(1)-(3)": (40, 42, 43),
        "12(2)": (45, 46), "16(1)": (14,), "16(2)-(3)": (14, 15),
        "16(4)-(5)": (16,), "16(6)": (19,), "17": (75,),
        "10": (23, 24), "6(1),11,12": (22, 44, 45),
    }
    output = []
    v2_changed = v2_unchanged = v3_mapped = 0
    review_ids = []
    for row in rows:
        section, question = str(row["section"]), str(row["question"])
        # Specific amended clauses are selected from the question wording.
        q = question.casefold()
        clause = None
        for token in amendments:
            if (token == "9" and any(word in q for word in ("escrow", "t represent", "t plus"))) or token in section:
                clause = token
        if section == "11(1)" and ("borrower information" in q or "borrower identity" in q):
            clause = "11(1)(i)(a)"
        if section == "11(1)" and ("monthly portfolio" in q or "non-performing" in q):
            clause = "11(1)(iii)(d)"
        if section == "8(1),(3)" and ("matching policy" in q or "select borrowers" in q):
            clause = "8(3)"
        if section == "9" and any(word in q for word in ("t plus", "holding period", "release borrower")):
            clause = "9"

        if clause in amendments:
            item, pdf_page = amendments[clause]
            v2_ref = f"RBI Aug 2024 Circular, Annex {item}, p. {pdf_page} (amends MD para {clause})"
            v2_changed += 1
        else:
            v2_ref = f"Underlying MD para {section}; no direct replacement in this circular."
            v2_unchanged += 1

        candidates = v3_sections.get(section)
        if candidates:
            chosen = candidates[0]
            if len(candidates) > 1:
                # Resolve common multi-paragraph topics from the permitted question text.
                selectors = {
                    "escrow": 38, "holding period": 38, "t plus": 38,
                    "aggregate exposure": 26, "leverage": 25, "borrower": 27,
                    "loan run": 29, "disbursed": 75, "closed": 75,
                    "outstanding": 75, "complaint": 75, "escrow breakdown": 75,
                    "approval": 17, "validity": 17, "application": 14,
                    "shareholding": 14, "transfer": 16, "address": 19,
                    "borrower identity": 40, "portfolio": 40, "npa": 40,
                    "fees": 35, "fixed fee": 35, "repayment": 35,
                    "closed user": 36, "outsourced": 36, "affiliate": 36,
                    "risk acknowledgement": 46, "capital loss": 46,
                    "recovery": 46, "disclaimer": 50,
                }
                chosen = next((num for term, num in selectors.items() if term in q and num in candidates), chosen)
            pdf_page = page_for_paragraph(v3_pages, chosen)
            if pdf_page is None:
                v3_ref = f"VERIFY_IN_REVIEW: Para {', '.join(map(str, candidates))}"
                review_ids.append(row["query_id"])
            else:
                v3_ref = f"RBI (NBFC-P2P Lending Platform) Directions, 2025, Para {chosen}, p. {pdf_page}"
                v3_mapped += 1
        else:
            v3_ref = f"VERIFY_IN_REVIEW: section {section}"
            review_ids.append(row["query_id"])
        output.append({"query_id": row["query_id"], "v2_reference": v2_ref, "v3_reference": v3_ref})

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output), encoding="utf-8")
    print(json.dumps({"rows": len(output), "unique_query_ids": len({r['query_id'] for r in output}),
                      "v2_amended": v2_changed, "v2_unchanged": v2_unchanged,
                      "v3_mapped": v3_mapped, "verify_in_review_query_ids": review_ids}, indent=2))


if __name__ == "__main__":
    main()
