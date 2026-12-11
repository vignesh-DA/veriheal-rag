"""Record only a verified, complete Phase 1 run in the project ledger."""

import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from eval.verify_phase1 import verify
from scripts.ingest_corpus import ROOT
from veriheal.experiments import read_rows


def record():
    checked = verify()
    brain = Path("brain.md")
    original = brain.read_text(encoding="utf8")
    if "- [x] **Phase 1:**" in original:
        return
    manifest = json.loads(Path("data/corpus_manifest.json").read_text())
    selection = json.loads((ROOT / "embedding.json").read_text())
    metrics = checked["metrics"]
    model = checked["embedding"]
    timestamp = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat(timespec="seconds")
    lines = [
        "### Phase 1 verified runs",
        "",
        (
            f"Recorded {timestamp}. FinanceBench revision `{manifest['revision']}`, "
            f"seed {manifest['seed']}. Verified {checked['documents']} documents and "
            f"{checked['chunks']} database chunks."
        ),
        "",
    ]
    for index, candidate in enumerate(selection["candidates"], 1):
        name = candidate["model"]
        trace = ROOT / "traces" / (name.split("/")[-1] + "_calibration.jsonl")
        scores = {k: candidate[k] for k in ("recall5", "recall20", "ndcg10", "latency_ms")}
        lines.append(
            f"- E{index} used {name}@{candidate['revision']} on calibration "
            f"(n={sum(1 for _ in read_rows(trace))}), code `{candidate['git_sha']}`, "
            f"metrics `{json.dumps(scores)}`, trace `{trace.as_posix()}`."
        )
    trace = ROOT / "traces/phase1_naive_test.jsonl"
    first = next(read_rows(trace))
    lines.append(
        f"- E3 used {first['generator']} at temperature 0 with {model['model']} "
        f"and {first['verifier']}@{first['verifier_revision']} (cutoff 0.5), "
        f"locked test, code `{checked['git_sha']}`, metrics `{json.dumps(metrics)}`, "
        f"trace `{trace.as_posix()}`. All gold questions were answerable."
    )
    content = original.replace("- [ ] **Phase 1:**", "- [x] **Phase 1:**", 1)
    content = re.sub(
        r"^- \*\*Overall Progress:\*\*.*$",
        "- **Overall Progress:** Phase 1 verified. Awaiting owner review.",
        content,
        flags=re.MULTILINE,
    )
    content = re.sub(
        r"^- \*\*Last Updated:\*\*.*$",
        "- **Last Updated:** " + timestamp[:10],
        content,
        flags=re.MULTILINE,
    )
    content = re.sub(
        r"^\| \*\*Embedding Model & Dim\*\*.*$",
        f"| **Embedding Model & Dim** | `{model['model']}` ({model['dimension']}) | E1–E2 | Locked |",
        content,
        flags=re.MULTILINE,
    )
    content = content.replace(
        "| Naive RAG | — | — | — | — | — | `pending` |",
        f"| Naive RAG (FinanceBench) | {metrics['unsupported_claim_rate_pct']} | {metrics['citation_precision']} | "
        f"Undefined | — | {metrics['p95_latency_ms']} | `{trace.as_posix()}` |",
    )
    content = content.replace("### Table 1 —", "\n".join(lines) + "\n\n### Table 1 —", 1)
    content = (
        content.replace(
            "Full corpus verification pending", "Verified against the manifest and indexed chunks"
        )
        .replace("Awaiting parsed corpus", "Verified against E1–E3")
        .replace("live evaluation pending", "E3 verified")
    )
    heading = "## 6. Next Session Handoff Prompt"
    content = (
        content.split(heading)[0]
        + heading
        + "\n> Present Phase 1 results for owner review. Await explicit approval for Phase 2.\n"
    )
    tmp = brain.with_suffix(".md.tmp")
    tmp.write_text(content, encoding="utf8")
    tmp.replace(brain)


if __name__ == "__main__":
    record()
