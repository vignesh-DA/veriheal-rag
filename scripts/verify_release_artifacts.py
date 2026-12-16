"""Verify release inputs without fetching assets or changing the cache."""
import hashlib
import json
import os
from pathlib import Path

from tiktoken import Encoding
from tiktoken_ext.openai_public import o200k_base

ROOT = Path(__file__).resolve().parents[1]
LOCK_NAMES = {"tau_rerank", "tau_nli", "tau_cache", "tau_contradict", "b3_cosine"}
TABLES = ("t1_embedding_calibration", "t1b_phase1_error_audit", "t2_ablation_static", "t3_cache_and_provenance")
BPE_URL = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
BPE_SHA = "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d"


def verify_files(root):
    artifacts = root / "paper_artifacts"
    locks = artifacts / "locks"
    manifest = json.loads((locks / "manifest.json").read_bytes())
    hashes = manifest["threshold_files"]
    if manifest["status"] != "frozen" or set(hashes) != {f"{key}.json" for key in LOCK_NAMES}:
        raise ValueError("Unexpected threshold manifest")
    for name, digest in hashes.items():
        if hashlib.sha256((locks / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {name}")
    files = [artifacts / "tables" / f"{table}.{ext}" for table in TABLES for ext in ("csv", "md")]
    files.extend(artifacts / "figures" / f"fig2_risk_coverage{view}.{ext}"
                 for view in ("", "_paired_valid") for ext in ("pdf", "png"))
    for file in files:
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Missing or empty: {file.name}")


def verify_tokenizer():
    directory = os.environ.get("TIKTOKEN_CACHE_DIR")
    if not directory:
        raise ValueError("Set TIKTOKEN_CACHE_DIR to the prepared offline cache")
    asset = Path(directory) / hashlib.sha1(BPE_URL.encode()).hexdigest()
    if not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest() != BPE_SHA:
        raise ValueError("Missing or invalid cached o200k_base asset")
    # Construct from this verified file even if tiktoken has an in-memory encoding.
    # Reject cache misses before the loader can attempt HTTP or repair the cache.
    from unittest.mock import patch

    with patch("tiktoken.load.read_file", side_effect=RuntimeError("Offline cache miss")):
        encoding = Encoding(**o200k_base())
    if encoding.decode(encoding.encode("VeriHeal")) != "VeriHeal":
        raise ValueError("o200k_base round trip failed")


if __name__ == "__main__":
    verify_files(ROOT)
    verify_tokenizer()
    print("Verified 5 locks, 8 tables, 4 plots and offline o200k_base")
