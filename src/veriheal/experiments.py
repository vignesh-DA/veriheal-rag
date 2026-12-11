import hashlib
import json
import os
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf8") as stream:
        for line in stream:
            yield json.loads(line)


class Checkpoint:
    """Single-writer durable JSONL. Discard only an unterminated tail after interruption."""

    def __init__(self, path, config):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = fingerprint(config)
        self.done = {}
        if self.path.exists():
            with self.path.open("rb+") as stream:
                while line := stream.readline():
                    if not line.endswith(b"\n"):
                        stream.seek(-len(line), 1)
                        stream.truncate()
                        break
                    row = json.loads(line)
                    if row["run_id"] != self.run_id:
                        raise ValueError("Checkpoint belongs to a different run configuration")
                    self.done[row["query_id"]] = row

    def save(self, row):
        key = row["query_id"]
        if key in self.done:
            raise ValueError(f"Duplicate checkpoint {key}")
        row = {**row, "run_id": self.run_id}
        with self.path.open("ab") as stream:
            stream.write((json.dumps(row) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
        self.done[key] = row
