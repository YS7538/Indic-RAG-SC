"""Validate the hand-written evaluation queries used to compare retrieval models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


VALID_LANG_TYPES = {"english", "hindi", "code_mixed"}
REQUIRED_FIELDS = {"query_id", "text", "lang_type", "scheme"}


def load_jsonl(path: Path) -> list[dict]:
    """Load JSONL with line-aware errors, because hand-edited labels often have typos."""
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number}: {error.msg}") from error
    return rows


def validate_queries(rows: list[dict]) -> list[dict]:
    """Validate the minimal schema before evaluation gives misleading language breakdowns."""
    seen_ids = set()
    for row in rows:
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            raise ValueError(f"Query missing fields: {missing}")
        if not all(isinstance(row[field], str) and row[field].strip() for field in REQUIRED_FIELDS):
            raise ValueError(f"Query fields must be non-empty strings: {row}")
        if row["query_id"] in seen_ids:
            raise ValueError(f"Duplicate query_id: {row['query_id']}")
        if row["lang_type"] not in VALID_LANG_TYPES:
            raise ValueError(f"lang_type must be one of {sorted(VALID_LANG_TYPES)}")
        seen_ids.add(row["query_id"])
    return rows


def load_queries(path: str | Path) -> list[dict]:
    """Return validated queries ready for embedding or analysis."""
    return validate_queries(load_jsonl(Path(path)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an evaluation query JSONL file.")
    parser.add_argument("--input", default="data/query_examples.jsonl")
    args = parser.parse_args()
    queries = load_queries(args.input)
    print(f"Validated {len(queries)} queries.")


if __name__ == "__main__":
    main()
