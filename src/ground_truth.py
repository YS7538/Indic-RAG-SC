"""Support careful manual relevance labelling without pretending keyword matches are truth."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

try:  # Supports both `python src/ground_truth.py` and `from src.ground_truth import ...`.
    from .query_set import load_jsonl, load_queries
except ImportError:  # pragma: no cover - used only for direct script execution.
    from query_set import load_jsonl, load_queries


REQUIRED_FIELDS = {"query_id", "relevant_chunk_ids"}


def load_chunks(path: str | Path) -> list[dict]:
    """Load chunks from JSONL and ensure labels can point to stable identifiers."""
    chunks = load_jsonl(Path(path))
    ids = [chunk.get("chunk_id") for chunk in chunks]
    if any(not chunk_id for chunk_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("Every chunk needs a unique, non-empty chunk_id.")
    return chunks


def validate_ground_truth(rows: list[dict], query_ids: set[str], chunk_ids: set[str] | None = None) -> dict[str, set[str]]:
    """Validate labels and return a query-to-relevant-ID map used by metrics."""
    labels: dict[str, set[str]] = {}
    for row in rows:
        missing = REQUIRED_FIELDS - set(row)
        if missing:
            raise ValueError(f"Ground-truth row missing fields: {missing}")
        query_id = row["query_id"]
        relevant = row["relevant_chunk_ids"]
        if query_id not in query_ids:
            raise ValueError(f"Label references unknown query_id: {query_id}")
        if query_id in labels:
            raise ValueError(f"Duplicate labels for query_id: {query_id}")
        if not isinstance(relevant, list) or not relevant or not all(isinstance(item, str) for item in relevant):
            raise ValueError(f"relevant_chunk_ids must be a non-empty list of strings: {query_id}")
        if chunk_ids is not None and not set(relevant).issubset(chunk_ids):
            raise ValueError(f"Label references unknown chunk(s): {set(relevant) - chunk_ids}")
        labels[query_id] = set(relevant)
    return labels


def load_ground_truth(path: str | Path, queries: list[dict], chunks: list[dict] | None = None) -> dict[str, set[str]]:
    """Load manually assigned relevance labels, checking against the current corpus."""
    chunk_ids = {chunk["chunk_id"] for chunk in chunks} if chunks is not None else None
    return validate_ground_truth(load_jsonl(Path(path)), {query["query_id"] for query in queries}, chunk_ids)


def keyword_tokens(text: str) -> set[str]:
    """Create a transparent suggestion signal for label work, not a retrieval baseline."""
    normalized = unicodedata.normalize("NFC", text).lower()
    return set(re.findall(r"[a-z0-9]+|[\u0900-\u097f]+", normalized))


def suggest_candidates(query: str, chunks: list[dict], top_n: int = 10, scheme: str | None = None) -> list[tuple[int, dict]]:
    """Rank chunks by token overlap so a human can label likely candidates quickly."""
    query_terms = keyword_tokens(query)
    candidates = []
    for chunk in chunks:
        if scheme and chunk["scheme"] != scheme:
            continue
        score = len(query_terms & keyword_tokens(chunk["text"]))
        candidates.append((score, chunk))
    return sorted(candidates, key=lambda item: item[0], reverse=True)[:top_n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Show keyword-ranked chunks for manual labelling.")
    parser.add_argument("--queries", default="data/query_examples.jsonl")
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--query-id", required=True)
    parser.add_argument("--top-n", type=int, default=10)
    args = parser.parse_args()
    queries = load_queries(args.queries)
    selected = next((item for item in queries if item["query_id"] == args.query_id), None)
    if selected is None:
        raise ValueError(f"Unknown query_id: {args.query_id}")
    print(f"Query ({selected['lang_type']}): {selected['text']}\n")
    for score, chunk in suggest_candidates(selected["text"], load_chunks(args.chunks), args.top_n, selected["scheme"]):
        preview = chunk["text"].replace("\n", " ")[:300]
        print(f"[{score}] {chunk['chunk_id']}: {preview}\n")


if __name__ == "__main__":
    main()
