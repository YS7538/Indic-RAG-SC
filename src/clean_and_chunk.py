"""Clean provenance-preserving source text and convert it into retrieval-sized chunks."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import ftfy
from langchain_text_splitters import RecursiveCharacterTextSplitter


def clean_text(text: str) -> str:
    """Repair common encoding damage before splitting so Hindi words remain searchable.

    Unicode NFC makes equivalent Devanagari character sequences compare consistently;
    this avoids missing a label merely because a page used a different normalization.
    """
    repaired = ftfy.fix_text(text)
    repaired = unicodedata.normalize("NFC", repaired)
    lines = []
    boilerplate = ("skip to main content", "copyright", "all rights reserved", "privacy policy")
    for line in repaired.splitlines():
        compact = re.sub(r"\s+", " ", line).strip()
        if compact and not any(phrase in compact.lower() for phrase in boilerplate):
            lines.append(compact)
    return "\n".join(lines)


def approximate_token_count(text: str) -> int:
    """Give a stable multilingual token proxy for configurable experimental chunk sizes."""
    return len(re.findall(r"[\w\u0900-\u097F]+", text, flags=re.UNICODE))


def extract_faq_pairs(text: str) -> list[str]:
    """Keep FAQ questions attached to answers when explicit Q/A markers are present."""
    pattern = re.compile(
        r"(?:^|\n)\s*(?:Q(?:uestion)?|प्रश्न)\s*[:.-]?\s*(.+?)\n\s*"
        r"(?:A(?:nswer)?|उत्तर)\s*[:.-]?\s*(.+?)(?=(?:\n\s*(?:Q(?:uestion)?|प्रश्न)\s*[:.-]?)|\Z)",
        re.IGNORECASE | re.DOTALL,
    )
    marked_pairs = [f"Question: {q.strip()}\nAnswer: {a.strip()}" for q, a in pattern.findall(text)]
    if marked_pairs:
        return marked_pairs

    # Many FAQ pages use heading text rather than literal "Q:" / "A:" labels.
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    inferred_pairs = []
    for index, line in enumerate(lines):
        if not line.endswith("?"):
            continue
        answer_lines = []
        for following in lines[index + 1 :]:
            if following.endswith("?"):
                break
            answer_lines.append(following)
        if answer_lines:
            inferred_pairs.append(f"Question: {line}\nAnswer: {' '.join(answer_lines)}")
    return inferred_pairs


def make_splitter(chunk_size: int, overlap: int) -> RecursiveCharacterTextSplitter:
    """Make recursive, sentence-friendly chunks using our token proxy as length metric."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    return RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", "। ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=approximate_token_count,
    )


def chunk_record(record: dict[str, Any], splitter: RecursiveCharacterTextSplitter) -> list[dict[str, str]]:
    """Prefer semantic FAQ units, with recursive chunks as a resilient fallback."""
    text = clean_text(record["raw_text"])
    faq_units = extract_faq_pairs(text)
    units = faq_units if faq_units else splitter.split_text(text)
    chunks = []
    for unit in units:
        # A very long answer still needs splitting or it will dominate a retrieval result.
        pieces = [unit] if approximate_token_count(unit) <= splitter._chunk_size else splitter.split_text(unit)
        chunks.extend(piece for piece in pieces if piece.strip())
    return [
        {
            "chunk_id": f"{record['source']}-{record['language'][:2]}-{index:04d}",
            "scheme": record["source"],
            "language": record["language"],
            "text": chunk,
        }
        for index, chunk in enumerate(chunks, start=1)
    ]


def load_raw_records(path: Path) -> list[dict[str, Any]]:
    """Load the JSON array emitted by scrape.py and reject accidental schema changes."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Raw source file must be a JSON array.")
    required = {"source", "url", "language", "raw_text"}
    for record in records:
        if not required.issubset(record):
            raise ValueError(f"Raw record missing fields: {required - set(record)}")
    return records


def write_jsonl(rows: list[dict[str, str]], path: Path) -> None:
    """Write one chunk per line, making manual review and incremental tooling simple."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw sources and produce chunk JSONL.")
    parser.add_argument("--input", default="data/raw_sources.json")
    parser.add_argument("--output", default="data/chunks.jsonl")
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()
    splitter = make_splitter(args.chunk_size, args.overlap)
    chunks = [chunk for record in load_raw_records(Path(args.input)) for chunk in chunk_record(record, splitter)]
    write_jsonl(chunks, Path(args.output))
    print(f"Saved {len(chunks)} chunks to {args.output}")


if __name__ == "__main__":
    main()
