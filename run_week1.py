"""Run the Week 1 data-to-benchmark workflow with visible progress messages."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.benchmark import benchmark
from src.clean_and_chunk import load_raw_records, make_splitter, chunk_record, write_jsonl
from src.embed_and_index import build_all_indexes
from src.scrape import DEFAULT_SOURCES, collect_source, write_raw_records


def collect_raw(raw_path: Path, use_existing: bool, local_sources: dict[str, str]) -> None:
    """Use a saved source when supplied; otherwise collect the two default official pages."""
    if use_existing:
        load_raw_records(raw_path)
        print(f"  Reusing existing raw data: {raw_path}")
        return
    records = []
    if not local_sources:
        records = [collect_source(scheme, url) for scheme, url in DEFAULT_SOURCES.items()]
    records.extend(collect_source(scheme, path, is_local=True) for scheme, path in local_sources.items())
    write_raw_records(records, raw_path)
    print(f"  Saved {len(records)} raw source record(s): {raw_path}")


def parse_local(values: list[str]) -> dict[str, str]:
    """Parse optional scheme=local-file inputs without adding a configuration framework."""
    parsed = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected scheme=path, got: {value}")
        scheme, path = value.split("=", 1)
        parsed[scheme] = path
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete Week 1 IndicRAG benchmark.")
    parser.add_argument("--raw", default="data/raw_sources.json")
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--queries", default="data/query_examples.jsonl")
    parser.add_argument("--labels", default="data/ground_truth_examples.jsonl")
    parser.add_argument("--local", action="append", default=[], help="scheme=HTML_or_PDF_path; repeatable")
    parser.add_argument("--reuse-raw", action="store_true", help="Skip downloading and use --raw as-is.")
    parser.add_argument("--chunk-size", type=int, default=450)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    raw_path, chunks_path = Path(args.raw), Path(args.chunks)
    print("[1/4] Collecting source text")
    collect_raw(raw_path, args.reuse_raw, parse_local(args.local))
    print("[2/4] Cleaning and chunking")
    splitter = make_splitter(args.chunk_size, args.overlap)
    chunks = [chunk for record in load_raw_records(raw_path) for chunk in chunk_record(record, splitter)]
    write_jsonl(chunks, chunks_path)
    print(f"  Saved {len(chunks)} chunks: {chunks_path}")
    print("[3/4] Embedding chunks and building FAISS indexes")
    build_all_indexes(chunks_path, batch_size=args.batch_size)
    print("[4/4] Benchmarking labelled queries")
    results = benchmark(chunks_path, args.queries, args.labels, batch_size=args.batch_size)
    print(results.to_markdown(index=False, floatfmt=".3f"))
    print("Finished. See artifacts/results for the Markdown table and chart.")


if __name__ == "__main__":
    main()
