"""Retrieve labelled queries and report comparable per-language retrieval metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:  # Supports both `python src/benchmark.py` and `from src.benchmark import ...`.
    from .embed_and_index import MODEL_SPECS, encode_texts, load_model
    from .ground_truth import load_chunks, load_ground_truth
    from .query_set import load_queries
except ImportError:  # pragma: no cover - used only for direct script execution.
    from embed_and_index import MODEL_SPECS, encode_texts, load_model
    from ground_truth import load_chunks, load_ground_truth
    from query_set import load_queries


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Measure whether the user sees at least one accepted answer in the first k results."""
    return float(bool(set(retrieved_ids[:k]) & relevant_ids))


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Reward the rank of the first relevant result, using the retrieved top-10 list."""
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


def retrieve_ids(index: faiss.Index, chunk_ids: list[str], query_vector: np.ndarray, top_k: int = 10) -> list[str]:
    """Translate FAISS row positions back into stable corpus chunk IDs."""
    _, positions = index.search(query_vector.reshape(1, -1), top_k)
    return [chunk_ids[position] for position in positions[0] if position >= 0]


def evaluate_model(spec, queries: list[dict], labels: dict[str, set[str]], index_dir: Path, batch_size: int = 16) -> list[dict]:
    """Retrieve every labelled query once, then retain individual metric observations."""
    index = faiss.read_index(str(index_dir / f"{spec.key}.faiss"))
    import json
    chunk_ids = json.loads((index_dir / f"{spec.key}_chunk_ids.json").read_text(encoding="utf-8"))
    evaluation_queries = [query for query in queries if query["query_id"] in labels]
    model = load_model(spec)
    vectors = encode_texts(model, [query["text"] for query in evaluation_queries], spec, "query", batch_size)
    observations = []
    for query, vector in zip(evaluation_queries, vectors):
        retrieved = retrieve_ids(index, chunk_ids, vector, top_k=10)
        relevant = labels[query["query_id"]]
        observations.append(
            {
                "model": spec.key,
                "lang_type": query["lang_type"],
                "Recall@3": recall_at_k(retrieved, relevant, 3),
                "Recall@5": recall_at_k(retrieved, relevant, 5),
                "MRR": reciprocal_rank(retrieved, relevant),
            }
        )
    return observations


def make_results_table(observations: list[dict]) -> pd.DataFrame:
    """Average per-query measurements by model and query language, including aggregate."""
    frame = pd.DataFrame(observations)
    language_rows = frame.groupby(["model", "lang_type"], as_index=False)[["Recall@3", "Recall@5", "MRR"]].mean()
    aggregate = frame.groupby("model", as_index=False)[["Recall@3", "Recall@5", "MRR"]].mean()
    aggregate["lang_type"] = "aggregate"
    return pd.concat([language_rows, aggregate], ignore_index=True).sort_values(["lang_type", "model"])


def save_grouped_chart(results: pd.DataFrame, output_path: Path) -> None:
    """Plot Recall@5 by language: the clearest first chart for multilingual comparison."""
    plot_rows = results[results["lang_type"] != "aggregate"]
    if plot_rows.empty:
        raise ValueError("No labelled language-specific rows available for charting.")
    pivot = plot_rows.pivot(index="lang_type", columns="model", values="Recall@5")
    axis = pivot.plot(kind="bar", figsize=(9, 5), rot=0)
    axis.set_title("Recall@5 by query language")
    axis.set_xlabel("Query type")
    axis.set_ylabel("Recall@5")
    axis.set_ylim(0, 1)
    axis.legend(title="Model")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close()


def benchmark(chunks_path: str | Path, queries_path: str | Path, labels_path: str | Path, index_dir: str | Path = "artifacts/indexes", output_dir: str | Path = "artifacts/results", batch_size: int = 16) -> pd.DataFrame:
    """Run all requested model comparisons and save a Markdown table plus PNG chart."""
    chunks = load_chunks(chunks_path)
    queries = load_queries(queries_path)
    labels = load_ground_truth(labels_path, queries, chunks)
    if not labels:
        raise ValueError("Add manual relevance labels before benchmarking.")
    observations = [row for spec in MODEL_SPECS for row in evaluate_model(spec, queries, labels, Path(index_dir), batch_size)]
    results = make_results_table(observations)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "benchmark_results.md").write_text(results.to_markdown(index=False, floatfmt=".3f"), encoding="utf-8")
    save_grouped_chart(results, destination / "recall_at_5_by_language.png")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FAISS retrieval against manual labels.")
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--queries", default="data/query_examples.jsonl")
    parser.add_argument("--labels", default="data/ground_truth_examples.jsonl")
    parser.add_argument("--index-dir", default="artifacts/indexes")
    parser.add_argument("--output-dir", default="artifacts/results")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    results = benchmark(args.chunks, args.queries, args.labels, args.index_dir, args.output_dir, args.batch_size)
    print(results.to_markdown(index=False, floatfmt=".3f"))


if __name__ == "__main__":
    main()
