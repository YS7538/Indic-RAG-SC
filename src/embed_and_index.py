"""Embed corpus chunks with explicit per-model retrieval conventions and FAISS indexes."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

try:  # Supports both direct script execution and the top-level package runner.
    from .ground_truth import load_chunks
except ImportError:  # pragma: no cover - used only for direct script execution.
    from ground_truth import load_chunks


@dataclass(frozen=True)
class ModelSpec:
    """Keep model-specific behaviour visible instead of scattering model-name checks."""

    key: str
    hub_name: str
    trust_remote_code: bool = False


MODEL_SPECS = (
    ModelSpec("bge_m3", "BAAI/bge-m3"),
    ModelSpec("multilingual_e5_large", "intfloat/multilingual-e5-large"),
    ModelSpec("jina_v3", "jinaai/jina-embeddings-v3", trust_remote_code=True),
)


def corpus_fingerprint(model: ModelSpec, chunks: list[dict]) -> str:
    """Identify exactly which model/text pairing a cached embedding array represents."""
    payload = {"model": model.hub_name, "chunks": [(row["chunk_id"], row["text"]) for row in chunks]}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_model(spec: ModelSpec) -> SentenceTransformer:
    """Load the encoder; Jina requires repository code for its task-aware interface."""
    return SentenceTransformer(spec.hub_name, trust_remote_code=spec.trust_remote_code)


def prepare_texts(texts: list[str], spec: ModelSpec, role: str) -> tuple[list[str], dict]:
    """Apply each model's documented query/document convention before encoding."""
    if spec.key == "multilingual_e5_large":
        # E5 was contrastively trained with these role prefixes; omitting them hurts retrieval.
        prefix = "query: " if role == "query" else "passage: "
        return [prefix + text for text in texts], {}
    if spec.key == "jina_v3":
        # Jina v3 selects retrieval adapters through task rather than a textual prefix.
        return texts, {"task": "retrieval.query" if role == "query" else "retrieval.passage"}
    # BGE-M3 supports dense retrieval directly; no mandatory prefix is needed for this benchmark.
    return texts, {}


def encode_texts(model: SentenceTransformer, texts: list[str], spec: ModelSpec, role: str, batch_size: int = 16) -> np.ndarray:
    """Encode and L2-normalize vectors so inner product is cosine similarity in FAISS."""
    prepared, extra = prepare_texts(texts, spec, role)
    vectors = model.encode(prepared, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, **extra)
    vectors = np.asarray(vectors, dtype=np.float32)
    # Without this, IndexFlatIP favours vector magnitude instead of angular semantic similarity.
    faiss.normalize_L2(vectors)
    return vectors


def embedding_paths(cache_dir: Path, spec: ModelSpec) -> tuple[Path, Path]:
    """Return paired array/metadata paths; metadata prevents unsafe cache reuse."""
    return cache_dir / f"{spec.key}.npy", cache_dir / f"{spec.key}.json"


def load_or_embed_chunks(chunks: list[dict], spec: ModelSpec, cache_dir: Path, batch_size: int = 16) -> np.ndarray:
    """Reuse compatible embeddings, otherwise calculate and describe a fresh cache entry."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    array_path, metadata_path = embedding_paths(cache_dir, spec)
    fingerprint = corpus_fingerprint(spec, chunks)
    if array_path.exists() and metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("fingerprint") == fingerprint:
            return np.load(array_path)
    vectors = encode_texts(load_model(spec), [chunk["text"] for chunk in chunks], spec, "passage", batch_size)
    np.save(array_path, vectors)
    metadata_path.write_text(json.dumps({"fingerprint": fingerprint, "chunk_ids": [c["chunk_id"] for c in chunks]}, indent=2), encoding="utf-8")
    return vectors


def build_and_save_index(vectors: np.ndarray, chunks: list[dict], spec: ModelSpec, index_dir: Path) -> Path:
    """Build an exact cosine-similarity index; exact search is appropriate for Week 1 scale."""
    index_dir.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    index_path = index_dir / f"{spec.key}.faiss"
    faiss.write_index(index, str(index_path))
    (index_dir / f"{spec.key}_chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks], indent=2), encoding="utf-8")
    return index_path


def build_all_indexes(chunks_path: str | Path, cache_dir: str | Path = "artifacts/embeddings", index_dir: str | Path = "artifacts/indexes", batch_size: int = 16) -> list[Path]:
    """Create one comparable index per requested model from the identical chunk corpus."""
    chunks = load_chunks(chunks_path)
    return [build_and_save_index(load_or_embed_chunks(chunks, spec, Path(cache_dir), batch_size), chunks, spec, Path(index_dir)) for spec in MODEL_SPECS]


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed chunks and build one FAISS index per model.")
    parser.add_argument("--chunks", default="data/chunks.jsonl")
    parser.add_argument("--cache-dir", default="artifacts/embeddings")
    parser.add_argument("--index-dir", default="artifacts/indexes")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    paths = build_all_indexes(args.chunks, args.cache_dir, args.index_dir, args.batch_size)
    print("Built indexes:", ", ".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
