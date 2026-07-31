# Week 1 design notes

## Data collection

The scraper saves the source URL and unmodified extracted text before cleaning. This makes the experiment auditable: a later cleaning change does not require downloading the source again. Government sites can block automated requests or change their HTML, so `scrape.py` also accepts a downloaded HTML/PDF file.

## Cleaning and chunks

FAQ answers are kept with their questions because the question supplies the context that makes an answer retrievable. Non-FAQ text uses overlapping recursive chunks: overlap protects facts that lie on a boundary, but too much overlap creates near-duplicate retrieval results. The token counter is deliberately an approximation; use one tokenizer consistently when comparing 256 and 512-token experiments.

## Evaluation labels

Ground truth is manual and can contain more than one relevant chunk. This is preferable to assuming the source's FAQ order is relevance. Keyword suggestions only speed up annotation; they must never be treated as labels.

## Embedding and retrieval

All vectors are L2-normalized and searched with inner product, which makes FAISS score cosine similarity. Query/document prompts are model-specific training conventions, not cosmetic text. Embedding cache keys include the model, chunk IDs, and text, so stale vectors are not silently reused after corpus edits.

## Metrics

Recall@k asks whether any manually relevant chunk appears in the first k results. MRR rewards placing the first relevant chunk high. Results are split by query language because one aggregate number can hide poor Hindi or code-mixed performance.
