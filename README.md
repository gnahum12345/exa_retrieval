# Rapid Embedding Trials

This project contains a minimal scaffold to run embedding generation, indexing and evaluation for large collections (target: up to 1M documents + 1M queries) on a local GPU.

Files
- `runner.py` - generate embeddings for a list of text documents and store them efficiently (memmap + metadata).
- `indexer.py` - EmbeddingIndex: loads embeddings and performs nearest-neighbor search (exhaustive dot-product) and provides extension points for quantized indexes.
- `evaluate.py` - evaluate queries against the index, measures accuracy metrics and latencies.
- `requirements.txt` - python deps.

Design notes
- Memory: use numpy memmap to avoid loading all embeddings in RAM during generation.
- Search: start with exhaustive dot-product (fast with matrix multiply), later add quantized / FAISS support.

Quick start (macOS / zsh):

1. Create a virtualenv and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Generate embeddings:

```bash
python runner.py --input docs.txt --out-dir ./data --model all-MiniLM-L6-v2 --batch-size 1024
```

CSV corpora (e.g. `docs.csv` with `doc_id,title,body` columns) are also supported:

```bash
python runner.py --docs-csv docs.csv --out-dir ./data
```

3. Run evaluation (queries file or query embeddings):

```bash
python evaluate.py --queries queries.txt --data-dir ./data --top-k 10
```

To evaluate with CSV/TSV queries (auto-detected via filename) and optional scored ground-truth (`scoredocs.csv` with `query_id,doc_id,score`):

```bash
python evaluate.py --queries queries.csv --scoredocs-csv scoredocs.csv --data-dir ./data --top-k 10
```

4. (Optional) Build and search with binary quantized embeddings:

```bash
python indexer.py --data-dir ./data --build-binary
python evaluate.py --queries queries.csv --data-dir ./data --index-type binary
```
