#!/usr/bin/env python3
"""Generate embeddings for a list of text documents and save them to a memmap.

Expected usage: runner.py --input docs.txt --out-dir ./data --model all-MiniLM-L6-v2 --batch-size 1024

The script writes:
- embeddings.dat (numpy memmap, float32, shape=(N, D))
- ids.txt (one id per line matching the order)
- meta.json (json with shape and model info)
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Callable, Iterator, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


DocIter = Iterator[Tuple[str, str]]
DocIterFactory = Callable[[], DocIter]


def _build_line_source(path: str) -> Tuple[int, List[str], DocIterFactory, dict]:
    print("Counting documents...")
    with open(path, "r", encoding="utf-8") as f:
        total = sum(1 for _ in f)
    print(f"Found {total} documents")
    print("Probing to get embedding dimension...")
    probe: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for _ in range(4):
            line = f.readline()
            if not line:
                break
            probe.append(line.strip())

    def iterator() -> DocIter:
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                yield line.rstrip("\n"), str(i)

    return total, probe, iterator, {"source_type": "line_file", "source_path": path}


def _build_file_list_source(list_path: str) -> Tuple[int, List[str], DocIterFactory, dict]:
    with open(list_path, "r", encoding="utf-8") as f:
        file_paths = [line.strip() for line in f if line.strip()]
    total = len(file_paths)
    print(f"Found {total} document files")
    probe: List[str] = []
    for p in file_paths[:4]:
        with open(p, "r", encoding="utf-8") as pf:
            probe.append(pf.read().strip())

    def iterator() -> DocIter:
        for path in file_paths:
            with open(path, "r", encoding="utf-8") as pf:
                text = pf.read().strip()
            yield text, os.path.basename(path)

    return total, probe, iterator, {"source_type": "file_list", "source_path": list_path}


def _build_docs_csv_source(path: str) -> Tuple[int, List[str], DocIterFactory, dict]:
    print(f"Reading docs CSV from {path}")
    total = 0
    probe: List[str] = []
    field_meta = {}

    def row_to_text(row: dict) -> Tuple[str, str]:
        doc_id = row.get("doc_id") or row.get("id")
        if doc_id is None:
            raise SystemExit("docs CSV must contain a 'doc_id' column")
        title = (row.get("title") or "").strip()
        body = (row.get("body") or row.get("text") or "").strip()
        text = " ".join(part for part in [title, body] if part).strip()
        return str(doc_id), text

    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames:
            field_meta["columns"] = reader.fieldnames
        for row in reader:
            doc_id, text = row_to_text(row)
            total += 1
            if len(probe) < 4:
                probe.append(text)

    if total == 0:
        raise SystemExit(f"No rows found in docs CSV {path}")

    def iterator() -> DocIter:
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                doc_id, text = row_to_text(row)
                yield text, doc_id

    meta = {"source_type": "docs_csv", "source_path": path}
    meta.update(field_meta)
    return total, probe, iterator, meta


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="one document per line file")
    group.add_argument("--file-list", help="file containing one path per line; each file is a document")
    group.add_argument("--docs-csv", help="CSV with document columns (doc_id, title, body/text)")
    parser.add_argument("--out-dir", required=True, help="directory to write embeddings and metadata")
    parser.add_argument("--model", default="sentence-transformers/msmarco-distilbert-dot-v5")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--preload", choices=["none", "numpy", "torch"], default="none",
                        help="optionally preload index after writing (numpy or torch)")
    args = parser.parse_args()

    ensure_dir(args.out_dir)
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model = SentenceTransformer(args.model, device=device)

    # First pass: count documents and probe to determine embedding dim
    if args.docs_csv:
        total, probe, iter_factory, source_meta = _build_docs_csv_source(args.docs_csv)
    elif args.file_list:
        total, probe, iter_factory, source_meta = _build_file_list_source(args.file_list)
    else:
        total, probe, iter_factory, source_meta = _build_line_source(args.input)

    if len(probe) == 0:
        raise SystemExit("Empty input file(s)")

    emb0 = model.encode(probe, convert_to_numpy=True)
    D = emb0.shape[1]

    emb_path = os.path.join(args.out_dir, "embeddings.dat")
    ids_path = os.path.join(args.out_dir, "ids.txt")
    meta_path = os.path.join(args.out_dir, "meta.json")

    print(f"Embedding dim: {D}; creating memmap at {emb_path}")
    mmap = np.memmap(emb_path, dtype=args.dtype, mode="w+", shape=(total, D))

    # write ids
    ids_f = open(ids_path, "w", encoding="utf-8")

    t0 = time.time()
    written = 0
    pbar = tqdm(total=total)
    batch_texts: List[str] = []
    batch_ids: List[str] = []
    for text, doc_id in iter_factory():
        batch_texts.append(text)
        batch_ids.append(doc_id)
        if len(batch_texts) >= args.batch_size:
            embs = model.encode(batch_texts, convert_to_numpy=True)
            start = written
            end = written + len(batch_texts)
            mmap[start:end, :] = embs
            for docid in batch_ids:
                ids_f.write(str(docid) + "\n")
            written += len(batch_texts)
            pbar.update(len(batch_texts))
            batch_texts = []
            batch_ids = []

    if batch_texts:
        embs = model.encode(batch_texts, convert_to_numpy=True)
        start = written
        end = written + len(batch_texts)
        mmap[start:end, :] = embs
        for docid in batch_ids:
            ids_f.write(str(docid) + "\n")
        written += len(batch_texts)
        pbar.update(len(batch_texts))

    if written != total:
        raise SystemExit(f"Wrote {written} docs but expected {total}. Check input preprocessing.")

    pbar.close()
    ids_f.close()
    # flush memmap
    mmap.flush()

    meta = {
        "num": total,
        "dim": D,
        "dtype": args.dtype,
        "model": args.model,
        "time_seconds": time.time() - t0,
    }
    meta.update(source_meta)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Done. Wrote metadata:", meta)

    # optionally preload into index
    if args.preload != "none":
        try:
            from indexer import EmbeddingIndex

            idx = EmbeddingIndex(args.out_dir)
            if args.preload == "numpy":
                print("Preloading embeddings into numpy RAM cache...")
                idx.preload_numpy()
            elif args.preload == "torch":
                print("Preloading embeddings into torch tensor (device=%s)..." % device)
                idx.preload_torch(device=device)
            print("Preload complete")
        except Exception as e:
            print("Preload failed:", e)


if __name__ == "__main__":
    main()
