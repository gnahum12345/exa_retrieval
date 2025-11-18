#!/usr/bin/env python3
"""Generate embeddings for a list of text documents and save them to a memmap.

Expected usage: runner.py --input docs.txt --out-dir ./data --model all-MiniLM-L6-v2 --batch-size 1024

The script writes:
- embeddings.dat (numpy memmap, float32, shape=(N, D))
- ids.txt (one id per line matching the order)
- meta.json (json with shape and model info)
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm


def stream_lines(path):
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            yield i, line.rstrip("\n")


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input", help="one document per line file")
    group.add_argument("--file-list", help="file containing one path per line; each file is a document")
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
    if args.file_list:
        with open(args.file_list, "r", encoding="utf-8") as f:
            file_paths = [line.strip() for line in f if line.strip()]
        total = len(file_paths)
        print(f"Found {total} document files")
        probe_paths = file_paths[:4]
        probe = []
        for p in probe_paths:
            with open(p, "r", encoding="utf-8") as pf:
                probe.append(pf.read().strip())
    else:
        print("Counting documents...")
        with open(args.input, "r", encoding="utf-8") as f:
            total = sum(1 for _ in f)
        print(f"Found {total} documents")
        print("Probing to get embedding dimension...")
        probe = []
        with open(args.input, "r", encoding="utf-8") as f:
            for _ in range(4):
                l = f.readline()
                if not l:
                    break
                probe.append(l.strip())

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
    batch = []
    idxs = []
    written = 0
    pbar = tqdm(total=total)
    if args.file_list:
        # iterate files
        for i, p in enumerate(file_paths):
            with open(p, "r", encoding="utf-8") as pf:
                text = pf.read().strip()
            batch.append(text)
            idxs.append(i)
            if len(batch) >= args.batch_size:
                embs = model.encode(batch, convert_to_numpy=True)
                mmap[idxs[0]:idxs[-1] + 1, :] = embs
                for j, path in zip(idxs, file_paths[idxs[0]:idxs[-1] + 1]):
                    ids_f.write(os.path.basename(path) + "\n")
                written += len(batch)
                pbar.update(len(batch))
                batch = []
                idxs = []

        if batch:
            embs = model.encode(batch, convert_to_numpy=True)
            mmap[idxs[0]:idxs[-1] + 1, :] = embs
            for j, path in zip(idxs, file_paths[idxs[0]:idxs[-1] + 1]):
                ids_f.write(os.path.basename(path) + "\n")
            written += len(batch)
            pbar.update(len(batch))
    else:
        with open(args.input, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                text = line.rstrip("\n")
                batch.append(text)
                idxs.append(i)
                if len(batch) >= args.batch_size:
                    embs = model.encode(batch, convert_to_numpy=True)
                    mmap[idxs[0]:idxs[-1] + 1, :] = embs
                    for j in idxs:
                        ids_f.write(str(j) + "\n")
                    written += len(batch)
                    pbar.update(len(batch))
                    batch = []
                    idxs = []

            if batch:
                embs = model.encode(batch, convert_to_numpy=True)
                mmap[idxs[0]:idxs[-1] + 1, :] = embs
                for j in idxs:
                    ids_f.write(str(j) + "\n")
                written += len(batch)
                pbar.update(len(batch))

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
