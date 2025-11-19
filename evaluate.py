#!/usr/bin/env python3
"""
Evaluate queries against an embedding index.

Supports:
- Computing metrics (accuracy@1, precision, recall)
- Running nearest-neighbor retrieval against dense or binary index
- Saving query embeddings (query_embeddings.dat, query_ids.txt, query_meta.json, query_index_mapping.json)
- Loading previously-saved query embeddings for search-only evaluation

This version fixes:
- Doc index → doc_id mapping for correct metrics
- Loadable query embedding paths
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

from indexer import EmbeddingIndex


# -------------------------------------------------------------------------
# Ground truth loaders
# -------------------------------------------------------------------------


def load_ground_truth(path: str) -> dict:
    gt = {}
    if not path:
        return gt
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                qid, did = parts[0], parts[1]
                gt[qid] = did
    return gt


def load_scoredocs_truth(path: str, limit: int | None = None) -> dict:
    if not path:
        return {}
    truth = {}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qid = row.get("query_id")
            doc_id = row.get("doc_id")
            if not qid or not doc_id:
                continue
            score_val = row.get("score")
            try:
                score = float(score_val) if score_val is not None else 0.0
            except ValueError:
                score = 0.0
            truth.setdefault(qid, []).append((doc_id, score))

    final = {}
    for qid, items in truth.items():
        sorted_items = sorted(items, key=lambda x: x[1], reverse=True)
        if limit is not None:
            sorted_items = sorted_items[:limit]
        final[qid] = [doc_id for doc_id, _ in sorted_items]
    return final


# -------------------------------------------------------------------------
# Metrics
# -------------------------------------------------------------------------


def compute_metrics(retrieved: dict, qids: List[str], gt: dict) -> dict:
    total = len(qids)
    correct_at_1 = 0
    precisions, recalls = [], []

    for qid in qids:
        truths = gt.get(qid)
        if truths is None:
            continue

        truth_list = truths if isinstance(truths, (list, tuple)) else [truths]
        truth_set = set(map(str, truth_list))

        preds = [str(docid) for docid, _ in retrieved.get(qid, [])]

        if preds and preds[0] in truth_set:
            correct_at_1 += 1

        overlap = truth_set.intersection(preds)
        precisions.append(1.0 if overlap else 0.0)
        recalls.append(1.0 if overlap else 0.0)

    return {
        "accuracy_at_1": correct_at_1 / total if total > 0 else None,
        "mean_precision": float(np.mean(precisions)) if precisions else None,
        "mean_recall": float(np.mean(recalls)) if recalls else None,
    }


# -------------------------------------------------------------------------
# Query file loaders
# -------------------------------------------------------------------------


def load_queries_from_file(path: str) -> Tuple[List[str], List[str]]:
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return _load_queries_structured(path, delimiter=",")
    if suffix == ".tsv":
        try:
            return _load_queries_structured(path, delimiter="\t")
        except SystemExit:
            pass
    return _load_queries_lines(path)


def _load_queries_structured(path: str, delimiter: str) -> Tuple[List[str], List[str]]:
    qids, q_texts = [], []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if "query_id" not in reader.fieldnames or "text" not in reader.fieldnames:
            raise SystemExit(f"{path} must contain columns query_id,text")
        for row in reader:
            qid = row.get("query_id")
            text = row.get("text")
            if qid and text:
                qids.append(str(qid))
                q_texts.append(text)
    return qids, q_texts


def _load_queries_lines(path: str) -> Tuple[List[str], List[str]]:
    qids, q_texts = [], []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                qid, q = line.split("\t", 1)
            else:
                qid, q = str(len(qids)), line
            qids.append(qid)
            q_texts.append(q)
    return qids, q_texts


# -------------------------------------------------------------------------
# Load saved query embeddings
# -------------------------------------------------------------------------


def load_saved_query_embeddings(data_dir: str):
    data_dir = Path(data_dir)
    emb_path = data_dir / "query_embeddings.dat"
    meta_path = data_dir / "query_meta.json"
    ids_path = data_dir / "query_ids.txt"

    if not emb_path.exists() or not meta_path.exists() or not ids_path.exists():
        raise FileNotFoundError(
            "Missing one or more saved query files: "
            "query_embeddings.dat, query_meta.json, query_ids.txt"
        )

    with open(meta_path, "r") as f:
        meta = json.load(f)

    shape = tuple(meta["shape"])
    dtype = meta.get("dtype", "float32")

    q_embs = np.memmap(str(emb_path), dtype=dtype, mode="r", shape=shape)

    with open(ids_path, "r") as f:
        qids = [line.strip() for line in f]

    return qids, q_embs


# -------------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", help="Query file if not loading embeddings.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--gt", required=False)
    parser.add_argument("--scoredocs-csv")
    parser.add_argument("--scoredocs-limit", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--index-type", choices=["standard", "binary"], default="standard"
    )
    parser.add_argument("--save-query-embeddings", action="store_true")
    parser.add_argument(
        "--load-query-embeddings",
        action="store_true",
        help="Use previously saved query embeddings instead of recomputing.",
    )
    args = parser.parse_args()

    index = EmbeddingIndex(args.data_dir, index_type=args.index_type)

    # ---------------------------------------------------------------------
    # Load OR encode query embeddings
    # ---------------------------------------------------------------------
    if args.load_query_embeddings:
        print("Loading saved query embeddings...")
        qids, q_embs_all = load_saved_query_embeddings(args.data_dir)
    else:
        if not args.queries:
            raise SystemExit(
                "Must provide --queries if not using --load-query-embeddings"
            )

        qids, q_texts = load_queries_from_file(args.queries)

        from sentence_transformers import SentenceTransformer
        import torch

        model_name = index.meta.get(
            "model", "sentence-transformers/msmarco-distilbert-dot-v5"
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(model_name, device=device)

        # If saving embeddings, allocate memmap
        if args.save_query_embeddings:
            test_vec = model.encode(["probe"], convert_to_numpy=True)
            qD = test_vec.shape[1]

            qemb_path = Path(args.data_dir) / "query_embeddings.dat"
            qid_path = Path(args.data_dir) / "query_ids.txt"
            qmeta_path = Path(args.data_dir) / "query_meta.json"
            qmap_path = Path(args.data_dir) / "query_index_mapping.json"

            qemb = np.memmap(
                qemb_path, dtype="float32", mode="w+", shape=(len(qids), qD)
            )
            query_map = {}

        q_embs_all = []  # for batching

    # ---------------------------------------------------------------------
    # Retrieval loop
    # ---------------------------------------------------------------------
    retrieved_all = {}
    latencies = []
    e2e_t0 = time.time()

    if args.load_query_embeddings:
        # ---------------------------------------------------------
        #   SEARCH ONLY — no embedding needed
        # ---------------------------------------------------------
        for i in range(0, len(qids), args.batch_size):
            batch_embs = q_embs_all[i : i + args.batch_size]
            ids_batch = qids[i : i + args.batch_size]

            t = time.time()
            results = index.search(batch_embs, top_k=args.top_k)
            search_t = time.time() - t

            latencies.append(
                {"encode": 0.0, "search": search_t, "batch_size": len(batch_embs)}
            )

            # map doc_index → doc_id (FIX)
            for offset, r in enumerate(results):
                qid = ids_batch[offset]
                retrieved_all[qid] = [(index.ids[idx], score) for idx, score in r]

    else:
        # ---------------------------------------------------------
        #   ENCODE + SEARCH
        # ---------------------------------------------------------
        row_cursor = 0

        for i in range(0, len(q_texts), args.batch_size):
            batch = q_texts[i : i + args.batch_size]
            ids_batch = qids[i : i + args.batch_size]

            # embedding step
            t0 = time.time()
            q_embs = model.encode(batch, convert_to_numpy=True)
            encode_t = time.time() - t0

            # save embeddings
            if args.save_query_embeddings:
                qemb[row_cursor : row_cursor + len(batch)] = q_embs
                for j, qid in enumerate(ids_batch):
                    query_map[qid] = row_cursor + j
                row_cursor += len(batch)

            # search step
            t1 = time.time()
            results = index.search(q_embs, top_k=args.top_k)
            search_t = time.time() - t1
            latencies.append(
                {"encode": encode_t, "search": search_t, "batch_size": len(batch)}
            )

            for offset, r in enumerate(results):
                qid = ids_batch[offset]
                retrieved_all[qid] = [(index.ids[idx], score) for idx, score in r]

        # finalize saving
        if args.save_query_embeddings:
            qemb.flush()

            with open(qid_path, "w") as f:
                for qid in qids:
                    f.write(qid + "\n")

            with open(qmeta_path, "w") as f:
                json.dump(
                    {
                        "model": model_name,
                        "shape": [len(qids), qD],
                        "dtype": "float32",
                        "file": qemb_path.name,
                    },
                    f,
                    indent=2,
                )

            with open(qmap_path, "w") as f:
                json.dump(query_map, f, indent=2)

    # ---------------------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------------------
    e2e = time.time() - e2e_t0

    gt = {}
    if args.gt:
        gt.update(load_ground_truth(args.gt))
    if args.scoredocs_csv:
        gt.update(load_scoredocs_truth(args.scoredocs_csv, limit=args.scoredocs_limit))

    metrics = compute_metrics(retrieved_all, qids, gt)

    print(
        json.dumps(
            {
                "metrics": metrics,
                "latencies": latencies,
                "e2e_seconds": e2e,
                "num_queries": len(qids),
                "top_k": args.top_k,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
