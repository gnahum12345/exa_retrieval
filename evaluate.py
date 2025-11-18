#!/usr/bin/env python3
"""Evaluate queries against the embedding index.

Supports computing nearest neighbors (using Indexer) and simple metrics.
Metrics computed when ground-truth is provided as a tab-separated file: query_id\ttruth_doc_id
"""
import argparse
import json
import os
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from tqdm import tqdm

from indexer import EmbeddingIndex


def load_ground_truth(path: str) -> dict:
    # expected: query_id\ttruth_id per line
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


def compute_metrics(retrieved: List[List[Tuple[int, float]]], qids: List[str], gt: dict) -> dict:
    # compute precision@k, recall@k and accuracy@1
    total = len(qids)
    correct_at_1 = 0
    precisions = []
    recalls = []
    for i, qid in enumerate(qids):
        truths = gt.get(qid)
        if truths is None:
            continue
        # single truth id for now
        truth = str(truths)
        preds = [str(docid) for docid, _ in retrieved[i]]
        if len(preds) > 0 and preds[0] == truth:
            correct_at_1 += 1
        k = len(preds)
        prec = 1.0 * (1 if truth in preds else 0)
        rec = 1.0 * (1 if truth in preds else 0)
        precisions.append(prec)
        recalls.append(rec)

    metrics = {
        "accuracy_at_1": correct_at_1 / total if total > 0 else None,
        "mean_precision": float(np.mean(precisions)) if precisions else None,
        "mean_recall": float(np.mean(recalls)) if recalls else None,
    }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", required=True, help="one query per line (optionally 'qid\tquery')")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--gt", required=False, help="ground truth file: qid\tdocid")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    index = EmbeddingIndex(args.data_dir)
    # load queries
    q_texts = []
    qids = []
    with open(args.queries, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                qid, q = line.split("\t", 1)
            else:
                qid = str(len(qids))
                q = line
            qids.append(qid)
            q_texts.append(q)

    # embed queries using the same model metadata
    from sentence_transformers import SentenceTransformer

    model_name = index.meta.get("model", "all-MiniLM-L6-v2")
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)

    retrieved_all = []
    latencies = []
    e2e_t0 = time.time()
    for i in range(0, len(q_texts), args.batch_size):
        batch = q_texts[i:i + args.batch_size]
        t0 = time.time()
        q_embs = model.encode(batch, convert_to_numpy=True)
        encode_t = time.time() - t0

        # search
        t0s = time.time()
        res = index.search(q_embs, top_k=args.top_k)
        search_t = time.time() - t0s
        latencies.append({"encode": encode_t, "search": search_t, "batch_size": len(batch)})
        # res will be list of lists when batch input
        for r in res:
            retrieved_all.append(r)

    e2e = time.time() - e2e_t0

    gt = load_ground_truth(args.gt) if args.gt else {}
    metrics = compute_metrics(retrieved_all, qids, gt)
    out = {
        "metrics": metrics,
        "latencies": latencies,
        "e2e_seconds": e2e,
        "num_queries": len(q_texts),
        "top_k": args.top_k,
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
