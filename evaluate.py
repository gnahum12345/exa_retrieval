#!/usr/bin/env python3
"""Evaluate queries against the embedding index.

Supports computing nearest neighbors (using Indexer) and simple metrics.
Metrics computed when ground-truth is provided as a tab-separated file: query_id\ttruth_doc_id
"""
import argparse
import csv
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
        if limit is not None and limit > 0:
            sorted_items = sorted_items[:limit]
        final[qid] = [doc_id for doc_id, _ in sorted_items]
    return final


def compute_metrics(retrieved: dict, qids: List[str], gt: dict) -> dict:
    # compute precision@k, recall@k and accuracy@1
    total = len(qids)
    correct_at_1 = 0
    precisions = []
    recalls = []
    for i, qid in enumerate(qids):
        truths = gt.get(qid)
        if truths is None:
            continue
        if isinstance(truths, (list, tuple, set)):
            truth_list = [str(t) for t in truths]
        else:
            truth_list = [str(truths)]
        truth_set = set(truth_list)
        preds = [str(docid) for docid, _ in retrieved.get(qid, [])]
        if len(preds) > 0 and preds[0] in truth_set:
            correct_at_1 += 1
        overlap = truth_set.intersection(preds)
        prec = 1.0 if overlap else 0.0
        rec = 1.0 if overlap else 0.0
        precisions.append(prec)
        recalls.append(rec)

    metrics = {
        "accuracy_at_1": correct_at_1 / total if total > 0 else None,
        "mean_precision": float(np.mean(precisions)) if precisions else None,
        "mean_recall": float(np.mean(recalls)) if recalls else None,
    }
    return metrics


def load_queries_from_file(path: str) -> Tuple[List[str], List[str]]:
    suffix = Path(path).suffix.lower()
    if suffix == ".csv":
        return _load_queries_structured(path, delimiter=",")
    if suffix == ".tsv":
        try:
            return _load_queries_structured(path, delimiter="\t")
        except SystemExit:
            pass  # fall back to plain TSV lines
    return _load_queries_lines(path)


def _load_queries_structured(path: str, delimiter: str) -> Tuple[List[str], List[str]]:
    qids: List[str] = []
    q_texts: List[str] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames or "query_id" not in reader.fieldnames or "text" not in reader.fieldnames:
            raise SystemExit(f"Structured query file {path} must contain 'query_id' and 'text' columns")
        for row in reader:
            qid = row.get("query_id")
            text = row.get("text")
            if not qid or not text:
                continue
            qids.append(str(qid))
            q_texts.append(text)
    return qids, q_texts


def _load_queries_lines(path: str) -> Tuple[List[str], List[str]]:
    qids: List[str] = []
    q_texts: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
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
    return qids, q_texts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", required=True,
                        help="queries file (.csv requires columns query_id,text; .tsv/plain treated as 'qid\\tquery' or one per line)")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--gt", required=False, help="ground truth file: qid\tdocid")
    parser.add_argument("--scoredocs-csv", help="CSV with query_id,doc_id,score; highest score acts as ground truth", default=None)
    parser.add_argument("--scoredocs-limit", type=int, default=1,
                        help="When using --scoredocs-csv, number of top scored docs per query to treat as relevant (default: 1)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--index-type", choices=["standard", "binary"], default="standard",
                        help="Index backend to use for search (default: standard)")
    args = parser.parse_args()

    index = EmbeddingIndex(args.data_dir, index_type=args.index_type)
    qids, q_texts = load_queries_from_file(args.queries)

    # embed queries using the same model metadata
    from sentence_transformers import SentenceTransformer

    model_name = index.meta.get("model", "sentence-transformers/msmarco-distilbert-dot-v5")
    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)

    retrieved_all = {}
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
        # map results to query ids in this batch
        for offset, r in enumerate(res):
            qid = qids[i + offset]
            retrieved_all[qid] = r

    e2e = time.time() - e2e_t0

    gt = {}
    if args.gt:
        gt.update(load_ground_truth(args.gt))
    if args.scoredocs_csv:
        gt.update(load_scoredocs_truth(args.scoredocs_csv, limit=args.scoredocs_limit))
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
