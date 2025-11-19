#!/usr/bin/env python3
"""
GPU-optimized evaluator with output_dir support.

Features:
---------
✓ Saves query embeddings into output_dir
✓ Saves retrieval results, metrics, latencies into output_dir
✓ GPU-first retrieval via EmbeddingIndex
✓ CPU fallback
✓ Fully batch-safe
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from indexer import EmbeddingIndex


# ---------------- GT loaders ----------------
def load_ground_truth(path: str):
    if not path:
        return {}
    gt = {}
    with open(path, "r") as f:
        for line in f:
            qid, did = line.strip().split("\t")[:2]
            gt[qid] = did
    return gt


def load_scoredocs_truth(path: str, limit: int | None = None):
    if not path:
        return {}
    truth = {}
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            qid, doc_id = row.get("query_id"), row.get("doc_id")
            if qid and doc_id:
                score = float(row.get("score") or 0.0)
                truth.setdefault(qid, []).append((doc_id, score))

    out = {}
    for qid, items in truth.items():
        items = sorted(items, key=lambda x: x[1], reverse=True)
        if limit:
            items = items[:limit]
        out[qid] = [d for d, s in items]
    return out


# ---------------- metrics ----------------
def compute_metrics(retrieved, qids, gt):
    total = len(qids)
    correct = 0
    precisions, recalls = [], []

    for qid in qids:
        truth = gt.get(qid)
        if truth is None:
            continue

        truths = {truth} if isinstance(truth, str) else set(truth)
        preds = [doc for doc, _ in retrieved.get(qid, [])]

        if preds and preds[0] in truths:
            correct += 1
        hit = any(p in truths for p in preds)
        precisions.append(1.0 if hit else 0.0)
        recalls.append(1.0 if hit else 0.0)

    return {
        "accuracy_at_1": correct / total if total else None,
        "mean_precision": float(np.mean(precisions)) if precisions else None,
        "mean_recall": float(np.mean(recalls)) if recalls else None,
    }


# ---------------- query loaders ----------------
def load_queries(path: str):
    suffix = Path(path).suffix.lower()
    if suffix in (".csv", ".tsv"):
        with open(path, "r") as f:
            r = csv.DictReader(f, delimiter="," if suffix == ".csv" else "\t")
            if "query_id" not in r.fieldnames or "text" not in r.fieldnames:
                raise SystemExit(f"{path} must contain query_id,text")
            qids, texts = [], []
            for row in r:
                qid, text = row.get("query_id"), row.get("text")
                if qid and text:
                    qids.append(qid)
                    texts.append(text)
        return qids, texts

    # else line-based format
    qids, texts = [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if "\t" in line:
                qid, q = line.split("\t", 1)
            else:
                qid, q = str(len(qids)), line
            qids.append(qid)
            texts.append(q)
    return qids, texts


# ---------------- saved embeddings ----------------
def load_saved_query_embeddings(dir: str):
    d = Path(dir)
    emb_path = d / "query_embeddings.dat"
    meta_path = d / "query_meta.json"
    ids_path = d / "query_ids.txt"

    if not emb_path.exists() or not meta_path.exists() or not ids_path.exists():
        raise FileNotFoundError("Saved query embedding files missing.")

    with open(meta_path, "r") as f:
        meta = json.load(f)

    shape = tuple(meta["shape"])
    dtype = meta.get("dtype", "float32")
    Q = np.memmap(str(emb_path), dtype=dtype, mode="r", shape=shape)

    with open(ids_path, "r") as f:
        ids = [line.strip() for line in f]

    return ids, Q


def run_training_pass(
    train_dir: str,
    q_embs: np.ndarray,
    qids: List[str],
    batch_size: int,
    top_k: int,
):
    """Run retrieval against the training directory and collect scored docs."""
    train_index = EmbeddingIndex(train_dir, index_type="standard")
    retrieved = {}
    ordered_hits: List[List[tuple]] = []

    for i in range(0, len(qids), batch_size):
        batch = q_embs[i : i + batch_size]
        ids_batch = qids[i : i + batch_size]
        results = train_index.search(batch, top_k=top_k)
        for qid, hits in zip(ids_batch, results):
            retrieved[qid] = hits
            ordered_hits.append(hits)

    return retrieved, ordered_hits


# ---------------- evaluator main ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queries")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--train-dir", default=None,
                   help="Optional directory to run training queries for RabitQ")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--gt")
    p.add_argument("--scoredocs-csv")
    p.add_argument("--scoredocs-limit", type=int, default=-1)
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=5120)
    p.add_argument("--index-type", choices=["standard", "binary", "rabitq"], default="standard")
    p.add_argument("--train-top-k", type=int, default=50,
                   help="Top-K to store for --train-dir scored docs")
    p.add_argument("--save-query-embeddings", action="store_true")
    p.add_argument("--load-query-embeddings", action="store_true")
    args = p.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    index = EmbeddingIndex(args.data_dir, index_type=args.index_type)
    if args.index_type == "binary": 
        index.build_binary_index(
            use_gpu=torch.cuda.is_available(), 
            gpu_batch_size=500_000, 
            overwrite=False, 
        )
    # -------------------------------------------------------
    # Load or encode queries
    # -------------------------------------------------------
    if args.load_query_embeddings:
        qids, q_embs = load_saved_query_embeddings(args.output_dir)

    else:
        if not args.queries:
            raise SystemExit("Need --queries unless using --load-query-embeddings")

        qids, qtexts = load_queries(args.queries)

        from sentence_transformers import SentenceTransformer

        model_name = index.meta.get("model", "sentence-transformers/msmarco-distilbert-dot-v5")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = SentenceTransformer(model_name, device=device)

        # Prepare for saving embeddings
        if args.save_query_embeddings:
            probe = model.encode(["probe"], convert_to_numpy=True)
            dim = probe.shape[1]

            qemb_path = outdir / "query_embeddings.dat"
            qids_path = outdir / "query_ids.txt"
            qmeta_path = outdir / "query_meta.json"

            mmap = np.memmap(qemb_path, dtype="float32", mode="w+", shape=(len(qids), dim))
            row = 0

        batches = []
        for i in range(0, len(qtexts), args.batch_size):
            batch = qtexts[i : i + args.batch_size]

            emb = model.encode(batch, convert_to_numpy=True)
            batches.append(emb)

            if args.save_query_embeddings:
                mmap[row : row + len(batch)] = emb
                row += len(batch)

        if args.save_query_embeddings:
            mmap.flush()
            with open(qids_path, "w") as f:
                for q in qids:
                    f.write(q + "\n")

            with open(qmeta_path, "w") as f:
                json.dump(
                    {"model": model_name, "shape": [len(qids), dim], "dtype": "float32"},
                    f,
                    indent=2,
                )

        q_embs = np.vstack(batches)

    # -------------------------------------------------------
    # Optional training pass for RaBitQ scoreddocs
    # -------------------------------------------------------
    if args.train_dir and args.index_type == "rabitq":
        train_retrieved, _ = run_training_pass(
            args.train_dir,
            q_embs,
            qids,
            args.batch_size,
            max(args.train_top_k, args.top_k),
        )

        # Save scored docs for RabitQ training
        train_json_path = outdir / "train_scoreddocs.json"
        with open(train_json_path, "w") as f:
            json.dump(train_retrieved, f, indent=2)

        train_csv_path = outdir / "train_scoreddocs.csv"
        with open(train_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["query_id", "doc_id", "score"])
            for qid in qids:
                hits = train_retrieved.get(qid, [])
                for doc_id, score in hits:
                    writer.writerow([qid, doc_id, score])

        print(f"Saved training scored docs to {train_json_path} and {train_csv_path}")

    # -------------------------------------------------------
    # Retrieval step
    # -------------------------------------------------------
    retrieved = {}
    latencies = []
    e2e_t0 = time.time()

    for i in range(0, len(qids), args.batch_size):
        batch = q_embs[i : i + args.batch_size]
        ids_batch = qids[i : i + args.batch_size]

        t0 = time.time()
        results = index.search(batch, top_k=args.top_k)
        t1 = time.time()

        latencies.append({"batch_size": len(batch), "search_seconds": t1 - t0})

        for qid, res in zip(ids_batch, results):
            # res is already (doc_id, score)
            retrieved[qid] = res

    # -------------------------------------------------------
    # Compute metrics
    # -------------------------------------------------------
    gt = {}
    if args.gt:
        gt.update(load_ground_truth(args.gt))
    if args.scoredocs_csv:
        gt.update(load_scoredocs_truth(args.scoredocs_csv, args.scoredocs_limit))

    metrics = compute_metrics(retrieved, qids, gt)
    e2e = time.time() - e2e_t0

    # -------------------------------------------------------
    # Save output files
    # -------------------------------------------------------
    # 1. retrieval results
    with open(outdir / "retrieval_results.json", "w") as f:
        json.dump(retrieved, f, indent=2)

    # 2. metrics
    with open(outdir / "metrics.json", "w") as f:
        json.dump(
            {
                "metrics": metrics,
                "e2e_seconds": e2e,
                "num_queries": len(qids),
                "top_k": args.top_k,
            },
            f,
            indent=2,
        )

    # 3. latencies
    with open(outdir / "latencies.json", "w") as f:
        json.dump(latencies, f, indent=2)

    print("Done. Results written to:", str(outdir))


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
GPU-optimized evaluator with RaBitQ training support.

Features:
---------
✓ Train RaBitQ using --train-dir with queries.csv and scoreddocs.csv
✓ Saves query embeddings into output_dir
✓ Saves retrieval results, metrics, latencies into output_dir
✓ GPU-first retrieval via EmbeddingIndex
✓ CPU fallback
✓ Fully batch-safe
"""

import argparse
import csv
import json
import time
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from indexer_v3 import EmbeddingIndex, QuantizationConfig


# ---------------- GT loaders ----------------
def load_ground_truth(path: str):
    if not path:
        return {}
    gt = {}
    with open(path, "r") as f:
        for line in f:
            qid, did = line.strip().split("\t")[:2]
            gt[qid] = did
    return gt


def load_scoredocs_truth(path: str, limit: int | None = None):
    if not path:
        return {}
    truth = {}
    with open(path, "r") as f:
        r = csv.DictReader(f)
        for row in r:
            qid, doc_id = row.get("query_id"), row.get("doc_id")
            if qid and doc_id:
                score = float(row.get("score") or 0.0)
                truth.setdefault(qid, []).append((doc_id, score))

    out = {}
    for qid, items in truth.items():
        items = sorted(items, key=lambda x: x[1], reverse=True)
        if limit:
            items = items[:limit]
        out[qid] = [d for d, s in items]
    return out


# ---------------- metrics ----------------
def compute_metrics(retrieved, qids, gt):
    total = len(qids)
    correct = 0
    precisions, recalls = [], []

    for qid in qids:
        truth = gt.get(qid)
        if truth is None:
            continue

        truths = {truth} if isinstance(truth, str) else set(truth)
        preds = [doc for doc, _ in retrieved.get(qid, [])]

        if preds and preds[0] in truths:
            correct += 1
        hit = any(p in truths for p in preds)
        precisions.append(1.0 if hit else 0.0)
        recalls.append(1.0 if hit else 0.0)

    return {
        "accuracy_at_1": correct / total if total else None,
        "mean_precision": float(np.mean(precisions)) if precisions else None,
        "mean_recall": float(np.mean(recalls)) if recalls else None,
    }


# ---------------- query loaders ----------------
def load_queries(path: str):
    suffix = Path(path).suffix.lower()
    if suffix in (".csv", ".tsv"):
        with open(path, "r") as f:
            r = csv.DictReader(f, delimiter="," if suffix == ".csv" else "\t")
            if "query_id" not in r.fieldnames or "text" not in r.fieldnames:
                raise SystemExit(f"{path} must contain query_id,text")
            qids, texts = [], []
            for row in r:
                qid, text = row.get("query_id"), row.get("text")
                if qid and text:
                    qids.append(qid)
                    texts.append(text)
        return qids, texts

    # else line-based format
    qids, texts = [], []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if "\t" in line:
                qid, q = line.split("\t", 1)
            else:
                qid, q = str(len(qids)), line
            qids.append(qid)
            texts.append(q)
    return qids, texts


# ---------------- saved embeddings ----------------
def load_saved_query_embeddings(dir: str):
    d = Path(dir)
    emb_path = d / "query_embeddings.dat"
    meta_path = d / "query_meta.json"
    ids_path = d / "query_ids.txt"

    if not emb_path.exists() or not meta_path.exists() or not ids_path.exists():
        raise FileNotFoundError("Saved query embedding files missing.")

    with open(meta_path, "r") as f:
        meta = json.load(f)

    shape = tuple(meta["shape"])
    dtype = meta.get("dtype", "float32")
    Q = np.memmap(str(emb_path), dtype=dtype, mode="r", shape=shape)

    with open(ids_path, "r") as f:
        ids = [line.strip() for line in f]

    return ids, Q


# ---------------- RaBitQ Training Data Loaders ----------------
def load_training_data(
    train_dir: str,
    index: EmbeddingIndex,
    model,
    batch_size: int = 5120,
) -> Tuple[np.ndarray, List[List[int]]]:
    """
    Load training queries and relevant doc IDs from train_dir.
    
    Args:
        train_dir: Directory containing queries.csv and scoreddocs.csv
        index: EmbeddingIndex to map doc_ids to indices
        model: SentenceTransformer model for encoding queries
        batch_size: Batch size for encoding
    
    Returns:
        training_embeddings: (N, D) numpy array
        training_doc_ids: List[List[int]] of relevant doc indices per query
    """
    train_path = Path(train_dir)
    queries_path = train_path / "queries.csv"
    scoredocs_path = train_path / "scoreddocs.csv"
    
    if not queries_path.exists():
        raise FileNotFoundError(f"Training queries not found: {queries_path}")
    if not scoredocs_path.exists():
        raise FileNotFoundError(f"Training scoredocs not found: {scoredocs_path}")
    
    print(f"[Training] Loading training data from {train_dir}")
    
    # Load training queries
    train_qids, train_texts = load_queries(str(queries_path))
    print(f"[Training] Loaded {len(train_qids)} training queries")
    
    # Load relevant docs per query
    scoredocs = load_scoredocs_truth(str(scoredocs_path), limit=None)
    print(f"[Training] Loaded scoredocs for {len(scoredocs)} queries")
    
    # Create mapping from doc_id string to index
    doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(index.ids)}
    
    # Build training_doc_ids list
    training_doc_ids = []
    valid_train_qids = []
    valid_train_texts = []
    
    for qid, text in zip(train_qids, train_texts):
        if qid in scoredocs:
            doc_ids_str = scoredocs[qid]  # List of doc_id strings
            # Convert to indices
            doc_indices = []
            for doc_id_str in doc_ids_str[:20]:  # Use top 20 relevant docs
                if doc_id_str in doc_id_to_idx:
                    doc_indices.append(doc_id_to_idx[doc_id_str])
            
            if doc_indices:  # Only include if we found valid docs
                training_doc_ids.append(doc_indices)
                valid_train_qids.append(qid)
                valid_train_texts.append(text)
    
    print(f"[Training] {len(valid_train_qids)} queries have valid relevant docs")
    
    # Encode training queries
    print(f"[Training] Encoding {len(valid_train_texts)} training queries...")
    training_embeddings = []
    
    for i in range(0, len(valid_train_texts), batch_size):
        batch = valid_train_texts[i : i + batch_size]
        emb = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
        training_embeddings.append(emb)
    
    training_embeddings = np.vstack(training_embeddings)
    print(f"[Training] Encoded embeddings shape: {training_embeddings.shape}")
    
    return training_embeddings, training_doc_ids


# ---------------- evaluator main ----------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queries", help="Test queries file")
    p.add_argument("--data-dir", required=True, help="Directory with embeddings")
    p.add_argument("--train-dir", default=None, help="Training directory with queries.csv and scoreddocs.csv")
    p.add_argument("--output-dir", required=True, help="Output directory for results")
    p.add_argument("--gt", help="Ground truth file")
    p.add_argument("--scoredocs-csv", help="Scored docs CSV for evaluation")
    p.add_argument("--scoredocs-limit", type=int, default=-1)
    p.add_argument("--top-k", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=5120)
    p.add_argument("--index-type", choices=["standard", "binary", "rabitq"], default="standard")
    p.add_argument("--num-centroids", type=int, default=256, help="Number of centroids for RaBitQ")
    p.add_argument("--train-sample-size", type=int, default=100_000, help="Doc sample size for RaBitQ training")
    p.add_argument("--train-iterations", type=int, default=20, help="K-means iterations for RaBitQ")
    p.add_argument("--rerank-factor", type=int, default=10, help="Rerank factor for RaBitQ search")
    p.add_argument("--build-index", action="store_true", help="Build quantization index")
    p.add_argument("--overwrite-index", action="store_true", help="Overwrite existing index")
    p.add_argument("--save-query-embeddings", action="store_true")
    p.add_argument("--load-query-embeddings", action="store_true")
    args = p.parse_args()

    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------------
    # Initialize index with appropriate config
    # -------------------------------------------------------
    if args.index_type == "rabitq":
        config = QuantizationConfig(
            method="rabitq",
            num_centroids=args.num_centroids,
            use_residual=True,
            train_iterations=args.train_iterations,
            use_gpu=True
        )
    elif args.index_type == "binary":
        config = QuantizationConfig(
            method="binary",
            use_gpu=True
        )
    else:
        config = None
 
    print(f"[Index] Initializing {args.index_type} index from {args.data_dir}")
    index = EmbeddingIndex(
        args.data_dir, 
        index_type=args.index_type, 
        quantization_config=config
    )
    
    # -------------------------------------------------------
    # Build quantization index if requested
    # -------------------------------------------------------
    if args.build_index:
        if args.index_type == "standard":
            print("[Index] Standard index does not require building")
        
        elif args.index_type == "binary":
            print("[Index] Building binary quantization index...")
            try:
                import torch
                use_gpu = torch.cuda.is_available()
            except ImportError:
                use_gpu = False
            
            index.build_quantization_index(
                overwrite=args.overwrite_index,
                batch_size=50_000,
                show_progress=True,
            )
            print("[Index] Binary index built successfully!")
        
        elif args.index_type == "rabitq":
            if not args.train_dir:
                raise SystemExit(
                    "ERROR: --train-dir required for building RaBitQ index.\n"
                    "Training directory must contain:\n"
                    "  - queries.csv (with query_id, text columns)\n"
                    "  - scoreddocs.csv (with query_id, doc_id, score columns)"
                )
            
            print("[Index] Building RaBitQ index with training data...")
            
            # Load model for encoding training queries
            from sentence_transformers import SentenceTransformer
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
            
            model_name = index.meta.get("model", "sentence-transformers/msmarco-distilbert-dot-v5")
            model = SentenceTransformer(model_name, device=device)
            
            # Load and encode training data
            training_embeddings, training_doc_ids = load_training_data(
                args.train_dir,
                index,
                model,
                batch_size=args.batch_size,
            )
            
            # Build RaBitQ index with training data
            print(f"[Index] Training RaBitQ with {len(training_embeddings)} queries...")
            index.build_quantization_index(
                training_queries=training_embeddings,
                training_doc_ids=training_doc_ids,
                overwrite=args.overwrite_index,
                batch_size=50_000,
                sample_size=args.train_sample_size,
                show_progress=True,
            )
            print("[Index] RaBitQ index built successfully!")
    
    # -------------------------------------------------------
    # Load or encode test queries
    # -------------------------------------------------------
    if args.load_query_embeddings:
        print("[Queries] Loading saved query embeddings...")
        qids, q_embs = load_saved_query_embeddings(args.output_dir)
        print(f"[Queries] Loaded {len(qids)} query embeddings")

    else:
        if not args.queries:
            raise SystemExit("ERROR: Need --queries unless using --load-query-embeddings")

        qids, qtexts = load_queries(args.queries)
        print(f"[Queries] Loaded {len(qids)} test queries")

        from sentence_transformers import SentenceTransformer
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"

        model_name = index.meta.get("model", "sentence-transformers/msmarco-distilbert-dot-v5")
        print(f"[Queries] Loading model: {model_name} on {device}")
        model = SentenceTransformer(model_name, device=device)

        # Prepare for saving embeddings
        if args.save_query_embeddings:
            probe = model.encode(["probe"], convert_to_numpy=True)
            dim = probe.shape[1]

            qemb_path = outdir / "query_embeddings.dat"
            qids_path = outdir / "query_ids.txt"
            qmeta_path = outdir / "query_meta.json"

            mmap = np.memmap(qemb_path, dtype="float32", mode="w+", shape=(len(qids), dim))
            row = 0

        print(f"[Queries] Encoding {len(qtexts)} queries...")
        batches = []
        for i in range(0, len(qtexts), args.batch_size):
            batch = qtexts[i : i + args.batch_size]

            emb = model.encode(batch, convert_to_numpy=True, show_progress_bar=False)
            batches.append(emb)

            if args.save_query_embeddings:
                mmap[row : row + len(batch)] = emb
                row += len(batch)

        if args.save_query_embeddings:
            mmap.flush()
            with open(qids_path, "w") as f:
                for q in qids:
                    f.write(q + "\n")

            with open(qmeta_path, "w") as f:
                json.dump(
                    {"model": model_name, "shape": [len(qids), dim], "dtype": "float32"},
                    f,
                    indent=2,
                )
            print(f"[Queries] Saved query embeddings to {qemb_path}")

        q_embs = np.vstack(batches)
        print(f"[Queries] Query embeddings shape: {q_embs.shape}")

    # -------------------------------------------------------
    # Retrieval step
    # -------------------------------------------------------
    print(f"[Search] Starting retrieval with {args.index_type} index (top_k={args.top_k})...")
    retrieved = {}
    latencies = []
    e2e_t0 = time.time()

    for i in range(0, len(qids), args.batch_size):
        batch = q_embs[i : i + args.batch_size]
        ids_batch = qids[i : i + args.batch_size]

        t0 = time.time()
        
        # For RaBitQ, pass rerank_factor
        if args.index_type == "rabitq":
            results = index.search(batch, top_k=args.top_k, rerank_factor=args.rerank_factor)
        else:
            results = index.search(batch, top_k=args.top_k)
        
        t1 = time.time()

        latencies.append({
            "batch_size": len(batch),
            "search_seconds": t1 - t0,
            "qps": len(batch) / (t1 - t0)
        })

        for qid, res in zip(ids_batch, results):
            # res is already (doc_id, score)
            retrieved[qid] = res

    e2e = time.time() - e2e_t0
    total_qps = len(qids) / e2e
    
    print(f"[Search] Completed in {e2e:.2f}s ({total_qps:.1f} QPS)")

    # -------------------------------------------------------
    # Compute metrics
    # -------------------------------------------------------
    gt = {}
    if args.gt:
        gt.update(load_ground_truth(args.gt))
    if args.scoredocs_csv:
        gt.update(load_scoredocs_truth(args.scoredocs_csv, args.scoredocs_limit))

    if gt:
        print(f"[Metrics] Computing metrics against {len(gt)} ground truth entries...")
        metrics = compute_metrics(retrieved, qids, gt)
        
        print("\n" + "="*60)
        print("RESULTS")
        print("="*60)
        print(f"Index Type:      {args.index_type}")
        print(f"Queries:         {len(qids)}")
        print(f"Top-K:           {args.top_k}")
        if args.index_type == "rabitq":
            print(f"Rerank Factor:   {args.rerank_factor}")
        print(f"E2E Time:        {e2e:.2f}s")
        print(f"Throughput:      {total_qps:.1f} QPS")
        print(f"\nAccuracy@1:      {metrics['accuracy_at_1']:.4f}" if metrics['accuracy_at_1'] else "")
        print(f"Mean Precision:  {metrics['mean_precision']:.4f}" if metrics['mean_precision'] else "")
        print(f"Mean Recall:     {metrics['mean_recall']:.4f}" if metrics['mean_recall'] else "")
        print("="*60 + "\n")
    else:
        metrics = {}
        print("[Metrics] No ground truth provided, skipping metrics")

    # -------------------------------------------------------
    # Save output files
    # -------------------------------------------------------
    # 1. retrieval results
    results_path = outdir / "retrieval_results.json"
    with open(results_path, "w") as f:
        json.dump(retrieved, f, indent=2)
    print(f"[Output] Saved retrieval results to {results_path}")

    # 2. metrics
    metrics_path = outdir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(
            {
                "index_type": args.index_type,
                "metrics": metrics,
                "e2e_seconds": e2e,
                "qps": total_qps,
                "num_queries": len(qids),
                "top_k": args.top_k,
                "rerank_factor": args.rerank_factor if args.index_type == "rabitq" else None,
            },
            f,
            indent=2,
        )
    print(f"[Output] Saved metrics to {metrics_path}")

    # 3. latencies
    latencies_path = outdir / "latencies.json"
    with open(latencies_path, "w") as f:
        json.dump(latencies, f, indent=2)
    print(f"[Output] Saved latencies to {latencies_path}")

    print(f"\n✓ All results written to: {outdir}")


if __name__ == "__main__":
    main()