#!/usr/bin/env python3
"""
Unified GPU-optimized evaluator for:
    • Standard float32 index
    • Binary Hamming index
    • RaBitQ multi-centroid index (Mode B)

Features:
---------
✓ Supports QuantizationConfig
✓ Trains RaBitQ using --train-dir
✓ Encodes queries (or loads saved embeddings)
✓ Runs GPU/CPU retrieval
✓ Computes metrics
✓ Saves results, latencies, and metrics
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict
import polars as pl
import numpy as np

from indexer_modulerized import (
    QuantizationConfig,
    EmbeddingIndexBinary,
    EmbeddingIndexRaBitQ,
)

try:
    import torch

    _HAS_TORCH = True
except:
    _HAS_TORCH = False


# ------------------------------------------------------------
# Standard EmbeddingIndex wrapper (float32 exhaustive search)
# ------------------------------------------------------------
class EmbeddingIndex:
    """
    Thin wrapper to unify:
        - Standard float32 exhaustive
        - Binary Hamming index
        - RaBitQ index
    """

    def __init__(
        self, data_dir, index_type, quantization_config=None, rabitq_search_centroids=8
    ):
        self.data_dir = Path(data_dir)
        self.index_type = index_type
        self.cfg = quantization_config

        if index_type == "standard":
            self._load_standard()

        elif index_type == "binary":
            self.idx = EmbeddingIndexBinary(data_dir, quant_config=quantization_config)

        elif index_type == "rabitq":
            self.idx = EmbeddingIndexRaBitQ(
                data_dir,
                quant_config=quantization_config,
                search_centroids=rabitq_search_centroids,
            )

        else:
            raise ValueError(f"Unknown index_type: {index_type}")

    # ============================================================
    # STANDARD FLOAT32 EXHAUSTIVE INDEX
    # ============================================================
    def _load_standard(self):
        """Load embeddings + metadata and optionally preload GPU."""
        meta_path = self.data_dir / "meta.json"
        with open(meta_path) as f:
            self.meta = json.load(f)

        num = self.meta["num"]
        dim = self.meta["dim"]

        # ----- CPU memmap -----
        self.emb = np.memmap(
            str(self.data_dir / "embeddings.dat"),
            dtype=np.float32,
            mode="r",
            shape=(num, dim),
        )

        # ----- Load IDs -----
        ids_path = self.data_dir / "ids.txt"
        if ids_path.exists():
            with open(ids_path) as f:
                self.ids = [x.strip() for x in f]
        else:
            self.ids = [str(i) for i in range(num)]

        # ----- Auto GPU detection -----
        self._use_gpu = False
        self._gpu_normed = False

        if _HAS_TORCH and torch.cuda.is_available():
            try:
                self._preload_torch()
                self._use_gpu = True
            except Exception as e:
                print("[Standard] GPU preload failed, falling back to CPU:", e)
                self._use_gpu = False

    # ------------------------------------------------------------
    # GPU Preload (H100 optimized)
    # ------------------------------------------------------------
    def _preload_torch(self):
        """
        Load embeddings into GPU memory once and normalize them.

        This uses:
            - float32 on GPU for exact cosine
            - torch.nn.functional.normalize on device
            - 1× copy into VRAM (fast)
        """

        import torch

        print("[Standard] Loading embeddings into GPU…")

        # Convert CPU memmap to contiguous float32 ndarray
        X = np.asarray(self.emb, dtype=np.float32)

        # Upload to GPU
        t = torch.from_numpy(X).cuda(non_blocking=True)

        # Normalize embeddings on GPU
        t = torch.nn.functional.normalize(t, p=2, dim=1)

        self._torch_emb = t  # shape (N, D)
        self._gpu_normed = True

        gb = t.nelement() * t.element_size() / 1e9
        print(f"[Standard] GPU preload complete: {gb:.2f} GB")

    # ============================================================
    # BUILD QUANTIZATION INDEX
    # ============================================================
    def build_quantization_index(
        self,
        training_queries=None,
        training_doc_ids=None,
        overwrite=False,
        batch_size=50_000,
        sample_size=100_000,
    ):
        if self.index_type == "standard":
            print("[Index] Standard index does not support build().")
            return

        if self.index_type == "binary":
            self.idx.build(overwrite=overwrite, batch=batch_size)
            return

        if self.index_type == "rabitq":
            if training_queries is None:
                raise ValueError("RaBitQ build requires training_queries")

            self.idx.build(
                training_queries,
                overwrite=overwrite,
                sample_size=sample_size,
                batch=batch_size,
            )
            return

    # ============================================================
    # SEARCH
    # ============================================================
    def search(self, q, top_k=10):
        if self.index_type == "standard":
            return self._search_standard(q, top_k)
        return self.idx.search(q, top_k)

    # ============================================================
    # GPU-ACCELERATED STANDARD EXHAUSTIVE SEARCH
    # ============================================================
    def _search_standard(self, Q, top_k):
        """
        Full GPU exhaustive cosine search.
        Falls back to CPU if no CUDA.

        GPU path:
            - normalize Q on GPU
            - stream DB in chunks (1M rows)
            - torch.topk for best-k
        """

        Q = np.asarray(Q, dtype=np.float32)
        if Q.ndim == 1:
            Q = Q[None, :]

        # =====================================================
        # ✓ GPU path
        # =====================================================
        if self._use_gpu:
            import torch

            Q_t = torch.from_numpy(Q).cuda()
            Q_t = torch.nn.functional.normalize(Q_t, p=2, dim=1)

            X = self._torch_emb  # (N, D)
            N = X.shape[0]
            B = Q_t.shape[0]

            # H100 optimal chunk
            CHUNK = 500_000 if N > 2_000_000 else N

            results = []

            for qi in range(B):
                q = Q_t[qi : qi + 1]  # (1, D)

                # Init merged top-k
                best_scores = torch.full(
                    (top_k,), -1e9, device="cuda", dtype=torch.float32
                )

                best_indices = torch.full((top_k,), -1, device="cuda", dtype=torch.long)

                for start in range(0, N, CHUNK):
                    end = min(start + CHUNK, N)
                    block = X[start:end]  # (C, D)

                    # cosine(sim) = dot(q, block)
                    scores = torch.matmul(q, block.T).squeeze(0)  # (C,)

                    vals, idxs = torch.topk(scores, top_k)
                    idxs += start

                    # Merge with global top-k
                    merged_scores = torch.cat([best_scores, vals])
                    merged_indices = torch.cat([best_indices, idxs])

                    new_scores, new_idx = torch.topk(merged_scores, top_k)
                    best_scores = new_scores
                    best_indices = merged_indices[new_idx]

                # Convert to Python output
                sc = best_scores.cpu().numpy()
                idx = best_indices.cpu().numpy()

                row = [(self.ids[int(idx[j])], float(sc[j])) for j in range(top_k)]
                row.sort(key=lambda x: -x[1])
                results.append(row)

            return results

        # =====================================================
        # ✓ CPU fallback
        # =====================================================
        Q = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-12)
        X = self.emb
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)

        scores = Q @ Xn.T

        out = []
        for i in range(Q.shape[0]):
            sc = scores[i]
            if top_k >= len(sc):
                idx = np.argsort(-sc)
            else:
                idx = np.argpartition(-sc, top_k)[:top_k]
                idx = idx[np.argsort(-sc[idx])]
            out.append([(self.ids[j], float(sc[j])) for j in idx])
        return out


# =====================================================================
# Ground truth loaders
# =====================================================================
def load_ground_truth(path: str) -> Dict[str, str]:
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

    # Treat non-positive limits as "no limit"
    if limit is not None and limit <= 0:
        limit = None

    # Load CSV with Polars
    df = pl.read_csv(path, columns=["query_id", "doc_id", "score"])

    # Convert score to float, fill nulls with 0.0
    df = df.with_columns(
        [
            pl.col("score").cast(pl.Float64).fill_null(0.0),
            pl.col("query_id").cast(pl.Utf8),
            pl.col("doc_id").cast(pl.Utf8),
        ]
    )

    # Group by query_id and sort within each group by score desc
    # Keep only needed columns
    grouped = (
        df.sort(["query_id", "score"], descending=[False, True])
        .group_by("query_id")
        .agg(pl.col("doc_id"))
    )

    out = {}
    for qid, doc_list in zip(grouped["query_id"], grouped["doc_id"]):
        # doc_list is a list of doc_ids for that qid
        docs = list(doc_list)
        out[str(qid)] = docs[:limit] if limit else docs
    return out


# =====================================================================
# METRICS
# =====================================================================
def compute_metrics(retrieved, qids, gt, k=10):
    """
    retrieved: dict[qid] = [(doc_id, score), ...] sorted by score desc
    qids: iterable of query ids
    gt: dict[qid] = single doc_id OR list of doc_ids
    k: cutoff

    Returns global metrics:
        accuracy@1
        fractional_precision@k
        binary_precision@k
        fractional_recall@k
        binary_recall@k
        mrr@k
    """

    total = len(qids)

    acc1 = 0

    frac_p_list = []
    bin_p_list = []

    frac_r_list = []
    bin_r_list = []

    mrr_list = []

    for qid in qids:
        truth = gt.get(qid)
        if truth is None:
            continue

        truths = {truth} if isinstance(truth, str) else set(truth)
        num_relevant = len(truths)

        preds = [doc for doc, _ in retrieved.get(qid, [])]
        topk = preds[:k]

        # --------------------------
        # Accuracy@1
        # --------------------------
        if preds and preds[0] in truths:
            acc1 += 1

        # Identify hits
        hits = truths.intersection(topk)
        nhits = len(hits)

        # --------------------------
        # Fractional Precision@K
        # --------------------------
        frac_p_list.append(nhits / k)

        # --------------------------
        # Binary Precision@K
        # --------------------------
        bin_p_list.append(1.0 if nhits > 0 else 0.0)

        # --------------------------
        # Fractional Recall@K
        # (# hits / total relevant)
        # --------------------------
        if num_relevant > 0:
            frac_r_list.append(nhits / num_relevant)
        else:
            frac_r_list.append(0.0)

        # --------------------------
        # Binary Recall@K
        # (hit indicator)
        # --------------------------
        bin_r_list.append(1.0 if nhits > 0 else 0.0)

        # --------------------------
        # MRR@K
        # --------------------------
        rr = 0.0
        for rank, doc in enumerate(topk, start=1):
            if doc in truths:
                rr = 1.0 / rank
                break
        mrr_list.append(rr)

    # -------------------------git -
    # Global Metric Aggregation
    # --------------------------
    return {
        "accuracy_at_1": acc1 / total if total else None,
        "fractional_precision_at_k": float(np.mean(frac_p_list))
        if frac_p_list
        else None,
        "binary_precision_at_k": float(np.mean(bin_p_list)) if bin_p_list else None,
        "fractional_recall_at_k": float(np.mean(frac_r_list)) if frac_r_list else None,
        "binary_recall_at_k": float(np.mean(bin_r_list)) if bin_r_list else None,
        "mrr_at_k": float(np.mean(mrr_list)) if mrr_list else None,
    }


# =====================================================================
# Query loaders
# =====================================================================
def load_queries(path: str):
    suffix = Path(path).suffix.lower()

    # ===========================
    # Case 1: CSV / TSV
    # ===========================
    if suffix in (".csv", ".tsv"):
        sep = "," if suffix == ".csv" else "\t"

        # Read with Polars
        df = pl.read_csv(path, separator=sep)

        # Polars robustly handles missing columns, so we check availability
        qcol = "query_id" if "query_id" in df.columns else None
        tcol = "text" if "text" in df.columns else None

        if not qcol or not tcol:
            raise ValueError(
                f"Expected 'query_id' and 'text' columns, got: {df.columns}"
            )

        # Convert to Python lists
        qids = df[qcol].cast(pl.Utf8).to_list()
        texts = df[tcol].cast(pl.Utf8).to_list()

        return qids, texts

    # ===========================
    # Case 2: Plain TXT (custom format)
    # ===========================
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


# =====================================================================
# Load saved embeddings
# =====================================================================
def load_saved_query_embeddings(dir: str):
    d = Path(dir)
    emb_path = d / "query_embeddings.dat"
    meta_path = d / "query_meta.json"
    ids_path = d / "query_ids.txt"

    with open(meta_path) as f:
        meta = json.load(f)
    shape = tuple(meta["shape"])
    Q = np.memmap(str(emb_path), dtype="float32", mode="r", shape=shape)

    with open(ids_path) as f:
        ids = [x.strip() for x in f]

    return ids, Q


# =====================================================================
# RaBitQ training-data loader
# =====================================================================
def load_training_data(train_dir, index, model, batch_size=4096):
    train_dir = Path(train_dir)

    qfile = train_dir / "queries.csv"
    sfile = train_dir / "scoreddocs.csv"

    if not qfile.exists() or not sfile.exists():
        raise FileNotFoundError(
            "Training directory must contain queries.csv and scoreddocs.csv"
        )

    print(f"[Training] Loading training data from {train_dir}")

    qids, qtexts = load_queries(str(qfile))
    print(f"[Training] Loaded {len(qids)} queries")

    scoredocs = load_scoredocs_truth(str(sfile))
    print(f"[Training] Loaded {len(scoredocs)} scoredocs entries")

    doc_id_to_idx = {doc: i for i, doc in enumerate(index.idx.ids)}

    valid_qtexts = []
    for idx, qid in enumerate(qids):
        valid_qtexts.append(qtexts[idx])

    print(f"[Training] Encoding {len(valid_qtexts)} queries")
    emb = model.encode(
        valid_qtexts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    print(f"[Training] Embed shape: {emb.shape}")

    return emb


# =====================================================================
# MAIN EVALUATOR
# =====================================================================
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queries", help="Test queries file")
    p.add_argument("--data-dir", required=True)
    p.add_argument("--train-dir")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--gt")
    p.add_argument("--scoredocs-csv")
    p.add_argument("--scoredocs-limit", type=int, default=-1)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument(
        "--index-type", choices=["standard", "binary", "rabitq"], default="standard"
    )
    p.add_argument("--num-centroids", type=int, default=256)
    p.add_argument("--train-sample-size", type=int, default=100_000)
    p.add_argument("--train-iterations", type=int, default=20)
    p.add_argument("--build-index", action="store_true")
    p.add_argument("--overwrite-index", action="store_true")
    p.add_argument("--save-query-embeddings", action="store_true")
    p.add_argument("--load-query-embeddings", action="store_true")

    args = p.parse_args()
    outdir = Path(args.output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    # -------------------------------
    # Build QuantizationConfig
    # -------------------------------
    if args.index_type == "rabitq":
        cfg = QuantizationConfig(
            method="rabitq",
            num_centroids=args.num_centroids,
            train_iterations=args.train_iterations,
            use_residual=True,
            use_gpu=True,
        )
    elif args.index_type == "binary":
        cfg = QuantizationConfig(method="binary", use_gpu=True)
    else:
        cfg = None

    # -------------------------------
    # Load Index
    # -------------------------------
    print(f"[Index] Initializing {args.index_type}")
    index = EmbeddingIndex(
        args.data_dir, index_type=args.index_type, quantization_config=cfg
    )

    # -------------------------------
    # Build Index (if requested)
    # -------------------------------
    if args.build_index:
        if args.index_type == "standard":
            print("[Index] Standard index does not require building")

        elif args.index_type == "binary":
            print("[Index] Building Binary index...")
            index.build_quantization_index(overwrite=args.overwrite_index)

        elif args.index_type == "rabitq":
            if not args.train_dir:
                raise ValueError("--train-dir required for RaBitQ")
            from sentence_transformers import SentenceTransformer

            device = "cuda" if _HAS_TORCH and torch.cuda.is_available() else "cpu"
            model_name = (
                index.idx.meta["model"]
                if hasattr(index.idx, "meta")
                else "sentence-transformers/msmarco-distilbert-dot-v5"
            )
            model = SentenceTransformer(model_name, device=device)

            training_embs = load_training_data(
                args.train_dir, index, model, batch_size=args.batch_size
            )

            print("[Index] Building RaBitQ...")
            index.build_quantization_index(
                training_queries=training_embs,
                overwrite=args.overwrite_index,
                sample_size=args.train_sample_size,
            )

    # -------------------------------
    # Query Embeddings
    # -------------------------------
    if args.load_query_embeddings:
        print("[Queries] Loading saved query embeddings")
        qids, Q = load_saved_query_embeddings(args.output_dir)

    else:
        if not args.queries:
            raise ValueError("Need --queries or --load-query-embeddings")

        qids, qtexts = load_queries(args.queries)
        print(f"[Queries] Loaded {len(qids)} queries")

        from sentence_transformers import SentenceTransformer

        device = "cuda" if _HAS_TORCH and torch.cuda.is_available() else "cpu"
        model_name = (
            index.idx.meta["model"]
            if args.index_type != "standard"
            else index.meta.get(
                "model", "sentence-transformers/msmarco-distilbert-dot-v5"
            )
        )
        model = SentenceTransformer(model_name, device=device)

        print("[Queries] Encoding query embeddings...")
        Q_batches = []
        for i in range(0, len(qtexts), args.batch_size):
            Q_batches.append(
                model.encode(qtexts[i : i + args.batch_size], convert_to_numpy=True)
            )

        Q = np.vstack(Q_batches)

    # -------------------------------
    # Retrieval
    # -------------------------------
    print(f"[Search] Starting retrieval top_k={args.top_k}")
    retrieved = {}
    latencies = []

    t0_all = time.time()

    for i in range(0, len(qids), args.batch_size):
        batch = Q[i : i + args.batch_size]
        ids_b = qids[i : i + args.batch_size]

        t0 = time.time()
        res = index.search(batch, top_k=args.top_k)
        t1 = time.time()

        latencies.append(
            {
                "batch_size": len(batch),
                "seconds": t1 - t0,
                "qps": len(batch) / (t1 - t0),
            }
        )

        for qid, rr in zip(ids_b, res):
            retrieved[qid] = rr

    total_time = time.time() - t0_all
    total_qps = len(qids) / total_time

    print(f"[Search] Completed in {total_time:.2f}s  QPS={total_qps:.1f}")

    # -------------------------------
    # Metrics
    # -------------------------------
    gt = {}
    if args.gt:
        gt.update(load_ground_truth(args.gt))
    if args.scoredocs_csv:
        gt.update(load_scoredocs_truth(args.scoredocs_csv, args.scoredocs_limit))

    if gt:
        metrics = compute_metrics(retrieved, qids, gt)
        print(metrics)
    else:
        metrics = {}
        print("[Metrics] No GT provided")

    # -------------------------------
    # Save outputs
    # -------------------------------
    with open(outdir / "retrieval_results.json", "w") as f:
        json.dump(retrieved, f, indent=2)

    with open(outdir / "metrics.json", "w") as f:
        json.dump(
            {
                "metrics": metrics,
                "index_type": args.index_type,
                "top_k": args.top_k,
                "e2e_seconds": total_time,
                "qps": total_qps,
                "num_queries": len(qids),
            },
            f,
            indent=2,
        )

    with open(outdir / "latencies.json", "w") as f:
        json.dump(latencies, f, indent=2)

    print("[Done] All results saved.")


if __name__ == "__main__":
    main()
