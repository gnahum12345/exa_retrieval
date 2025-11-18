"""Embedding index utilities.

Provides a simple EmbeddingIndex that loads numpy memmap embeddings and performs
exhaustive dot-product nearest neighbor search. Also supports optional binary
quantization for approximate retrieval using sign bits.
"""
from __future__ import annotations

from typing import List, Tuple, Optional, Literal
import json
import numpy as np
import os
from pathlib import Path

try:
    import torch

    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

_BITCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class EmbeddingIndex:
    def __init__(self, data_dir: str, index_type: Literal["standard", "binary"] = "standard", binary_path: Optional[str] = None):
        self.data_dir = Path(data_dir)
        self.meta_path = self.data_dir / "meta.json"
        if not self.meta_path.exists():
            raise FileNotFoundError(f"meta.json not found in {data_dir}")
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        emb_path = self.data_dir / "embeddings.dat"
        if not emb_path.exists():
            raise FileNotFoundError(f"embeddings.dat not found in {data_dir}")

        dtype = self.meta.get("dtype", "float32")
        shape = (self.meta["num"], self.meta["dim"])
        # load as memmap to avoid copying large arrays by default
        self.embeddings = np.memmap(str(emb_path), dtype=dtype, mode="r", shape=shape)
        # optional in-memory cache (numpy array) for faster repeat search
        self._cache: Optional[np.ndarray] = None
        # optional torch tensor cache for GPU searches
        self._torch_cache: Optional["torch.Tensor"] = None if _HAS_TORCH else None

        # binary quantization state
        if index_type not in ("standard", "binary"):
            raise ValueError(f"Unsupported index_type: {index_type}")
        self._use_binary = index_type == "binary"
        self._binary_embeddings: Optional[np.memmap] = None
        self._binary_path = Path(binary_path) if binary_path else (self.data_dir / "binary_embeddings.dat")
        self._binary_packed_dim: Optional[int] = self.meta.get("binary_packed_dim")
        self._binary_bitorder: str = self.meta.get("binary_bitorder", "little")

        ids_path = self.data_dir / "ids.txt"
        if ids_path.exists():
            with open(ids_path, "r", encoding="utf-8") as f:
                self.ids = [line.strip() for line in f]
        else:
            self.ids = [str(i) for i in range(shape[0])]

        if self._use_binary:
            self._ensure_binary_embeddings()

    # ------------------------------------------------------------------
    # Core search entry points
    # ------------------------------------------------------------------
    def search(self, query_emb: np.ndarray, top_k: int = 10) -> List[Tuple[int, float]]:
        """Exhaustive dot-product search. Returns list of (doc_index, score) sorted desc.

        This method will choose the fastest available backend:
        - If binary mode is enabled, use Hamming distance on sign bits.
        - Else if torch is available and a torch cache is loaded (or device is cuda), use GPU/torch matmul in chunks.
        - Else fallback to numpy-based search, using memmap streaming to limit RAM.

        query_emb shape: (D,) or (B, D)
        If batch, returns results for each query as a list of lists.
        """
        q = np.asarray(query_emb)
        if self._use_binary:
            if q.ndim == 1:
                return self._search_binary_single(q, top_k)
            if q.ndim == 2:
                return [self._search_binary_single(qq, top_k) for qq in q]
            raise ValueError("query_emb must be 1D or 2D array")

        if q.ndim == 1:
            # single query
            if _HAS_TORCH and self._torch_cache is not None:
                return self._search_torch_single(q, top_k)
            else:
                return self._search_numpy_single(q, top_k)
        elif q.ndim == 2:
            results = []
            if _HAS_TORCH:
                # if a torch cache exists, prefer chunked GPU batched matmul; else use streaming per-query
                if self._torch_cache is not None:
                    return self._search_torch_batch(q, top_k)
                else:
                    # fallback: perform per-query streaming torch on available device
                    return [self._search_torch_stream_single(qq, top_k) for qq in q]
            else:
                for qq in q:
                    results.append(self._search_numpy_single(qq, top_k))
                return results
        else:
            raise ValueError("query_emb must be 1D or 2D array")

    # ------------------------------------------------------------------
    # Dense search helpers
    # ------------------------------------------------------------------
    def preload_numpy(self) -> None:
        """Load the full embeddings into a contiguous numpy array (RAM)."""
        if self._cache is None:
            self._cache = np.array(self.embeddings, copy=True)

    def preload_torch(self, device: Optional[str] = None, dtype: Optional[str] = None) -> None:
        """Load the full embeddings into a torch tensor cache on the given device.

        device: 'cuda' or 'cpu' or None (auto-detect). dtype: torch dtype name or None.
        """
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is not available")
        dev = device
        if dev is None:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        if self._cache is None:
            # load into numpy first to ensure contiguous
            self.preload_numpy()
        t = torch.from_numpy(self._cache)
        if dtype is not None:
            t = t.to(getattr(torch, dtype))
        self._torch_cache = t.to(dev)

    def _search_numpy_single(self, q: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
        q = q.astype(self.embeddings.dtype)
        if self._cache is not None:
            scores = np.dot(self._cache, q)
        else:
            # stream in chunks to avoid allocating full dense array
            N, D = self.embeddings.shape
            chunk = max(1_000_00, 1024)  # ~100k by default, tuned for memory vs throughput
            scores = np.empty(N, dtype=self.embeddings.dtype)
            for start in range(0, N, chunk):
                end = min(N, start + chunk)
                block = np.asarray(self.embeddings[start:end])
                scores[start:end] = np.dot(block, q)

        if top_k >= len(scores):
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, top_k - 1)[:top_k]
            idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx]

    def _search_torch_single(self, q: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
        # q is numpy; convert and move to device of torch cache
        tq = torch.from_numpy(q.astype(self.embeddings.dtype))
        device = self._torch_cache.device
        tq = tq.to(device)
        scores = torch.mv(self._torch_cache, tq)
        # convert to cpu numpy
        scores_np = scores.cpu().numpy()
        if top_k >= scores_np.shape[0]:
            idx = np.argsort(-scores_np)
        else:
            idx = np.argpartition(-scores_np, top_k - 1)[:top_k]
            idx = idx[np.argsort(-scores_np[idx])]
        return [(int(i), float(scores_np[i])) for i in idx]

    def _search_torch_batch(self, q_batch: np.ndarray, top_k: int) -> List[List[Tuple[int, float]]]:
        tq = torch.from_numpy(q_batch.astype(self.embeddings.dtype))
        device = self._torch_cache.device
        tq = tq.to(device)
        # scores: (B, N) = tq @ embeddings.T
        # to avoid storing full (B, N) on GPU for very large N, compute in chunks
        B = tq.shape[0]
        N = self._torch_cache.shape[0]
        batch_results: List[List[Tuple[int, float]]] = [[] for _ in range(B)]
        chunk = max(1_000_00, 1024)
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            block = self._torch_cache[start:end]  # (C, D)
            # compute (B, C)
            scores_block = tq.matmul(block.t())  # (B, C)
            scores_block_cpu = scores_block.cpu().numpy()
            for i in range(B):
                # accumulate scores in a temporary array per query on CPU if first chunk
                if start == 0:
                    batch_results[i] = list(zip(range(start, end), scores_block_cpu[i]))
                else:
                    batch_results[i].extend(list(zip(range(start, end), scores_block_cpu[i])))

        # now select top_k per query
        final_results: List[List[Tuple[int, float]]] = []
        for items in batch_results:
            idxs = np.array([it[0] for it in items], dtype=np.int64)
            scores = np.array([it[1] for it in items], dtype=float)
            if top_k >= len(scores):
                order = np.argsort(-scores)
            else:
                order = np.argpartition(-scores, top_k - 1)[:top_k]
                order = order[np.argsort(-scores[order])]
            final_results.append([(int(int(idxs[o])), float(scores[o])) for o in order])
        return final_results

    def _search_torch_stream_single(self, q: np.ndarray, top_k: int, device: Optional[str] = None, chunk: int = 100_000) -> List[Tuple[int, float]]:
        """Stream memmap blocks to a torch device in chunks and compute dot products.

        This allows running searches on GPU without preloading the entire index to GPU memory.
        """
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is not available")
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        tq = torch.from_numpy(q.astype(self.embeddings.dtype)).to(dev)
        N, D = self.embeddings.shape
        scores = np.empty(N, dtype=self.embeddings.dtype)
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            block = np.asarray(self.embeddings[start:end])
            tb = torch.from_numpy(block).to(dev)
            # (C, D) @ (D,) -> (C,)
            sb = torch.mv(tb, tq)
            scores[start:end] = sb.cpu().numpy()

        if top_k >= len(scores):
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, top_k - 1)[:top_k]
            idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx]

    # ------------------------------------------------------------------
    # Binary quantization
    # ------------------------------------------------------------------
    def _ensure_binary_embeddings(self) -> None:
        if self._binary_embeddings is not None:
            return
        packed_dim = self._binary_packed_dim
        if packed_dim is None:
            raise FileNotFoundError(
                "Binary index metadata missing. Run build_binary_index() first to create binary embeddings."
            )
        if not self._binary_path.exists():
            raise FileNotFoundError(
                f"Binary embeddings file {self._binary_path} not found. Run build_binary_index() to generate it."
            )
        self._binary_embeddings = np.memmap(
            str(self._binary_path),
            dtype=np.uint8,
            mode="r",
            shape=(self.meta["num"], packed_dim),
        )

    def _pack_bits(self, vec: np.ndarray) -> np.ndarray:
        if self._binary_packed_dim is None:
            raise RuntimeError("Binary index metadata unavailable; run build_binary_index first.")
        bits = np.packbits(vec >= 0, axis=-1, bitorder=self._binary_bitorder)
        if bits.shape[0] == self._binary_packed_dim:
            return bits.astype(np.uint8, copy=False)
        padded = np.zeros(self._binary_packed_dim, dtype=np.uint8)
        padded[:bits.shape[0]] = bits
        return padded

    def _search_binary_single(self, q: np.ndarray, top_k: int) -> List[Tuple[int, float]]:
        self._ensure_binary_embeddings()
        q_bits = self._pack_bits(q)
        total = self.meta["num"]
        chunk = max(50_000, 1024)
        scores = np.empty(total, dtype=np.float32)
        dimension = self.meta["dim"]
        for start in range(0, total, chunk):
            end = min(total, start + chunk)
            block = np.asarray(self._binary_embeddings[start:end])
            xor = np.bitwise_xor(block, q_bits)
            dists = _BITCOUNT_LUT[xor].sum(axis=1, dtype=np.int32)
            scores[start:end] = dimension - 2 * dists

        if top_k >= total:
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, top_k - 1)[:top_k]
            idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx]

    def build_binary_index(self, overwrite: bool = False, chunk_size: int = 50_000) -> Path:
        """Create or overwrite binary quantized embeddings using vector sign bits."""
        packed_dim = (self.meta["dim"] + 7) // 8
        out_path = self._binary_path
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"{out_path} already exists. Pass overwrite=True to rebuild.")

        print(f"Building binary index at {out_path} (packed bytes per vec={packed_dim})")
        bin_map = np.memmap(str(out_path), dtype=np.uint8, mode="w+", shape=(self.meta["num"], packed_dim))
        for start in range(0, self.meta["num"], chunk_size):
            end = min(self.meta["num"], start + chunk_size)
            block = np.asarray(self.embeddings[start:end])
            bits = np.packbits(block >= 0, axis=1, bitorder="little")
            if bits.shape[1] < packed_dim:
                padded = np.zeros((bits.shape[0], packed_dim), dtype=np.uint8)
                padded[:, :bits.shape[1]] = bits
                bits = padded
            bin_map[start:end] = bits.astype(np.uint8)
        bin_map.flush()
        del bin_map

        self.meta["binary_packed_dim"] = packed_dim
        self.meta["binary_bitorder"] = "little"
        self.meta["binary_file"] = os.path.basename(str(out_path))
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, indent=2)
        print("Binary index written and metadata updated.")

        # reload metadata + binary map if we intend to use it immediately
        self._binary_packed_dim = packed_dim
        self._binary_bitorder = "little"
        if self._use_binary:
            self._binary_embeddings = np.memmap(
                str(out_path), dtype=np.uint8, mode="r", shape=(self.meta["num"], packed_dim)
            )
        return out_path

    # ------------------------------------------------------------------
    # Placeholder future quantizers
    # ------------------------------------------------------------------
    def build_quantized(self, method: str = "pq", **kwargs):
        """Build a quantized index (placeholder)."""
        raise NotImplementedError("Quantized index building is not implemented yet")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Embedding index helper utilities.")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--query", help="Optional query text embedding file (npz) for quick search demo.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--build-binary", action="store_true", help="Build binary quantized embeddings.")
    parser.add_argument("--overwrite-binary", action="store_true", help="Overwrite existing binary embeddings.")
    parser.add_argument("--use-binary", action="store_true", help="Use binary search backend for queries.")
    args = parser.parse_args()

    index = EmbeddingIndex(args.data_dir, use_binary=args.use_binary)
    if args.build_binary:
        index.build_binary_index(overwrite=args.overwrite_binary)

    if args.query:
        raise SystemExit("Direct CLI querying is not implemented; use evaluate.py instead.")
