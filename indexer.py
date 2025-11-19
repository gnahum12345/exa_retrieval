"""Embedding index utilities with unified quantization backends.

Provides a single EmbeddingIndex that supports:
- Dense search (CPU/GPU)
- Simple binary quantization
- RaBitQ (residual-aware binary quantization)

All backends share the same API for seamless switching.
"""

from __future__ import annotations

from typing import List, Tuple, Optional, Literal, Dict, Any
import json
import numpy as np
import os
from pathlib import Path
from dataclasses import dataclass, asdict
import heapq

try:
    import torch
    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

try:
    from tqdm import tqdm
    _HAS_TQDM = True
except ImportError:
    _HAS_TQDM = False
    class tqdm:
        def __init__(self, iterable=None, total=None, desc=None, **kwargs):
            self.iterable = iterable
            self.n = 0
        def __iter__(self):
            for item in self.iterable:
                yield item
                self.n += 1
        def update(self, n=1):
            self.n += n
        def close(self):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass

_BITCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
_EPS = 1e-12


@dataclass
class QuantizationConfig:
    """Configuration for quantization methods."""
    # Common
    method: Literal["none", "binary", "rabitq"] = "none"
    bitorder: str = "little"
    
    # RaBitQ specific
    num_centroids: int = 256
    use_residual: bool = True
    train_iterations: int = 20
    use_gpu: bool = True
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, data: dict) -> "QuantizationConfig":
        return cls(**data)


class EmbeddingIndex:
    """
    Unified embedding index with multiple backends:
    - standard: Dense float32/BF16 search (GPU/CPU)
    - binary: Simple sign-bit quantization
    - rabitq: Residual-aware binary quantization (trained)
    """
    
    def __init__(
        self,
        data_dir: str,
        index_type: Literal["standard", "binary", "rabitq"] = "standard",
        quantization_config: Optional[QuantizationConfig] = None,
    ):
        self.data_dir = Path(data_dir)
        self.index_type = index_type
        
        # Load metadata
        self.meta_path = self.data_dir / "meta.json"
        if not self.meta_path.exists():
            raise FileNotFoundError(f"meta.json not found in {data_dir}")
        
        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)
        
        # Load embeddings
        emb_path = self.data_dir / "embeddings.dat"
        if not emb_path.exists():
            raise FileNotFoundError(f"embeddings.dat not found in {data_dir}")
        
        dtype = self.meta.get("dtype", "float32")
        shape = (self.meta["num"], self.meta["dim"])
        self.embeddings = np.memmap(str(emb_path), dtype=dtype, mode="r", shape=shape)
        
        # Dense search caches
        self._cache: Optional[np.ndarray] = None
        self._torch_cache: Optional["torch.Tensor"] = None if _HAS_TORCH else None
        
        # Load IDs
        ids_path = self.data_dir / "ids.txt"
        if ids_path.exists():
            with open(ids_path, "r", encoding="utf-8") as f:
                self.ids = [line.strip() for line in f]
        else:
            self.ids = [str(i) for i in range(shape[0])]
        
        # Quantization config
        if quantization_config is None:
            quantization_config = QuantizationConfig(method=index_type)
        self.quant_config = quantization_config
        
        # Quantization-specific state
        self._quant_dir = self.data_dir / "quantization"
        self._quant_dir.mkdir(exist_ok=True)
        
        # Simple binary
        self._binary_embeddings: Optional[np.memmap] = None
        self._binary_packed_dim: Optional[int] = None
        
        # RaBitQ
        self._rabitq_centroids: Optional[np.ndarray] = None
        self._rabitq_assignments: Optional[np.ndarray] = None
        self._rabitq_codes: Optional[np.memmap] = None
        
        # Auto-load index if it exists
        if self.index_type in ("binary", "rabitq"):
            self._try_load_quantization_index()
    
    # ================================================================
    # PUBLIC API - Search
    # ================================================================
    
    def search(
        self, 
        query_emb: np.ndarray, 
        top_k: int = 10,
        rerank_factor: int = 10,  # Only used for RaBitQ
    ) -> List[Tuple[str, float]] | List[List[Tuple[str, float]]]:
        """
        Search using the configured backend.
        
        Args:
            query_emb: (D,) or (B, D) query embedding(s)
            top_k: Number of results to return
            rerank_factor: For RaBitQ, retrieve top_k * rerank_factor then rerank
        
        Returns:
            List of (doc_id, score) tuples, or list of lists for batch queries
        """
        q, is_batch = self._prepare_queries(query_emb)
        
        if self.index_type == "standard":
            return self._search_dense(q, top_k, is_batch)
        elif self.index_type == "binary":
            return self._search_binary(q, top_k, is_batch)
        elif self.index_type == "rabitq":
            return self._search_rabitq(q, top_k, is_batch, rerank_factor)
        else:
            raise ValueError(f"Unknown index_type: {self.index_type}")
    
    # ================================================================
    # PUBLIC API - Index Building
    # ================================================================
    
    def build_quantization_index(
        self,
        training_queries: Optional[np.ndarray] = None,
        training_doc_ids: Optional[List[List[int]]] = None,
        overwrite: bool = False,
        batch_size: int = 50_000,
        sample_size: int = 100_000,
        show_progress: bool = True,
    ) -> Path:
        """
        Build quantization index for binary or RaBitQ.
        
        Args:
            training_queries: Required for RaBitQ, ignored for binary
            training_doc_ids: Optional relevant docs per query for RaBitQ training
            overwrite: Whether to overwrite existing index
            batch_size: Batch size for processing
            sample_size: Number of docs to sample for RaBitQ training
            show_progress: Show progress bars
        
        Returns:
            Path to the built index
        """
        if self.index_type == "standard":
            return; 
            # raise ValueError("No quantization needed for standard index")
        
        if self.index_type == "binary":
            return self._build_binary_index(overwrite, batch_size, show_progress)
        
        elif self.index_type == "rabitq":
            if training_queries is None:
                raise ValueError("training_queries required for RaBitQ")
            return self._build_rabitq_index(
                training_queries,
                training_doc_ids,
                overwrite,
                batch_size,
                sample_size,
                show_progress,
            )
    
    
    def preload_numpy(self) -> None:
        """Load full embeddings into RAM (for dense search)."""
        if self._cache is None:
            dense = np.array(self.embeddings, dtype=np.float32, copy=True)
            self._cache = self._normalize_matrix(dense)
    
    
    def preload_torch(
        self, 
        device: Optional[str] = None, 
        dtype: Optional[str] = None
    ) -> None:
        """Load embeddings into PyTorch tensor (for GPU dense search)."""
        if not _HAS_TORCH:
            raise RuntimeError("PyTorch is not available")
        
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        if self._cache is None:
            self.preload_numpy()
        
        t = torch.from_numpy(self._cache)
        if dtype is not None:
            t = t.to(getattr(torch, dtype))
        self._torch_cache = t.to(dev)
    
    # ================================================================
    # DENSE SEARCH (Standard)
    # ================================================================
    
    def _search_dense(self, q: np.ndarray, top_k: int, is_batch: bool):
        """Dense search dispatcher."""
        print(f"[search-dense] Using dense search backend: {is_batch=}")
        if not is_batch:
            if _HAS_TORCH and self._torch_cache is not None:
                return self._search_torch_single(q, top_k)
            return self._search_numpy_single(q, top_k)
        
        if _HAS_TORCH and self._torch_cache is not None:
            print(f"[search-dense] using search torch batch")
            return self._search_torch_batch(q, top_k)
        
        return [self._search_numpy_single(qq, top_k) for qq in q]
    
    
    def _search_numpy_single(self, q: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        """Single query numpy search."""
        if self._cache is not None:
            scores = np.dot(self._cache, q)
        else:
            N, D = self.embeddings.shape
            chunk = 100_000
            scores = np.empty(N, dtype=np.float32)
            for start in range(0, N, chunk):
                end = min(N, start + chunk)
                block = self._load_normalized_block(start, end)
                scores[start:end] = np.dot(block, q)
        
        if top_k >= len(scores):
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, top_k - 1)[:top_k]
            idx = idx[np.argsort(-scores[idx])]
        
        return [(self.ids[i], float(scores[i])) for i in idx]
    
    
    def _search_torch_single(self, q: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        """Single query GPU search."""
        tq = torch.from_numpy(q.astype(np.float32, copy=False))
        device = self._torch_cache.device
        tq = tq.to(device)
        scores = torch.mv(self._torch_cache, tq)
        scores_np = scores.cpu().numpy()
        
        if top_k >= scores_np.shape[0]:
            idx = np.argsort(-scores_np)
        else:
            idx = np.argpartition(-scores_np, top_k - 1)[:top_k]
            idx = idx[np.argsort(-scores_np[idx])]
        
        return [(self.ids[i], float(scores_np[i])) for i in idx]
    
    

    def _search_torch_batch(self, q_batch: np.ndarray, top_k: int):
        device = self._torch_cache.device

        # (B, D)
        tq = torch.from_numpy(q_batch.astype(np.float32, copy=False)).to(device)
        B = tq.shape[0]
        N = self._torch_cache.shape[0]

        chunk = 1_000_000

        # Store partial top-k per query
        # Each entry: (scores_tensor[B,top_k], indices_tensor[B,top_k])
        partial_scores = []
        partial_indices = []

        for start in range(0, N, chunk):
            end = min(N, start + chunk)

            block = self._torch_cache[start:end]  # (chunk, D)

            # Compute (B, chunk) block of scores
            scores = tq @ block.t()

            # ---- GPU top-k directly ----
            # keep only top-k from this chunk
            vals, idxs = torch.topk(scores, k=top_k, dim=1)

            # convert chunk-local idx -> global idx
            idxs = idxs + start

            partial_scores.append(vals)
            partial_indices.append(idxs)

            print(f"[search-dense-torch-batch] completed chunk {start} → {end}", end="\r")

        # Now merge all partial top-k lists
        # Concatenate all chunk-level results: shape becomes (B, num_chunks * top_k)
        all_scores = torch.cat(partial_scores, dim=1)
        all_indices = torch.cat(partial_indices, dim=1)

        # Final global top-k
        final_vals, final_idxs = torch.topk(all_scores, k=top_k, dim=1)

        # Map final_idxs into global indices
        final_doc_indices = torch.gather(all_indices, 1, final_idxs)

        # Move to CPU
        final_vals = final_vals.cpu().numpy()
        final_doc_indices = final_doc_indices.cpu().numpy()

        # Build final result list
        results = []
        for i in range(B):
            res = []
            for score, idx in zip(final_vals[i], final_doc_indices[i]):
                res.append((self.ids[int(idx)], float(score)))
            results.append(res)

        print("\n[search-dense-torch-batch] completed")
        return results

    
    # ================================================================
    # SIMPLE BINARY SEARCH
    # ================================================================
    
    def _build_binary_index(
        self, 
        overwrite: bool, 
        batch_size: int, 
        show_progress: bool
    ) -> Path:
        """Build simple binary quantization index."""
        packed_dim = (self.meta["dim"] + 7) // 8
        out_path = self._quant_dir / "binary_embeddings.dat"
        
        if out_path.exists() and not overwrite:
            raise FileExistsError(f"{out_path} exists. Set overwrite=True")
        
        print(f"[Binary] Building index at {out_path}")
        
        N = self.meta["num"]
        bin_map = np.memmap(
            str(out_path),
            dtype=np.uint8,
            mode="w+",
            shape=(N, packed_dim)
        )
        
        use_gpu = self.quant_config.use_gpu and _HAS_TORCH and torch.cuda.is_available()
        
        if use_gpu:
            self._build_binary_gpu(bin_map, packed_dim, batch_size, show_progress)
        else:
            self._build_binary_cpu(bin_map, packed_dim, batch_size, show_progress)
        
        bin_map.flush()
        
        # Save metadata
        self._binary_packed_dim = packed_dim
        meta = {
            "packed_dim": packed_dim,
            "bitorder": self.quant_config.bitorder,
            "method": "binary",
        }
        with open(self._quant_dir / "binary_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        
        print("[Binary] Index built successfully")
        return out_path
    
    
    def _build_binary_gpu(self, bin_map, packed_dim, batch_size, show_progress):
        """GPU-accelerated binary quantization."""
        device = "cuda"
        N = self.meta["num"]
        
        with tqdm(total=N, desc="Binary quantization (GPU)", disable=not show_progress) as pbar:
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                batch = np.array(self.embeddings[start:end], dtype=np.float32)
                
                t = torch.from_numpy(batch).to(device)
                norms = torch.norm(t, dim=1, keepdim=True).clamp_min(1e-12)
                t = t / norms
                signs = (t >= 0).to(torch.uint8).cpu().numpy()
                
                bits = np.packbits(signs, axis=1, bitorder=self.quant_config.bitorder)
                if bits.shape[1] < packed_dim:
                    padded = np.zeros((bits.shape[0], packed_dim), dtype=np.uint8)
                    padded[:, :bits.shape[1]] = bits
                    bits = padded
                
                bin_map[start:end] = bits
                pbar.update(end - start)
    
    
    def _build_binary_cpu(self, bin_map, packed_dim, batch_size, show_progress):
        """CPU binary quantization."""
        N = self.meta["num"]
        
        with tqdm(total=N, desc="Binary quantization (CPU)", disable=not show_progress) as pbar:
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                block = self._load_normalized_block(start, end)
                
                bits = np.packbits(block >= 0, axis=1, bitorder=self.quant_config.bitorder)
                if bits.shape[1] < packed_dim:
                    padded = np.zeros((bits.shape[0], packed_dim), dtype=np.uint8)
                    padded[:, :bits.shape[1]] = bits
                    bits = padded
                
                bin_map[start:end] = bits
                pbar.update(end - start)
    
    
    def _search_binary(self, q: np.ndarray, top_k: int, is_batch: bool):
        """Binary search dispatcher."""
        self._ensure_binary_index()
        
        if not is_batch:
            return self._search_binary_single(q, top_k)
        return [self._search_binary_single(qq, top_k) for qq in q]
    
    
    def _search_binary_single(self, q: np.ndarray, top_k: int) -> List[Tuple[str, float]]:
        """Single query binary search."""
        q_bits = self._pack_bits(q)
        
        N = self.meta["num"]
        D = self.meta["dim"]
        chunk = 100_000
        scores = np.empty(N, dtype=np.float32)
        
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            block = np.asarray(self._binary_embeddings[start:end])
            xor = np.bitwise_xor(block, q_bits)
            dists = _BITCOUNT_LUT[xor].sum(axis=1, dtype=np.int32)
            scores[start:end] = D - 2 * dists
        
        if top_k >= N:
            idx = np.argsort(-scores)
        else:
            idx = np.argpartition(-scores, top_k - 1)[:top_k]
            idx = idx[np.argsort(-scores[idx])]
        
        return [(self.ids[i], float(scores[i])) for i in idx]
    
    
    def _ensure_binary_index(self):
        """Load binary index if not already loaded."""
        if self._binary_embeddings is not None:
            return
        
        meta_path = self._quant_dir / "binary_meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                "Binary index not found. Run build_quantization_index() first."
            )
        
        with open(meta_path, "r") as f:
            meta = json.load(f)
        
        self._binary_packed_dim = meta["packed_dim"]
        bin_path = self._quant_dir / "binary_embeddings.dat"
        
        self._binary_embeddings = np.memmap(
            str(bin_path),
            dtype=np.uint8,
            mode="r",
            shape=(self.meta["num"], self._binary_packed_dim)
        )
    
    # ================================================================
    # RaBitQ SEARCH
    # ================================================================
    
    def _build_rabitq_index(
        self,
        training_queries: np.ndarray,
        training_doc_ids: Optional[List[List[int]]],
        overwrite: bool,
        batch_size: int,
        sample_size: int,
        show_progress: bool,
    ) -> Path:
        """Build RaBitQ index with training."""
        rabitq_dir = self._quant_dir / "rabitq"
        rabitq_dir.mkdir(exist_ok=True)
        
        centroids_path = rabitq_dir / "centroids.npy"
        if centroids_path.exists() and not overwrite:
            raise FileExistsError(f"{centroids_path} exists. Set overwrite=True")
        
        print(f"[RaBitQ] Training with {len(training_queries)} queries")
        
        # Step 1: Train centroids
        self._rabitq_centroids = self._train_rabitq_centroids(
            training_queries,
            training_doc_ids,
            sample_size,
            show_progress,
        )
        
        np.save(centroids_path, self._rabitq_centroids)
        print(f"[RaBitQ] Centroids saved to {centroids_path}")
        
        # Step 2: Quantize all documents
        print(f"[RaBitQ] Quantizing {self.meta['num']} documents")
        
        packed_dim = (self.meta["dim"] + 7) // 8
        assignments_path = rabitq_dir / "assignments.npy"
        codes_path = rabitq_dir / "binary_codes.dat"
        
        self._rabitq_assignments = np.zeros(self.meta["num"], dtype=np.uint16)
        codes_map = np.memmap(
            str(codes_path),
            dtype=np.uint8,
            mode="w+",
            shape=(self.meta["num"], packed_dim)
        )
        
        use_gpu = self.quant_config.use_gpu and _HAS_TORCH and torch.cuda.is_available()
        
        if use_gpu:
            self._build_rabitq_gpu(codes_map, packed_dim, batch_size, show_progress)
        else:
            self._build_rabitq_cpu(codes_map, packed_dim, batch_size, show_progress)
        
        codes_map.flush()
        np.save(assignments_path, self._rabitq_assignments)
        
        # Save metadata
        meta = {
            "packed_dim": packed_dim,
            "num_centroids": self.quant_config.num_centroids,
            "use_residual": self.quant_config.use_residual,
            "bitorder": self.quant_config.bitorder,
            "method": "rabitq",
        }
        with open(rabitq_dir / "rabitq_meta.json", "w") as f:
            json.dump(meta, f, indent=2)
        
        print("[RaBitQ] Index built successfully")
        return codes_path
    
    
    def _train_rabitq_centroids(
        self,
        training_queries: np.ndarray,
        training_doc_ids: Optional[List[List[int]]],
        sample_size: int,
        show_progress: bool,
    ) -> np.ndarray:
        """Train RaBitQ centroids using k-means."""
        # Normalize queries
        training_queries = self._normalize_matrix(training_queries)
        
        # Sample documents
        N = self.meta["num"]
        D = self.meta["dim"]
        
        if training_doc_ids:
            doc_indices = set()
            for doc_list in training_doc_ids:
                doc_indices.update(doc_list[:10])
            doc_indices = list(doc_indices)[:sample_size]
        else:
            doc_indices = np.random.choice(N, min(sample_size, N), replace=False)
        
        print(f"[RaBitQ] Loading {len(doc_indices)} training documents")
        training_docs = np.zeros((len(doc_indices), D), dtype=np.float32)
        
        for i, idx in enumerate(tqdm(doc_indices, desc="Loading docs", disable=not show_progress)):
            training_docs[i] = self.embeddings[idx]
        
        training_docs = self._normalize_matrix(training_docs)
        training_data = np.vstack([training_queries, training_docs])
        
        print(f"[RaBitQ] Running k-means on {training_data.shape[0]} vectors")
        
        use_gpu = self.quant_config.use_gpu and _HAS_TORCH and torch.cuda.is_available()
        return self._kmeans(
            training_data,
            self.quant_config.num_centroids,
            self.quant_config.train_iterations,
            use_gpu,
            show_progress,
        )
    
    
    def _kmeans(
        self,
        data: np.ndarray,
        k: int,
        iterations: int,
        use_gpu: bool,
        show_progress: bool,
    ) -> np.ndarray:
        """K-means clustering."""
        if use_gpu and _HAS_TORCH and torch.cuda.is_available():
            return self._kmeans_gpu(data, k, iterations, show_progress)
        return self._kmeans_cpu(data, k, iterations, show_progress)
    
    
    def _kmeans_gpu(self, data: np.ndarray, k: int, iterations: int, show_progress: bool) -> np.ndarray:
        """GPU k-means."""
        device = "cuda"
        data_t = torch.from_numpy(data).to(device)
        N, D = data.shape
        
        # K-means++ init
        centroids = self._kmeans_plusplus_init(data, k)
        centroids_t = torch.from_numpy(centroids).to(device)
        
        iterator = range(iterations)
        if show_progress:
            iterator = tqdm(iterator, desc="K-means")
        
        for _ in iterator:
            distances = torch.cdist(data_t, centroids_t)
            assignments = torch.argmin(distances, dim=1)
            
            new_centroids = torch.zeros_like(centroids_t)
            for c in range(k):
                mask = assignments == c
                if mask.sum() > 0:
                    new_centroids[c] = data_t[mask].mean(dim=0)
                else:
                    new_centroids[c] = data_t[torch.randint(N, (1,))]
            
            norms = torch.norm(new_centroids, dim=1, keepdim=True).clamp_min(1e-12)
            centroids_t = new_centroids / norms
        
        return centroids_t.cpu().numpy()
    
    
    def _kmeans_cpu(self, data: np.ndarray, k: int, iterations: int, show_progress: bool) -> np.ndarray:
        """CPU k-means."""
        N, D = data.shape
        centroids = self._kmeans_plusplus_init(data, k)
        
        iterator = range(iterations)
        if show_progress:
            iterator = tqdm(iterator, desc="K-means (CPU)")
        
        for _ in iterator:
            distances = np.zeros((N, k), dtype=np.float32)
            for c in range(k):
                distances[:, c] = np.linalg.norm(data - centroids[c], axis=1)
            
            assignments = np.argmin(distances, axis=1)
            
            new_centroids = np.zeros_like(centroids)
            for c in range(k):
                mask = assignments == c
                if mask.sum() > 0:
                    new_centroids[c] = data[mask].mean(axis=0)
                else:
                    new_centroids[c] = data[np.random.randint(N)]
            
            norms = np.linalg.norm(new_centroids, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            centroids = new_centroids / norms
        
        return centroids
    
    
    def _kmeans_plusplus_init(self, data: np.ndarray, k: int) -> np.ndarray:
        """K-means++ initialization."""
        N, D = data.shape
        centroids = np.zeros((k, D), dtype=np.float32)
        centroids[0] = data[np.random.randint(N)]
        
        for i in range(1, min(k, 10)):  # Only do k++ for first 10 to save time
            dists = np.array([np.linalg.norm(data - centroids[j], axis=1) for j in range(i)]).min(axis=0)
            probs = dists ** 2
            probs /= probs.sum()
            centroids[i] = data[np.random.choice(N, p=probs)]
        
        # Random for the rest
        if k > 10:
            centroids[10:] = data[np.random.choice(N, k - 10, replace=False)]
        
        return centroids
    
    
    def _build_rabitq_gpu(self, codes_map, packed_dim, batch_size, show_progress):
        """GPU RaBitQ quantization."""
        device = "cuda"
        centroids_t = torch.from_numpy(self._rabitq_centroids).to(device)
        N = self.meta["num"]
        
        with tqdm(total=N, desc="RaBitQ quantization (GPU)", disable=not show_progress) as pbar:
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                
                batch = np.array(self.embeddings[start:end], dtype=np.float32)
                batch = self._normalize_matrix(batch)
                batch_t = torch.from_numpy(batch).to(device)
                
                distances = torch.cdist(batch_t, centroids_t)
                assignments = torch.argmin(distances, dim=1)
                self._rabitq_assignments[start:end] = assignments.cpu().numpy()
                
                if self.quant_config.use_residual:
                    assigned_centroids = centroids_t[assignments]
                    residuals = batch_t - assigned_centroids
                    norms = torch.norm(residuals, dim=1, keepdim=True).clamp_min(1e-12)
                    to_quantize = residuals / norms
                else:
                    to_quantize = batch_t
                
                signs = (to_quantize >= 0).to(torch.uint8).cpu().numpy()
                bits = np.packbits(signs, axis=1, bitorder=self.quant_config.bitorder)
                
                if bits.shape[1] < packed_dim:
                    padded = np.zeros((bits.shape[0], packed_dim), dtype=np.uint8)
                    padded[:, :bits.shape[1]] = bits
                    bits = padded
                
    
    def _build_rabitq_cpu(self, codes_map, packed_dim, batch_size, show_progress):
        """CPU RaBitQ quantization."""
        N = self.meta["num"]
        
        with tqdm(total=N, desc="RaBitQ quantization (CPU)", disable=not show_progress) as pbar:
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                
                batch = self._load_normalized_block(start, end)
                
                distances = np.zeros((batch.shape[0], self._rabitq_centroids.shape[0]))
                for c in range(self._rabitq_centroids.shape[0]):
                    distances[:, c] = np.linalg.norm(batch - self._rabitq_centroids[c], axis=1)
                
                assignments = np.argmin(distances, axis=1)
                self._rabitq_assignments[start:end] = assignments
                
                if self.quant_config.use_residual:
                    assigned_centroids = self._rabitq_centroids[assignments]
                    residuals = batch - assigned_centroids
                    norms = np.linalg.norm(residuals, axis=1, keepdims=True)
                    norms[norms < 1e-12] = 1.0
                    to_quantize = residuals / norms
                else:
                    to_quantize = batch
                
                signs = (to_quantize >= 0).astype(np.uint8)
                bits = np.packbits(signs, axis=1, bitorder=self.quant_config.bitorder)
                
                if bits.shape[1] < packed_dim:
                    padded = np.zeros((bits.shape[0], packed_dim), dtype=np.uint8)
                    padded[:, :bits.shape[1]] = bits
                    bits = padded
                
                codes_map[start:end] = bits
                pbar.update(end - start)
    
    
    def _search_rabitq(self, q: np.ndarray, top_k: int, is_batch: bool, rerank_factor: int):
        """RaBitQ search dispatcher."""
        self._ensure_rabitq_index()
        
        if not is_batch:
            return self._search_rabitq_single(q, top_k, rerank_factor)
        return [self._search_rabitq_single(qq, top_k, rerank_factor) for qq in q]
    
    
    def _search_rabitq_single(
        self,
        query: np.ndarray,
        top_k: int,
        rerank_factor: int,
    ) -> List[Tuple[str, float]]:
        """Single query RaBitQ search with reranking."""
        # Find nearest centroid for query
        distances = np.linalg.norm(self._rabitq_centroids - query, axis=1)
        query_centroid_idx = int(np.argmin(distances))
        
        # Compute query residual
        if self.quant_config.use_residual:
            query_residual = query - self._rabitq_centroids[query_centroid_idx]
            query_residual = self._normalize_vector(query_residual)
            query_to_quantize = query_residual
        else:
            query_to_quantize = query
        
        # Quantize query
        query_bits = self._pack_bits(query_to_quantize)
        
        # Binary search: retrieve top candidates
        candidates_k = min(top_k * rerank_factor, self.meta["num"])
        candidate_indices = self._rabitq_binary_search(query_bits, candidates_k)
        
        # Rerank with exact dot product
        scores = np.zeros(len(candidate_indices), dtype=np.float32)
        for i, idx in enumerate(candidate_indices):
            doc_vec = self.embeddings[idx]
            doc_vec = self._normalize_vector(doc_vec)
            scores[i] = np.dot(query, doc_vec)
        
        # Get top-k after reranking
        if top_k >= len(scores):
            top_indices = np.argsort(-scores)
        else:
            top_indices = np.argpartition(-scores, top_k - 1)[:top_k]
            top_indices = top_indices[np.argsort(-scores[top_indices])]
        
        return [(self.ids[candidate_indices[i]], float(scores[i])) for i in top_indices]
    
    
    def _rabitq_binary_search(self, query_bits: np.ndarray, top_k: int) -> List[int]:
        """Fast binary search for RaBitQ."""
        N = self.meta["num"]
        D = self.meta["dim"]
        chunk = 100_000
        
        all_indices = []
        all_scores = []
        
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            block = np.asarray(self._rabitq_codes[start:end])
            
            xor = np.bitwise_xor(block, query_bits)
            dists = _BITCOUNT_LUT[xor].sum(axis=1)
            scores = D - 2 * dists
            
            all_indices.append(np.arange(start, end))
            all_scores.append(scores)
        
        all_indices = np.concatenate(all_indices)
        all_scores = np.concatenate(all_scores)
        
        if top_k >= len(all_scores):
            top_idx = np.argsort(-all_scores)
        else:
            top_idx = np.argpartition(-all_scores, top_k - 1)[:top_k]
            top_idx = top_idx[np.argsort(-all_scores[top_idx])]
        
        return all_indices[top_idx].tolist()
    
    
    def _ensure_rabitq_index(self):
        """Load RaBitQ index if not already loaded."""
        rabitq_dir = self._quant_dir / "rabitq"
        
        if self._rabitq_centroids is None:
            centroids_path = rabitq_dir / "centroids.npy"
            if not centroids_path.exists():
                raise FileNotFoundError(
                    "RaBitQ index not found. Run build_quantization_index() with training_queries first."
                )
            self._rabitq_centroids = np.load(centroids_path)
        
        if self._rabitq_assignments is None:
            assignments_path = rabitq_dir / "assignments.npy"
            self._rabitq_assignments = np.load(assignments_path)
        
        if self._rabitq_codes is None:
            meta_path = rabitq_dir / "rabitq_meta.json"
            with open(meta_path, "r") as f:
                meta = json.load(f)
            
            packed_dim = meta["packed_dim"]
            codes_path = rabitq_dir / "binary_codes.dat"
            
            self._rabitq_codes = np.memmap(
                str(codes_path),
                dtype=np.uint8,
                mode="r",
                shape=(self.meta["num"], packed_dim)
            )
    
    # ================================================================
    # UTILITIES
    # ================================================================
    
    def _try_load_quantization_index(self):
        """Try to auto-load existing quantization index."""
        try:
            if self.index_type == "binary":
                self._ensure_binary_index()
            elif self.index_type == "rabitq":
                self._ensure_rabitq_index()
        except FileNotFoundError:
            pass  # Index not built yet
    
    
    def _prepare_queries(self, query_emb: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Normalize and prepare query."""
        q = np.asarray(query_emb, dtype=np.float32)
        if q.ndim == 1:
            return self._normalize_vector(q), False
        elif q.ndim == 2:
            return self._normalize_matrix(q), True
        else:
            raise ValueError("query_emb must be 1D or 2D array")
    
    
    def _pack_bits(self, vec: np.ndarray) -> np.ndarray:
        """Pack a vector into binary representation."""
        normalized = self._normalize_vector(vec)
        bits = np.packbits(normalized >= 0, axis=-1, bitorder=self.quant_config.bitorder)
        
        packed_dim = self._binary_packed_dim or (self.meta["dim"] + 7) // 8
        
        if bits.shape[0] == packed_dim:
            return bits.astype(np.uint8, copy=False)
        
        padded = np.zeros(packed_dim, dtype=np.uint8)
        padded[:bits.shape[0]] = bits
        return padded
    
    
    def _load_normalized_block(self, start: int, end: int) -> np.ndarray:
        """Load and normalize a block of embeddings."""
        block = np.array(self.embeddings[start:end], dtype=np.float32, copy=True)
        if block.size == 0:
            return block
        return self._normalize_matrix(block)
    
    
    def _normalize_vector(self, vec: np.ndarray) -> np.ndarray:
        """Normalize a single vector."""
        vec = vec.astype(np.float32, copy=False)
        norm = np.linalg.norm(vec)
        if norm <= _EPS:
            return vec
        return vec / norm
    
    
    def _normalize_matrix(self, mat: np.ndarray) -> np.ndarray:
        """Normalize rows of a matrix."""
        if mat.ndim != 2:
            raise ValueError("Expected 2D array for normalization")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.clip(norms, _EPS, None)
        mat = mat / norms
        return mat


if __name__ == "__main__":
    """
    Quick start guide for building RaBitQ index.
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Embedding Index with RaBitQ support")
    parser.add_argument("--data-dir", required=True, help="Path to embeddings directory")
    parser.add_argument(
        "--index-type", 
        choices=["standard", "binary", "rabitq"],
        default="standard",
        help="Type of index to use"
    )
    parser.add_argument("--build", action="store_true", help="Build quantization index")
    parser.add_argument(
        "--training-queries",
        help="Path to training queries .npy file (required for RaBitQ)"
    )
    parser.add_argument("--num-centroids", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=50_000)
    parser.add_argument("--sample-size", type=int, default=100_000)
    parser.add_argument("--overwrite", action="store_true")
    
    args = parser.parse_args()
    
    # Create config
    if args.index_type == "rabitq":
        config = QuantizationConfig(
            method="rabitq",
            num_centroids=args.num_centroids,
            use_residual=True,
            train_iterations=20,
            use_gpu=True
        )
    elif args.index_type == "binary":
        config = QuantizationConfig(
            method="binary",
            use_gpu=True
        )
    else:
        config = None
    
    # Initialize index
    index = EmbeddingIndex(
        data_dir=args.data_dir,
        index_type=args.index_type,
        quantization_config=config
    )
    
    # Build if requested
    if args.build:
        if args.index_type == "rabitq":
            if not args.training_queries:
                raise ValueError("--training-queries required for RaBitQ")
            
            training_queries = np.load(args.training_queries)
            print(f"Loaded {len(training_queries)} training queries")
            
            index.build_quantization_index(
                training_queries=training_queries,
                overwrite=args.overwrite,
                batch_size=args.batch_size,
                sample_size=args.sample_size,
                show_progress=True
            )
        else:
            index.build_quantization_index(
                overwrite=args.overwrite,
                batch_size=args.batch_size,
                show_progress=True
            )
        
        print(f"✓ {args.index_type} index built successfully!")
    
    print(f"\nIndex ready. Type: {args.index_type}")
    print(f"Total embeddings: {index.meta['num']:,}")
    print(f"Dimension: {index.meta['dim']}")