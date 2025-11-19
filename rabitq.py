"""
RaBitQ: Residual-Aware Binary Quantization for High-Dimensional Vectors
------------------------------------------------------------------------

Key innovations:
1. Learn optimal centroids from training data
2. Quantize residuals (vector - centroid) instead of raw vectors
3. Store centroid assignments for better reconstruction
4. Support multi-codebook for improved accuracy

Based on the paper: "RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search"
"""

from __future__ import annotations
from typing import List, Tuple, Optional, Dict, Literal
import json
import numpy as np
import os
from pathlib import Path
from dataclasses import dataclass, asdict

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
            self.total = total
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
class RaBitQConfig:
    """Configuration for RaBitQ quantization."""
    num_centroids: int = 256  # Number of centroids to learn
    num_subvectors: int = 1   # Number of subvector splits (for multi-codebook)
    use_residual: bool = True  # Whether to quantize residuals
    train_iterations: int = 20  # K-means iterations
    centroid_norm_threshold: float = 0.1  # Min norm for valid centroids
    use_gpu: bool = True  # Use GPU for training if available
    bitorder: str = "little"
    
    def to_dict(self) -> dict:
        return asdict(self)


class RaBitQIndex:
    """
    RaBitQ quantization index that learns optimal centroids and quantizes residuals.
    
    Architecture:
    1. Learn centroids using k-means on training data
    2. Assign each vector to nearest centroid
    3. Quantize residual (vector - centroid) to binary
    4. Store: binary codes + centroid assignments + centroids
    """
    
    def __init__(
        self,
        data_dir: str,
        config: Optional[RaBitQConfig] = None,
        rabitq_path: Optional[str] = None,
    ):
        self.data_dir = Path(data_dir)
        self.config = config or RaBitQConfig()
        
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
        
        # Load IDs
        ids_path = self.data_dir / "ids.txt"
        if ids_path.exists():
            with open(ids_path, "r", encoding="utf-8") as f:
                self.ids = [line.strip() for line in f]
        else:
            self.ids = [str(i) for i in range(shape[0])]
        
        # RaBitQ specific paths
        self._rabitq_dir = Path(rabitq_path) if rabitq_path else (self.data_dir / "rabitq")
        self._rabitq_dir.mkdir(exist_ok=True)
        
        # RaBitQ data structures (loaded lazily)
        self.centroids: Optional[np.ndarray] = None
        self.centroid_assignments: Optional[np.ndarray] = None
        self.binary_codes: Optional[np.memmap] = None
        self._packed_dim: Optional[int] = None
        
    # ============================================================
    # TRAINING: Learn Centroids from Query/Doc Pairs
    # ============================================================
    
    def train(
        self,
        training_queries: np.ndarray,
        training_doc_ids: Optional[List[List[int]]] = None,
        sample_size: int = 100_000,
        show_progress: bool = True,
    ):
        """
        Train RaBitQ centroids using k-means on training data.
        
        Args:
            training_queries: (N_train, D) array of query embeddings
            training_doc_ids: Optional list of relevant doc indices per query
            sample_size: Number of document embeddings to sample for training
            show_progress: Show progress bars
        """
        print(f"[RaBitQ] Training with {len(training_queries)} queries")
        print(f"[RaBitQ] Config: {self.config.num_centroids} centroids, "
              f"residual={self.config.use_residual}")
        
        # Normalize training queries
        training_queries = self._normalize_matrix(training_queries)
        
        # Sample document embeddings for training
        N = self.meta["num"]
        D = self.meta["dim"]
        
        if training_doc_ids:
            # Use relevant docs from training pairs
            doc_indices = set()
            for doc_list in training_doc_ids:
                doc_indices.update(doc_list[:10])  # Top 10 per query
            doc_indices = list(doc_indices)[:sample_size]
        else:
            # Random sampling
            doc_indices = np.random.choice(N, min(sample_size, N), replace=False)
        
        print(f"[RaBitQ] Loading {len(doc_indices)} document embeddings for training...")
        training_docs = np.zeros((len(doc_indices), D), dtype=np.float32)
        
        for i, idx in enumerate(tqdm(doc_indices, desc="Loading training docs", disable=not show_progress)):
            training_docs[i] = self.embeddings[idx]
        
        training_docs = self._normalize_matrix(training_docs)
        
        # Combine queries and docs for centroid learning
        training_data = np.vstack([training_queries, training_docs])
        print(f"[RaBitQ] Training on {training_data.shape[0]} vectors")
        
        # Learn centroids using k-means
        self.centroids = self._kmeans(
            training_data,
            k=self.config.num_centroids,
            iterations=self.config.train_iterations,
            use_gpu=self.config.use_gpu and _HAS_TORCH,
            show_progress=show_progress,
        )
        
        # Save centroids
        centroids_path = self._rabitq_dir / "centroids.npy"
        np.save(centroids_path, self.centroids)
        print(f"[RaBitQ] Centroids saved to {centroids_path}")
        
        # Save config
        config_path = self._rabitq_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(self.config.to_dict(), f, indent=2)
        print(f"[RaBitQ] Config saved to {config_path}")
    
    
    def _kmeans(
        self,
        data: np.ndarray,
        k: int,
        iterations: int = 20,
        use_gpu: bool = True,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        K-means clustering with GPU acceleration.
        
        Returns: (k, D) array of centroids
        """
        N, D = data.shape
        
        if use_gpu and _HAS_TORCH and torch.cuda.is_available():
            return self._kmeans_gpu(data, k, iterations, show_progress)
        else:
            return self._kmeans_cpu(data, k, iterations, show_progress)
    
    
    def _kmeans_gpu(
        self,
        data: np.ndarray,
        k: int,
        iterations: int,
        show_progress: bool,
    ) -> np.ndarray:
        """GPU-accelerated k-means using PyTorch."""
        device = "cuda"
        data_t = torch.from_numpy(data).to(device)
        N, D = data.shape
        
        # Initialize centroids with k-means++
        centroids = self._kmeans_plus_plus_init(data, k)
        centroids_t = torch.from_numpy(centroids).to(device)
        
        iterator = range(iterations)
        if show_progress:
            iterator = tqdm(iterator, desc="K-means iterations")
        
        for iteration in iterator:
            # Assign points to nearest centroid
            # distances: (N, k)
            distances = torch.cdist(data_t, centroids_t)
            assignments = torch.argmin(distances, dim=1)
            
            # Update centroids
            new_centroids = torch.zeros_like(centroids_t)
            for c in range(k):
                mask = assignments == c
                if mask.sum() > 0:
                    new_centroids[c] = data_t[mask].mean(dim=0)
                else:
                    # Reinitialize empty centroid
                    new_centroids[c] = data_t[torch.randint(N, (1,))]
            
            # Normalize centroids
            norms = torch.norm(new_centroids, dim=1, keepdim=True).clamp_min(1e-12)
            centroids_t = new_centroids / norms
        
        return centroids_t.cpu().numpy()
    
    
    def _kmeans_cpu(
        self,
        data: np.ndarray,
        k: int,
        iterations: int,
        show_progress: bool,
    ) -> np.ndarray:
        """CPU k-means implementation."""
        N, D = data.shape
        
        # Initialize with k-means++
        centroids = self._kmeans_plus_plus_init(data, k)
        
        iterator = range(iterations)
        if show_progress:
            iterator = tqdm(iterator, desc="K-means iterations (CPU)")
        
        for iteration in iterator:
            # Assign to nearest centroid
            distances = np.zeros((N, k), dtype=np.float32)
            for c in range(k):
                distances[:, c] = np.linalg.norm(data - centroids[c], axis=1)
            
            assignments = np.argmin(distances, axis=1)
            
            # Update centroids
            new_centroids = np.zeros_like(centroids)
            for c in range(k):
                mask = assignments == c
                if mask.sum() > 0:
                    new_centroids[c] = data[mask].mean(axis=0)
                else:
                    new_centroids[c] = data[np.random.randint(N)]
            
            # Normalize
            norms = np.linalg.norm(new_centroids, axis=1, keepdims=True)
            norms[norms < 1e-12] = 1.0
            centroids = new_centroids / norms
        
        return centroids
    
    
    def _kmeans_plus_plus_init(self, data: np.ndarray, k: int) -> np.ndarray:
        """K-means++ initialization for better starting centroids."""
        N, D = data.shape
        centroids = np.zeros((k, D), dtype=np.float32)
        
        # First centroid: random
        centroids[0] = data[np.random.randint(N)]
        
        for i in range(1, k):
            # Distance to nearest existing centroid
            distances = np.array([
                np.linalg.norm(data - centroids[j], axis=1).min()
                for j in range(i)
            ]).min(axis=0)
            
            # Sample proportional to squared distance
            probs = distances ** 2
            probs /= probs.sum()
            centroids[i] = data[np.random.choice(N, p=probs)]
        
        return centroids
    
    
    # ============================================================
    # BUILD INDEX: Quantize All Embeddings
    # ============================================================
    
    def build_index(
        self,
        overwrite: bool = False,
        batch_size: int = 50_000,
        show_progress: bool = True,
    ):
        """
        Build RaBitQ index for all embeddings:
        1. Assign each vector to nearest centroid
        2. Compute residual (vector - centroid)
        3. Quantize residual to binary
        """
        # Load centroids
        self._load_centroids()
        
        N = self.meta["num"]
        D = self.meta["dim"]
        packed_dim = (D + 7) // 8
        self._packed_dim = packed_dim
        
        # Output paths
        assignments_path = self._rabitq_dir / "assignments.npy"
        binary_path = self._rabitq_dir / "binary_codes.dat"
        
        if assignments_path.exists() and not overwrite:
            raise FileExistsError(f"{assignments_path} exists. Set overwrite=True")
        
        print(f"[RaBitQ] Building index for {N:,} vectors")
        print(f"[RaBitQ] Packed dimension: {packed_dim} bytes per vector")
        
        # Prepare output arrays
        self.centroid_assignments = np.zeros(N, dtype=np.uint16)  # Supports up to 65k centroids
        binary_mmap = np.memmap(
            str(binary_path),
            dtype=np.uint8,
            mode="w+",
            shape=(N, packed_dim)
        )
        
        # Process in batches
        use_gpu = self.config.use_gpu and _HAS_TORCH and torch.cuda.is_available()
        
        if use_gpu:
            self._build_index_gpu(binary_mmap, batch_size, show_progress)
        else:
            self._build_index_cpu(binary_mmap, batch_size, show_progress)
        
        binary_mmap.flush()
        
        # Save assignments
        np.save(assignments_path, self.centroid_assignments)
        print(f"[RaBitQ] Assignments saved to {assignments_path}")
        
        # Update metadata
        rabitq_meta = {
            "packed_dim": packed_dim,
            "num_centroids": self.config.num_centroids,
            "use_residual": self.config.use_residual,
            "bitorder": self.config.bitorder,
        }
        
        meta_path = self._rabitq_dir / "rabitq_meta.json"
        with open(meta_path, "w") as f:
            json.dump(rabitq_meta, f, indent=2)
        
        print("[RaBitQ] Index build complete!")
    
    
    def _build_index_gpu(
        self,
        binary_mmap: np.memmap,
        batch_size: int,
        show_progress: bool,
    ):
        """GPU-accelerated index building."""
        device = "cuda"
        centroids_t = torch.from_numpy(self.centroids).to(device)
        N = self.meta["num"]
        
        with tqdm(total=N, desc="Building RaBitQ index (GPU)", disable=not show_progress) as pbar:
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                
                # Load and normalize batch
                batch = np.array(self.embeddings[start:end], dtype=np.float32)
                batch = self._normalize_matrix(batch)
                batch_t = torch.from_numpy(batch).to(device)
                
                # Find nearest centroid
                distances = torch.cdist(batch_t, centroids_t)
                assignments = torch.argmin(distances, dim=1)
                self.centroid_assignments[start:end] = assignments.cpu().numpy()
                
                # Compute residuals
                if self.config.use_residual:
                    assigned_centroids = centroids_t[assignments]
                    residuals = batch_t - assigned_centroids
                    # Normalize residuals
                    norms = torch.norm(residuals, dim=1, keepdim=True).clamp_min(1e-12)
                    residuals = residuals / norms
                    to_quantize = residuals
                else:
                    to_quantize = batch_t
                
                # Quantize to binary
                signs = (to_quantize >= 0).to(torch.uint8).cpu().numpy()
                bits = np.packbits(signs, axis=1, bitorder=self.config.bitorder)
                
                # Pad if needed
                if bits.shape[1] < self._packed_dim:
                    padded = np.zeros((bits.shape[0], self._packed_dim), dtype=np.uint8)
                    padded[:, :bits.shape[1]] = bits
                    bits = padded
                
                binary_mmap[start:end] = bits
                pbar.update(end - start)
    
    
    def _build_index_cpu(
        self,
        binary_mmap: np.memmap,
        batch_size: int,
        show_progress: bool,
    ):
        """CPU index building."""
        N = self.meta["num"]
        
        with tqdm(total=N, desc="Building RaBitQ index (CPU)", disable=not show_progress) as pbar:
            for start in range(0, N, batch_size):
                end = min(start + batch_size, N)
                
                # Load and normalize
                batch = np.array(self.embeddings[start:end], dtype=np.float32)
                batch = self._normalize_matrix(batch)
                
                # Find nearest centroid
                distances = np.zeros((batch.shape[0], self.centroids.shape[0]))
                for c in range(self.centroids.shape[0]):
                    distances[:, c] = np.linalg.norm(batch - self.centroids[c], axis=1)
                
                assignments = np.argmin(distances, axis=1)
                self.centroid_assignments[start:end] = assignments
                
                # Compute residuals
                if self.config.use_residual:
                    assigned_centroids = self.centroids[assignments]
                    residuals = batch - assigned_centroids
                    norms = np.linalg.norm(residuals, axis=1, keepdims=True)
                    norms[norms < 1e-12] = 1.0
                    residuals = residuals / norms
                    to_quantize = residuals
                else:
                    to_quantize = batch
                
                # Quantize
                signs = (to_quantize >= 0).astype(np.uint8)
                bits = np.packbits(signs, axis=1, bitorder=self.config.bitorder)
                
                if bits.shape[1] < self._packed_dim:
                    padded = np.zeros((bits.shape[0], self._packed_dim), dtype=np.uint8)
                    padded[:, :bits.shape[1]] = bits
                    bits = padded
                
                binary_mmap[start:end] = bits
                pbar.update(end - start)
    
    
    # ============================================================
    # SEARCH: Query Processing
    # ============================================================
    
    def search(
        self,
        query_emb: np.ndarray,
        top_k: int = 10,
        rerank_factor: int = 10,
    ) -> List[Tuple[str, float]]:
        """
        Search using RaBitQ index.
        
        Args:
            query_emb: (D,) or (B, D) query embedding(s)
            top_k: Number of results to return
            rerank_factor: Retrieve top_k * rerank_factor with binary, then rerank
        
        Returns:
            List of (id, score) tuples
        """
        # Load index if needed
        self._ensure_index_loaded()
        
        # Prepare query
        q, is_batch = self._prepare_query(query_emb)
        
        if is_batch:
            return [self._search_single(qi, top_k, rerank_factor) for qi in q]
        else:
            return self._search_single(q, top_k, rerank_factor)
    
    
    def _search_single(
        self,
        query: np.ndarray,
        top_k: int,
        rerank_factor: int,
    ) -> List[Tuple[str, float]]:
        """Single query search with binary + reranking."""
        # Find nearest centroid for query
        query_centroid_idx = self._find_nearest_centroid(query)
        
        # Compute query residual
        if self.config.use_residual:
            query_residual = query - self.centroids[query_centroid_idx]
            query_residual = self._normalize_vector(query_residual)
            query_to_quantize = query_residual
        else:
            query_to_quantize = query
        
        # Quantize query
        query_bits = self._quantize_vector(query_to_quantize)
        
        # Binary search: retrieve top candidates
        candidates_k = min(top_k * rerank_factor, self.meta["num"])
        candidate_ids = self._binary_search(query_bits, candidates_k)
        
        # Rerank with exact dot product
        candidate_indices = candidate_ids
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
    
    
    def _binary_search(self, query_bits: np.ndarray, top_k: int) -> List[int]:
        """Fast binary search using Hamming distance."""
        N = self.meta["num"]
        D = self.meta["dim"]
        chunk = 100_000
        
        all_indices = []
        all_scores = []
        
        for start in range(0, N, chunk):
            end = min(N, start + chunk)
            block = np.asarray(self.binary_codes[start:end])
            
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
    
    
    # ============================================================
    # UTILITIES
    # ============================================================
    
    def _load_centroids(self):
        """Load centroids from disk."""
        if self.centroids is not None:
            return
        
        centroids_path = self._rabitq_dir / "centroids.npy"
        if not centroids_path.exists():
            raise FileNotFoundError(
                f"Centroids not found at {centroids_path}. Run train() first."
            )
        
        self.centroids = np.load(centroids_path)
        print(f"[RaBitQ] Loaded {self.centroids.shape[0]} centroids")
    
    
    def _ensure_index_loaded(self):
        """Load RaBitQ index structures."""
        self._load_centroids()
        
        if self.centroid_assignments is None:
            assignments_path = self._rabitq_dir / "assignments.npy"
            self.centroid_assignments = np.load(assignments_path)
        
        if self.binary_codes is None:
            binary_path = self._rabitq_dir / "binary_codes.dat"
            meta_path = self._rabitq_dir / "rabitq_meta.json"
            
            with open(meta_path, "r") as f:
                rabitq_meta = json.load(f)
            
            self._packed_dim = rabitq_meta["packed_dim"]
            self.binary_codes = np.memmap(
                str(binary_path),
                dtype=np.uint8,
                mode="r",
                shape=(self.meta["num"], self._packed_dim)
            )
    
    
    def _find_nearest_centroid(self, vec: np.ndarray) -> int:
        """Find nearest centroid to a vector."""
        distances = np.linalg.norm(self.centroids - vec, axis=1)
        return int(np.argmin(distances))
    
    
    def _quantize_vector(self, vec: np.ndarray) -> np.ndarray:
        """Quantize a vector to binary."""
        signs = (vec >= 0).astype(np.uint8)
        bits = np.packbits(signs, axis=-1, bitorder=self.config.bitorder)
        
        if bits.shape[0] < self._packed_dim:
            padded = np.zeros(self._packed_dim, dtype=np.uint8)
            padded[:bits.shape[0]] = bits
            return padded
        
        return bits
    
    
    def _prepare_query(self, query: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Normalize and prepare query."""
        q = np.asarray(query, dtype=np.float32)
        if q.ndim == 1:
            return self._normalize_vector(q), False
        elif q.ndim == 2:
            return self._normalize_matrix(q), True
        else:
            raise ValueError("Query must be 1D or 2D")
    
    
    def _normalize_vector(self, vec: np.ndarray) -> np.ndarray:
        """Normalize a single vector."""
        norm = np.linalg.norm(vec)
        if norm < _EPS:
            return vec
        return vec / norm
    
    
    def _normalize_matrix(self, mat: np.ndarray) -> np.ndarray:
        """Normalize rows of a matrix."""
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms < _EPS] = 1.0
        return mat / norms


# ============================================================
# USAGE EXAMPLE
# ============================================================

if __name__ == "__main__":
    """
    Example usage:
    
    # 1. Train RaBitQ on query/doc pairs
    index = RaBitQIndex(
        data_dir="./embeddings",
        config=RaBitQConfig(num_centroids=256, use_residual=True)
    )
    
    # Load training queries (e.g., from a dataset)
    training_queries = np.load("training_queries.npy")
    training_doc_ids = [...] # Optional: relevant doc IDs per query
    
    index.train(training_queries, training_doc_ids)
    
    # 2. Build index for all documents
    index.build_index()
    
    # 3. Search
    query = np.random.randn(768)
    results = index.search(query, top_k=10)
    print(results)
    """
    pass