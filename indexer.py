#!/usr/bin/env python3
"""
High-Performance Hamming Index
------------------------------------

Features:
    ✓ GPU-accelerated search (H100/Hopper optimized)
    ✓ Fully vectorized batch search
    ✓ CPU fallback uses all cores (220 core optimized)
    ✓ Memory-mapped binary codes
    ✓ Fast sign-bit quantization using packbits
    ✓ Streams DB in large chunks for maximum throughput
"""

from __future__ import annotations
import numpy as np
import json
import multiprocessing
from pathlib import Path
from typing import Optional
import heapq

from joblib import Parallel, delayed

try:
    import torch

    _HAS_TORCH = True
except Exception:
    _HAS_TORCH = False

try:
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False

# -----------------------------------------------
# Precomputed popcount LUT for uint8 (0–255)
# -----------------------------------------------
_BITCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


from dataclasses import dataclass, asdict


@dataclass
class QuantizationConfig:
    method: str = "none"  # "binary" or "rabitq"
    bitorder: str = "little"  # bit packing order
    num_centroids: int = 256  # RaBitQ
    train_iterations: int = 20  # RaBitQ KMeans
    use_residual: bool = True  # RaBitQ residuals
    use_gpu: bool = True  # GPU accel where possible

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)


_BITCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


# ============================================================
# Base class: provides normalization & common query utilities
# ============================================================
class EmbeddingIndexBase:
    def __init__(
        self, data_dir: str, quant_config: Optional[QuantizationConfig] = None
    ):
        self.data_dir = Path(data_dir)

        # Load meta.json
        meta_path = self.data_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing meta.json in {data_dir}")
        with open(meta_path) as f:
            self.meta = json.load(f)

        # Load dense embeddings (float32 memmap)
        num = self.meta["num"]
        dim = self.meta["dim"]
        emb_path = self.data_dir / "embeddings.dat"

        self.embeddings = np.memmap(
            str(emb_path), dtype="float32", mode="r", shape=(num, dim)
        )

        # Load ids
        ids_path = self.data_dir / "ids.txt"
        if ids_path.exists():
            with open(ids_path) as f:
                self.ids = [x.strip() for x in f]
        else:
            # fallback: "0", "1", ...
            self.ids = [str(i) for i in range(num)]
        self.cfg = quant_config or QuantizationConfig(method="none")

    # --------------------------
    # Row / vector normalization
    # --------------------------
    def _norm_rows(self, X: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-12, None)
        return X / norms

    def _norm_vec(self, v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v)
        if n <= 1e-12:
            return v
        return v / n

    # --------------------------
    # Query prep
    # --------------------------
    def _prepare_queries(self, q: np.ndarray):
        q = np.asarray(q, dtype=np.float32)

        if q.ndim == 1:  # single query
            return self._norm_vec(q), False
        if q.ndim == 2:  # batch
            return self._norm_rows(q), True
        raise ValueError("query must be 1D or 2D array")


# =====================================================================
#                   OPTIMIZED BINARY HAMMING INDEX
# =====================================================================


# ================================================================
# FINAL BINARY HAMMING INDEX (H100 optimized)
# ================================================================
class EmbeddingIndexBinary(EmbeddingIndexBase):
    def __init__(self, data_dir: str, quant_config=None):
        super().__init__(data_dir, quant_config)

        self.quant_dir = self.data_dir / "binary"
        self.quant_dir.mkdir(exist_ok=True)

        self._bin = None
        self._packed_dim = None
        self._gpu_lut = None

        self._try_load()

    # ---------------------------------------------------------------
    # GPU LUT
    # ---------------------------------------------------------------
    def _ensure_gpu_lut(self):
        if self._gpu_lut is not None:
            self._gpu_lut = self._gpu_lut.reshape(256).contiguous()
            return

        if not (_HAS_TORCH and torch.cuda.is_available()):
            return

        lut = (
            torch.tensor(
                [bin(i).count("1") for i in range(256)],
                dtype=torch.uint8,
                device="cuda",
            )
            .reshape(256)
            .contiguous()
        )

        self._gpu_lut = lut

    # ---------------------------------------------------------------
    # BUILD
    # ---------------------------------------------------------------
    def build(self, overwrite=False, batch=500_000):
        N = self.meta["num"]
        D = self.meta["dim"]
        P = (D + 7) // 8
        out_path = self.quant_dir / "codes.dat"

        if out_path.exists() and not overwrite:
            raise FileExistsError("Binary index already exists.")

        print(f"[Binary Build] N={N:,}, dim={D}, packed={P}")

        use_gpu = _HAS_TORCH and torch.cuda.is_available()

        if use_gpu:
            print("[Binary Build] Normalizing DB on GPU…")
            X_t = torch.from_numpy(np.asarray(self.embeddings, dtype=np.float32)).cuda(
                non_blocking=True
            )
            X_t = torch.nn.functional.normalize(X_t, p=2, dim=1)
        else:
            print("[Binary Build] Normalizing DB on CPU…")
            X_cpu = self._norm_rows(np.array(self.embeddings, copy=True))

        codes = np.memmap(str(out_path), dtype="uint8", mode="w+", shape=(N, P))

        ranges = [(s, min(s + batch, N)) for s in range(0, N, batch)]

        def process(start, end):
            if use_gpu:
                blk = X_t[start:end]
                signs = (blk >= 0).to(torch.uint8).cpu().numpy()
            else:
                signs = (X_cpu[start:end] >= 0).astype(np.uint8)

            bits = np.packbits(signs, axis=1, bitorder=self.cfg.bitorder)
            if bits.shape[1] < P:
                pad = np.zeros((bits.shape[0], P), dtype=np.uint8)
                pad[:, : bits.shape[1]] = bits
                bits = pad

            codes[start:end] = bits

        Parallel(n_jobs=min(220, multiprocessing.cpu_count()), backend="threading")(
            delayed(process)(s, e) for s, e in ranges
        )

        codes.flush()

        meta = {"method": "binary", "packed_dim": P, "bitorder": self.cfg.bitorder}
        with open(self.quant_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        self._try_load()
        print("[Binary Build] DONE")

    # ---------------------------------------------------------------
    # SEARCH
    # ---------------------------------------------------------------
    def search(self, q, top_k=10):
        q_norm, is_batch = self._prepare_queries(q)
        q_bits = np.packbits(
            (q_norm >= 0).astype(np.uint8), axis=-1, bitorder=self.cfg.bitorder
        )

        if not is_batch:
            return self._search_batch_gpu(q_bits[None, :], top_k)[0]

        if _HAS_TORCH and torch.cuda.is_available():
            return self._search_batch_gpu(q_bits, top_k)
        else:
            return self._search_batch_cpu(q_bits, top_k)

    # ---------------------------------------------------------------
    # GPU SEARCH — FINAL OPTIMIZED VERSION
    # ---------------------------------------------------------------
    def _search_batch_gpu(self, Q_bits, top_k):
        self._ensure_gpu_lut()
        DB = self._bin
        N = DB.shape[0]
        D = self.meta["dim"]
        P = self._packed_dim

        Q_gpu = torch.from_numpy(Q_bits).to(torch.uint8).cuda()
        B = Q_gpu.shape[0]

        DOC_CHUNK = 50_000

        results = []

        with torch.inference_mode():
            for qs in range(0, B, 1024):
                qe = min(B, qs + 1024)
                Qc = Q_gpu[qs:qe]
                qB = Qc.shape[0]

                best_scores = torch.full((qB, top_k), -1e30, device="cuda")
                best_idx = torch.full((qB, top_k), -1, device="cuda", dtype=torch.long)

                for ds in range(0, N, DOC_CHUNK):
                    de = min(N, ds + DOC_CHUNK)

                    block = (
                        torch.from_numpy(np.asarray(DB[ds:de], copy=True))
                        .to(torch.uint8)
                        .cuda()
                    )

                    # XOR (qB, C, P)
                    xor = torch.bitwise_xor(Qc.unsqueeze(1), block.unsqueeze(0)).to(
                        torch.uint8
                    )

                    qB, C, Pn = xor.shape
                    d_int = torch.zeros((qB, C), dtype=torch.int32, device="cuda")

                    P_CHUNK = 8  # SAFE ON H100

                    for ps in range(0, Pn, P_CHUNK):
                        pe = min(Pn, ps + P_CHUNK)

                        xs = xor[:, :, ps:pe]  # (qB, C, p_chunk)
                        xs_long = xs.to(torch.long)

                        pop = self._gpu_lut[xs_long]  # vectorized LUT

                        d_int += pop.sum(dim=2).to(torch.int32)

                    # final scores
                    d = d_int.to(torch.float32)
                    scores = D - 2.0 * d

                    scores = D - 2.0 * d

                    vals, idxs = torch.topk(scores, top_k, dim=1)
                    idxs += ds

                    merged_scores = torch.cat([best_scores, vals], dim=1)
                    merged_idx = torch.cat([best_idx, idxs], dim=1)

                    new_scores, new_top = torch.topk(merged_scores, top_k, dim=1)
                    best_scores = new_scores
                    best_idx = merged_idx.gather(1, new_top)

                # convert chunk to python
                bs = best_scores.cpu().numpy()
                bi = best_idx.cpu().numpy()

                for i in range(qB):
                    row = [
                        (self.ids[int(bi[i, j])], float(bs[i, j])) for j in range(top_k)
                    ]
                    row.sort(key=lambda x: -x[1])
                    results.append(row)

        return results

    # ---------------------------------------------------------------
    # CPU SEARCH
    # ---------------------------------------------------------------
    def _search_batch_cpu(self, Q_bits, top_k):
        DB = self._bin
        N = DB.shape[0]
        D = self.meta["dim"]
        B = Q_bits.shape[0]

        CHUNK = 2_000_000
        ranges = [(s, min(s + CHUNK, N)) for s in range(0, N, CHUNK)]

        heaps = [[] for _ in range(B)]

        def proc(start, end):
            block = np.asarray(DB[start:end])
            xor = Q_bits[:, None, :] ^ block[None, :, :]
            d = _BITCOUNT_LUT[xor].sum(axis=2)
            scores = D - 2 * d

            for qi in range(B):
                h = heaps[qi]
                srow = scores[qi]
                for j in range(srow.shape[0]):
                    v = srow[j]
                    di = start + j
                    if len(h) < top_k:
                        heapq.heappush(h, (v, di))
                    elif v > h[0][0]:
                        heapq.heapreplace(h, (v, di))

        Parallel(n_jobs=min(220, multiprocessing.cpu_count()), backend="threading")(
            delayed(proc)(s, e) for s, e in ranges
        )

        out = []
        for qi in range(B):
            row = sorted(heaps[qi], key=lambda x: -x[0])
            out.append([(self.ids[i], float(s)) for s, i in row])
        return out

    # ---------------------------------------------------------------
    # LOAD INDEX
    # ---------------------------------------------------------------
    def _try_load(self):
        meta_path = self.quant_dir / "meta.json"
        if not meta_path.exists():
            return
        with open(meta_path) as f:
            m = json.load(f)

        self._packed_dim = m["packed_dim"]

        codes_path = self.quant_dir / "codes.dat"
        self._bin = np.memmap(
            str(codes_path),
            dtype=np.uint8,
            mode="r",
            shape=(self.meta["num"], self._packed_dim),
        )


# ---------------------------------------------------------
# RaBitQ INDEX (Multi-Centroid, GPU/CPU Optimized)
# ---------------------------------------------------------
class EmbeddingIndexRaBitQ(EmbeddingIndexBase):
    def __init__(
        self, data_dir, quant_config: QuantizationConfig, search_centroids: int = 8
    ):
        """
        search_centroids: L nearest centroids per query (IVF-L)
        """
        super().__init__(data_dir)

        self.cfg = quant_config
        self.L = search_centroids  # multi-centroid search
        self.quant_dir = self.data_dir / "rabitq"
        self.quant_dir.mkdir(exist_ok=True)

        # loaded state
        self.centroids = None
        self.assignments = None
        self.codes = None  # memmap binary codes
        self._packed_dim = None

        # GPU LUT for popcount
        self._gpu_lut = None

        self._try_load()

    # -----------------------------------------------------
    # Build (GPU accelerated when possible)
    # -----------------------------------------------------
    def build(
        self, training_queries, overwrite=False, sample_size=100_000, batch=200_000
    ):
        """
        Optimized RaBitQ build:
            ✓ Normalize full DB on GPU (if available)
            ✓ Centroid training on GPU
            ✓ All assignments/residuals/sign-bits on GPU
            ✓ CPU only packbits + memmap
            ✓ Supports up to 220-core CPU parallelism
            ✓ ADDED LOGGING
        """

        import numpy as np
        import multiprocessing
        from joblib import Parallel, delayed
        import torch
        import os

        N = self.meta["num"]
        D = self.meta["dim"]
        P = (D + 7) // 8
        use_gpu = _HAS_TORCH and torch.cuda.is_available()

        print(f"[RaBitQ-Build] Starting with N={N:,}, D={D}")
        print(
            f"[RaBitQ-Build] k={self.cfg.num_centroids}, iters={self.cfg.train_iterations}"
        )

        # ======================================================
        # STEP 0 — Normalize training queries
        # ======================================================
        use_gpu = _HAS_TORCH and torch.cuda.is_available()

        print("[RaBitQ-Build] Normalizing training queries…")
        if use_gpu:
            tq_t = torch.from_numpy(training_queries).float().cuda()
            tq_t = torch.nn.functional.normalize(tq_t, dim=1)
            training_queries = tq_t.cpu().numpy()
        else:
            training_queries = self._norm_rows(training_queries)

        # ======================================================
        # STEP 1 — Load DB + Normalize (GPU-first)
        # ======================================================
        print("[RaBitQ-Build] Loading embeddings…")
        if use_gpu:
            X_t = torch.from_numpy(np.asarray(self.embeddings, dtype=np.float32)).cuda(
                non_blocking=True
            )

            print("[RaBitQ-Build] Normalizing full DB on GPU…")
            X_t = torch.nn.functional.normalize(X_t, p=2, dim=1)
            X_cpu = None
        else:
            print("[RaBitQ-Build] Normalizing full DB on CPU…")
            X_cpu = self._norm_rows(np.array(self.embeddings, copy=True))
            X_t = None

        # ======================================================
        # STEP 2 — Train centroids on GPU
        # ======================================================
        print(f"[RaBitQ-Build] Sampling {sample_size:,} docs for KMeans training…")

        if sample_size < N:
            if use_gpu:
                idx = np.random.choice(N, sample_size, replace=False)
                docs = X_t[idx].cpu().numpy()
            else:
                idx = np.random.choice(N, sample_size, replace=False)
                docs = X_cpu[idx]
        else:
            docs = X_t.cpu().numpy() if use_gpu else X_cpu

        train_data = np.vstack([training_queries, docs])
        print(f"[RaBitQ-Build] KMeans training dataset: {train_data.shape}")

        print("[RaBitQ-Build] Training centroids (GPU)…")
        self.centroids = self._kmeans_cosine_gpu(
            train_data, self.cfg.num_centroids, self.cfg.train_iterations
        )
        np.save(self.quant_dir / "centroids.npy", self.centroids)
        C = self.centroids

        # ======================================================
        # LOGGING: CENTROID HEALTH SUMMARY
        # ======================================================
        norms = np.linalg.norm(C, axis=1)
        pair = C @ C.T
        max_offdiag = (pair - np.eye(len(C))).max()

        print("\n[RaBitQ] Centroid Summary:")
        print("---------------------------------------")
        print(f"  shape: {C.shape}")
        print(f"  mean_norm: {norms.mean():.5f}")
        print(f"  min_norm : {norms.min():.5f}")
        print(f"  max_norm : {norms.max():.5f}")
        print(f"  max pairwise sim (off-diag): {max_offdiag:.5f}")
        print(f"  num_centroids: {self.cfg.num_centroids}")
        print("---------------------------------------\n")

        # ======================================================
        # Prepare output files
        # ======================================================
        codes_path = self.quant_dir / "codes.dat"
        assigns_path = self.quant_dir / "assignments.npy"

        if os.path.exists(codes_path) and not overwrite:
            raise FileExistsError("RaBitQ codes already exist.")

        self.assignments = np.zeros(N, dtype=np.uint16)
        codes_mm = np.memmap(str(codes_path), dtype=np.uint8, mode="w+", shape=(N, P))

        # GPU centroids
        if use_gpu:
            C_t = torch.from_numpy(C).float().cuda()

        # ======================================================
        # STEP 3 — ENCODING DB
        # ======================================================
        print("[RaBitQ-Build] Encoding residual bits…")

        ranges = [(s, min(s + batch, N)) for s in range(0, N, batch)]
        if _HAS_TQDM:
            from tqdm import tqdm

            ranges = tqdm(ranges, desc="RaBitQ Encoding", ncols=90)

        # ======================================================
        # LOGGING: helper for 1st block
        # ======================================================
        logged_first_block = False

        def process_block(start, end):
            B = end - start

            if use_gpu:
                block_t = X_t[start:end]
                sims = block_t @ C_t.T
                a_t = torch.argmax(sims, dim=1)
                a = a_t.cpu().numpy()
                self.assignments[start:end] = a

                cent_t = C_t[a]
                R = torch.nn.functional.normalize(block_t - cent_t, dim=1)
                signs = (R >= 0).to(torch.uint8).cpu().numpy()
            else:
                block = X_cpu[start:end]
                sims = block @ C.T
                a = np.argmax(sims, axis=1)
                self.assignments[start:end] = a

                R = self._norm_rows(block - C[a])
                signs = (R >= 0).astype(np.uint8)

            # LOG residual sanity for first block
            nonlocal logged_first_block
            if not logged_first_block:
                if use_gpu:
                    rn = float(torch.norm(R, dim=1).mean().cpu().item())
                else:
                    rn = float(np.linalg.norm(R, axis=1).mean())
                print(f"[RaBitQ] Residual mean L2 norm (block 0): {rn:.5f}")

                uniq, cnts = np.unique(a, return_counts=True)
                print("[RaBitQ] Assignment histogram (block 0):")
                print(" ", dict(zip(uniq.tolist(), cnts.tolist())))

                logged_first_block = True

            # packbits
            bits = np.packbits(signs, axis=1, bitorder=self.cfg.bitorder)

            if bits.shape[1] < P:
                pad = np.zeros((B, P), dtype=np.uint8)
                pad[:, : bits.shape[1]] = bits
                bits = pad

            codes_mm[start:end] = bits

        Parallel(n_jobs=min(220, multiprocessing.cpu_count()), backend="threading")(
            delayed(process_block)(s, e) for s, e in ranges
        )

        codes_mm.flush()
        np.save(assigns_path, self.assignments)

        # ======================================================
        # LOGGING: FINAL ASSIGNMENT HISTOGRAM
        # ======================================================
        uniq, cnts = np.unique(self.assignments, return_counts=True)
        print("\n[RaBitQ] FINAL assignment histogram summary:")
        print(f"  nonempty buckets : {np.sum(cnts > 0)} / {len(cnts)}")
        print(f"  max bucket size  : {cnts.max()}")
        print(f"  min bucket size  : {cnts.min()}")
        print("--------------------------------------------------\n")

        # ======================================================
        # SAVE META
        # ======================================================
        meta = {
            "method": "rabitq",
            "packed_dim": P,
            "num_centroids": self.cfg.num_centroids,
            "bitorder": self.cfg.bitorder,
        }
        with open(self.quant_dir / "meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        self._try_load()
        print("[RaBitQ-Build] DONE ✓ (with full logging).")

    # -----------------------------------------------------
    # Search (unchanged except logs if desired)
    # -----------------------------------------------------
    def search(self, q, top_k=10):
        q, batch = self._prepare_queries(q)
        if batch:
            return self._search_batch(q, top_k)
        else:
            return self._search_single(q, top_k)

    # ---------------- SINGLE QUERY -----------------------
    def _search_single(self, q, top_k):
        C = self.centroids
        D = self.meta["dim"]

        sims = C @ q
        L = min(self.L, len(sims))
        centroids = np.argpartition(-sims, L - 1)[:L]
        centroids = centroids[np.argsort(-sims[centroids])]

        doc_ids = np.where(np.isin(self.assignments, centroids))[0]
        if len(doc_ids) == 0:
            return []

        c0 = centroids[0]
        q_res = self._norm_vec(q - C[c0])
        q_bits = np.packbits(
            (q_res >= 0).astype(np.uint8), axis=0, bitorder=self.cfg.bitorder
        )

        bucket_codes = self.codes[doc_ids]

        xor = np.bitwise_xor(bucket_codes, q_bits)
        d = _BITCOUNT_LUT[xor].sum(axis=1)
        approx = D - 2 * d

        if top_k >= len(approx):
            idx = np.argsort(-approx)
        else:
            idx = np.argpartition(-approx, top_k)[:top_k]
            idx = idx[np.argsort(-approx[idx])]

        cand_ids = doc_ids[idx]

        Xn = self._norm_rows(self.embeddings[cand_ids])
        scr = Xn @ q

        if top_k >= len(scr):
            fi = np.argsort(-scr)
        else:
            fi = np.argpartition(-scr, top_k)[:top_k]
            fi = fi[np.argsort(-scr[fi])]

        return [(self.ids[cand_ids[j]], float(scr[j])) for j in fi]

    # ---------------- BATCH SEARCH ------------------------

    def _search_batch(self, Q, top_k):
        """
        Full GPU-accelerated multi-centroid batch search.
        Streams DB chunks, supports 100M+ docs on H100.
        ADDED: optional logging markers
        """
        B = Q.shape[0]
        C = self.centroids
        D = self.meta["dim"]
        N = self.meta["num"]
        P = self._packed_dim
        A = self.assignments
        codes = self.codes

        use_gpu = _HAS_TORCH and torch.cuda.is_available()

        # -----------------------------
        # 1. Multi-centroid assignment
        # -----------------------------
        if use_gpu:
            Q_t = torch.from_numpy(Q).float().cuda()
            Q_t = torch.nn.functional.normalize(Q_t, dim=1)
            Q = Q_t.cpu().numpy()
            C_t = torch.from_numpy(C).float().cuda()
            sims = Q_t @ C_t.T
            sims_cpu = sims.cpu().numpy()
        else:
            Q = self._norm_rows(Q)
            sims_cpu = Q @ C.T

        L = min(self.L, C.shape[0])
        topL = np.argpartition(-sims_cpu, L - 1, axis=1)[:, :L]

        # -----------------------------
        # Pre-allocate results
        # -----------------------------
        out_scores = [None] * B
        out_indices = [None] * B

        DB_CHUNK = 150_000

        # GPU LUT for popcount
        if use_gpu and self._gpu_lut is None:
            lut = torch.tensor(
                [bin(i).count("1") for i in range(256)],
                dtype=torch.uint8,
                device="cuda",
            ).reshape(-1)
            self._gpu_lut = lut

        QUERY_BATCH = 32 if use_gpu else 1

        # -----------------------------
        # 2. Process queries in micro-batches
        # -----------------------------
        for qb_start in range(0, B, QUERY_BATCH):
            qb_end = min(B, qb_start + QUERY_BATCH)
            q_batch = Q[qb_start:qb_end]
            b = q_batch.shape[0]

            if use_gpu:
                Qb_t = torch.from_numpy(q_batch).float().cuda()

            # residual vs best centroid only
            c0 = sims_cpu[qb_start:qb_end].argmax(axis=1)
            q_res = q_batch - C[c0]
            q_res = self._norm_rows(q_res)
            q_bits = (q_res >= 0).astype(np.uint8)
            q_bits = np.packbits(q_bits, axis=1, bitorder=self.cfg.bitorder)

            # candidate IDs for each query in the micro-batch
            cand_ids_list = []
            for qi in range(b):
                Lc = topL[qb_start + qi]
                mask = np.isin(A, Lc)
                cand = np.where(mask)[0]
                cand_ids_list.append(cand)

            # allocate top-k buffers
            best_scores = [np.full(top_k, -np.inf, dtype=np.float32) for _ in range(b)]
            best_indices = [np.full(top_k, -1, dtype=np.int64) for _ in range(b)]

            # -----------------------------
            # 3. STREAM DB CHUNKS
            # -----------------------------
            for i, cand_ids in enumerate(cand_ids_list):
                if len(cand_ids) == 0:
                    continue

                Csize = len(cand_ids)

                # optional logging
                # print(f"[RaBitQ-Search] Query {qb_start+i} candidate set: {Csize}")

                for start in range(0, Csize, DB_CHUNK):
                    end = min(start + DB_CHUNK, Csize)
                    block_ids = cand_ids[start:end]
                    block = np.asarray(codes[block_ids])

                    if use_gpu:
                        q_t = torch.from_numpy(q_bits[i]).cuda()
                        docs_t = torch.from_numpy(block).cuda()

                        xor = torch.bitwise_xor(docs_t, q_t)
                        d = self._gpu_lut[xor.reshape(-1).long()]
                        d = d.reshape(xor.shape).sum(dim=1).float()
                        approx = (D - 2 * d).cpu().numpy()
                    else:
                        xor = np.bitwise_xor(block, q_bits[i])
                        dd = _BITCOUNT_LUT[xor].sum(axis=1)
                        approx = D - 2 * dd

                    # merge top-k
                    s = best_scores[i]
                    idx = best_indices[i]

                    if len(approx) <= top_k:
                        cand_scores = approx
                        cand_ids2 = block_ids
                    else:
                        t = np.argpartition(-approx, top_k)[:top_k]
                        cand_scores = approx[t]
                        cand_ids2 = block_ids[t]

                    merged_s = np.concatenate([s, cand_scores])
                    merged_i = np.concatenate([idx, cand_ids2])

                    if len(merged_s) > top_k:
                        tk = np.argpartition(-merged_s, top_k - 1)[:top_k]
                        merged_s = merged_s[tk]
                        merged_i = merged_i[tk]

                    order = np.argsort(-merged_s)
                    best_scores[i] = merged_s[order]
                    best_indices[i] = merged_i[order]

            # -----------------------------
            # 4. EXACT RERANK (GPU if available)
            # -----------------------------
            if use_gpu:
                for i in range(b):
                    ids = best_indices[i]
                    if ids[0] < 0:
                        out_scores[qb_start + i] = []
                        out_indices[qb_start + i] = []
                        continue

                    vecs = torch.from_numpy(self.embeddings[ids]).float().cuda()
                    vecs = torch.nn.functional.normalize(vecs, dim=1)
                    qv = Qb_t[i]
                    scr = (vecs @ qv).cpu().numpy()
                    order = np.argsort(-scr)

                    out_scores[qb_start + i] = scr[order][:top_k]
                    out_indices[qb_start + i] = ids[order][:top_k]
            else:
                for i in range(b):
                    ids = best_indices[i]
                    if ids[0] < 0:
                        out_scores[qb_start + i] = []
                        out_indices[qb_start + i] = []
                        continue

                    Xn = self._norm_rows(self.embeddings[ids])
                    scr = Xn @ q_batch[i]
                    order = np.argsort(-scr)

                    out_scores[qb_start + i] = scr[order][:top_k]
                    out_indices[qb_start + i] = ids[order][:top_k]

        # -----------------------------
        # 5. Format final results
        # -----------------------------
        results = []
        for i in range(B):
            if len(out_scores[i]) == 0:
                results.append([])
                continue

            res = [
                (self.ids[int(idx)], float(score))
                for idx, score in zip(out_indices[i], out_scores[i])
            ]
            results.append(res)

        return results

    # -----------------------------------------------------
    # GPU Cosine KMeans WITH LOGGING
    # -----------------------------------------------------
    def _kmeans_cosine_gpu(self, X, k, iters):
        """
        GPU-accelerated cosine KMeans.
        ADDED LOGGING: inertia, drift, empty clusters
        """
        import torch

        N, D = X.shape

        use_gpu = _HAS_TORCH and torch.cuda.is_available()
        if not use_gpu:
            print("[RaBitQ-KMeans] GPU not available → CPU fallback")
            return self._kmeans_cosine_cpu(X, k, iters)

        X_t = torch.from_numpy(X).float().cuda()

        # init centroids
        centroids = [X[np.random.randint(N)]]
        for i in range(1, min(k, 10)):
            C_t = torch.from_numpy(np.stack(centroids)).float().cuda()
            sims = (X_t @ C_t.T).max(dim=1).values
            d = 1 - sims
            p = (d * d) / torch.sum(d * d)
            idx = torch.multinomial(p, 1)
            centroids.append(X[int(idx)])

        if k > 10:
            extra = np.random.choice(N, k - 10, replace=False)
            for e in extra:
                centroids.append(X[e])

        C = torch.from_numpy(np.vstack(centroids)).float().cuda()
        C = torch.nn.functional.normalize(C, dim=1)

        prevC = C.clone()

        print(f"[RaBitQ-KMeans] Running {iters} iterations…")

        for it in range(iters):
            sims = X_t @ C.T
            a = torch.argmax(sims, dim=1)

            # ---- LOGGING ----
            with torch.no_grad():
                dist = 1 - sims[torch.arange(N), a]
                inertia = float(dist.mean().cpu())

                counts = torch.bincount(a, minlength=k).cpu().numpy()
                drift = torch.norm(C - prevC, dim=1).cpu().numpy()

                print(
                    f"[KMeans] iter={it + 1}/{iters} "
                    f"inertia={inertia:.5f} "
                    f"mean_drift={drift.mean():.5f} "
                    f"max_drift={drift.max():.5f} "
                    f"empty={np.sum(counts == 0)}"
                )

            prevC = C.clone()

            # update
            newC = torch.zeros_like(C)
            for j in range(k):
                mask = a == j
                if int(mask.sum()) > 0:
                    newC[j] = X_t[mask].mean(dim=0)
                else:
                    ridx = int(torch.randint(N, (1,)))
                    newC[j] = X_t[ridx]

            C = torch.nn.functional.normalize(newC, dim=1)

        print("[RaBitQ-KMeans] Training complete.")

        return C.cpu().numpy()

    # -----------------------------------------------------
    # CPU fallback KMeans WITH LOGGING
    # -----------------------------------------------------
    def _kmeans_cosine_cpu(self, X, k, iters):
        """
        CPU fallback KMeans (cosine)
        ADDED LOGGING
        """
        N, D = X.shape
        centroids = [X[np.random.randint(N)]]

        for i in range(1, min(k, 10)):
            sims = X @ np.stack(centroids).T
            d = 1 - sims.max(axis=1)
            p = (d * d) / np.sum(d * d)
            centroids.append(X[np.random.choice(N, p=p)])

        if k > 10:
            extra = np.random.choice(N, k - 10, replace=False)
            for e in extra:
                centroids.append(X[e])

        C = self._norm_rows(np.vstack(centroids))

        print(f"[RaBitQ-KMeans-CPU] Running {iters} iterations…")

        prevC = C.copy()

        for it in range(iters):
            sims = X @ C.T
            a = np.argmax(sims, axis=1)

            dist = 1 - sims[np.arange(N), a]
            inertia = dist.mean()
            counts = np.bincount(a, minlength=k)
            drift = np.linalg.norm(C - prevC, axis=1)

            print(
                f"[KMeans-CPU] iter={it + 1}/{iters} "
                f"inertia={inertia:.5f} "
                f"mean_drift={drift.mean():.5f} "
                f"max_drift={drift.max():.5f} "
                f"empty={np.sum(counts == 0)}"
            )

            prevC = C.copy()

            newC = np.zeros_like(C)
            for j in range(k):
                mask = a == j
                if np.any(mask):
                    newC[j] = X[mask].mean(axis=0)
                else:
                    newC[j] = X[np.random.randint(N)]

            C = self._norm_rows(newC)

        print("[RaBitQ-KMeans-CPU] Training complete.")

        return C

    # -----------------------------------------------------
    # Loader
    # -----------------------------------------------------
    def _try_load(self):
        meta_path = self.quant_dir / "meta.json"
        if not meta_path.exists():
            return

        with open(meta_path) as f:
            m = json.load(f)

        P = m["packed_dim"]
        self._packed_dim = P

        Cpath = self.quant_dir / "centroids.npy"
        Apth = self.quant_dir / "assignments.npy"
        Cdpth = self.quant_dir / "codes.dat"

        if Cpath.exists():
            self.centroids = np.load(Cpath)
        if Apth.exists():
            self.assignments = np.load(Apth)
        if Cdpth.exists():
            self.codes = np.memmap(
                str(Cdpth), dtype=np.uint8, mode="r", shape=(self.meta["num"], P)
            )
