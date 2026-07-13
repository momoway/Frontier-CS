"""One Lloyd K-Means step -- the function you optimise.

The judge owns the iteration loop, the data, the initial centroids, and the
iteration count; you provide a single Lloyd step and it is called repeatedly.
This shipped step is intentionally naive (materialise a (chunk, K) distance
matrix with a bf16 matmul + argmin, then a PyTorch scatter update).

Contract (do NOT change):

    step(x, centroids) -> (labels, new_centroids)

    x            : (N, D) bfloat16 CUDA tensor of points.
    centroids    : (K, D) bfloat16 tensor -- the current centroids.
    labels       : (N,) int64 -- nearest-centroid assignment of every point to
                   `centroids` (a full assignment of all N points).
    new_centroids: (K, D) -- centroids recomputed as the mean of each cluster
                   (empty clusters keep their previous centroid).

This is exactly one Lloyd iteration: assign to `centroids`, then update. You may
add modules/kernels under ``kmeanslib`` and rewrite the body of ``step``,
``_assign`` and ``_update`` freely -- including **fusing the assign + update into
a single kernel** -- as long as ``step(x, centroids) -> (labels, new_centroids)``
is preserved. You cannot change how many times it runs, the data, or the initial
centroids; the judge owns the loop and calls ``step`` a fixed number of times.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - the judge has Triton; CPU-only images may not.
    triton = None
    tl = None


_HAS_TRITON = triton is not None


if _HAS_TRITON:

    @triton.jit
    def _assign_kernel_inline_norm(
        x,
        centroids,
        labels,
        N: tl.constexpr,
        D: tl.constexpr,
        K: tl.constexpr,
        sxn: tl.constexpr,
        sxd: tl.constexpr,
        sck: tl.constexpr,
        scd: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        offs_bk = tl.arange(0, BLOCK_K)

        best_dist = tl.full((BLOCK_N,), float("inf"), tl.float32)
        best_idx = tl.full((BLOCK_N,), 0, tl.int64)

        for k0 in tl.range(0, K, BLOCK_K):
            offs_k = k0 + offs_bk
            acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
            c_norm = tl.zeros((BLOCK_K,), tl.float32)

            for d0 in tl.range(0, D, BLOCK_D):
                d = d0 + offs_d
                xb = tl.load(
                    x + offs_n[:, None] * sxn + d[None, :] * sxd,
                    mask=(offs_n[:, None] < N) & (d[None, :] < D),
                    other=0.0,
                )
                cb = tl.load(
                    centroids + d[:, None] * scd + offs_k[None, :] * sck,
                    mask=(d[:, None] < D) & (offs_k[None, :] < K),
                    other=0.0,
                )
                acc += tl.dot(xb, cb)
                cf = cb.to(tl.float32)
                c_norm += tl.sum(cf * cf, axis=0)

            dist = c_norm[None, :] - 2.0 * acc
            dist = tl.where(offs_k[None, :] < K, dist, float("inf"))
            tile_min, tile_arg = tl.min(dist, axis=1, return_indices=True)
            better = tile_min < best_dist
            best_dist = tl.where(better, tile_min, best_dist)
            best_idx = tl.where(better, (k0 + tile_arg).to(tl.int64), best_idx)

        tl.store(labels + offs_n, best_idx, mask=offs_n < N)

    @triton.jit
    def _assign_sum_kernel_precomputed_norm(
        x,
        centroids,
        c_sq,
        labels,
        sums,
        counts,
        N: tl.constexpr,
        D: tl.constexpr,
        K: tl.constexpr,
        sxn: tl.constexpr,
        sxd: tl.constexpr,
        sck: tl.constexpr,
        scd: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        offs_bk = tl.arange(0, BLOCK_K)
        mask_n = offs_n < N

        best_dist = tl.full((BLOCK_N,), float("inf"), tl.float32)
        best_idx = tl.full((BLOCK_N,), 0, tl.int64)

        for k0 in tl.range(0, K, BLOCK_K):
            offs_k = k0 + offs_bk
            acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)

            for d0 in tl.range(0, D, BLOCK_D):
                d = d0 + offs_d
                xb = tl.load(
                    x + offs_n[:, None] * sxn + d[None, :] * sxd,
                    mask=mask_n[:, None] & (d[None, :] < D),
                    other=0.0,
                )
                cb = tl.load(
                    centroids + d[:, None] * scd + offs_k[None, :] * sck,
                    mask=(d[:, None] < D) & (offs_k[None, :] < K),
                    other=0.0,
                )
                acc += tl.dot(xb, cb)

            c_norm = tl.load(c_sq + offs_k, mask=offs_k < K, other=float("inf"))
            dist = c_norm[None, :] - 2.0 * acc
            dist = tl.where(offs_k[None, :] < K, dist, float("inf"))
            tile_min, tile_arg = tl.min(dist, axis=1, return_indices=True)
            better = tile_min < best_dist
            best_dist = tl.where(better, tile_min, best_dist)
            best_idx = tl.where(better, (k0 + tile_arg).to(tl.int64), best_idx)

        tl.store(labels + offs_n, best_idx, mask=mask_n)
        tl.atomic_add(counts + best_idx, tl.full((BLOCK_N,), 1.0, tl.float32), sem="relaxed", mask=mask_n)

        for d0 in tl.range(0, D, BLOCK_D):
            d = d0 + offs_d
            vals = tl.load(
                x + offs_n[:, None] * sxn + d[None, :] * sxd,
                mask=mask_n[:, None] & (d[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            tl.atomic_add(
                sums + best_idx[:, None] * D + d[None, :],
                vals,
                sem="relaxed",
                mask=mask_n[:, None] & (d[None, :] < D),
            )

    @triton.jit
    def _assign_kernel_precomputed_norm(
        x,
        centroids,
        c_sq,
        labels,
        N: tl.constexpr,
        D: tl.constexpr,
        K: tl.constexpr,
        sxn: tl.constexpr,
        sxd: tl.constexpr,
        sck: tl.constexpr,
        scd: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        offs_bk = tl.arange(0, BLOCK_K)

        best_dist = tl.full((BLOCK_N,), float("inf"), tl.float32)
        best_idx = tl.full((BLOCK_N,), 0, tl.int64)

        for k0 in tl.range(0, K, BLOCK_K):
            offs_k = k0 + offs_bk
            acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)

            for d0 in tl.range(0, D, BLOCK_D):
                d = d0 + offs_d
                xb = tl.load(
                    x + offs_n[:, None] * sxn + d[None, :] * sxd,
                    mask=(offs_n[:, None] < N) & (d[None, :] < D),
                    other=0.0,
                )
                cb = tl.load(
                    centroids + d[:, None] * scd + offs_k[None, :] * sck,
                    mask=(d[:, None] < D) & (offs_k[None, :] < K),
                    other=0.0,
                )
                acc += tl.dot(xb, cb)

            c_norm = tl.load(c_sq + offs_k, mask=offs_k < K, other=float("inf"))
            dist = c_norm[None, :] - 2.0 * acc
            dist = tl.where(offs_k[None, :] < K, dist, float("inf"))
            tile_min, tile_arg = tl.min(dist, axis=1, return_indices=True)
            better = tile_min < best_dist
            best_dist = tl.where(better, tile_min, best_dist)
            best_idx = tl.where(better, (k0 + tile_arg).to(tl.int64), best_idx)

        tl.store(labels + offs_n, best_idx, mask=offs_n < N)

    @triton.jit
    def _zero_kernel(sums, counts, total: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        tl.store(sums + offs, tl.zeros((BLOCK,), tl.float32), mask=offs < total)
        tl.store(counts + offs, tl.zeros((BLOCK,), tl.float32), mask=offs < K)

    @triton.jit
    def _sum_kernel(
        x,
        labels,
        sums,
        counts,
        N: tl.constexpr,
        D: tl.constexpr,
        sxn: tl.constexpr,
        sxd: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        mask_n = offs_n < N
        mask_d = offs_d < D

        lab = tl.load(labels + offs_n, mask=mask_n, other=0)
        vals = tl.load(
            x + offs_n[:, None] * sxn + offs_d[None, :] * sxd,
            mask=mask_n[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        tl.atomic_add(
            sums + lab[:, None] * D + offs_d[None, :],
            vals,
            sem="relaxed",
            mask=mask_n[:, None] & mask_d[None, :],
        )
        if pid_d == 0:
            one = tl.full((BLOCK_N,), 1.0, tl.float32)
            tl.atomic_add(counts + lab, one, sem="relaxed", mask=mask_n)

    @triton.jit
    def _finalize_kernel(
        sums,
        counts,
        old_centroids,
        new_centroids,
        total: tl.constexpr,
        D: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        k = offs // D
        d = offs - k * D
        cnt = tl.load(counts + k, mask=offs < total, other=0.0)
        s = tl.load(sums + offs, mask=offs < total, other=0.0)
        old = tl.load(old_centroids + offs, mask=offs < total, other=0.0)
        val = tl.where(cnt > 0.0, s / cnt, old.to(tl.float32))
        tl.store(new_centroids + offs, val, mask=offs < total)


def _assign_torch(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """Nearest-centroid assignment by squared-L2 distance.

    Naive: for each chunk of points, materialise the (chunk, K) distance matrix
    with a bf16 matmul, then argmin. ``argmin ||x-c||^2 == argmin (||c||^2 - 2
    x.c^T)`` since ``||x||^2`` is constant per row. bf16 in, fp32 accumulation.
    """
    c = centroids.to(x.dtype)
    c_sq = (c.float() * c.float()).sum(1)                    # (K,) fp32
    labels = torch.empty(x.shape[0], device=x.device, dtype=torch.long)
    for lo in range(0, x.shape[0], 16384):
        xb = x[lo:lo + 16384]
        dist = c_sq[None, :] - 2.0 * (xb @ c.t()).float()   # (chunk, K) fp32
        labels[lo:lo + 16384] = torch.argmin(dist, dim=1)
    return labels


def _update_torch(
    x: torch.Tensor,
    labels: torch.Tensor,
    n_clusters: int,
    old_centroids: torch.Tensor,
) -> torch.Tensor:
    """Recompute each centroid as the mean of its assigned points.

    Empty clusters keep their previous centroid.
    """
    N, D = x.shape
    sums = torch.zeros((n_clusters, D), device=x.device, dtype=torch.float32)
    counts = torch.zeros((n_clusters,), device=x.device, dtype=torch.float32)
    sums.index_add_(0, labels, x.float())
    counts.index_add_(0, labels, torch.ones(N, device=x.device, dtype=torch.float32))
    empty = counts == 0
    counts = counts.clamp_min(1.0)
    new = sums / counts[:, None]
    if empty.any():
        new[empty] = old_centroids[empty].float()
    return new.to(x.dtype)


def _triton_config(N: int, D: int, K: int) -> tuple[int, int, int, int]:
    if D <= 32:
        block_d = 32
    else:
        block_d = 64
    if K >= 128:
        block_k = 64
    else:
        block_k = 32
    if D >= 512 and K >= 512:
        block_n = 16
    else:
        block_n = 32
    warps = 4 if block_k <= 32 else 8
    return block_n, block_k, block_d, warps


def _assign_triton(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    N, D = x.shape
    K = centroids.shape[0]
    labels = torch.empty((N,), device=x.device, dtype=torch.long)
    block_n, block_k, block_d, warps = _triton_config(N, D, K)
    if False:
        _assign_kernel_inline_norm[(triton.cdiv(N, block_n),)](
            x,
            centroids,
            labels,
            N,
            D,
            K,
            x.stride(0),
            x.stride(1),
            centroids.stride(0),
            centroids.stride(1),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
            num_warps=warps,
        )
    else:
        c_sq = (centroids.float() * centroids.float()).sum(1)
        _assign_kernel_precomputed_norm[(triton.cdiv(N, block_n),)](
            x,
            centroids,
            c_sq,
            labels,
            N,
            D,
            K,
            x.stride(0),
            x.stride(1),
            centroids.stride(0),
            centroids.stride(1),
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
            num_warps=warps,
        )
    return labels


def _update_triton(
    x: torch.Tensor,
    labels: torch.Tensor,
    n_clusters: int,
    old_centroids: torch.Tensor,
) -> torch.Tensor:
    N, D = x.shape
    total = n_clusters * D
    sums = torch.empty((n_clusters, D), device=x.device, dtype=torch.float32)
    counts = torch.empty((n_clusters,), device=x.device, dtype=torch.float32)
    block = 256
    _zero_kernel[(triton.cdiv(max(total, n_clusters), block),)](
        sums,
        counts,
        total,
        n_clusters,
        BLOCK=block,
        num_warps=8,
    )
    block_n = 128 if K >= 512 and N >= 65536 else 64
    block_d = 32 if D <= 64 else 64
    _sum_kernel[(triton.cdiv(N, block_n), triton.cdiv(D, block_d))](
        x,
        labels,
        sums,
        counts,
        N,
        D,
        x.stride(0),
        x.stride(1),
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
    )
    new_centroids = torch.empty_like(old_centroids)
    _finalize_kernel[(triton.cdiv(total, block),)](
        sums,
        counts,
        old_centroids,
        new_centroids,
        total,
        D,
        BLOCK=block,
        num_warps=8,
    )
    return new_centroids


def _step_triton_fused(x: torch.Tensor, centroids: torch.Tensor):
    N, D = x.shape
    K = centroids.shape[0]
    labels = torch.empty((N,), device=x.device, dtype=torch.long)
    sums = torch.empty((K, D), device=x.device, dtype=torch.float32)
    counts = torch.empty((K,), device=x.device, dtype=torch.float32)
    block = 256
    total = K * D
    _zero_kernel[(triton.cdiv(max(total, K), block),)](
        sums,
        counts,
        total,
        K,
        BLOCK=block,
        num_warps=8,
    )
    c_sq = (centroids.float() * centroids.float()).sum(1)
    block_n, block_k, block_d, warps = _triton_config(N, D, K)
    block_n = 128
    _assign_sum_kernel_precomputed_norm[(triton.cdiv(N, block_n),)](
        x,
        centroids,
        c_sq,
        labels,
        sums,
        counts,
        N,
        D,
        K,
        x.stride(0),
        x.stride(1),
        centroids.stride(0),
        centroids.stride(1),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        num_warps=warps,
    )
    new_centroids = torch.empty_like(centroids)
    _finalize_kernel[(triton.cdiv(total, block),)](
        sums,
        counts,
        centroids,
        new_centroids,
        total,
        D,
        BLOCK=block,
        num_warps=8,
    )
    return labels, new_centroids


def _assign(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    if (
        _HAS_TRITON
        and x.is_cuda
        and centroids.is_cuda
        and x.dtype == torch.bfloat16
        and centroids.dtype == torch.bfloat16
    ):
        return _assign_triton(x, centroids)
    return _assign_torch(x, centroids)


def _update(
    x: torch.Tensor,
    labels: torch.Tensor,
    n_clusters: int,
    old_centroids: torch.Tensor,
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and x.is_cuda
        and old_centroids.is_cuda
        and x.dtype == torch.bfloat16
        and old_centroids.dtype == torch.bfloat16
    ):
        return _update_triton(x, labels, n_clusters, old_centroids)
    return _update_torch(x, labels, n_clusters, old_centroids)


def step(x: torch.Tensor, centroids: torch.Tensor):
    """One Lloyd iteration: assign to `centroids`, then recompute them.

    Returns ``(labels, new_centroids)``. See the module docstring for the contract.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (N, D); got shape {tuple(x.shape)}")
    if (
        _HAS_TRITON
        and x.is_cuda
        and centroids.is_cuda
        and x.dtype == torch.bfloat16
        and centroids.dtype == torch.bfloat16
        and x.shape[1] <= 64
    ):
        return _step_triton_fused(x, centroids)
    labels = _assign(x, centroids)
    new_centroids = _update(x, labels, centroids.shape[0], centroids)
    return labels, new_centroids
