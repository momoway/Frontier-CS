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
except Exception:  # pragma: no cover - the CPU agent image has no Triton.
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _assign_sum_kernel(
        x_ptr,
        c_ptr,
        c_sq_ptr,
        labels_ptr,
        sums_ptr,
        counts_ptr,
        N: tl.constexpr,
        D: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
        DO_SUM: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k_base = tl.arange(0, BLOCK_K)
        offs_d = tl.arange(0, BLOCK_D)
        valid_m = offs_m < N

        best = tl.full((BLOCK_M,), float("inf"), tl.float32)
        best_idx = tl.zeros((BLOCK_M,), tl.int64)

        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + offs_k_base
            acc = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
            for d0 in range(0, D, BLOCK_D):
                d = d0 + offs_d
                xb = tl.load(
                    x_ptr + offs_m[:, None] * D + d[None, :],
                    mask=valid_m[:, None],
                    other=0.0,
                )
                cb = tl.load(
                    c_ptr + offs_k[None, :] * D + d[:, None],
                    mask=offs_k[None, :] < K,
                    other=0.0,
                )
                acc += tl.dot(xb, cb, out_dtype=tl.float32)

            c_sq = tl.load(c_sq_ptr + offs_k, mask=offs_k < K, other=float("inf"))
            dist = c_sq[None, :] - 2.0 * acc
            dist = tl.where(offs_k[None, :] < K, dist, float("inf"))
            row_min = tl.min(dist, axis=1)
            row_idx = tl.min(tl.where(dist == row_min[:, None], offs_k[None, :], K), axis=1)

            take = row_min < best
            best = tl.where(take, row_min, best)
            best_idx = tl.where(take, row_idx, best_idx)

        tl.store(labels_ptr + offs_m, best_idx, mask=valid_m)
        if DO_SUM:
            tl.atomic_add(counts_ptr + best_idx, 1.0, sem="relaxed", mask=valid_m)

            for d0 in range(0, D, BLOCK_D):
                d = d0 + offs_d
                vals = tl.load(
                    x_ptr + offs_m[:, None] * D + d[None, :],
                    mask=valid_m[:, None],
                    other=0.0,
                ).to(tl.float32)
                tl.atomic_add(
                    sums_ptr + best_idx[:, None] * D + d[None, :],
                    vals,
                    sem="relaxed",
                    mask=valid_m[:, None],
                )


    @triton.jit
    def _finalize_kernel(
        sums_ptr,
        counts_ptr,
        old_ptr,
        out_ptr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        k = tl.program_id(0)
        d = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
        mask = d < D
        cnt = tl.load(counts_ptr + k)
        summed = tl.load(sums_ptr + k * D + d, mask=mask, other=0.0)
        old = tl.load(old_ptr + k * D + d, mask=mask, other=0.0).to(tl.float32)
        new = tl.where(cnt > 0.0, summed / cnt, old)
        tl.store(out_ptr + k * D + d, new, mask=mask)


def _assign(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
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


def _update(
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


def _can_use_triton(x: torch.Tensor, centroids: torch.Tensor) -> bool:
    if triton is None:
        return False
    if x.ndim != 2 or centroids.ndim != 2:
        return False
    if not x.is_cuda or not centroids.is_cuda:
        return False
    if x.dtype != torch.bfloat16 or centroids.dtype != torch.bfloat16:
        return False
    if not x.is_contiguous() or not centroids.is_contiguous():
        return False
    if x.shape[1] != centroids.shape[1]:
        return False
    # The judged workloads use D in {64, 128, 256, 512}; this keeps the dot
    # tile static and avoids surprising unsupported shapes.
    return x.shape[1] in (64, 128, 256, 512)


def _triton_step(x: torch.Tensor, centroids: torch.Tensor):
    N, D = x.shape
    K = centroids.shape[0]
    fused_update = True
    labels = torch.empty((N,), device=x.device, dtype=torch.long)
    if fused_update:
        sums = torch.empty((K, D), device=x.device, dtype=torch.float32)
        counts = torch.empty((K,), device=x.device, dtype=torch.float32)
        sums.zero_()
        counts.zero_()
    else:
        sums = torch.empty((1, 1), device=x.device, dtype=torch.float32)
        counts = torch.empty((1,), device=x.device, dtype=torch.float32)

    c = centroids.to(x.dtype)
    c_sq = (c.float() * c.float()).sum(1)

    block_m = 128
    block_k = 64 if D == 512 else 128
    block_d = 64
    stages = 2 if D == 256 else 3

    grid = (triton.cdiv(N, block_m),)
    _assign_sum_kernel[grid](
        x,
        c,
        c_sq,
        labels,
        sums,
        counts,
        N,
        D,
        K,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        DO_SUM=fused_update,
        num_warps=4,
        num_stages=stages,
    )

    if not fused_update:
        return labels, _update(x, labels, K, centroids)

    new_centroids = torch.empty_like(centroids)
    _finalize_kernel[(K, triton.cdiv(D, 64))](
        sums,
        counts,
        centroids,
        new_centroids,
        D,
        BLOCK_D=64,
        num_warps=2,
        num_stages=3,
    )
    return labels, new_centroids


def step(x: torch.Tensor, centroids: torch.Tensor):
    """One Lloyd iteration: assign to `centroids`, then recompute them.

    Returns ``(labels, new_centroids)``. See the module docstring for the contract.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (N, D); got shape {tuple(x.shape)}")
    if _can_use_triton(x, centroids):
        return _triton_step(x, centroids)
    labels = _assign(x, centroids)
    new_centroids = _update(x, labels, centroids.shape[0], centroids)
    return labels, new_centroids
