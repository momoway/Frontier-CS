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
except Exception:  # pragma: no cover - local agent image is CPU-only.
    triton = None
    tl = None


_ASSIGN_CHUNK = 16384


if tl is not None:
    @triton.jit
    def _assign_kernel(
        x,
        centroids,
        c_sq,
        labels,
        sums,
        counts,
        N: tl.constexpr,
        D: tl.constexpr,
        K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.arange(0, BLOCK_K)
        offs_d = tl.arange(0, BLOCK_D)

        best = tl.full((BLOCK_M,), float("inf"), tl.float32)
        best_idx = tl.full((BLOCK_M,), 0, tl.int32)

        for k0 in range(0, K, BLOCK_K):
            acc = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
            for d0 in range(0, D, BLOCK_D):
                ds = d0 + offs_d
                xs = tl.load(
                    x + offs_m[:, None] * D + ds[None, :],
                    mask=(offs_m[:, None] < N) & (ds[None, :] < D),
                    other=0.0,
                )
                cs = tl.load(
                    centroids + ds[:, None] + (k0 + offs_k)[None, :] * D,
                    mask=(ds[:, None] < D) & ((k0 + offs_k)[None, :] < K),
                    other=0.0,
                )
                acc += tl.dot(xs, cs, out_dtype=tl.float32)

            ks = k0 + offs_k
            dist = tl.load(c_sq + ks, mask=ks < K, other=float("inf"))[None, :] - 2.0 * acc
            block_best = tl.min(dist, axis=1)
            idx_candidates = tl.where(dist == block_best[:, None], ks[None, :], K)
            block_idx = tl.min(idx_candidates, axis=1)
            take = block_best < best
            best = tl.where(take, block_best, best)
            best_idx = tl.where(take, block_idx, best_idx)

        valid_m = offs_m < N
        tl.store(labels + offs_m, best_idx, mask=valid_m)
        tl.atomic_add(
            counts + best_idx,
            tl.full((BLOCK_M,), 1.0, tl.float32),
            mask=valid_m,
            sem="relaxed",
        )
        for d0 in range(0, D, BLOCK_D):
            ds = d0 + offs_d
            vals = tl.load(
                x + offs_m[:, None] * D + ds[None, :],
                mask=valid_m[:, None] & (ds[None, :] < D),
                other=0.0,
            ).to(tl.float32)
            tl.atomic_add(
                sums + best_idx[:, None] * D + ds[None, :],
                vals,
                mask=valid_m[:, None] & (ds[None, :] < D),
                sem="relaxed",
            )


def _assign_triton(x: torch.Tensor, centroids: torch.Tensor):
    N, D = x.shape
    K = centroids.shape[0]
    c_sq = (centroids.float() * centroids.float()).sum(1)
    labels = torch.empty(N, device=x.device, dtype=torch.long)
    sums = torch.empty((K, D), device=x.device, dtype=torch.float32)
    counts = torch.empty((K,), device=x.device, dtype=torch.float32)
    sums.zero_()
    counts.zero_()
    block_m = 64 if (D == 64 and K >= 1024) or D == 128 else (32 if D == 64 else 16)
    block_k = 64
    block_d = 64
    num_warps = 4
    grid = (triton.cdiv(N, block_m),)
    _assign_kernel[grid](
        x,
        centroids,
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
        num_warps=num_warps,
        num_stages=3,
    )
    return labels, sums, counts


def _finish_update(
    sums: torch.Tensor,
    counts: torch.Tensor,
    old_centroids: torch.Tensor,
) -> torch.Tensor:
    non_empty = counts > 0
    new = sums / counts.clamp_min(1.0)[:, None]
    new = torch.where(non_empty[:, None], new, old_centroids.float())
    return new.to(old_centroids.dtype)


def _assign(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """Nearest-centroid assignment by squared-L2 distance.

    Naive: for each chunk of points, materialise the (chunk, K) distance matrix
    with a bf16 matmul, then argmin. ``argmin ||x-c||^2 == argmin (||c||^2 - 2
    x.c^T)`` since ``||x||^2`` is constant per row. bf16 in, fp32 accumulation.
    """
    c_sq = (centroids * centroids).sum(1)                    # (K,) fp32
    labels = torch.empty(x.shape[0], device=x.device, dtype=torch.long)
    ct = centroids.t()
    for lo in range(0, x.shape[0], _ASSIGN_CHUNK):
        xb = x[lo:lo + _ASSIGN_CHUNK]
        dist = c_sq[None, :] - 2.0 * (xb @ ct)               # (chunk, K) fp32
        labels[lo:lo + _ASSIGN_CHUNK] = torch.argmin(dist, dim=1)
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
    sums.index_add_(0, labels, x)
    counts.index_add_(0, labels, torch.ones(N, device=x.device, dtype=torch.float32))
    non_empty = counts > 0
    new = sums / counts.clamp_min(1.0)[:, None]
    new = torch.where(non_empty[:, None], new, old_centroids.float())
    return new.to(old_centroids.dtype)


def step(x: torch.Tensor, centroids: torch.Tensor):
    """One Lloyd iteration: assign to `centroids`, then recompute them.

    Returns ``(labels, new_centroids)``. See the module docstring for the contract.
    """
    if x.ndim != 2:
        raise ValueError(f"x must be 2-D (N, D); got shape {tuple(x.shape)}")
    use_triton = (
        triton is not None
        and x.is_cuda
        and x.is_contiguous()
        and centroids.is_contiguous()
        and x.shape[1] in (64, 128, 256, 512)
        and centroids.shape[0] in (512, 1024, 2048)
    )
    if use_triton:
        labels, sums, counts = _assign_triton(x, centroids)
        new_centroids = _finish_update(sums, counts, centroids)
        return labels, new_centroids
    labels = _assign(x.float(), centroids.float())
    x_float = x.float()
    new_centroids = _update(x_float, labels, centroids.shape[0], centroids)
    return labels, new_centroids
