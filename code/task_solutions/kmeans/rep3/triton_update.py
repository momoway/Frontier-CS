from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _scatter_sum_kernel(
    x,
    labels,
    sums,
    counts,
    N: tl.constexpr,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_n = offs_n < N
    mask_d = offs_d < D

    labs = tl.load(labels + offs_n, mask=mask_n, other=0)
    vals = tl.load(
        x + offs_n[:, None] * D + offs_d[None, :],
        mask=mask_n[:, None] & mask_d[None, :],
        other=0.0,
    ).to(tl.float32)
    tl.atomic_add(
        sums + labs[:, None] * D + offs_d[None, :],
        vals,
        sem="relaxed",
        mask=mask_n[:, None] & mask_d[None, :],
    )
    tl.atomic_add(
        counts + labs,
        1.0,
        sem="relaxed",
        mask=mask_n & (pid_d == 0),
    )


@triton.jit
def _finalize_kernel(
    sums,
    counts,
    old_centroids,
    out,
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_k = tl.program_id(0)
    pid_d = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask = offs_d < D
    count = tl.load(counts + pid_k)
    summed = tl.load(sums + pid_k * D + offs_d, mask=mask, other=0.0)
    old = tl.load(old_centroids + pid_k * D + offs_d, mask=mask, other=0.0).to(tl.float32)
    mean = summed / count
    val = tl.where(count > 0.0, mean, old)
    tl.store(out + pid_k * D + offs_d, val, mask=mask)


def update(x: torch.Tensor, labels: torch.Tensor, n_clusters: int, old_centroids: torch.Tensor) -> torch.Tensor:
    N, D = x.shape
    sums = torch.zeros((n_clusters, D), device=x.device, dtype=torch.float32)
    counts = torch.zeros((n_clusters,), device=x.device, dtype=torch.float32)
    block_d = 64 if D == 32 or (D == 64 and n_clusters == 256) else 128
    _scatter_sum_kernel[(triton.cdiv(N, 128), triton.cdiv(D, block_d))](
        x,
        labels,
        sums,
        counts,
        N,
        D,
        BLOCK_N=128,
        BLOCK_D=block_d,
        num_warps=4,
    )
    out = torch.empty_like(old_centroids)
    _finalize_kernel[(n_clusters, triton.cdiv(D, 64))](
        sums,
        counts,
        old_centroids,
        out,
        n_clusters,
        D,
        BLOCK_D=64,
        num_warps=2,
    )
    return out