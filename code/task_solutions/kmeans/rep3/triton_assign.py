from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _assign_dot_kernel(
    x,
    centroids,
    labels,
    N: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, BLOCK_D)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < N

    best_vals = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    best_idx = tl.zeros((BLOCK_M,), tl.int32)

    for k0 in range(0, K, BLOCK_K):
        acc = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
        for d0 in range(0, D, BLOCK_D):
            x_blk = tl.load(
                x + offs_m[:, None] * D + (d0 + offs_d)[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            c_blk = tl.load(
                centroids + (k0 + offs_k)[:, None] * D + (d0 + offs_d)[None, :],
            )
            acc += tl.dot(x_blk, tl.trans(c_blk), out_dtype=tl.float32)

        vals = tl.max(acc, axis=1)
        is_arg = acc == vals[:, None]
        idxs = tl.min(tl.where(is_arg, k0 + offs_k, K), axis=1)
        replace = vals > best_vals
        best_vals = tl.where(replace, vals, best_vals)
        best_idx = tl.where(replace, idxs, best_idx)

    tl.store(labels + offs_m, best_idx, mask=mask_m)


def assign(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    N, D = x.shape
    K = centroids.shape[0]
    labels = torch.empty((N,), device=x.device, dtype=torch.long)
    block_m = 64 if K >= 512 else 32
    block_k = 128
    block_d = 64 if D >= 128 else 32
    _assign_dot_kernel[(triton.cdiv(N, block_m),)](
        x,
        centroids,
        labels,
        N,
        D,
        K,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return labels