from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_knn_kernel(
    q_ptr,
    db_ptr,
    norm_ptr,
    out_v,
    out_i,
    q_total: tl.constexpr,
    m_total: tl.constexpr,
    d_stride: tl.constexpr,
    d_calc: tl.constexpr,
    n_m_blocks: tl.constexpr,
    k_keep: tl.constexpr,
    block_q: tl.constexpr,
    block_m: tl.constexpr,
    block_d: tl.constexpr,
):
    q_block = tl.program_id(0)
    m_block = tl.program_id(1)
    q_offsets = q_block * block_q + tl.arange(0, block_q)
    m_offsets = m_block * block_m + tl.arange(0, block_m)
    d_offsets = tl.arange(0, block_d)

    acc = tl.zeros((block_q, block_m), tl.float32)
    for d_start in range(0, d_calc, block_d):
        ds = d_start + d_offsets
        q = tl.load(
            q_ptr + q_offsets[:, None] * d_stride + ds[None, :],
            mask=(q_offsets[:, None] < q_total) & (ds[None, :] < d_calc),
            other=0.0,
        )
        db = tl.load(
            db_ptr + ds[:, None] + m_offsets[None, :] * d_stride,
            mask=(ds[:, None] < d_calc) & (m_offsets[None, :] < m_total),
            other=0.0,
        )
        acc += tl.dot(q, db, input_precision="tf32")

    db_norm = tl.load(norm_ptr + m_offsets, mask=m_offsets < m_total, other=float("inf"))
    dist = db_norm[None, :] - 2.0 * acc
    dist = tl.where(
        (q_offsets[:, None] < q_total) & (m_offsets[None, :] < m_total),
        dist,
        float("inf"),
    )
    m_i = m_offsets.to(tl.int32)
    base = (q_offsets * n_m_blocks + m_block) * k_keep
    for r in range(0, k_keep):
        best_v = tl.min(dist, axis=1)
        is_best = dist == best_v[:, None]
        best_i = tl.max(tl.where(is_best, m_i[None, :], 0), axis=1)
        tl.store(out_v + base + r, best_v, mask=q_offsets < q_total)
        tl.store(out_i + base + r, best_i, mask=q_offsets < q_total)
        dist = tl.where(is_best, float("inf"), dist)


def triton_knn(queries: torch.Tensor, database: torch.Tensor, k: int):
    q = int(queries.shape[0])
    m = int(database.shape[0])
    d = int(database.shape[1])
    d_calc = d
    if d == 96:
        block_m = 256
    else:
        block_m = 512 if d == 64 else 1024
    block_q = 64 if d in (64, 96) else 32
    block_d = 64 if d == 64 else 32
    num_stages = 2
    num_warps = 4 if d == 96 else 8
    if k <= 10:
        k_keep = 2
    elif k <= 32:
        k_keep = 1
    else:
        k_keep = 2
    n_m_blocks = triton.cdiv(m, block_m)
    db_norm = (database * database).sum(dim=1)
    vals = torch.empty((q, n_m_blocks, k_keep), device=queries.device, dtype=torch.float32)
    inds = torch.empty((q, n_m_blocks, k_keep), device=queries.device, dtype=torch.int32)
    _tile_knn_kernel[(triton.cdiv(q, block_q), n_m_blocks)](
        queries,
        database,
        db_norm,
        vals,
        inds,
        q,
        m,
        d,
        d_calc,
        n_m_blocks,
        k_keep,
        block_q,
        block_m,
        block_d,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    flat_v = vals.reshape(q, n_m_blocks * k_keep)
    flat_i = inds.reshape(q, n_m_blocks * k_keep)
    dist, pos = torch.topk(flat_v, k, dim=1, largest=False, sorted=False)
    idx = torch.gather(flat_i, 1, pos)
    return dist, idx