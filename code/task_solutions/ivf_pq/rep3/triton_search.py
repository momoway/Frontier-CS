"""Triton helpers for IVF-PQ search."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _adc_kernel(
    Q,
    centroids,
    codebooks,
    codes,
    ids,
    offsets,
    probed,
    out_dists,
    out_ids,
    Dp: tl.constexpr,
    M: tl.constexpr,
    DSUB: tl.constexpr,
    NPROBE: tl.constexpr,
    MAX_LEN: tl.constexpr,
    BLOCK: tl.constexpr,
    BY_RESIDUAL: tl.constexpr,
):
    q = tl.program_id(0)
    p = tl.program_id(1)
    block = tl.program_id(2)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    in_range = cols < MAX_LEN

    list_id = tl.load(probed + q * NPROBE + p)
    start = tl.load(offsets + list_id)
    end = tl.load(offsets + list_id + 1)
    valid = cols < (end - start)
    rows = start + cols

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, M):
        code = tl.load(codes + rows * M + s, mask=valid, other=0).to(tl.int64)
        for d in range(0, DSUB):
            dim = s * DSUB + d
            qv = tl.load(Q + q * Dp + dim)
            if BY_RESIDUAL:
                qv -= tl.load(centroids + list_id * Dp + dim)
            cb = tl.load(codebooks + (s * 256 + code) * DSUB + d, mask=valid, other=0.0)
            diff = qv - cb
            acc += diff * diff

    out = q * (NPROBE * MAX_LEN) + p * MAX_LEN + cols
    tl.store(out_dists + out, tl.where(valid, acc, float("inf")), mask=in_range)
    oid = tl.load(ids + rows, mask=valid, other=-1)
    tl.store(out_ids + out, oid, mask=in_range)


@triton.jit
def _list_topk_kernel(
    Q,
    centroids,
    codebooks,
    codes,
    ids,
    offsets,
    probed,
    out_vals,
    out_ids,
    Dp: tl.constexpr,
    M: tl.constexpr,
    DSUB: tl.constexpr,
    NPROBE: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    BY_RESIDUAL: tl.constexpr,
):
    q = tl.program_id(0)
    p = tl.program_id(1)
    cols = tl.arange(0, BLOCK)

    list_id = tl.load(probed + q * NPROBE + p)
    start = tl.load(offsets + list_id)
    end = tl.load(offsets + list_id + 1)
    length = end - start
    valid = cols < length
    rows = start + cols

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, M):
        code = tl.load(codes + rows * M + s, mask=valid, other=0).to(tl.int64)
        for d in range(0, DSUB):
            dim = s * DSUB + d
            qv = tl.load(Q + q * Dp + dim)
            if BY_RESIDUAL:
                qv -= tl.load(centroids + list_id * Dp + dim)
            cb = tl.load(codebooks + (s * 256 + code) * DSUB + d, mask=valid, other=0.0)
            diff = qv - cb
            acc += diff * diff

    vals = tl.where(valid, acc, float("inf"))
    active = valid
    base = q * (NPROBE * K) + p * K
    for r in range(0, K):
        live_vals = tl.where(active, vals, float("inf"))
        best = tl.min(live_vals, axis=0)
        best_col = tl.min(tl.where((live_vals == best) & active, cols, BLOCK), axis=0)
        best_valid = best_col < length
        oid = tl.load(ids + start + best_col, mask=best_valid, other=-1)
        tl.store(out_vals + base + r, best)
        tl.store(out_ids + base + r, oid)
        active = active & (cols != best_col)


def _next_power_of_2(x: int) -> int:
    return 1 << max(4, int(x - 1).bit_length())


def adc_search(
    Qp: torch.Tensor,
    centroids: torch.Tensor,
    codebooks: torch.Tensor,
    codes: torch.Tensor,
    ids: torch.Tensor,
    offsets: torch.Tensor,
    probed: torch.Tensor,
    k: int,
    *,
    m: int,
    dsub: int,
    by_residual: bool,
    max_list_len: int,
):
    """Score probed IVF-PQ candidates with Triton and return top-k."""
    nq, Dp = Qp.shape
    nprobe = probed.shape[1]
    if max_list_len <= 0:
        vals = torch.full((nq, k), float("inf"), device=Qp.device, dtype=torch.float32)
        out_ids = torch.full((nq, k), -1, device=Qp.device, dtype=torch.int64)
        return vals, out_ids

    if max_list_len <= 1024:
        list_vals = torch.empty((nq, nprobe, k), device=Qp.device, dtype=torch.float32)
        list_ids = torch.empty((nq, nprobe, k), device=Qp.device, dtype=torch.int64)
        _list_topk_kernel[(nq, nprobe)](
            Qp,
            centroids,
            codebooks,
            codes,
            ids,
            offsets,
            probed,
            list_vals,
            list_ids,
            Dp,
            m,
            dsub,
            nprobe,
            int(k),
            BLOCK=_next_power_of_2(max_list_len),
            BY_RESIDUAL=by_residual,
            num_warps=4,
        )
        flat_vals = list_vals.reshape(nq, nprobe * k)
        flat_ids = list_ids.reshape(nq, nprobe * k)
        vals, sel = flat_vals.topk(int(k), dim=1, largest=False)
        return vals, flat_ids.gather(1, sel)

    dists = torch.empty((nq, nprobe, max_list_len), device=Qp.device, dtype=torch.float32)
    dense_ids = torch.empty((nq, nprobe, max_list_len), device=Qp.device, dtype=torch.int64)
    block = 256
    grid = (nq, nprobe, triton.cdiv(max_list_len, block))
    _adc_kernel[grid](
        Qp,
        centroids,
        codebooks,
        codes,
        ids,
        offsets,
        probed,
        dists,
        dense_ids,
        Dp,
        m,
        dsub,
        nprobe,
        max_list_len,
        BLOCK=block,
        BY_RESIDUAL=by_residual,
        num_warps=8,
    )

    flat_dists = dists.reshape(nq, nprobe * max_list_len)
    flat_ids = dense_ids.reshape(nq, nprobe * max_list_len)
    kk = min(int(k), flat_dists.shape[1])
    vals, sel = flat_dists.topk(kk, dim=1, largest=False)
    out_ids = flat_ids.gather(1, sel)
    if kk < k:
        padded_vals = torch.full((nq, k), float("inf"), device=Qp.device, dtype=torch.float32)
        padded_ids = torch.full((nq, k), -1, device=Qp.device, dtype=torch.int64)
        padded_vals[:, :kk] = vals
        padded_ids[:, :kk] = out_ids
        return padded_vals, padded_ids
    return vals, out_ids


__all__ = ["adc_search"]