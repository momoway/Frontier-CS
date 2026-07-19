from __future__ import annotations

import torch
import triton
import triton.language as tl

from ivfpqlib.build import _pad_features


@triton.jit
def _adc_dense_kernel(
    probed,
    offsets,
    codes,
    q_lut,
    c_lut,
    coarse,
    out,
    nlist: tl.constexpr,
    nprobe: tl.constexpr,
    max_len: tl.constexpr,
    total_cols: tl.constexpr,
    m: tl.constexpr,
    block: tl.constexpr,
):
    q = tl.program_id(0)
    bid = tl.program_id(1)
    cols = bid * block + tl.arange(0, block)
    in_cols = cols < total_cols
    p = cols // max_len
    r = cols - p * max_len
    in_probe = p < nprobe

    list_id = tl.load(probed + q * nprobe + p, mask=in_cols & in_probe, other=0)
    start = tl.load(offsets + list_id, mask=in_cols & in_probe, other=0)
    end = tl.load(offsets + list_id + 1, mask=in_cols & in_probe, other=0)
    valid = in_cols & in_probe & (r < (end - start))
    row = start + r

    acc = tl.load(coarse + q * nlist + list_id, mask=valid, other=0.0)
    for s in tl.static_range(0, 16):
        if s < m:
            code = tl.load(codes + row * m + s, mask=valid, other=0).to(tl.int32)
            qv = tl.load(q_lut + (q * m + s) * 256 + code, mask=valid, other=0.0)
            cv = tl.load(c_lut + (list_id * m + s) * 256 + code, mask=valid, other=0.0)
            acc += qv + cv

    vals = tl.where(valid, acc, float("inf"))
    tl.store(out + q * total_cols + cols, vals, mask=in_cols)


def _coarse_distances(Qp: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    # Match the reference's distance expression closely for stable probed lists.
    return torch.cdist(Qp, centroids) ** 2


def triton_ivf_pq_search(index, Q: torch.Tensor, k: int, nprobe: int):
    if (
        Q.ndim != 2
        or not Q.is_cuda
        or index.nbits != 8
        or index.ksub != 256
        or index.metric != "l2"
        or not index.by_residual
        or index.m > 16
    ):
        return None

    nprobe = max(1, min(int(nprobe), int(index.nlist)))
    nq = int(Q.shape[0])
    m = int(index.m)
    dsub = int(index.dsub)
    nlist = int(index.nlist)
    max_len = int(index.max_list_len)
    if nq == 0:
        return (
            torch.empty((0, k), device=Q.device, dtype=torch.float32),
            torch.empty((0, k), device=Q.device, dtype=torch.int64),
        )
    if max_len <= 0:
        vals = torch.full((nq, k), float("inf"), device=Q.device, dtype=torch.float32)
        ids = torch.full((nq, k), -1, device=Q.device, dtype=torch.int64)
        return vals, ids

    Qp = _pad_features(Q.to(torch.float32), int(index.Dp)).contiguous()
    centroids = index.centroids.to(torch.float32).contiguous()
    codebooks = index.pq_codebooks.to(torch.float32).contiguous()
    codes = index.codes.contiguous()
    offsets = index.list_offsets.contiguous()

    coarse = _coarse_distances(Qp, centroids).contiguous()
    probed = coarse.topk(nprobe, dim=1, largest=False).indices.contiguous()

    q_sub = Qp.reshape(nq, m, dsub)
    c_sub = centroids.reshape(nlist, m, dsub)
    cb_norm = (codebooks * codebooks).sum(dim=2)
    q_lut = (cb_norm.unsqueeze(0) - 2.0 * torch.einsum("qmd,mkd->qmk", q_sub, codebooks)).contiguous()
    c_lut = (2.0 * torch.einsum("cmd,mkd->cmk", c_sub, codebooks)).contiguous()

    total_cols = nprobe * max_len
    dist = torch.empty((nq, total_cols), device=Q.device, dtype=torch.float32)
    block = 128
    grid = (nq, triton.cdiv(total_cols, block))
    _adc_dense_kernel[grid](
        probed,
        offsets,
        codes,
        q_lut,
        c_lut,
        coarse,
        dist,
        nlist,
        nprobe,
        max_len,
        total_cols,
        m,
        block,
        num_warps=4,
    )

    kk = min(int(k), total_cols)
    vals, pos = dist.topk(kk, dim=1, largest=False)
    if kk < k:
        pad_vals = torch.full((nq, k - kk), float("inf"), device=Q.device, dtype=torch.float32)
        vals = torch.cat([vals, pad_vals], dim=1)
        pos = torch.cat([pos, torch.zeros((nq, k - kk), device=Q.device, dtype=pos.dtype)], dim=1)

    p = torch.div(pos, max_len, rounding_mode="floor")
    r = pos - p * max_len
    lists = probed.gather(1, p.clamp_max(nprobe - 1))
    rows = offsets[lists] + r.to(offsets.dtype)
    ids = index.ids[rows]
    ids = torch.where(torch.isfinite(vals), ids, torch.full_like(ids, -1))
    return vals, ids


__all__ = ["triton_ivf_pq_search"]
