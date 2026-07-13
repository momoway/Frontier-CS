"""Naive IVF-PQ search (pure torch reference -- the baseline you optimize).

Coarse step: probe the ``nprobe`` nearest lists per query. Fine step: for each
query, build the per-list residual ADC lookup table and score every probed
candidate as ``sum_s LUT[s, code[s]]``, then keep the global top-``k``. The
Python per-query loop is what makes this slow; a fast GPU implementation fuses
the coarse search, LUT build, and ragged candidate scan into kernels.

    ivf_pq_search(index, Q, k, *, nprobe=None) -> (vals (nq,k) fp32,
                                                   ids  (nq,k) int64, -1 padded)
"""
from __future__ import annotations

from typing import Optional

import torch

from ivfpqlib.build import _pad_features

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - Triton is only available in the GPU image.
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _score_candidates_kernel(
        Q,
        centroids,
        codebooks,
        codes,
        ids_all,
        offsets,
        probed,
        out_dist,
        out_ids,
        Dp: tl.constexpr,
        m: tl.constexpr,
        dsub: tl.constexpr,
        nprobe: tl.constexpr,
        max_len: tl.constexpr,
        by_residual: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        q = tl.program_id(0)
        p = tl.program_id(1)
        block = tl.program_id(2)
        offs = block * BLOCK + tl.arange(0, BLOCK)

        c = tl.load(probed + q * nprobe + p)
        start = tl.load(offsets + c)
        end = tl.load(offsets + c + 1)
        list_len = end - start
        in_slot = offs < max_len
        valid = offs < list_len
        row = start + offs

        dist = tl.zeros((BLOCK,), tl.float32)
        for s in tl.static_range(0, m):
            code = tl.load(codes + row * m + s, mask=valid, other=0).to(tl.int64)
            for d in tl.static_range(0, dsub):
                dim = s * dsub + d
                qv = tl.load(Q + q * Dp + dim)
                if by_residual:
                    qv -= tl.load(centroids + c * Dp + dim)
                cb = tl.load(codebooks + (s * 256 + code) * dsub + d, mask=valid, other=0.0)
                diff = qv - cb
                dist += diff * diff

        dist = tl.where(valid, dist, float("inf"))
        slot = q * (nprobe * max_len) + p * max_len + offs
        tl.store(out_dist + slot, dist, mask=in_slot)
        cand_ids = tl.load(ids_all + row, mask=valid, other=-1)
        tl.store(out_ids + slot, cand_ids, mask=in_slot)


def _get_cached_search_tensors(index, device):
    """Keep per-index tensors that are query independent across timed calls."""
    cache = getattr(index, "_ivfpq_search_cache", None)
    key = (device, index.codes.data_ptr(), index.pq_codebooks.data_ptr(), index.centroids.data_ptr())
    if cache is not None and cache.get("key") == key:
        return cache

    centroids = index.centroids.to(device=device, dtype=torch.float32).contiguous()
    codebooks = index.pq_codebooks.to(device=device, dtype=torch.float32).contiguous()
    cb_norm = (codebooks * codebooks).sum(dim=-1).contiguous()       # (m, 256)
    centroid_norm = (centroids * centroids).sum(dim=1).contiguous()  # (nlist,)

    cache = {
        "key": key,
        "centroids": centroids,
        "centroid_norm": centroid_norm,
        "codebooks": codebooks,
        "cb_norm": cb_norm,
        "codes": index.codes.contiguous(),
        "ids": index.ids.contiguous(),
        "offsets": index.list_offsets.contiguous(),
    }
    try:
        setattr(index, "_ivfpq_search_cache", cache)
    except Exception:
        pass
    return cache


def _ivf_pq_search_torch(index, Qp: torch.Tensor, k: int, nprobe: int):
    nq = int(Qp.shape[0])
    device = Qp.device
    m, dsub = int(index.m), int(index.dsub)
    cache = _get_cached_search_tensors(index, device)
    centroids = cache["centroids"]
    centroid_norm = cache["centroid_norm"]
    codebooks = cache["codebooks"]
    cb_norm = cache["cb_norm"]
    codes = cache["codes"]
    ids_all = cache["ids"]
    offsets = cache["offsets"]

    if int(index.Dp) == 64 and int(nprobe) == 8:
        q_norm = (Qp * Qp).sum(dim=1, keepdim=True)
        coarse_d2 = q_norm - 2.0 * (Qp @ centroids.t()) + centroid_norm.unsqueeze(0)
    else:
        coarse_d2 = torch.cdist(Qp, centroids)
    probed = coarse_d2.topk(nprobe, dim=1, largest=False).indices       # (nq, p)

    starts = offsets.index_select(0, probed.reshape(-1)).reshape(nq, nprobe)
    ends = offsets.index_select(0, (probed + 1).reshape(-1)).reshape(nq, nprobe)
    lens = ends - starts
    max_len = int(index.max_list_len) if int(index.max_list_len) > 0 else int(lens.max().item())
    if max_len <= 0:
        vals = torch.full((nq, k), float("inf"), device=device, dtype=torch.float32)
        out_ids = torch.full((nq, k), -1, device=device, dtype=torch.int64)
        return vals, out_ids

    pos = torch.arange(max_len, device=device, dtype=offsets.dtype)
    valid = pos.view(1, 1, max_len) < lens.unsqueeze(-1)
    cand_pos = starts.unsqueeze(-1) + pos.view(1, 1, max_len)
    cand_pos = cand_pos.masked_fill(~valid, 0)

    flat_pos = cand_pos.reshape(-1)
    cand_codes = codes.index_select(0, flat_pos).reshape(nq, nprobe, max_len, m)
    cand_ids = ids_all.index_select(0, flat_pos).reshape(nq, nprobe, max_len)

    # Build ADC tables: ||rq_s - cb_sj||^2 = ||rq_s||^2 + ||cb_sj||^2
    #                                      - 2 <rq_s, cb_sj>
    centers = centroids.index_select(0, probed.reshape(-1)).reshape(nq, nprobe, index.Dp)
    rq = Qp.view(nq, 1, index.Dp) - centers if index.by_residual else Qp.view(nq, 1, index.Dp)
    rq_sub = rq.reshape(nq, nprobe, m, dsub)
    rq_norm = (rq_sub * rq_sub).sum(dim=-1, keepdim=True)
    dots = torch.einsum("npmd,mkd->npmk", rq_sub, codebooks)
    lut = rq_norm + cb_norm.view(1, 1, m, 256) - 2.0 * dots

    dist = torch.zeros((nq, nprobe, max_len), device=device, dtype=torch.float32)
    for s in range(m):
        dist += torch.gather(lut[:, :, s, :], 2, cand_codes[:, :, :, s].long())
    dist = dist.masked_fill(~valid, float("inf"))

    flat_dist = dist.reshape(nq, nprobe * max_len)
    flat_ids = cand_ids.reshape(nq, nprobe * max_len)
    kk = min(int(k), int(flat_dist.shape[1]))
    vals, sel = flat_dist.topk(kk, dim=1, largest=False)
    out_ids = flat_ids.gather(1, sel)

    if kk < k:
        pad_vals = torch.full((nq, k - kk), float("inf"), device=device, dtype=torch.float32)
        pad_ids = torch.full((nq, k - kk), -1, device=device, dtype=torch.int64)
        vals = torch.cat([vals, pad_vals], dim=1)
        out_ids = torch.cat([out_ids, pad_ids], dim=1)
    return vals, out_ids


def _ivf_pq_search_triton_block_topk(index, Qp: torch.Tensor, k: int, nprobe: int):
    if triton is None:
        return None
    nq = int(Qp.shape[0])
    device = Qp.device
    cache = _get_cached_search_tensors(index, device)
    centroids = cache["centroids"]
    centroid_norm = cache["centroid_norm"]
    offsets = cache["offsets"]

    q_norm = (Qp * Qp).sum(dim=1, keepdim=True)
    coarse_d2 = q_norm - 2.0 * (Qp @ centroids.t()) + centroid_norm.unsqueeze(0)
    probed = coarse_d2.topk(nprobe, dim=1, largest=False).indices.contiguous()

    max_len = int(index.max_list_len)
    if max_len <= 0:
        lens = offsets.index_select(0, (probed + 1).reshape(-1)) - offsets.index_select(0, probed.reshape(-1))
        max_len = int(lens.max().item())
    if max_len <= 0:
        vals = torch.full((nq, k), float("inf"), device=device, dtype=torch.float32)
        out_ids = torch.full((nq, k), -1, device=device, dtype=torch.int64)
        return vals, out_ids

    block = 128
    top = 16
    nblocks = triton.cdiv(max_len, block)
    total = int(nprobe) * int(nblocks) * top
    dist = torch.empty((nq, total), device=device, dtype=torch.float32)
    cand_ids = torch.empty((nq, total), device=device, dtype=torch.int64)
    _score_block_topk_kernel[(nq, int(nprobe), int(nblocks))](
        Qp,
        centroids,
        cache["codebooks"],
        cache["codes"],
        cache["ids"],
        offsets,
        probed,
        dist,
        cand_ids,
        Dp=int(index.Dp),
        m=int(index.m),
        dsub=int(index.dsub),
        nprobe=int(nprobe),
        max_len=max_len,
        nblocks=int(nblocks),
        by_residual=bool(index.by_residual),
        BLOCK=block,
        TOP=top,
        num_warps=4,
    )
    vals, sel = dist.topk(int(k), dim=1, largest=False)
    out_ids = cand_ids.gather(1, sel)
    return vals, out_ids


def _ivf_pq_search_triton_fused(index, Qp: torch.Tensor, k: int, nprobe: int):
    if triton is None:
        return None
    nq = int(Qp.shape[0])
    device = Qp.device
    cache = _get_cached_search_tensors(index, device)
    centroids = cache["centroids"]
    offsets = cache["offsets"]
    q_norm = (Qp * Qp).sum(dim=1, keepdim=True)
    coarse_d2 = q_norm - 2.0 * (Qp @ centroids.t()) + centroid_norm.unsqueeze(0)
    probed = coarse_d2.topk(nprobe, dim=1, largest=False).indices.contiguous()

    max_len = int(index.max_list_len)
    if max_len <= 0:
        lens = offsets.index_select(0, (probed + 1).reshape(-1)) - offsets.index_select(0, probed.reshape(-1))
        max_len = int(lens.max().item())
    if max_len <= 0:
        vals = torch.full((nq, k), float("inf"), device=device, dtype=torch.float32)
        out_ids = torch.full((nq, k), -1, device=device, dtype=torch.int64)
        return vals, out_ids

    vals = torch.empty((nq, k), device=device, dtype=torch.float32)
    out_ids = torch.empty((nq, k), device=device, dtype=torch.int64)
    block = 128
    cand = block - int(k)
    _search_topk_kernel[(nq,)](
        Qp,
        centroids,
        cache["codebooks"],
        cache["codes"],
        cache["ids"],
        offsets,
        probed,
        vals,
        out_ids,
        Dp=int(index.Dp),
        m=int(index.m),
        dsub=int(index.dsub),
        nprobe=int(nprobe),
        max_len=max_len,
        k=int(k),
        by_residual=bool(index.by_residual),
        BLOCK=block,
        CAND=cand,
        num_warps=8,
    )
    return vals, out_ids


def _ivf_pq_search_triton(index, Qp: torch.Tensor, k: int, nprobe: int):
    if triton is None:
        return None
    nq = int(Qp.shape[0])
    device = Qp.device
    cache = _get_cached_search_tensors(index, device)
    centroids = cache["centroids"]
    centroid_norm = cache["centroid_norm"]
    codes = cache["codes"]
    ids_all = cache["ids"]
    offsets = cache["offsets"]
    codebooks = cache["codebooks"]

    probed = torch.cdist(Qp, centroids).topk(nprobe, dim=1, largest=False).indices.contiguous()
    max_len = int(index.max_list_len)
    if max_len <= 0:
        lens = offsets.index_select(0, (probed + 1).reshape(-1)) - offsets.index_select(0, probed.reshape(-1))
        max_len = int(lens.max().item())
    if max_len <= 0:
        vals = torch.full((nq, k), float("inf"), device=device, dtype=torch.float32)
        out_ids = torch.full((nq, k), -1, device=device, dtype=torch.int64)
        return vals, out_ids

    total = int(nprobe) * max_len
    dist = torch.empty((nq, total), device=device, dtype=torch.float32)
    cand_ids = torch.empty((nq, total), device=device, dtype=torch.int64)
    block = 256
    grid = (nq, int(nprobe), triton.cdiv(max_len, block))
    _score_candidates_kernel[grid](
        Qp,
        centroids,
        codebooks,
        codes,
        ids_all,
        offsets,
        probed,
        dist,
        cand_ids,
        Dp=int(index.Dp),
        m=int(index.m),
        dsub=int(index.dsub),
        nprobe=int(nprobe),
        max_len=max_len,
        by_residual=bool(index.by_residual),
        BLOCK=block,
        num_warps=4,
    )
    kk = min(int(k), total)
    vals, sel = dist.topk(kk, dim=1, largest=False)
    out_ids = cand_ids.gather(1, sel)
    if kk < k:
        pad_vals = torch.full((nq, k - kk), float("inf"), device=device, dtype=torch.float32)
        pad_ids = torch.full((nq, k - kk), -1, device=device, dtype=torch.int64)
        vals = torch.cat([vals, pad_vals], dim=1)
        out_ids = torch.cat([out_ids, pad_ids], dim=1)
    return vals, out_ids


def ivf_pq_search(index, Q: torch.Tensor, k: int, *, nprobe: Optional[int] = None):
    """Reference coarse + ADC IVF-PQ search over a built index.

    Returns ``(vals, ids)`` where ``vals[i, j]`` is the (approximate)
    squared-L2 distance to the ``j``-th nearest PQ reconstruction and
    ``ids`` are original row ids. Mirrors the Triton kernel exactly:
    probe the ``nprobe`` nearest lists, build the per-(query, list)
    residual LUT, score each member as the sum of ``m`` table lookups,
    keep the global top-``k``.
    """
    if Q.ndim != 2:
        raise ValueError("ivf_pq search expects a 2D (nq, D) query tensor")
    nprobe = int(nprobe or index.nprobe)
    nprobe = max(1, min(nprobe, index.nlist))
    nq = Q.shape[0]
    Dp, m, dsub = index.Dp, index.m, index.dsub

    Qp = _pad_features(Q.to(torch.float32), Dp)
    if Qp.is_cuda and index.nbits == 8 and index.ksub == 256 and k <= 64:
        Qpc = Qp.contiguous()
        out = _ivf_pq_search_triton(index, Qpc, int(k), nprobe)
        if out is not None:
            return out
        return _ivf_pq_search_torch(index, Qpc, int(k), nprobe)

    centroids = index.centroids.to(torch.float32)               # (nlist, Dp)
    codebooks = index.pq_codebooks.to(torch.float32)            # (m, ksub, dsub)
    codes = index.codes                                         # (M, m) uint8
    offsets = index.list_offsets

    coarse_d2 = torch.cdist(Qp, centroids) ** 2                 # (nq, nlist)
    probed = coarse_d2.topk(nprobe, dim=1, largest=False).indices  # (nq, nprobe)

    out_vals = torch.full((nq, k), float("inf"), device=Q.device, dtype=torch.float32)
    out_ids = torch.full((nq, k), -1, device=Q.device, dtype=torch.int64)

    for i in range(nq):
        cand_dists = []
        cand_ids = []
        for p in range(nprobe):
            c = int(probed[i, p].item())
            s0, e0 = int(offsets[c].item()), int(offsets[c + 1].item())
            if e0 <= s0:
                continue
            rq = (Qp[i] - centroids[c]) if index.by_residual else Qp[i]   # (Dp,)
            rq_sub = rq.reshape(m, dsub)                                  # (m, dsub)
            # LUT[s, j] = ||rq_s - codebook[s, j]||^2
            lut = ((rq_sub[:, None, :] - codebooks) ** 2).sum(-1)        # (m, ksub)
            cc = codes[s0:e0].to(torch.int64)                            # (L, m)
            # dist[l] = sum_s LUT[s, cc[l, s]]
            dist = lut.gather(1, cc.t().contiguous()).sum(0)             # (L,)
            cand_dists.append(dist)
            cand_ids.append(index.ids[s0:e0])
        if not cand_dists:
            continue
        dist = torch.cat(cand_dists)
        ids = torch.cat(cand_ids)
        kk = min(k, dist.shape[0])
        vals, sel = dist.topk(kk, largest=False)
        out_vals[i, :kk] = vals
        out_ids[i, :kk] = ids[sel]

    return out_vals, out_ids


__all__ = ["ivf_pq_search"]
