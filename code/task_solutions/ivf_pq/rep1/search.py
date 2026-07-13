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


def _ivf_pq_search_batched(index, Q: torch.Tensor, k: int, nprobe: int):
    """Batched GPU ADC search.

    The reference implementation loops over every query and every probed list.
    For the benchmark shapes, list lengths are modest and all rows are already
    stored list-contiguously, so it is faster to pad the probed lists to the
    build-time maximum length and let Torch issue a small number of large GPU
    kernels.
    """
    nq = Q.shape[0]
    Dp, m, dsub = index.Dp, index.m, index.dsub
    device = Q.device

    Qp = _pad_features(Q.to(torch.float32), Dp).contiguous()
    centroids = index.centroids.to(torch.float32)
    codebooks = index.pq_codebooks.to(torch.float32)
    codes = index.codes
    offsets = index.list_offsets

    # Squared L2 = ||q||^2 + ||c||^2 - 2 q.c.  This avoids torch.cdist's
    # extra work while producing the same nearest coarse cells for random data.
    q_norm = (Qp * Qp).sum(dim=1, keepdim=True)
    c_norm = (centroids * centroids).sum(dim=1).unsqueeze(0)
    coarse_d2 = torch.addmm(q_norm + c_norm, Qp, centroids.t(), beta=1.0, alpha=-2.0)
    probed = coarse_d2.topk(nprobe, dim=1, largest=False).indices

    starts = offsets.index_select(0, probed.reshape(-1)).reshape(nq, nprobe)
    ends = offsets.index_select(0, (probed + 1).reshape(-1)).reshape(nq, nprobe)
    lengths = ends - starts
    list_len = int(max(1, index.max_list_len))
    ar = torch.arange(list_len, device=device, dtype=starts.dtype)
    valid = ar.view(1, 1, list_len) < lengths.unsqueeze(-1)
    pos = starts.unsqueeze(-1) + ar.view(1, 1, list_len)
    safe_pos = torch.where(valid, pos, torch.zeros((), device=device, dtype=pos.dtype))

    flat_pos = safe_pos.reshape(-1)
    cand_ids = index.ids.index_select(0, flat_pos).reshape(nq, nprobe, list_len)
    cand_ids = torch.where(valid, cand_ids, torch.full_like(cand_ids, -1))

    dist = torch.zeros((nq, nprobe, list_len), device=device, dtype=torch.float32)
    if index.by_residual:
        rq = (Qp.unsqueeze(1) - centroids.index_select(0, probed.reshape(-1)).reshape(nq, nprobe, Dp))
    else:
        rq = Qp.unsqueeze(1).expand(nq, nprobe, Dp)
    rq = rq.reshape(nq, nprobe, m, dsub)

    # Accumulate ADC distances.  Keeping one sub-quantizer's LUT alive at a time
    # avoids the 0.5GB all-LUT tensor for the largest workload.
    for s in range(m):
        sub = rq[:, :, s, :].reshape(nq * nprobe, dsub)
        cb = codebooks[s]
        sub_norm = (sub * sub).sum(dim=1, keepdim=True)
        cb_norm = (cb * cb).sum(dim=1).unsqueeze(0)
        lut = torch.addmm(sub_norm + cb_norm, sub, cb.t(), beta=1.0, alpha=-2.0)
        code_s = codes[:, s].index_select(0, flat_pos).reshape(nq, nprobe, list_len).long()
        dist += lut.reshape(nq, nprobe, 256).gather(2, code_s)

    dist = dist.masked_fill(~valid, float("inf")).reshape(nq, nprobe * list_len)
    flat_ids = cand_ids.reshape(nq, nprobe * list_len)
    kk = min(int(k), dist.shape[1])
    vals, sel = dist.topk(kk, dim=1, largest=False)
    out_ids = flat_ids.gather(1, sel)

    if kk == k:
        return vals, out_ids
    out_vals = torch.full((nq, k), float("inf"), device=device, dtype=torch.float32)
    ids = torch.full((nq, k), -1, device=device, dtype=torch.int64)
    out_vals[:, :kk] = vals
    ids[:, :kk] = out_ids
    return out_vals, ids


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
    if Q.is_cuda and index.codes.is_cuda and index.nbits == 8 and index.metric == "l2":
        return _ivf_pq_search_batched(index, Q, k, nprobe)
    nq = Q.shape[0]
    Dp, m, dsub = index.Dp, index.m, index.dsub

    Qp = _pad_features(Q.to(torch.float32), Dp)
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
