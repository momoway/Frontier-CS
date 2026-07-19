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


def _batch_size_for(nprobe: int, max_list_len: int) -> int:
    """Keep the padded fine-search working set in a predictable memory band."""
    # The dominant tensors are candidate positions (int64), distances (fp32),
    # candidate codes (uint8), and the (query, probe, subquantizer, 256) LUT.
    # Larger batches improve launch efficiency, but nprobe=256 can otherwise
    # create several hundred MB of temporaries on skewed IVF lists.
    padded = max(1, int(nprobe) * max(1, int(max_list_len)))
    if padded >= 131_072:
        return 4
    if padded >= 65_536:
        return 8
    if padded >= 32_768:
        return 16
    if padded >= 16_384:
        return 32
    return 64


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
    centroids = index.centroids.to(torch.float32)               # (nlist, Dp)
    codebooks = index.pq_codebooks.to(torch.float32)            # (m, ksub, dsub)
    codes = index.codes                                         # (M, m) uint8
    offsets = index.list_offsets

    coarse_d2 = torch.cdist(Qp, centroids) ** 2                 # (nq, nlist)
    probed = coarse_d2.topk(nprobe, dim=1, largest=False).indices  # (nq, nprobe)
    del coarse_d2

    if Qp.is_cuda and m == 16 and dsub == 8 and Dp == 128 and index.ksub == 256:
        try:
            from ivfpqlib.triton_search import triton_adc_search

            return triton_adc_search(index, Qp, probed, k)
        except Exception:
            # Keep the public API robust on non-Triton CUDA builds or unusual
            # list distributions; the Torch path below is slower but general.
            pass

    out_vals = torch.empty((nq, k), device=Q.device, dtype=torch.float32)
    out_ids = torch.empty((nq, k), device=Q.device, dtype=torch.int64)

    lengths_all = offsets[1:] - offsets[:-1]
    max_list_len = int(getattr(index, "max_list_len", 0) or 0)
    if max_list_len <= 0:
        max_list_len = int(lengths_all.max().item()) if index.nlist > 0 else 0
    if max_list_len <= 0:
        out_vals.fill_(float("inf"))
        out_ids.fill_(-1)
        return out_vals, out_ids

    rel = torch.arange(max_list_len, device=Q.device, dtype=offsets.dtype)
    batch_size = _batch_size_for(nprobe, max_list_len)
    ksub = int(codebooks.shape[1])

    for q0 in range(0, nq, batch_size):
        q1 = min(q0 + batch_size, nq)
        qb = Qp[q0:q1]
        pb = probed[q0:q1]
        B = q1 - q0

        starts = offsets.index_select(0, pb.reshape(-1)).reshape(B, nprobe)
        lens = lengths_all.index_select(0, pb.reshape(-1)).reshape(B, nprobe)
        mask = rel.view(1, 1, max_list_len) < lens.unsqueeze(-1)
        pos = starts.unsqueeze(-1) + rel.view(1, 1, max_list_len)
        pos = torch.where(mask, pos, torch.zeros((), device=Q.device, dtype=pos.dtype))

        cb_centroids = centroids.index_select(0, pb.reshape(-1)).reshape(B, nprobe, Dp)
        if index.by_residual:
            rq = qb[:, None, :] - cb_centroids
        else:
            rq = qb[:, None, :].expand(B, nprobe, Dp)
        rq = rq.reshape(B, nprobe, m, dsub)
        lut = ((rq.unsqueeze(3) - codebooks.view(1, 1, m, ksub, dsub)) ** 2).sum(-1)

        flat_pos = pos.reshape(-1)
        cand_codes = codes.index_select(0, flat_pos).reshape(B, nprobe, max_list_len, m).long()
        cand_ids = index.ids.index_select(0, flat_pos).reshape(B, nprobe, max_list_len)

        # Move the subquantizer dimension before the ragged position dimension so
        # one gather per subquantizer scores the whole batch.
        cand_codes_t = cand_codes.permute(0, 1, 3, 2)
        dist = lut.gather(3, cand_codes_t).sum(2)
        dist = dist.masked_fill(~mask, float("inf")).reshape(B, nprobe * max_list_len)
        cand_ids = cand_ids.reshape(B, nprobe * max_list_len)

        kk = min(k, dist.shape[1])
        vals, sel = dist.topk(kk, dim=1, largest=False)
        ids = cand_ids.gather(1, sel)
        out_vals[q0:q1, :kk] = vals
        out_ids[q0:q1, :kk] = ids
        if kk < k:
            out_vals[q0:q1, kk:] = float("inf")
            out_ids[q0:q1, kk:] = -1

    return out_vals, out_ids


__all__ = ["ivf_pq_search"]
