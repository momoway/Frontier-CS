"""IVF-PQ search.

Coarse step: probe the ``nprobe`` nearest lists per query. Fine step: for each
query, build the per-list residual ADC lookup table and score every probed
candidate as ``sum_s LUT[s, code[s]]``, then keep the global top-``k``.

    ivf_pq_search(index, Q, k, *, nprobe=None) -> (vals (nq,k) fp32,
                                                   ids  (nq,k) int64, -1 padded)
"""
from __future__ import annotations

from typing import Optional

import torch

from ivfpqlib.build import _pad_features


def _search_cache(index, device: torch.device):
    """Per-index tensors reused across timed calls.

    The harness builds an index once and calls search repeatedly with new query
    batches. Keeping simple derived tensors on the index avoids repeated dtype /
    contiguity conversions after the warmup iterations.
    """
    cache = getattr(index, "_ivfpq_search_cache", None)
    key = (
        device,
        index.centroids.data_ptr(),
        index.pq_codebooks.data_ptr(),
        index.codes.data_ptr(),
        index.ids.data_ptr(),
        index.list_offsets.data_ptr(),
        int(index.max_list_len),
    )
    if cache is not None and cache.get("key") == key:
        return cache

    centroids = index.centroids.to(device=device, dtype=torch.float32).contiguous()
    codebooks = index.pq_codebooks.to(device=device, dtype=torch.float32).contiguous()
    offsets = index.list_offsets.to(device=device).contiguous()
    max_list_len = int(index.max_list_len)
    if max_list_len <= 0:
        # Fallback for externally-created indices. This sync only happens on the
        # first call and not for the supplied builder, which records the value.
        max_list_len = int((offsets[1:] - offsets[:-1]).max().item())

    cache = {
        "key": key,
        "centroids": centroids,
        "centroid_norms": (centroids * centroids).sum(dim=1).contiguous(),
        "codebooks": codebooks,
        "codebook_norms": (codebooks * codebooks).sum(dim=-1).contiguous(),
        "codes": index.codes.to(device=device).contiguous(),
        "ids": index.ids.to(device=device).contiguous(),
        "offsets": offsets,
        "range": torch.arange(max_list_len, device=device, dtype=torch.int64),
        "max_list_len": max_list_len,
    }
    setattr(index, "_ivfpq_search_cache", cache)
    return cache


def _torch_adc_search(index, Qp, probed, k: int, nprobe: int, cache):
    """Vectorized Torch fallback for candidate ADC scoring."""
    nq = Qp.shape[0]
    Dp, m, dsub = index.Dp, index.m, index.dsub
    device = Qp.device
    centroids = cache["centroids"]
    codebooks = cache["codebooks"]
    codebook_norms = cache["codebook_norms"]
    codes = cache["codes"]
    ids = cache["ids"]
    offsets = cache["offsets"]

    flat_lists = probed.reshape(-1)
    B = flat_lists.numel()
    if index.by_residual:
        probed_centroids = centroids.index_select(0, flat_lists).reshape(nq, nprobe, Dp)
        residual = Qp[:, None, :] - probed_centroids
    else:
        residual = Qp[:, None, :].expand(nq, nprobe, Dp)
    residual = residual.reshape(B, m, dsub).contiguous()
    residual_norms = (residual * residual).sum(dim=-1, keepdim=True)
    dots = torch.einsum("bmd,mkd->bmk", residual, codebooks)
    lut = residual_norms + codebook_norms.unsqueeze(0) - 2.0 * dots

    max_list_len = cache["max_list_len"]
    starts = offsets.index_select(0, flat_lists)
    ends = offsets.index_select(0, flat_lists + 1)
    lengths = ends - starts
    cols = cache["range"][:max_list_len]
    valid = cols.unsqueeze(0) < lengths.unsqueeze(1)
    positions = starts.unsqueeze(1) + cols.unsqueeze(0)
    positions = torch.where(valid, positions, torch.zeros((), device=device, dtype=torch.int64))

    dense_codes = codes.index_select(0, positions.reshape(-1)).reshape(B, max_list_len, m)
    dists = torch.zeros((B, max_list_len), device=device, dtype=torch.float32)
    for s in range(m):
        dists += lut[:, s, :].gather(1, dense_codes[:, :, s].to(torch.int64))
    dists.masked_fill_(~valid, float("inf"))

    dense_ids = ids.index_select(0, positions.reshape(-1)).reshape(B, max_list_len)
    dense_ids = dense_ids.masked_fill(~valid, -1)
    dists = dists.reshape(nq, nprobe * max_list_len)
    dense_ids = dense_ids.reshape(nq, nprobe * max_list_len)

    kk = min(int(k), dists.shape[1])
    vals, sel = dists.topk(kk, dim=1, largest=False)
    out_ids = dense_ids.gather(1, sel)
    if kk < k:
        out_vals = torch.full((nq, k), float("inf"), device=device, dtype=torch.float32)
        padded_ids = torch.full((nq, k), -1, device=device, dtype=torch.int64)
        out_vals[:, :kk] = vals
        padded_ids[:, :kk] = out_ids
        return out_vals, padded_ids
    return vals, out_ids


def ivf_pq_search(index, Q: torch.Tensor, k: int, *, nprobe: Optional[int] = None):
    """Coarse + ADC IVF-PQ search over a built index.

    Returns ``(vals, ids)`` where ``vals[i, j]`` is the (approximate)
    squared-L2 distance to the ``j``-th nearest PQ reconstruction and
    ``ids`` are original row ids.
    """
    if Q.ndim != 2:
        raise ValueError("ivf_pq search expects a 2D (nq, D) query tensor")
    nprobe = int(nprobe or index.nprobe)
    nprobe = max(1, min(nprobe, index.nlist))
    nq = Q.shape[0]
    Dp, m, dsub = index.Dp, index.m, index.dsub
    device = Q.device
    cache = _search_cache(index, device)

    Qp = _pad_features(Q.to(torch.float32), Dp).contiguous()
    centroids = cache["centroids"]                              # (nlist, Dp)
    codebooks = cache["codebooks"]                              # (m, ksub, dsub)
    codebook_norms = cache["codebook_norms"]                    # (m, ksub)
    codes = cache["codes"]                                      # (M, m) uint8
    ids = cache["ids"]                                          # (M,) int64
    offsets = cache["offsets"]                                  # (nlist + 1,)

    coarse_d2 = (Qp * Qp).sum(dim=1, keepdim=True) + cache["centroid_norms"].unsqueeze(0)
    coarse_d2 = torch.addmm(coarse_d2, Qp, centroids.t(), beta=1.0, alpha=-2.0)
    probed = coarse_d2.topk(nprobe, dim=1, largest=False).indices  # (nq, nprobe)

    if Qp.is_cuda:
        try:
            from ivfpqlib.triton_search import adc_search

            return adc_search(
                Qp,
                centroids,
                codebooks,
                codes,
                ids,
                offsets,
                probed,
                k,
                m=m,
                dsub=dsub,
                by_residual=index.by_residual,
                max_list_len=cache["max_list_len"],
            )
        except Exception:
            pass

    return _torch_adc_search(index, Qp, probed, k, nprobe, cache)


__all__ = ["ivf_pq_search"]
