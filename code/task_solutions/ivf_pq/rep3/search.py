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

try:  # Triton is present in the GPU judge image through PyTorch.
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - CPU-only agent image has no torch/triton.
    triton = None
    tl = None


if triton is not None:
    @triton.jit
    def _adc_dense_kernel(
        Q,
        centroids,
        codebooks,
        codes,
        offsets,
        probed,
        out_dist,
        out_pos,
        Dp: tl.constexpr,
        M: tl.constexpr,
        DSUB: tl.constexpr,
        NPROBE: tl.constexpr,
        MAX_LEN: tl.constexpr,
        TOTAL_SLOTS: tl.constexpr,
        BY_RESIDUAL: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        lb = tl.program_id(0)
        p = tl.program_id(1)
        q = tl.program_id(2)

        offs = lb * BLOCK_L + tl.arange(0, BLOCK_L)
        store_mask = offs < MAX_LEN
        list_id = tl.load(probed + q * NPROBE + p)
        start = tl.load(offsets + list_id)
        end = tl.load(offsets + list_id + 1)
        valid = store_mask & (offs < (end - start))
        pos = start + offs

        dist = tl.zeros((BLOCK_L,), tl.float32)
        for s in tl.static_range(0, M):
            code = tl.load(codes + pos * M + s, mask=valid, other=0).to(tl.int64)
            subdist = tl.zeros((BLOCK_L,), tl.float32)
            for d in tl.static_range(0, DSUB):
                dim = s * DSUB + d
                qv = tl.load(Q + q * Dp + dim).to(tl.float32)
                if BY_RESIDUAL:
                    qv -= tl.load(centroids + list_id * Dp + dim).to(tl.float32)
                cb = tl.load(
                    codebooks + s * 256 * DSUB + code * DSUB + d,
                    mask=valid,
                    other=0.0,
                ).to(tl.float32)
                diff = qv - cb
                subdist += diff * diff
            dist += subdist

        out = q * TOTAL_SLOTS + p * MAX_LEN + offs
        tl.store(out_dist + out, tl.where(valid, dist, float("inf")), mask=store_mask)
        tl.store(out_pos + out, tl.where(valid, pos, -1).to(tl.int32), mask=store_mask)


def _probe_block_size(nq: int, max_list_len: int) -> int:
    """Pick a small probe block that bounds temporary dense candidate tensors."""
    if nq <= 0 or max_list_len <= 0:
        return 1
    # A block holds one float32 distance and one int64 id matrix per probe, plus
    # the running top-k. Keeping this around ten million candidates avoids large
    # allocation spikes on the high-Q workloads while cutting topk calls sharply.
    elems_per_probe = max(1, int(nq) * int(max_list_len))
    return max(1, min(8, 10_000_000 // elems_per_probe))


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

    with torch.inference_mode():
        nprobe = int(nprobe or index.nprobe)
        nprobe = max(1, min(nprobe, index.nlist))
        nq = int(Q.shape[0])
        Dp, m, dsub = int(index.Dp), int(index.m), int(index.dsub)

        Qp = _pad_features(Q.to(torch.float32), Dp).contiguous()
        centroids = index.centroids.to(torch.float32).contiguous()
        codebooks = index.pq_codebooks.to(torch.float32).contiguous()
        codebooks_t = codebooks.transpose(1, 2).contiguous()
        codebook_norm = (codebooks * codebooks).sum(-1).contiguous()
        codes = index.codes
        ids_all = index.ids
        offsets = index.list_offsets

        coarse_d2 = torch.cdist(Qp, centroids) ** 2
        probed = coarse_d2.topk(nprobe, dim=1, largest=False).indices

        out_vals = torch.full((nq, k), float("inf"), device=Q.device, dtype=torch.float32)
        out_ids = torch.full((nq, k), -1, device=Q.device, dtype=torch.int64)
        if nq == 0 or k <= 0:
            return out_vals, out_ids

        max_list_len = int(getattr(index, "max_list_len", 0) or 0)
        if max_list_len <= 0:
            lengths = offsets[1:] - offsets[:-1]
            max_list_len = int(lengths.max().item()) if lengths.numel() else 0
        if max_list_len <= 0:
            return out_vals, out_ids

        arange_l = torch.arange(max_list_len, device=Q.device, dtype=offsets.dtype)
        block_p = _probe_block_size(nq, max_list_len)

        if triton is not None and Qp.is_cuda:
            total_slots = int(nprobe) * int(max_list_len)
            dense_dist = torch.empty((nq, total_slots), device=Q.device, dtype=torch.float32)
            dense_pos = torch.empty((nq, total_slots), device=Q.device, dtype=torch.int32)
            block_l = 128
            grid = (triton.cdiv(max_list_len, block_l), nprobe, nq)
            _adc_dense_kernel[grid](
                Qp,
                centroids,
                codebooks,
                codes,
                offsets,
                probed,
                dense_dist,
                dense_pos,
                Dp,
                m,
                dsub,
                nprobe,
                max_list_len,
                total_slots,
                bool(index.by_residual),
                BLOCK_L=block_l,
                num_warps=4,
            )
            out_vals, sel = dense_dist.topk(k, dim=1, largest=False)
            pos_sel = dense_pos.gather(1, sel).to(torch.int64)
            flat_pos = pos_sel.clamp_min(0).reshape(-1)
            out_ids = ids_all.index_select(0, flat_pos).reshape(nq, k)
            out_ids = torch.where(
                (pos_sel >= 0) & torch.isfinite(out_vals),
                out_ids,
                torch.full_like(out_ids, -1),
            )
            return out_vals, out_ids

        for p0 in range(0, nprobe, block_p):
            p1 = min(p0 + block_p, nprobe)
            block_vals = []
            block_ids = []
            for p in range(p0, p1):
                lists = probed[:, p]
                starts = offsets.index_select(0, lists)
                ends = offsets.index_select(0, lists + 1)
                lens = ends - starts
                pos = starts[:, None] + arange_l[None, :]
                valid = arange_l[None, :] < lens[:, None]
                pos = torch.where(valid, pos, torch.zeros((), device=Q.device, dtype=offsets.dtype))

                if index.by_residual:
                    rq = Qp - centroids.index_select(0, lists)
                else:
                    rq = Qp
                rq_sub = rq.reshape(nq, m, dsub)
                rq_by_m = rq_sub.permute(1, 0, 2).contiguous()
                dots = torch.bmm(rq_by_m, codebooks_t)
                rq_norm = (rq_by_m * rq_by_m).sum(-1)
                lut_by_m = rq_norm[:, :, None] + codebook_norm[:, None, :] - 2.0 * dots

                dist = torch.zeros((nq, max_list_len), device=Q.device, dtype=torch.float32)
                for s in range(m):
                    code_s = codes[pos, s].to(torch.int64)
                    dist += lut_by_m[s].gather(1, code_s)
                dist = dist.masked_fill(~valid, float("inf"))

                cand_ids = ids_all.index_select(0, pos.reshape(-1)).reshape(nq, max_list_len)
                cand_ids = torch.where(valid, cand_ids, torch.full_like(cand_ids, -1))
                block_vals.append(dist)
                block_ids.append(cand_ids)

            cand_vals = torch.cat([out_vals, *block_vals], dim=1)
            cand_ids = torch.cat([out_ids, *block_ids], dim=1)
            out_vals, sel = cand_vals.topk(k, dim=1, largest=False)
            out_ids = cand_ids.gather(1, sel)

        return out_vals, out_ids


__all__ = ["ivf_pq_search"]
