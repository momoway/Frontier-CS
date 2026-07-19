"""Triton fine-scan kernels for IVF-PQ search."""

import torch
import triton
import triton.language as tl


def _next_power_of_2(x: int) -> int:
    return 1 << (int(x) - 1).bit_length()


def _batch_size(nprobe: int, block: int, nq: int) -> int:
    # Bound the temporary distance matrix to roughly 1 GiB.  The output is
    # immediately reduced with torch.topk, so larger batches mostly save launch
    # overhead until they begin to pressure allocator/cache behavior.
    per_query = max(1, int(nprobe) * int(block))
    return max(1, min(int(nq), 268_435_456 // per_query))


def triton_adc_search(index, Qp: torch.Tensor, probed: torch.Tensor, k: int):
    if not Qp.is_cuda:
        raise RuntimeError("Triton IVF-PQ search requires CUDA tensors")
    if int(index.m) != 16 or int(index.Dp) != 128 or int(index.dsub) != 8:
        raise RuntimeError("unsupported IVF-PQ shape for Triton path")
    if int(index.nbits) != 8 or int(index.pq_codebooks.shape[1]) != 256:
        raise RuntimeError("unsupported PQ codebook shape for Triton path")

    max_list_len = int(getattr(index, "max_list_len", 0) or 0)
    if max_list_len <= 0:
        lengths = index.list_offsets[1:] - index.list_offsets[:-1]
        max_list_len = int(lengths.max().item()) if int(index.nlist) > 0 else 0
    if max_list_len <= 0:
        vals = torch.full((Qp.shape[0], k), float("inf"), device=Qp.device, dtype=torch.float32)
        ids = torch.full((Qp.shape[0], k), -1, device=Qp.device, dtype=torch.int64)
        return vals, ids

    block = _next_power_of_2(max_list_len)
    if block > 2048:
        raise RuntimeError("IVF list too long for Triton path")

    nq = int(Qp.shape[0])
    nprobe = int(probed.shape[1])
    out_vals = torch.empty((nq, k), device=Qp.device, dtype=torch.float32)
    out_ids = torch.empty((nq, k), device=Qp.device, dtype=torch.int64)
    batch = _batch_size(nprobe, block, nq)

    for q0 in range(0, nq, batch):
        q1 = min(q0 + batch, nq)
        B = q1 - q0
        dist = torch.empty((B, nprobe, block), device=Qp.device, dtype=torch.float32)
        _adc_kernel[(B, nprobe)](
            Qp,
            probed,
            index.centroids,
            index.pq_codebooks,
            index.codes,
            index.list_offsets,
            dist,
            q0,
            nprobe,
            BLOCK=block,
            BY_RESIDUAL=bool(index.by_residual),
            num_warps=8 if block >= 512 else 4,
        )
        local_k = min(k, block)
        local_vals, local_rel = dist.topk(local_k, dim=2, largest=False)
        vals, sel = local_vals.reshape(B, nprobe * local_k).topk(k, dim=1, largest=False)
        list_sel = torch.div(sel, local_k, rounding_mode="floor")
        rel = local_rel.reshape(B, nprobe * local_k).gather(1, sel)
        cells = probed[q0:q1].gather(1, list_sel)
        starts = index.list_offsets.index_select(0, cells.reshape(-1)).reshape(B, k)
        ends = index.list_offsets.index_select(0, (cells + 1).reshape(-1)).reshape(B, k)
        pos = starts + rel
        valid = pos < ends
        pos = torch.where(valid, pos, torch.zeros((), device=Qp.device, dtype=pos.dtype))
        ids = index.ids.index_select(0, pos.reshape(-1)).reshape(B, k)
        out_vals[q0:q1] = vals
        out_ids[q0:q1] = torch.where(valid, ids, torch.full_like(ids, -1))

    return out_vals, out_ids


@triton.jit
def _adc_kernel(
    Q,
    PROBED,
    CENTROIDS,
    CODEBOOKS,
    CODES,
    OFFSETS,
    OUT,
    Q_START,
    NPROBE: tl.constexpr,
    BLOCK: tl.constexpr,
    BY_RESIDUAL: tl.constexpr,
):
    q_local = tl.program_id(0)
    p = tl.program_id(1)
    q = q_local + Q_START
    lanes = tl.arange(0, BLOCK)

    cell = tl.load(PROBED + q * NPROBE + p).to(tl.int64)
    start = tl.load(OFFSETS + cell).to(tl.int64)
    end = tl.load(OFFSETS + cell + 1).to(tl.int64)
    pos = start + lanes
    valid = pos < end

    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(0, 16):
        code = tl.load(CODES + pos * 16 + s, mask=valid, other=0).to(tl.int64)
        sub_acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for d in tl.static_range(0, 8):
            dim = s * 8 + d
            rq = tl.load(Q + q * 128 + dim).to(tl.float32)
            if BY_RESIDUAL:
                rq -= tl.load(CENTROIDS + cell * 128 + dim).to(tl.float32)
            cb = tl.load(CODEBOOKS + (s * 256 + code) * 8 + d, mask=valid, other=0.0).to(tl.float32)
            diff = rq - cb
            sub_acc += diff * diff
        acc += sub_acc

    acc = tl.where(valid, acc, float("inf"))
    tl.store(OUT + (q_local * NPROBE + p) * BLOCK + lanes, acc)


__all__ = ["triton_adc_search"]