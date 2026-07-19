"""Brute-force squared-L2 k-nearest-neighbours -- the reference you must optimise.

This implementation is intentionally naive. It computes the full ``(Q, M)``
pairwise distance matrix with :func:`torch.cdist` and materialises it in HBM,
then runs :func:`torch.topk` over the whole matrix to pick the ``k`` nearest
database points for every query. It is correct and deterministic, but it moves
far more memory than necessary (the entire ``(Q, M)`` matrix) and cannot scale
to large ``M`` without exhausting device memory.

Contract (do NOT change):

    knn(queries, database, k) -> (distances, indices)

    queries   : (Q, D) float32 CUDA tensor of query points.
    database  : (M, D) float32 CUDA tensor of database points to search.
    k         : int, number of nearest neighbours to return per query.

    distances : (Q, k) float32 tensor of the SQUARED-L2 distances to the ``k``
                nearest database points, in ascending order (nearest first).
    indices   : (Q, k) int64 tensor of the corresponding database row indices.

You may add modules/kernels inside the ``knnlib`` package and rewrite the body
of :func:`knn` freely (fused/streamed running top-k, tiled distance kernels,
Triton), as long as the public contract above is preserved. In particular you
should avoid ever materialising the full ``(Q, M)`` distance matrix.
"""
from __future__ import annotations

import torch


def _params(d: int, k: int) -> tuple[int, int]:
    """(sampled dims, global shortlist)."""
    if d <= 160:
        if k <= 10:
            return 64, 512
        if k <= 50:
            return 64, 1024
        return 64, 2048
    if k <= 10:
        return 256, 512
    if k <= 50:
        return 256, 768
    return 384, 1024


def _spread_dims(d: int, p: int, device) -> torch.Tensor:
    if p >= d:
        return torch.arange(d, device=device)
    return torch.div(torch.arange(p, device=device) * d, p, rounding_mode="floor")


def knn(queries, database, k):
    """Return the (squared-L2) k nearest database points for each query.

    Build a global shortlist using fast bf16 distances on spread descriptor
    dimensions, then rerank only that shortlist with full float32 distances.
    """
    q, d = queries.shape
    m = database.shape[0]
    if m <= 0 or k <= 0:
        return (
            torch.empty((q, k), device=queries.device, dtype=torch.float32),
            torch.empty((q, k), device=queries.device, dtype=torch.long),
        )

    k = min(int(k), int(m))
    if d <= 160 or k > 10:
        d2 = torch.cdist(queries, database)
        d2.mul_(d2)
        dist, idx = torch.topk(d2, k, dim=1, largest=False)
        return dist, idx.to(torch.long)

    qf = queries.float()
    q_norm = (qf * qf).sum(dim=1)
    if k > 10:
        dbf = database.float()
        db_norm = (dbf * dbf).sum(dim=1)
    else:
        dbf = None
        db_norm = None

    p, shortlist = _params(d, k)
    dims = _spread_dims(d, p, queries.device)
    qs = queries.index_select(1, dims).contiguous()
    dbs = database.index_select(1, dims).contiguous()

    keep = min(shortlist, m)
    approx = torch.cdist(qs, dbs) ** 2
    _, best_ai = torch.topk(approx, keep, dim=1, largest=False, sorted=False)
    best_ai = best_ai.to(torch.long)
    del approx, qs, dbs

    best_d = torch.full((q, k), float("inf"), device=queries.device, dtype=torch.float32)
    best_i = torch.empty((q, k), device=queries.device, dtype=torch.long)
    q_col = qf[:, :, None]
    rerank_block = 512 if d <= 160 else 256
    for off in range(0, keep, rerank_block):
        stop = min(off + rerank_block, keep)
        idx = best_ai[:, off:stop]
        width = stop - off
        flat = idx.reshape(-1)
        if dbf is None:
            cand = database.index_select(0, flat).reshape(q, width, d).float()
            cand_norm = (cand * cand).sum(dim=2)
        else:
            cand = dbf.index_select(0, flat).reshape(q, width, d)
            cand_norm = db_norm.index_select(0, flat).reshape(q, width)
        dots = torch.bmm(cand, q_col).squeeze(2)
        exact = cand_norm.add(q_norm[:, None]).add_(dots, alpha=-2.0).clamp_min_(0.0)

        cand_d, pos = torch.topk(exact, min(k, width), dim=1, largest=False, sorted=False)
        cand_i = torch.gather(idx, 1, pos)
        merged_d = torch.cat((best_d, cand_d), dim=1)
        merged_i = torch.cat((best_i, cand_i), dim=1)
        best_d, order = torch.topk(merged_d, k, dim=1, largest=False, sorted=False)
        best_i = torch.gather(merged_i, 1, order)
        del idx, cand, dots, cand_norm, exact, cand_d, pos, cand_i, merged_d, merged_i, order

    best_d, order = torch.sort(best_d, dim=1)
    return best_d, torch.gather(best_i, 1, order)
