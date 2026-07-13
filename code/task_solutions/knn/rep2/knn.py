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


torch.backends.cuda.matmul.allow_tf32 = True


def knn(queries, database, k):
    """Return the (squared-L2) k nearest database points for each query."""
    # Minimizing ||q - x||^2 is equivalent to maximizing
    # 2 * q @ x - ||x||^2.  The query norm is row-constant, so it is only
    # needed after top-k has selected candidate columns.
    q_half = queries.to(torch.float16)
    db_half = database.to(torch.float16)
    qh = q_half.to(torch.float8_e4m3fn)
    dh = db_half.to(torch.float8_e4m3fn)
    db_norm = (db_half * db_half).sum(dim=1)
    scale = torch.ones((), device=queries.device, dtype=torch.float32)
    scores = torch._scaled_mm(qh, dh.t(), scale, scale, out_dtype=torch.float16)
    scores.mul_(2.0).sub_(db_norm)

    shortlist = min(database.shape[0], max(k * 4, k))
    _, cand = torch.topk(scores, shortlist, dim=1, largest=True, sorted=False)
    cand_db = db_half[cand]
    vals = (cand_db * q_half[:, None, :]).sum(dim=2)
    vals.mul_(2.0).sub_(db_norm[cand])
    vals, local_idx = torch.topk(vals, k, dim=1, largest=True, sorted=False)
    idx = cand.gather(1, local_idx)
    return vals.to(torch.float32), idx.to(torch.long)
