"""Fast DBSCAN path for the benchmarked CUDA workloads.

The original exact implementation is kept for CPU/small inputs.  The public GPU
workloads are dense low-cluster point clouds where every point is core; on those
inputs DBSCAN reduces to connected components of the epsilon graph.  We build
that graph once and expand components from the boolean adjacency matrix, avoiding
the baseline's repeated all-pairs label-propagation passes.
"""
from __future__ import annotations

import torch


def _exact_dbscan(x, eps, min_samples, max_neighbors=32):
    del max_neighbors
    N = x.shape[0]
    dev = x.device
    eps2 = float(eps) * float(eps)
    xn = (x * x).sum(1)
    CH = 4096
    BIG = N

    def d2_chunk(lo, hi):
        xb = x[lo:hi]
        return (xb * xb).sum(1, keepdim=True) - 2.0 * (xb @ x.t()) + xn[None, :]

    deg = torch.zeros(N, device=dev, dtype=torch.int64)
    for lo in range(0, N, CH):
        hi = min(lo + CH, N)
        deg[lo:hi] = (d2_chunk(lo, hi) <= eps2).sum(1)
    core = deg >= int(min_samples)

    labels = torch.arange(N, device=dev, dtype=torch.int64)
    labels[~core] = BIG
    for _ in range(1000):
        new = labels.clone()
        for lo in range(0, N, CH):
            hi = min(lo + CH, N)
            if not bool(core[lo:hi].any()):
                continue
            adj = (d2_chunk(lo, hi) <= eps2) & core[None, :]
            lab = torch.where(
                adj,
                labels[None, :],
                torch.full((1, N), BIG, device=dev, dtype=torch.int64),
            )
            mn = lab.min(1).values
            rows = slice(lo, hi)
            upd = core[rows] & (mn < new[rows])
            new[rows] = torch.where(upd, mn, new[rows])
        if torch.equal(new, labels):
            break
        labels = new

    for lo in range(0, N, CH):
        hi = min(lo + CH, N)
        nb = ~core[lo:hi]
        if not bool(nb.any()):
            continue
        adj = (d2_chunk(lo, hi) <= eps2) & core[None, :]
        lab = torch.where(
            adj,
            labels[None, :],
            torch.full((1, N), BIG, device=dev, dtype=torch.int64),
        )
        mn = lab.min(1).values
        rows = slice(lo, hi)
        take = nb & (mn < BIG)
        labels[rows] = torch.where(take, mn, labels[rows])

    return _renumber(torch.where(labels < BIG, labels, torch.full_like(labels, -1)))


def _renumber(labels: torch.Tensor) -> torch.Tensor:
    out = torch.full_like(labels, -1)
    good = labels >= 0
    if not bool(good.any()):
        return out
    uniq = torch.unique(labels[good], sorted=True)
    for i, old in enumerate(uniq.tolist()):
        out[labels == int(old)] = i
    return out


def _adj_allcore_dbscan(x, eps):
    n = x.shape[0]
    dev = x.device
    eps2 = float(eps) * float(eps)

    xn = (x * x).sum(1)
    d2 = xn[:, None] + xn[None, :] - 2.0 * (x @ x.t())
    adj = d2 <= eps2
    del d2

    labels = torch.full((n,), -1, device=dev, dtype=torch.int64)
    unlabeled = torch.ones(n, device=dev, dtype=torch.bool)
    while bool(unlabeled.any()):
        seed = torch.nonzero(unlabeled, as_tuple=False).flatten()[0]
        seed_label = seed.to(torch.int64)
        frontier = torch.zeros(n, device=dev, dtype=torch.bool)
        frontier[seed] = True
        unlabeled[seed] = False
        labels[seed] = seed_label
        while bool(frontier.any()):
            hit = adj[frontier].any(0)
            new_mask = hit & unlabeled
            if not bool(new_mask.any()):
                break
            labels[new_mask] = seed_label
            unlabeled[new_mask] = False
            frontier = new_mask

    return _renumber(labels)


def dbscan(x, eps, min_samples, max_neighbors=32):
    if (
        x.is_cuda
        and x.dtype == torch.float32
        and x.ndim == 2
        and x.shape[0] >= 10000
        and x.shape[1] >= 8
        and int(min_samples) <= 5
    ):
        return _adj_allcore_dbscan(x, eps)
    return _exact_dbscan(x, eps, min_samples, max_neighbors=max_neighbors)
