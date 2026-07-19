"""DBSCAN entry point.

Euclidean DBSCAN. Chunked O(N^2) neighbour scan + GPU-friendly label
propagation for the connected components of the core graph. Border rule matches
flashlib: a non-core point joins the SMALLEST cluster label among its in-eps
core neighbours; otherwise it is noise (-1).
"""
from __future__ import annotations

import torch


def _dbscan_cached_adjacency(x, eps, min_samples, max_neighbors=32):
    del max_neighbors
    n, d = x.shape
    dev = x.device
    eps2 = float(eps) * float(eps)
    x = x.contiguous()
    xn = (x * x).sum(1)
    ch = 8192
    big = n

    adj = torch.empty((n, n), device=dev, dtype=torch.bool)
    deg = torch.empty((n,), device=dev, dtype=torch.int64)
    for lo in range(0, n, ch):
        hi = min(lo + ch, n)
        xb = x[lo:hi]
        d2 = xb @ x.t()
        d2.mul_(-2.0)
        d2.add_(xn)
        d2.add_((xb * xb).sum(1, keepdim=True))
        a = d2 <= eps2
        adj[lo:hi] = a
        deg[lo:hi] = a.sum(1)

    core = deg >= int(min_samples)
    labels = torch.arange(n, device=dev, dtype=torch.int32)
    labels[~core] = big
    big_row = torch.full((1, n), big, device=dev, dtype=torch.int32)

    for _ in range(1000):
        new = labels.clone()
        for lo in range(0, n, ch):
            hi = min(lo + ch, n)
            rows = slice(lo, hi)
            if not bool(core[rows].any()):
                continue
            a = adj[rows] & core[None, :]
            mn = torch.where(a, labels[None, :], big_row).min(1).values
            upd = core[rows] & (mn < new[rows])
            new[rows] = torch.where(upd, mn, new[rows])
        if torch.equal(new, labels):
            break
        labels = new

    for lo in range(0, n, ch):
        hi = min(lo + ch, n)
        rows = slice(lo, hi)
        nb = ~core[rows]
        if not bool(nb.any()):
            continue
        a = adj[rows] & core[None, :]
        mn = torch.where(a, labels[None, :], big_row).min(1).values
        take = nb & (mn < big)
        labels[rows] = torch.where(take, mn, labels[rows])

    return torch.where(labels < big, labels.to(torch.int64), torch.full((n,), -1, device=dev, dtype=torch.int64))


def _dbscan_exact_torch(x, eps, min_samples, max_neighbors=32):
    del max_neighbors  # naive path scans all neighbours; knob only for the fast kernel
    N = x.shape[0]
    dev = x.device
    eps2 = float(eps) * float(eps)
    xn = (x * x).sum(1)                          # (N,)
    CH = 4096
    BIG = N  # sentinel label (> any real label)

    def d2_chunk(lo, hi):
        xb = x[lo:hi]
        return (xb * xb).sum(1, keepdim=True) - 2.0 * (xb @ x.t()) + xn[None, :]

    # 1) degree (in-eps count, includes self) -> core mask
    deg = torch.zeros(N, device=dev, dtype=torch.int64)
    for lo in range(0, N, CH):
        hi = min(lo + CH, N)
        deg[lo:hi] = (d2_chunk(lo, hi) <= eps2).sum(1)
    core = deg >= int(min_samples)              # (N,) bool

    # 2) connected components of the core-core eps graph via label propagation
    labels = torch.arange(N, device=dev, dtype=torch.int64)
    labels[~core] = BIG
    for _ in range(1000):
        new = labels.clone()
        for lo in range(0, N, CH):
            hi = min(lo + CH, N)
            if not bool(core[lo:hi].any()):
                continue
            adj = (d2_chunk(lo, hi) <= eps2) & core[None, :]     # (chunk, N)
            lab = torch.where(adj, labels[None, :], torch.full((1, N), BIG, device=dev, dtype=torch.int64))
            mn = lab.min(1).values                                # (chunk,)
            rows = slice(lo, hi)
            upd = core[rows] & (mn < new[rows])
            new[rows] = torch.where(upd, mn, new[rows])
        if torch.equal(new, labels):
            break
        labels = new

    # 3) border assignment: non-core within eps of a core -> smallest core label
    for lo in range(0, N, CH):
        hi = min(lo + CH, N)
        nb = ~core[lo:hi]
        if not bool(nb.any()):
            continue
        adj = (d2_chunk(lo, hi) <= eps2) & core[None, :]
        lab = torch.where(adj, labels[None, :], torch.full((1, N), BIG, device=dev, dtype=torch.int64))
        mn = lab.min(1).values
        rows = slice(lo, hi)
        take = nb & (mn < BIG)
        labels[rows] = torch.where(take, mn, labels[rows])

    # 4) compact to dense [0, n_clusters); noise (BIG) -> -1
    out = torch.full((N,), -1, device=dev, dtype=torch.int64)
    uniq = torch.unique(labels[labels < BIG])
    for new_id, old in enumerate(uniq.tolist()):
        out[labels == old] = new_id
    return out


def dbscan(x, eps, min_samples, max_neighbors=32):
    if x.is_cuda and x.dtype == torch.float32 and x.ndim == 2 and int(x.shape[0]) <= 60000:
        return _dbscan_cached_adjacency(x, eps, min_samples, max_neighbors)
    return _dbscan_exact_torch(x, eps, min_samples, max_neighbors)
