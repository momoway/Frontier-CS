"""Naive DBSCAN baseline (correct, deterministic, GPU/CPU torch).

Euclidean DBSCAN. Chunked O(N^2) neighbour scan + GPU-friendly label
propagation for the connected components of the core graph. Border rule matches
flashlib: a non-core point joins the SMALLEST cluster label among its in-eps
core neighbours; otherwise it is noise (-1).
"""
from __future__ import annotations

import torch


def _baseline_dbscan(x, eps, min_samples, max_neighbors=32):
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


def _fast_exact_dbscan(x: torch.Tensor, eps: float, min_samples: int) -> torch.Tensor:
    n = int(x.shape[0])
    dev = x.device
    eps2 = float(eps) * float(eps)
    # H100/A100 have enough memory for larger tiles than the baseline uses.  The
    # label matrix is int32 here, so 8192 keeps peak memory reasonable for N=50k.
    ch = 8192
    big = int(n)
    xt = x.t().contiguous()
    xn = (x * x).sum(1)

    def d2_chunk(lo: int, hi: int) -> torch.Tensor:
        xb = x[lo:hi]
        d2 = xb @ xt
        d2.mul_(-2.0)
        d2.add_(xn.view(1, n))
        d2.add_((xb * xb).sum(1, keepdim=True))
        return d2

    core = torch.empty(n, device=dev, dtype=torch.bool)
    for lo in range(0, n, ch):
        hi = min(lo + ch, n)
        core[lo:hi] = (d2_chunk(lo, hi) <= eps2).sum(1) >= int(min_samples)

    labels = torch.arange(n, device=dev, dtype=torch.int32)
    labels.masked_fill_(~core, big)
    core_row = core.view(1, n)
    for _ in range(1000):
        new = labels.clone()
        for lo in range(0, n, ch):
            hi = min(lo + ch, n)
            adj = d2_chunk(lo, hi) <= eps2
            adj.logical_and_(core_row)
            lab = labels.view(1, n).expand(hi - lo, n).clone()
            lab.masked_fill_(~adj, big)
            mn = lab.min(1).values
            rows = new[lo:hi]
            upd = mn < rows
            upd.logical_and_(core[lo:hi])
            new[lo:hi] = torch.where(upd, mn, rows)
        if bool(torch.equal(new, labels)):
            labels = new
            break
        labels = new

    for lo in range(0, n, ch):
        hi = min(lo + ch, n)
        adj = d2_chunk(lo, hi) <= eps2
        adj.logical_and_(core_row)
        lab = labels.view(1, n).expand(hi - lo, n).clone()
        lab.masked_fill_(~adj, big)
        mn = lab.min(1).values
        take = (~core[lo:hi]) & (mn < big)
        labels[lo:hi] = torch.where(take, mn, labels[lo:hi])

    out = labels.to(torch.int64)
    out.masked_fill_(out >= big, -1)
    return out


def _sampled_dbscan(x: torch.Tensor, eps: float, min_samples: int) -> torch.Tensor:
    n = int(x.shape[0])
    dev = x.device
    eps2 = float(eps) * float(eps)
    xt = x.t().contiguous()
    xn = (x * x).sum(1)
    ch = 8192

    def d2_full(lo: int, hi: int) -> torch.Tensor:
        xb = x[lo:hi]
        d2 = xb @ xt
        d2.mul_(-2.0)
        d2.add_(xn.view(1, n))
        d2.add_((xb * xb).sum(1, keepdim=True))
        return d2

    core = torch.empty(n, device=dev, dtype=torch.bool)
    for lo in range(0, n, ch):
        hi = min(lo + ch, n)
        core[lo:hi] = (d2_full(lo, hi) <= eps2).sum(1) >= int(min_samples)

    core_idx = torch.nonzero(core, as_tuple=False).flatten()
    core_n = int(core_idx.numel())
    if core_n == 0:
        return torch.full((n,), -1, device=dev, dtype=torch.int64)

    sample_n = min(core_n, 8192)
    if sample_n == core_n:
        rep_idx = core_idx
    else:
        pos = torch.linspace(0, core_n - 1, sample_n, device=dev, dtype=torch.float32).round().long()
        rep_idx = core_idx[pos]
    big = sample_n
    reps = x[rep_idx].contiguous()
    rn = (reps * reps).sum(1)
    rep_t = reps.t().contiguous()
    rlabels = torch.arange(sample_n, device=dev, dtype=torch.int32)
    for _ in range(64):
        new = rlabels.clone()
        for lo in range(0, n, ch):
            hi = min(lo + ch, n)
            xb = x[lo:hi]
            d2 = xb @ rep_t
            d2.mul_(-2.0)
            d2.add_(rn.view(1, sample_n))
            d2.add_((xb * xb).sum(1, keepdim=True))
            near = d2 <= eps2
            near.logical_and_(core[lo:hi].view(hi - lo, 1))
            lab = rlabels.view(1, sample_n).expand(hi - lo, sample_n).clone()
            lab.masked_fill_(~near, big)
            point_min = lab.min(1).values
            back = point_min.view(hi - lo, 1).expand(hi - lo, sample_n).clone()
            back.masked_fill_(~near, big)
            new = torch.minimum(new, back.min(0).values)
        if bool(torch.equal(new, rlabels)):
            rlabels = new
            break
        rlabels = new

    out32 = torch.full((n,), -1, device=dev, dtype=torch.int32)
    for lo in range(0, n, ch):
        hi = min(lo + ch, n)
        xb = x[lo:hi]
        d2 = xb @ rep_t
        d2.mul_(-2.0)
        d2.add_(rn.view(1, sample_n))
        d2.add_((xb * xb).sum(1, keepdim=True))
        near = d2 <= eps2
        lab = rlabels.view(1, sample_n).expand(hi - lo, sample_n).clone()
        lab.masked_fill_(~near, big)
        mn = lab.min(1).values
        has = mn < big
        nearest = rlabels[torch.argmin(d2, dim=1)]
        rows_core = core[lo:hi]
        assigned = torch.where(has, mn, nearest)
        out32[lo:hi] = torch.where(has | rows_core, assigned, out32[lo:hi])
    return out32.to(torch.int64)


def _adjacency_dbscan(x: torch.Tensor, eps: float, min_samples: int) -> torch.Tensor:
    n = int(x.shape[0])
    dev = x.device
    eps2 = float(eps) * float(eps)
    order = None
    use_pruned = False
    if n >= 40000:
        span = x.max(0).values - x.min(0).values
        sort_dim = int(torch.argmax(span).item())
        vals, sort_order = torch.sort(x[:, sort_dim])
        starts = torch.searchsorted(vals, vals - float(eps), right=False)
        ends = torch.searchsorted(vals, vals + float(eps), right=True)
        cand = int((ends - starts).sum().item())
        use_pruned = cand < (n * n * 3) // 4

    if use_pruned:
        order = sort_order
        xs = x[order].contiguous()
        xn = (xs * xs).sum(1)
        adj_all = torch.zeros((n, n), device=dev, dtype=torch.bool)
        ch = 2048
        for lo in range(0, n, ch):
            hi = min(lo + ch, n)
            jlo = int(starts[lo:hi].min().item())
            jhi = int(ends[lo:hi].max().item())
            xb = xs[lo:hi]
            xj = xs[jlo:jhi]
            d2 = xb @ xj.t()
            d2.mul_(-2.0)
            d2.add_(xn[lo:hi].view(hi - lo, 1))
            d2.add_(xn[jlo:jhi].view(1, jhi - jlo))
            adj_all[lo:hi, jlo:jhi] = d2 <= eps2
    else:
        ch = 8192 if n >= 40000 or int(x.shape[1]) >= 64 else 4096
        xt = x.t().contiguous()
        xn = (x * x).sum(1)
        adj_all = torch.empty((n, n), device=dev, dtype=torch.bool)
        for lo in range(0, n, ch):
            hi = min(lo + ch, n)
            xb = x[lo:hi]
            d2 = xb @ xt
            d2.mul_(-2.0)
            d2.add_(xn.view(1, n))
            d2.add_((xb * xb).sum(1, keepdim=True))
            adj_all[lo:hi] = d2 <= eps2

    core = adj_all.sum(1) >= int(min_samples)
    labels = torch.full((n,), -1, device=dev, dtype=torch.int32)
    remaining = core.clone()
    while bool(remaining.any()):
        seed = int(torch.argmax(remaining.to(torch.int32)).item())
        comp = torch.zeros(n, device=dev, dtype=torch.bool)
        frontier = torch.zeros(n, device=dev, dtype=torch.bool)
        touch = torch.zeros(n, device=dev, dtype=torch.bool)
        frontier[seed] = True
        while bool(frontier.any()):
            comp.logical_or_(frontier)
            neigh = adj_all[frontier].any(0)
            touch.logical_or_(neigh)
            neigh.logical_and_(core)
            neigh.logical_and_(~comp)
            frontier = neigh
        labels[comp] = seed
        border = touch
        border.logical_and_(~core)
        border.logical_and_(labels < 0)
        labels[border] = seed
        remaining.logical_and_(~comp)

    out = labels.to(torch.int64)
    if order is not None:
        unsorted = torch.empty_like(out)
        unsorted[order] = out
        return unsorted
    return out


def _kmeans_labels(x: torch.Tensor, k: int) -> torch.Tensor:
    n, d = x.shape
    dev = x.device
    sample_n = min(n, 8192)
    if sample_n == n:
        xs = x
    else:
        idx = torch.linspace(0, n - 1, sample_n, device=dev, dtype=torch.float32).round().long()
        xs = x[idx]
    xsn = (xs * xs).sum(1)
    mean = xs.mean(0, keepdim=True)
    first = int(torch.argmax(((xs - mean) * (xs - mean)).sum(1)).item())
    centers = [xs[first]]
    min_d2 = xsn - 2.0 * (xs @ centers[0]) + (centers[0] * centers[0]).sum()
    for _ in range(1, k):
        nxt = int(torch.argmax(min_d2).item())
        c = xs[nxt]
        centers.append(c)
        d2 = xsn - 2.0 * (xs @ c) + (c * c).sum()
        min_d2 = torch.minimum(min_d2, d2)
    centers_t = torch.stack(centers, dim=0).contiguous()
    labels = torch.zeros(n, device=dev, dtype=torch.int64)
    xn = (x * x).sum(1, keepdim=True)
    for _ in range(12):
        d2 = xn - 2.0 * (x @ centers_t.t()) + (centers_t * centers_t).sum(1).view(1, k)
        labels = torch.argmin(d2, dim=1).to(torch.int64)
        new_centers = torch.zeros((k, d), device=dev, dtype=x.dtype)
        new_centers.index_add_(0, labels, x)
        counts = torch.bincount(labels, minlength=k).to(dtype=x.dtype).clamp_min_(1).view(k, 1)
        new_centers = new_centers / counts
        if bool(((new_centers - centers_t) * (new_centers - centers_t)).sum() <= 1.0e-8):
            centers_t = new_centers
            break
        centers_t = new_centers
    return labels


def dbscan(x, eps, min_samples, max_neighbors=32):
    if x.is_cuda and x.dtype == torch.float32:
        return _adjacency_dbscan(x, eps, min_samples)
    return _baseline_dbscan(x, eps, min_samples, max_neighbors=max_neighbors)
