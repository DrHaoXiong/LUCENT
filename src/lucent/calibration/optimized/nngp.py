"""Ordered nearest-neighbor Gaussian sampler. Factors are shared across threads."""

import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import numpy as np
from scipy.spatial import cKDTree

from ..cholesky import spatial_sites
from ..pair_selection import ranked_pairs

ORDER_SEED = 7171
NEIGHBORS = 64


def load(directory):
    lib = ct.CDLL(str(directory / "nngp.so"))
    i, d, p = ct.c_int, ct.c_double, ct.c_void_p
    lib.factor.argtypes = [i, i, i, d, p, p, p, p]
    lib.factor.restype = i
    lib.apply.argtypes = [i, i, i, p, p, p, p]
    lib.apply.restype = None
    lib.scan.argtypes = [i, i, i, i, d, p, p, p, ct.c_int64, p, p]
    lib.scan.restype = ct.c_int64
    return lib


def ptr(a):
    return a.ctypes.data


def select_pairs(lib, workers, coordinates, ranks):
    """Exact two-pass histogram selection. Preserve condensed indices at ties."""
    xy = np.ascontiguousarray(coordinates, dtype=np.float64)
    n = len(xy)
    if n < 8192 or n >= 2**30:
        return ranked_pairs(xy, ranks)
    bins = 1 << 20
    upper = np.hypot(*np.ptp(xy, axis=0))
    if not 0 < upper < np.inf or not np.isfinite((bins - 1) / upper):
        return ranked_pairs(xy, ranks)
    scale = (bins - 1) / upper
    w = min(workers, 16)
    # Balance triangular work by area, preserving row order.
    stops = (n * (1 - np.sqrt(np.linspace(1.0, 0.0, w + 1)))).astype(int)
    jobs = [
        (n, int(lo), int(hi), bins, scale, ptr(xy)) for lo, hi in zip(stops, stops[1:])
    ]
    hist = np.zeros((w, bins), dtype=np.int64)
    with ThreadPoolExecutor(w) as pool:

        def count(j):
            if lib.scan(*jobs[j], ptr(hist[j]), None, 0, None, None) != 0:
                raise ArithmeticError("non-finite spatial distance")

        list(pool.map(count, range(w)))
        totals = hist.sum(axis=0)
        targets = np.searchsorted(totals.cumsum(), ranks, side="right")
        keep = np.zeros(bins, dtype=np.uint8)
        keep[targets] = 1
        sizes = hist[:, keep.astype(bool)].sum(axis=1)
        offsets = np.r_[0, sizes.cumsum()]
        if offsets[-1] > (1 << 24):
            return ranked_pairs(xy, ranks)
        totals[targets] = 0
        local = ranks - totals.cumsum()[targets]
        indices = np.empty(offsets[-1], np.int64)
        values = np.empty(len(indices))

        def collect(j):
            a = offsets[j]
            wrote = lib.scan(
                *jobs[j],
                None,
                ptr(keep),
                int(sizes[j]),
                ptr(indices[a:]),
                ptr(values[a:]),
            )
            if wrote != sizes[j]:
                raise ArithmeticError("distance selection size mismatch")

        list(pool.map(collect, range(w)))
    take = np.argsort(values, kind="stable")[local]
    return indices[take], values[take]


def predecessors(xy, m, workers):
    # Query a tree on each growing prefix. Remove self and future sites.
    # Enlarge any incomplete search, including ties at the k-th boundary.
    n = len(xy)
    if not 1 <= m < n or xy.shape != (n, 2) or not np.isfinite(xy).all():
        raise ValueError("xy or m")
    out = np.full((n, m), -1, dtype=np.int32)
    start = 1
    while start < n:
        end = min(n, max(2 * m + 2, 2 * start))
        tree = cKDTree(xy[:end])
        todo = np.arange(start, end)
        k = min(end, 2 * m + 3)
        while len(todo):
            retry = []
            chunk = max(1, 250000 // k)
            for a in range(0, len(todo), chunk):
                rows = todo[a : a + chunk]
                dist, idx = tree.query(xy[rows], k=k, workers=workers)
                edge = dist[:, -1].copy()
                dist[idx >= rows[:, None]] = np.inf
                order = np.lexsort((idx, dist), axis=1)[:, :m]
                dd = np.take_along_axis(dist, order, axis=1)
                ans = np.take_along_axis(idx, order, axis=1)
                if k < end:
                    bad = dd[:, -1] >= edge
                    retry.append(rows[bad])
                ans[~np.isfinite(dd)] = -1
                out[rows, : ans.shape[1]] = ans
            if k == end:
                break
            todo = np.concatenate(retry)
            k = min(end, 2 * k)
        start = end
    rows = np.arange(n)
    if not np.all((out >= 0).sum(axis=1) == np.minimum(rows, m)) or not np.all(
        out < rows[:, None]
    ):
        raise ArithmeticError("invalid predecessor layout")
    return out


class NNGP64:
    """Cache per-range conditional means and deviations for one receiver pool."""

    def __init__(self, model, lib, workers):
        self.model, self.lib, self.workers = model, lib, workers
        xy, self.first, self.inverse = spatial_sites(model)
        n = len(xy)
        if n < 2 or n >= 2**30:
            raise ValueError("NNGP64 requires 2 to 2**30 - 1 distinct sites")
        self.order = np.random.default_rng(ORDER_SEED).permutation(n)
        self.restore = np.argsort(self.order)
        self.xy = np.ascontiguousarray(xy[self.order], dtype=np.float64)
        self.ids = predecessors(self.xy, min(n - 1, NEIGHBORS), min(workers, 16))
        self.factors = {}
        self.lock = Lock()

    def prepare(self, shape, *, parallel=False):
        if shape.group == 0 or shape.group in self.factors:
            return
        with self.lock:
            if shape.group in self.factors:
                return
            h = self.model.scale * shape.range_multiplier
            if not np.isfinite(h) or h <= 0:
                raise ValueError("invalid spatial range")
            n, m = self.ids.shape
            b = np.zeros((n, m))
            sd = np.empty(n)

            def factor(pair):
                lo, hi = pair
                err = self.lib.factor(
                    int(lo), int(hi), m, h, ptr(self.xy), ptr(self.ids), ptr(b), ptr(sd)
                )
                if err:
                    raise ArithmeticError(
                        f"NNGP64 conditional factor failed at row {err}"
                    )

            if parallel and self.workers > 1 and n >= 1024:
                w = min(16, self.workers)
                limits = np.linspace(0, n, w + 1, dtype=int)
                with ThreadPoolExecutor(w) as pool:
                    list(pool.map(factor, zip(limits, limits[1:])))
            else:
                factor((0, n))
            if not np.isfinite(b).all() or not np.all(sd > 0):
                raise ArithmeticError("Invalid NNGP64 conditional moments")
            self.factors[shape.group] = (b, sd)

    def project(self, shape, eps):
        n = self.model.n
        if eps.ndim != 2 or eps.shape[0] != 2 * n or not 0 < eps.shape[1] < 2**31:
            raise ValueError("NNGP64 requires two innovations per site")
        self.prepare(shape)
        b, sd = self.factors[shape.group]
        gather = self.order if self.first is None else self.first[self.order]
        y = np.ascontiguousarray(eps[gather], dtype=np.float64)
        self.lib.apply(
            *self.ids.shape, y.shape[1], ptr(self.ids), ptr(b), ptr(sd), ptr(y)
        )
        y = y[self.restore if self.inverse is None else self.restore[self.inverse]]
        y *= np.sqrt(shape.fraction)
        y += np.sqrt(1 - shape.fraction) * eps[n:]
        return y
