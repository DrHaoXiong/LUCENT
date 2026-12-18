"""Ordered nearest-neighbor Gaussian sampler. Factors are shared across threads."""

import ctypes as ct
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock, local
import numpy as np
from scipy.spatial import cKDTree

from ..cholesky import spatial_sites
from ..pair_selection import ranked_pairs

_factor_worker = local()
ORDER_SEED = 7171
NEIGHBORS = 64


def load(directory):
    lib = ct.CDLL(str(directory / "nngp.so"))
    i, d, p = ct.c_int, ct.c_double, ct.c_void_p
    lib.factor.argtypes = [i, i, i, d, p, p, p, p]
    lib.factor.restype = i
    lib.execution_order.argtypes = [i, i, p, p, p]
    lib.execution_order.restype = i
    lib.apply.argtypes = [i, i, i, p, p, p, p]
    lib.apply.restype = None
    lib.project_fields.argtypes = [i]*4 + [p]*7 + [d, d, p, p]
    lib.project_fields.restype = None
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


def _local_order(lib, xy, ids):
    """Topologically reorder the fixed graph using Morton-ordered DFS roots."""
    n, m = ids.shape
    # Coordinate quantization is only a traversal hint. Selection and the
    # conditional solves use the original coordinates at full precision.
    span = np.ptp(xy, axis=0)
    if not np.isfinite(span).all():
        return np.arange(n, dtype=np.int32)
    z = ((xy - xy.min(axis=0)) / np.where(span > 0, span, 1) * 65535).astype(np.uint32)
    for shift, mask in ((8, 0x00FF00FF), (4, 0x0F0F0F0F), (2, 0x33333333), (1, 0x55555555)):
        z = (z | (z << shift)) & np.uint32(mask)
    roots = np.argsort(z[:, 0] | (z[:, 1] << 1), kind="stable").astype(np.int32)
    order = np.empty(n, dtype=np.int32)
    if lib.execution_order(n, m, ptr(ids), ptr(roots), ptr(order)):
        raise ArithmeticError("Invalid NNGP64 execution order")
    return order


class _FactorWork:
    """Callers waiting for one range can take disjoint rows of its factor."""

    def __init__(self, compute, n, workers):
        self.compute = compute
        self.remaining = min(4 * workers, max(1, n // 64)) if workers > 1 else 1
        self.parts = iter(range(self.remaining))
        self.n, self.count = n, self.remaining
        self.lock = Lock()
        self.done = Future()

    def help(self):
        while True:
            with self.lock:
                part = next(self.parts, None)
                if part is None or self.done.done():
                    break
            try:
                self.compute(part * self.n // self.count, (part + 1) * self.n // self.count)
            except BaseException as exc:
                with self.lock:
                    if not self.done.done():
                        self.done.set_exception(exc)
                raise
            with self.lock:
                self.remaining -= 1
                if not self.remaining:
                    self.done.set_result(None)
        self.done.result()


class NNGP64:
    """Cache per-range conditional means and deviations for one receiver pool."""

    def __init__(self, model, lib, workers):
        self.model, self.lib, self.workers = model, lib, workers
        xy, self.first, self.inverse = spatial_sites(model)
        n = len(xy)
        if n < 2 or n >= 2**30:
            raise ValueError("NNGP64 requires 2 to 2**30 - 1 distinct sites")
        self.order = np.random.default_rng(ORDER_SEED).permutation(n)
        self.xy = np.ascontiguousarray(xy[self.order], dtype=np.float64)
        self.ids = predecessors(self.xy, min(n - 1, NEIGHBORS), min(workers, 16))
        if n >= 8192:
            # Select neighbors ONCE in seed order. Change only storage and
            # execution order, including the innovation gather/restore maps.
            layout = _local_order(lib, self.xy, self.ids)
            inverse = np.empty(n, dtype=np.int32)
            inverse[layout] = np.arange(n, dtype=np.int32)
            self.order = self.order[layout]
            self.xy = self.xy[layout]
            self.ids = self.ids[layout]
            m = self.ids.shape[1]
            self.ids[m:] = inverse[self.ids[m:]]
        self.restore = np.argsort(self.order)
        self.factors = {}
        self.lock = Lock()
        self._pending = {}

    def _factor_work(self, shape):
        h = self.model.scale * shape.range_multiplier
        if not np.isfinite(h) or h <= 0:
            raise ValueError("invalid spatial range")
        n, m = self.ids.shape
        b = np.zeros((n, m))
        sd = np.empty(n)

        def factor(lo, hi):
            err = self.lib.factor(
                lo, hi, m, h, ptr(self.xy), ptr(self.ids), ptr(b), ptr(sd)
            )
            if err:
                raise ArithmeticError(f"NNGP64 conditional factor failed at row {err}")

        workers = min(16, self.workers) if n >= 1024 else 1
        return _FactorWork(factor, n, workers), b, sd, workers

    def prepare(self, shape, *, parallel=False):
        group = shape.group
        if group == 0 or group in self.factors:
            return
        with self.lock:
            if group in self.factors:
                return
            owner = group not in self._pending
            if owner:
                self._pending[group] = self._factor_work(shape)
            work, b, sd, workers = self._pending[group]

        try:
            # Only explicit prewarming may create a pool. During an outer
            # refit, each caller can finish the job even if nobody joins.
            if parallel and owner and workers > 1:
                with ThreadPoolExecutor(workers) as pool:
                    jobs = [pool.submit(work.help) for _ in range(workers)]
                    for job in jobs:
                        job.result()
            else:
                pool = getattr(_factor_worker, "pool", None)
                if owner and pool is not None and len(sd) >= 8192:
                    # Spare slots may join, but queued helpers are never
                    # required for completion when all workers are busy.
                    for _ in range(workers - 1):
                        pool.submit(work.help)
                work.help()
            with self.lock:
                if group not in self.factors:
                    if not np.isfinite(b).all() or not np.all(sd > 0):
                        raise ArithmeticError("Invalid NNGP64 conditional moments")
                    self.factors[group] = (b, sd)
        finally:
            with self.lock:
                current = self._pending.get(group)
                if current is not None and current[0] is work:
                    del self._pending[group]

    def project(self, shape, eps, *, workspace=None, _packed=False):
        """Return projected fields, or private work and code storage for tiled scoring."""
        n = self.model.n
        if eps.ndim != 2 or eps.shape[0] != 2 * n or not 0 < eps.shape[1] < 2**31:
            raise ValueError("NNGP64 requires two innovations per site")
        if _packed and (self.inverse is not None or workspace is None or n < 8192
                        or eps.shape[1] > 64 or eps.shape[1] % 8 or eps.dtype != np.float64
                        or not eps.flags.f_contiguous or not eps.flags.aligned):
            raise ValueError("Invalid packed scoring batch")
        self.prepare(shape)
        b, sd = self.factors[shape.group]
        if (eps.dtype == np.float64 and eps.flags.f_contiguous and eps.flags.aligned
                and n < 2**31):
            # Allocate privately per call. The same geometry is shared by workers.
            w = eps.shape[1]
            # Only immediate scoring may borrow scratch. Public projections
            # must stay valid after subsequent calls on this worker.
            if workspace is not None and n >= 8192 and w <= 64:
                length = len(self.xy)*w + (n*w//8 if _packed else n*w)
                if not workspace or workspace[0].size < length:
                    workspace[:] = [np.empty(length)]
                work = workspace[0][:len(self.xy)*w].reshape(-1, w)
                tail = workspace[0][len(self.xy)*w:length]
                out = tail.view(np.uint8) if _packed else tail.reshape(n, w)
            else:
                work = np.empty((len(self.xy), w))
                out = np.empty((n, w))
            self.lib.project_fields(
                n, *self.ids.shape, w, ptr(self.ids), ptr(b), ptr(sd),
                ptr(self.restore), None if self.first is None else ptr(self.first),
                None if self.inverse is None else ptr(self.inverse),
                ptr(eps), np.sqrt(shape.fraction),
                np.sqrt(1 - shape.fraction), ptr(work), None if _packed else ptr(out),
            )
            return (work, out) if _packed else out
        gather = self.order if self.first is None else self.first[self.order]
        y = np.ascontiguousarray(eps[gather], dtype=np.float64)
        self.lib.apply(
            *self.ids.shape, y.shape[1], ptr(self.ids), ptr(b), ptr(sd), ptr(y)
        )
        y = y[self.restore if self.inverse is None else self.restore[self.inverse]]
        y *= np.sqrt(shape.fraction)
        y += np.sqrt(1 - shape.fraction) * eps[n:]
        return y
