"""Optional float64 inner field kernel for a frozen receiver pool."""
import ctypes
from queue import Empty
from pathlib import Path
import subprocess

import numpy as np
from scipy.special import cython_special
from ..refit import innovations


def _pointer(array):
    return array.ctypes.data


def build(directory):
    source = Path(__file__).with_name("cutoff.c")
    path = Path(directory) / "layer4.so"
    subprocess.run(["cc", "-std=c11", "-O3", "-ffp-contract=off", "-fno-fast-math",
                    "-fPIC", "-shared", str(source), "-o", str(path), "-lm"], check=True)


def load(directory):
    lib = ctypes.CDLL(str(Path(directory) / "layer4.so"))
    p, i, long = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    for name, args in [
        ("bind_normal", [p,p]), ("prepare_guards", [i,p,p,p]),
        ("labels", [i,p,i,p,p,p,p]), ("transform", [i]*4+[long]*2+[p]*11)
    ]:
        function = getattr(lib, name)
        function.argtypes = args
        function.restype = None
    lib.sparse_scores.argtypes = [i]*5+[long]*2+[p]*11
    lib.sparse_scores.restype = i
    lib.spatial_score_rows.argtypes = (
        [i, i, p, p, p, ctypes.c_double, ctypes.c_double, i, i] + [p]*6 + [i] + [p]*5
    )
    lib.spatial_score_rows.restype = i
    get = ctypes.pythonapi.PyCapsule_GetPointer
    get.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get.restype = p
    lib.bind_normal(*(get(cython_special.__pyx_capi__[name], b"double (double, int __pyx_skip_dispatch)")
                      for name in ("__pyx_fuse_1ndtr","ndtri")))
    return lib


class Cutoffs:
    def __init__(self, lib, probabilities):
        self.lib = lib
        self.cum = np.ascontiguousarray(probabilities, dtype=np.float64)
        self.lo = np.empty_like(self.cum)
        self.hi = np.empty_like(self.cum)
        self.args = (len(self.cum), *map(_pointer, (self.cum, self.lo, self.hi)))
        lib.prepare_guards(*self.args)

    def labels(self, z):
        flat = np.ascontiguousarray(z, dtype=np.float64).ravel()
        result = np.empty(len(flat), dtype=np.int64)
        self.lib.labels(len(flat), _pointer(flat), *self.args, _pointer(result))
        return result.reshape(np.shape(z))


def _sparse_plan(coeff):
    """Pack finite nonzeros in ascending receiver order for one active set."""
    rows, n = coeff.shape
    if (coeff.dtype != np.float64 or rows < 2 or n <= 1024 or n >= 2**31
            or rows >= 2**31 or not coeff.flags.c_contiguous):
        return None
    counts = np.count_nonzero(coeff, axis=1)
    nnz = int(counts.sum())
    if nnz > min(coeff.size // 3, 1 << 20):
        return None
    flat = np.flatnonzero(coeff)
    weights = coeff.ravel()[flat]
    if not np.isfinite(weights).all():
        return None
    return np.r_[0, counts.cumsum(dtype=np.int64)], (flat % n).astype(np.int32), weights


class FieldKernel:
    """One instance per receiver group/worker. project supplies the original Gaussian transform."""
    def __init__(self, lib, project, values, outside, *, small_first=False, buffers=None):
        self.lib = lib
        self.project = project
        self.buffers = buffers
        self.noise_pool = None
        self.values = np.asarray(values)
        self.outside = np.ascontiguousarray(outside, dtype=np.int64)
        if (self.values.ndim != 1 or len(self.values) == 0 or self.values[0] != 0
                or self.outside.shape != self.values.shape or np.any(np.diff(self.values) <= 0)
                or np.any(self.outside < 0) or not np.array_equal(self.outside, outside)):
            raise ValueError("Expected ordered full-section counts starting with zero")
        self._source_outside = outside
        self.small_first = small_first
        self._fit = None
        self._bins = np.empty(0, dtype=np.int64)
        self._counts = np.empty_like(self.outside)
        self._ranks = np.empty(len(self.values))

    def _prepare(self, fit):
        if fit is self._fit:
            return
        support = fit["values"]
        cum = np.asarray(fit["cumulative"])
        if (len(support) == 0 or cum.shape != (len(support)+1,) or
                not np.isfinite(cum).all() or np.any(np.diff(cum)<0) or
                cum[0] != 0 or np.any(cum[1:-1]>1)):
            raise ValueError("Invalid fitted count distribution")
        mapping = np.searchsorted(self.values, support)
        if np.any(mapping >= len(self.values)) or not np.array_equal(self.values[mapping], support):
            raise ValueError("Receiver count outside full-section support")
        self._map = np.ascontiguousarray(mapping,dtype=np.int64)
        # The original native search clamps indices to the last support value.
        self._cuts = Cutoffs(self.lib, cum[1:-1])
        self._can_tile = (self.buffers is not None and len(self.values) <= 128
                          and len(self._cuts.cum) >= 2 and np.isfinite(self._cuts.hi).all())
        self._fit = fit

    def transform(self, fit, z, contrast=None):
        self._prepare(fit)
        z = np.asarray(z, dtype=np.float64)
        n, batches = z.shape
        if len(self._bins) != n:
            self._bins = np.empty(n, dtype=np.int64)
        if contrast is None:
            out = np.empty((n, batches))
            c = None
        else:
            contrast = np.ascontiguousarray(contrast,dtype=np.float64)
            if contrast.shape != (n,):
                raise ValueError("Contrast does not match receiver field")
            c = _pointer(contrast)
            out = np.empty(batches)
        self.lib.transform(n,batches,len(self.values),len(self._cuts.cum),
                           z.strides[0]//8,z.strides[1]//8,_pointer(z),*self._cuts.args[1:],
                           _pointer(self._map),_pointer(self.outside),c,_pointer(self._bins),
                           _pointer(self._counts),_pointer(self._ranks),_pointer(out))
        return out

    def _multi(self, fit, projected, coeff, plan):
        n, width = projected.shape
        if plan is not None and width in (8, 16, 32, 48, 64):
            self._prepare(fit)
            if len(self._bins) != n:
                self._bins = np.empty(n, dtype=np.int64)
            out = np.empty((len(coeff), width))
            z = np.asarray(projected, dtype=np.float64)
            ok = self.lib.sparse_scores(
                n, width, len(self.values), len(self._cuts.cum), len(coeff),
                z.strides[0]//8, z.strides[1]//8, _pointer(z), *self._cuts.args[1:],
                _pointer(self._map), _pointer(self.outside), _pointer(self._bins),
                *map(_pointer, plan), _pointer(out))
            if ok:
                return out
        ranks = self.transform(fit, projected)
        return np.einsum("ij,jk->ik", coeff, ranks, optimize=False)

    def _pool(self, values, outside):
        if ((values is not self.values and not np.array_equal(values,self.values)) or
                (outside is not self._source_outside and not np.array_equal(outside,self.outside))):
            raise ValueError("Kernel is bound to a different receiver pool")

    def draw(self, backend, fit, rng, n, width):
        """Only recycle full spatial batches. The original RNG owns every draw."""
        if self.noise_pool is not None and width == 64 and fit["shape"] != 0:
            try:
                eps = self.noise_pool.get_nowait()
            except Empty:
                pass
            else:
                rng.standard_normal(out=eps.T)
                return eps
        return innovations(backend, fit, rng, n, width)

    def release(self, eps, n):
        if self.noise_pool is not None and eps.shape == (2*n, 64):
            self.noise_pool.put(eps)

    def _packed_scores(self, backend, fit, eps, contrast, plan):
        # Borrow scratch only for immediate scores. Keep the original projection
        # for repeated sites, partial lanes and unsupported count distributions.
        w = eps.shape[1]
        if (self.buffers is None or fit["shape"] == 0 or w not in (8, 16, 32, 48, 64)
                or backend.nngp.inverse is not None or eps.dtype != np.float64
                or not eps.flags.f_contiguous or not eps.flags.aligned):
            return None
        self._prepare(fit)
        if not self._can_tile:
            return None
        sampler = backend.nngp
        n = sampler.model.n
        if plan is None:
            c = np.ascontiguousarray(contrast, dtype=np.float64)
            if c.shape != (n,):
                raise ValueError("Contrast does not match receiver field")
            args = (_pointer(c), 0, None, None, None)
            out = np.empty(w)
        else:
            if contrast.shape[1] != n:
                raise ValueError("Contrasts do not match receiver field")
            args = (None, len(contrast), *map(_pointer, plan))
            out = np.empty((len(contrast), w))
        shape = sampler.model.shapes[fit["shape"]]
        work, codes = sampler.project(shape, eps, workspace=self.buffers, _packed=True)
        if not self.lib.spatial_score_rows(
                n, w, _pointer(sampler.restore), _pointer(work), _pointer(eps),
                np.sqrt(shape.fraction), np.sqrt(1-shape.fraction),
                len(self.values), *self._cuts.args, _pointer(self._map), _pointer(self.outside),
                *args, _pointer(codes), _pointer(out)):
            return None
        backend.generated += w
        backend.spatial += w
        return out

    def _single(self, backend, fit, eps, contrast):
        out = self._packed_scores(backend, fit, eps, contrast, None)
        if out is not None:
            return out
        return self.transform(fit,self.project(backend,fit,eps),contrast)

    def _grouped(self, backend, fit, eps, coeff, plan):
        if plan is not None:
            out = self._packed_scores(backend, fit, eps, coeff, plan)
            if out is not None:
                return out
        return self._multi(fit, self.project(backend, fit, eps), coeff, plan)

    def score(self, backend, fit, eps, values, outside, contrast):
        self._pool(values,outside)
        return self._single(backend, fit, eps, contrast)

    def rounds(self, raw, values, outside, coeff, backend, fit, group_seed, cutoffs,
               r, begin, end, rc, score, *, tail=None):
        self._pool(values,outside)
        k = np.asarray(cutoffs)
        hits = np.zeros(len(k),dtype=np.int64)
        equals = np.zeros_like(hits)
        complete = np.zeros_like(hits)
        physical = 0
        for u in range(begin,end):
            eps = innovations(backend, fit, rc._rng(group_seed,"outer",u), len(raw), 1)
            outer = backend.bootstrap(fit,eps)
            field = rc.positive_ecdf(outer,values,outside)
            t = np.array([rc._score(c,field)[0] for c in coeff])
            inactive = (t<=1e-12) | (np.ptp(field)<=1e-15)
            hits += inactive & (k==r)
            active = np.flatnonzero(~inactive)
            if not len(active):
                continue
            refit = backend.fit(outer[:,0])
            rng = rc._rng(group_seed,"inner",u)
            counts = np.zeros_like(k)
            done = 0
            # IID fields bypass BLAS; changing their batch width reproduces the
            # same columns. Preserve full-budget tie diagnostics for R <= 64.
            short_first = self.small_first or (refit["shape"] == 0 and r > 64)
            # A grouped Cholesky run can have only one contrast left after
            # earlier retirements. With k=0 its first exceedance settles the
            # event. Probe a prefix, then finish the same 64-draw block if
            # necessary. Preserve the original small-budget and eigen paths.
            probe = (not short_first and r > 64 and len(active) == 1
                     and k[active[0]] == 0 and getattr(backend, "split_innovations", False))
            stream = None
            selected = plan = None
            try:
                while len(active):
                    # Keep short probes and grouped arithmetic unchanged. Once
                    # only one contrast remains, its score batches are independent.
                    if (tail is not None and stream is None and done >= 1024
                            and r - done > 64 and len(active) == 1
                            and refit["shape"] != 0 and tail.helpers >= 2):
                        stream = tail.scores(refit, rng, len(raw), coeff[active[0]], r - done)
                    if stream is not None:
                        x = next(stream)[None, :]
                        size = x.shape[1]
                    else:
                        size = 64
                        if probe and done < 64:
                            size = 16 if done == 0 else 48
                        elif short_first and len(active)==1 and k[active[0]]==0 and done<56:
                            size = 8 if done==0 else (16 if done==8 else 32)
                        size = min(size,r-done)
                        eps = self.draw(backend, refit, rng, len(raw), size)
                        if len(active)==1:
                            x = self._single(backend, refit, eps, coeff[active[0]])[None,:]
                        else:
                            # Within an outer draw the active set only shrinks.
                            if selected is None or len(selected) != len(active):
                                selected = coeff[active]
                                plan = _sparse_plan(selected) if len(self.values) <= 128 else None
                            x = self._grouped(backend, refit, eps, selected, plan)
                        self.release(eps, len(raw))
                    counts[active] += np.count_nonzero(x>=t[active,None],axis=1)
                    done += size
                    physical += size
                    stop = (counts[active]>k[active]) | (counts[active]+r-done<=k[active])
                    idx = active[stop]
                    hits[idx] += counts[idx]<=k[idx]
                    if done==r:
                        complete[idx] += 1
                        equals[idx] += counts[idx]==k[idx]
                    active = active[~stop]
            finally:
                if stream is not None:
                    stream.close()
        return hits.tolist(),equals.tolist(),complete.tolist(),physical
