"""Grouped RC1 calibration with optional native Linux kernels."""
from contextlib import contextmanager
from functools import partial
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
from .. import refit
from ..backend import CPUBackend
from ..copula import CountGeometry, GRID_FRACTIONS, GRID_RANGES
from ..geometry import LazyGeometryModel
from . import field_kernel
from .compat import check_native, special_pointers, NativeUnavailable
from .fit import EmpiricalPairs, Moments, Prepared, make_fit, make_probability
from .sequential import two_stage
from .sequential_family import adjust_family
from .batch import calibrate_batch

__all__ = ["optimized_session", "adjust_family", "calibrate_batch"]


def _compile_library(directory, name, *, vector=False, openmp=True):
    src = Path(__file__).with_name(name + ".c")
    output = directory / (name + ".so")
    options = ["-mavx2"] if vector or name == "nngp" else []
    libraries = ["-lmvec", "-lm"] if vector else ["-lm"]
    subprocess.run(["cc", "-O3", "-fPIC", "-shared", *(["-fopenmp"] if openmp else []), "-fno-fast-math",
                    "-ffp-contract=off", *options, str(src), *libraries, "-o", str(output)],
                   check=True)


def _function(lib, name, args, result=None):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


class _Session:
    def __init__(self, directory, sampler, workers=1):
        self.workers = workers
        if sampler == "nngp64":
            from .nngp import load
            self.nngp = load(directory)
        self.sampler = sampler
        self.geometry = None
        self.geometry_section = None
        self.grid = ct.CDLL(str(directory / "grid.so"))
        self.bounds = ct.CDLL(str(directory / "bounds.so"))
        self.quad = ct.CDLL(str(directory / "quadrature.so"))
        pointers = special_pointers()
        self.fields = field_kernel.load(directory, pointers)
        ptr, integer = ct.c_void_p, ct.c_int
        for lib in (self.grid, self.bounds):
            bind = _function(lib, "bind_special", [ptr, ptr])
            bind(pointers[0], pointers[2])
        self._bounds = _function(self.bounds, "row_bounds", [ptr]+[integer]*3+[ptr]*10+[integer], integer)
        self.row_bounds = partial(self._bounds, None)
        self.empirical_bounds = _function(
            self.bounds, "empirical_bounds", [ptr]+[integer]*3+[ptr]*10, integer
        )
        self._grid = _function(self.grid, "adaptive_rectangles", [ptr]+[integer]*3+[ptr]*4)
        abi = [integer]*4+[ptr]*9
        _function(self.quad, "moment_integrate", [ptr]+abi)
        _function(self.quad, "create_ctx", [], ptr)
        _function(self.quad, "fit_scratch", [ptr], ptr)
        _function(self.quad, "free_ctx", [ptr])
        _function(self.quad, "context_stats", [ptr, ptr])
        direct = _function(self.quad, "integrate", abi)
        self.direct = SimpleNamespace(rectangles=partial(self._grid, None), integrate=direct)
        self.grid_prob = make_probability(self.direct)

    def calibrate_group(self, data, section, receptor, receiver_label, hypotheses, *,
                        large_pool_blas_threads=8, **settings):
        """hypotheses maps distinct positive hypothesis IDs to (ligand, sender label)."""
        with self._prepare(data, receptor, receiver_label, hypotheses, large_pool_blas_threads) as group:
            raw, values, outside, contrasts, backend, fitted, fields = group
            if self.sampler == "nngp64":
                from .parallel import run_group
                return run_group(self, group, list(hypotheses),
                                 (section, receptor, receiver_label), **settings)
            return two_stage(raw, values, outside, contrasts, list(hypotheses),
                             (section, receptor, receiver_label), backend, fitted, refit,
                             fields.score, round_sampler=fields.rounds, **settings)

    def _release_geometry(self):
        if self.geometry is not None:
            # Model shapes refer back to the model. Release large bases before GC.
            self.geometry.model._decompositions.clear()
            for name in ("cpu_sampler", "cuda_sampler", "nngp_sampler"):
                sampler = getattr(self.geometry, name, None)
                if sampler is not None:
                    sampler.factors.clear()
            self.geometry = None
            self.geometry_section = None

    def _receiver_geometry(self, data, xy):
        if self.geometry_section is data and np.array_equal(self.geometry.coordinates, xy):
            return self.geometry
        self._release_geometry()
        model = LazyGeometryModel(xy, GRID_FRACTIONS, GRID_RANGES)
        if getattr(self, "sampler", None) == "nngp64":
            from .nngp import NNGP64, select_pairs
            geometry = CountGeometry(xy, model, pair_selector=partial(select_pairs, self.nngp, self.workers))
            geometry.nngp_sampler = NNGP64(model, self.nngp, self.workers)
            self.geometry = geometry
        else:
            self.geometry = CountGeometry(xy, model)
        self.geometry_section = data
        return self.geometry

    @contextmanager
    def _prepare(self, data, receptor, receiver_label, hypotheses, large_pool_blas_threads):
        from ...spatial import prepare_group_inputs

        if not hypotheses:
            raise ValueError("Expected at least one positive hypothesis")
        rows = list(prepare_group_inputs(data, receptor, receiver_label, hypotheses.values()))
        first = rows[0]
        if len(first["raw"]) <= 8 or any((r["summary"]["centered_score"] or 0) <= 1e-12
                                         for r in rows):
            raise ValueError("Grouped calibration requires a full pool of at least 9 and positive contrasts")
        raw, values, outside = (first[k] for k in ("raw", "values", "outside"))
        xy = first["coordinates"]
        geometry = self._receiver_geometry(data, xy)
        contrasts = np.stack([row["contrast"] for row in rows])
        with self._state(geometry, values, outside, len(rows), large_pool_blas_threads) as state:
            backend, fields = state
            yield raw, values, outside, contrasts, backend, backend.fit(raw), fields

    @contextmanager
    def _state(self, geometry, values, outside, n_contrasts, large_pool_blas_threads=1):
        """Private fit and transform buffers for one worker on shared geometry."""
        backend = CPUBackend(geometry, threads=1,
                             large_pool_blas_threads=large_pool_blas_threads, sampler=self.sampler)
        moments = Moments(self.quad)
        try:
            scratch = self.quad.fit_scratch(moments.ctx)
            direct = SimpleNamespace(rectangles=partial(self._grid, scratch),
                                     integrate=self.direct.integrate)
            high = Prepared(geometry.n, direct, moments)
            def probability(func, al, ah, bl, bh, rho, order=None):
                if order is None:
                    return high.base(func, al, ah, bl, bh, rho)
                return high(func, al, ah, bl, bh, rho, order)
            backend.probability = probability
            workspace = None
            if geometry.distinct_pair_layout is not None:
                workspace = EmpiricalPairs(
                    len(geometry.pairs), partial(self.empirical_bounds, scratch), direct.rectangles, high
                )
            fit = make_fit(partial(self._bounds, scratch), dict(fits=0, evaluated=0, rechecks=0),
                           workspace=workspace)
            backend.fit = fit.__get__(backend)
            project = CPUBackend.project
            buffers = None
            if self.sampler == "nngp64" and geometry.n >= 8192:
                buffers = []
                project = partial(project, workspace=buffers)
            fields = field_kernel.FieldKernel(self.fields, project, values, outside,
                                               small_first=n_contrasts == 1, buffers=buffers)
            yield backend, fields
        finally:
            # The instance-bound native fit otherwise keeps its own backend
            # (including the dense spectral cache) alive until cyclic GC.
            backend.__dict__.pop("fit", None)
            moments.close()
            backend.close()


def _reference_score(backend, fit, eps, values, outside, contrast):
    raw = backend.bootstrap(fit, eps)
    return refit._score(contrast, refit.positive_ecdf(raw, values, outside))


class _ReferenceSession(_Session):
    """Reuse grouped inputs, geometry, seeds and stopping with the CPU reference."""
    def __init__(self, sampler):
        if sampler not in ("eigen", "cpu-cholesky"):
            raise ValueError("Reference batches require eigen or cpu-cholesky")
        self.sampler = sampler
        self.geometry = self.geometry_section = None

    @contextmanager
    def _state(self, geometry, values, outside, n_contrasts, large_pool_blas_threads=1):
        from .core import rounds
        backend = CPUBackend(geometry, threads=1, sampler=self.sampler,
                             large_pool_blas_threads=large_pool_blas_threads)
        try:
            yield backend, SimpleNamespace(score=_reference_score, rounds=rounds)
        finally:
            backend.close()


@contextmanager
def _kernel_directory():
    """Keep a private native-library directory alive until its workers exit."""
    check_native()
    with tempfile.TemporaryDirectory(prefix="lucent-rc1-") as directory:
        yield Path(directory)


def _compile_kernels(directory, *, nngp=False, multiprocess=False):
    from .native_cache import cached_build

    openmp = not (nngp or multiprocess)
    names = ["grid", "bounds", "quadrature", "layer4"]
    if nngp:
        names.append("nngp")

    def compile_all():
        if nngp:
            _compile_library(directory, "nngp", openmp=False)
        _compile_library(directory, "grid", openmp=openmp)
        _compile_library(directory, "bounds", openmp=openmp)
        _compile_library(directory, "quadrature", vector=True, openmp=openmp)
        field_kernel.build(directory)

    try:
        cached_build(directory, names, openmp, compile_all)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise NativeUnavailable(
            "Native build failed. Check cc, OpenMP and glibc development files. "
            "CPU batches can use --backend reference."
        ) from exc


@contextmanager
def optimized_session(*, sampler="eigen", workers=1):
    """Create a native session. NNGP64 supports shared-memory parallel draws."""
    if type(workers) is not int or workers < 1 or (sampler != "nngp64" and workers != 1):
        raise ValueError("Session workers must be positive and >1 requires nngp64")
    with _kernel_directory() as directory:
        _compile_kernels(directory, nngp=sampler == "nngp64")
        session = _Session(directory, sampler, workers)
        try:
            yield session
        finally:
            session._release_geometry()
