"""Preflight for the optional native kernels. Never change the requested sampler."""
import ctypes as ct
import math
from pathlib import Path
import platform
import shutil
import warnings

import scipy
from scipy import special


class NativeUnavailable(RuntimeError):
    """The local machine cannot load the optional native kernels."""


def special_pointers():
    """Verify the generated Cython names and signatures before binding any kernel."""
    try:
        from scipy.special import cython_special
        api = cython_special.__pyx_capi__
        get = ct.pythonapi.PyCapsule_GetPointer
        get.argtypes = [ct.py_object, ct.c_char_p]
        get.restype = ct.c_void_p
        unary = b"double (double, int __pyx_skip_dispatch)"
        binary = b"double (double, double, int __pyx_skip_dispatch)"
        pointers = []
        for name, signature, func, args in (
            ("__pyx_fuse_1ndtr", unary, special.ndtr, (0.75,)),
            ("ndtri", unary, special.ndtri, (0.75,)),
            ("owens_t", binary, special.owens_t, (0.75, 0.5)),
        ):
            address = get(api[name], signature)
            prototype = ct.PYFUNCTYPE(ct.c_double, *([ct.c_double] * len(args)), ct.c_int)
            if not math.isclose(prototype(address)(*args, 1), func(*args), rel_tol=1e-13):
                raise ValueError(f"{name} failed its numerical check")
            pointers.append(address)
        return tuple(pointers)
    except (ImportError, AttributeError, KeyError, ValueError, TypeError) as exc:
        raise NativeUnavailable(
            f"SciPy {scipy.__version__} native special-function binding failed ({exc}). "
            "Use the tested SciPy 1.17.1 environment or --backend reference for CPU batches."
        ) from exc


def check_native():
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        raise NativeUnavailable("Native LUCENT kernels require x86-64 Linux (including WSL2)")
    try:
        flags = Path("/proc/cpuinfo").read_text().split()
    except OSError as exc:
        raise NativeUnavailable("Cannot check AVX2 in /proc/cpuinfo") from exc
    if "avx2" not in flags:
        raise NativeUnavailable("Native LUCENT kernels require AVX2")
    if not shutil.which("cc"):
        raise NativeUnavailable("Native LUCENT kernels require a C compiler (cc, GCC recommended)")
    try:
        # Probe the actual symbol; a version string alone misses vendor backports.
        getattr(ct.CDLL("libmvec.so.1"), "_ZGVdN4v_erfc")
    except (OSError, AttributeError) as exc:
        raise NativeUnavailable("Native LUCENT kernels require libmvec with vector erfc (glibc >= 2.35)") from exc
    special_pointers()


def resolve_backend(backend, sampler):
    if backend not in ("auto", "native", "reference"):
        raise ValueError(f"Unknown batch backend: {backend}")
    if sampler not in ("eigen", "cpu-cholesky", "cuda-cholesky", "nngp64"):
        raise ValueError(f"Unknown batch sampler: {sampler}")
    if sampler in ("cuda-cholesky", "nngp64"):
        if backend == "reference":
            raise ValueError(f"{sampler} requires the native batch backend")
        return "native"
    if backend == "auto":
        try:
            check_native()
        except NativeUnavailable as exc:
            warnings.warn(f"{exc}. Using the slower CPU reference batch ({sampler}).",
                          RuntimeWarning, stacklevel=2)
            return "reference"
        return "native"
    return backend
