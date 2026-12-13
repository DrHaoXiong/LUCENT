"""Float64 Cholesky sampler for the exponential spatial reference."""
import numpy as np
from .cholesky import spatial_sites
from .geometry import spatial_kernel


class CudaCholesky:
    def __init__(self, model):
        try:
            import cupy as cp
            from cupyx import errstate
        except ImportError as exc:
            raise RuntimeError("cuda-cholesky requires CuPy and a working CUDA runtime") from exc
        try:
            if cp.cuda.runtime.getDeviceCount() < 1:
                raise RuntimeError("cuda-cholesky requires a CUDA device")
            device = cp.cuda.Device()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise RuntimeError("cuda-cholesky could not access a CUDA device") from exc
        self.cp = cp
        self.errstate = errstate
        self.device = device
        self.model = model
        self.factors = {}
        # Coincident sites share a spatial innovation and retain independent nuggets.
        self.xy, self.first, inverse = spatial_sites(model)
        self.inverse = cp.asarray(inverse) if inverse is not None else None

    def project(self, shape, eps):
        cp = self.cp
        n = self.model.n
        if eps.ndim != 2 or eps.shape[0] != 2 * n:
            raise ValueError("Spatial Cholesky sampling requires two independent innovations per site")
        with self.device:
            if shape.group not in self.factors:
                kernel = spatial_kernel(self.xy, self.model.scale, shape.range_multiplier)
                with self.errstate(linalg="raise"):
                    self.factors[shape.group] = cp.linalg.cholesky(cp.asarray(kernel))
            if self.first is None and eps.flags.f_contiguous:
                # The RNG stores both innovations for each draw contiguously.
                # Upload them together before slicing to avoid two host copies.
                noise = cp.asarray(eps)
                spatial_noise, nugget = noise[:n], noise[n:]
            else:
                spatial = eps[:n] if self.first is None else eps[self.first]
                spatial_noise, nugget = cp.asarray(spatial), cp.asarray(eps[n:])
            field = self.factors[shape.group] @ spatial_noise
            if self.inverse is not None:
                field = field[self.inverse]
            # Covariance is f*K + (1-f)*I, including on duplicate coordinates.
            field *= np.sqrt(shape.fraction)
            field += np.sqrt(1 - shape.fraction) * nugget
            return field.get()
