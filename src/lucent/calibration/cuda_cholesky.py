"""Float64 Cholesky sampler for the exponential spatial reference."""
import numpy as np
from scipy.spatial.distance import cdist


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
        unique, first, inverse = np.unique(model.xy, axis=0, return_index=True, return_inverse=True)
        repeated = len(unique) < model.n
        self.xy = unique if repeated else model.xy
        self.first = first if repeated else None
        self.inverse = cp.asarray(inverse.ravel()) if repeated else None

    def project(self, shape, eps):
        cp = self.cp
        n = self.model.n
        if eps.ndim != 2 or eps.shape[0] != 2 * n:
            raise ValueError("Spatial Cholesky sampling requires two independent innovations per site")
        with self.device:
            if shape.group not in self.factors:
                kernel = cdist(self.xy, self.xy)
                kernel /= -(self.model.scale * shape.range_multiplier)
                np.exp(kernel, out=kernel)
                with self.errstate(linalg="raise"):
                    self.factors[shape.group] = cp.linalg.cholesky(cp.asarray(kernel))
            spatial_noise = eps[:n] if self.first is None else eps[self.first]
            field = self.factors[shape.group] @ cp.asarray(spatial_noise)
            if self.inverse is not None:
                field = field[self.inverse]
            # Covariance is f*K + (1-f)*I, including on duplicate coordinates.
            field *= np.sqrt(shape.fraction)
            field += np.sqrt(1 - shape.fraction) * cp.asarray(eps[n:])
            return field.get()
