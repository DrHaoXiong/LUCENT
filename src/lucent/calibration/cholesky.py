"""Exact CPU sampling with one triangular factor per spatial range."""
import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.blas import dtrmm, dtrmv

from .geometry import spatial_kernel


def spatial_sites(model):
    """Coincident sites share spatial noise but retain independent nuggets."""
    xy, first, inverse = np.unique(model.xy, axis=0, return_index=True, return_inverse=True)
    if len(xy) == model.n:
        return model.xy, None, None
    return xy, first, inverse.ravel()


class CPUCholesky:
    def __init__(self, model):
        self.model = model
        self.xy, self.first, self.inverse = spatial_sites(model)
        self.factors = {}

    def project(self, shape, eps):
        n = self.model.n
        if eps.ndim != 2 or eps.shape[0] != 2 * n:
            raise ValueError("Spatial Cholesky sampling requires two independent innovations per site")
        if shape.group not in self.factors:
            kernel = spatial_kernel(self.xy, self.model.scale, shape.range_multiplier)
            # The symmetric matrix's transpose is Fortran contiguous for LAPACK.
            self.factors[shape.group] = cholesky(kernel.T, lower=True, overwrite_a=True)
        spatial_noise = eps[:n] if self.first is None else eps[self.first]
        factor = self.factors[shape.group]
        root = np.sqrt(shape.fraction)
        if eps.shape[1] == 1:
            # Outer draws are single columns. BLAS TRMV overwrites its vector,
            # so request a separate result even for contiguous innovations.
            field = dtrmv(factor, spatial_noise[:, 0], lower=1, overwrite_x=0)[:, None]
            field *= root
        else:
            field = dtrmm(root, factor, spatial_noise, lower=1)
        if self.inverse is not None:
            field = field[self.inverse]
        field += np.sqrt(1 - shape.fraction) * eps[n:]
        return field
