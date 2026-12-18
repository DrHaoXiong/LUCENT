"""CPU-budgeted native sampler for the bounded CAD Visium receiver pools."""
import time
import numpy as np
from scipy.special import ndtr
from .threaded import ThreadedBackend

class CPUBackend(ThreadedBackend):
    def __init__(self,geom,threads=4,*,large_pool_blas_threads=8,sampler="eigen"):
        if type(large_pool_blas_threads) is not int or large_pool_blas_threads < 1:
            raise ValueError("large_pool_blas_threads must be a positive integer")
        if sampler not in ("eigen", "cpu-cholesky", "cuda-cholesky", "nngp64"):
            raise ValueError("Unknown Gaussian field sampler")
        self.nngp = None
        if sampler == "nngp64":
            self.nngp = getattr(geom, "nngp_sampler", None)
            if self.nngp is None:
                raise ValueError("NNGP64 requires the optimized session")
            self.generated = self.spatial = 0
        self.cuda = None
        if sampler == "cuda-cholesky":
            from .cuda_cholesky import CudaCholesky
            if getattr(geom, "cuda_sampler", None) is None:
                geom.cuda_sampler = CudaCholesky(geom.model)
            self.cuda = geom.cuda_sampler
        self.cpu_cholesky = None
        if sampler == "cpu-cholesky":
            from .cholesky import CPUCholesky
            if getattr(geom, "cpu_sampler", None) is None:
                geom.cpu_sampler = CPUCholesky(geom.model)
            self.cpu_cholesky = geom.cpu_sampler
        self.split_innovations = sampler != "eigen"
        super().__init__(geom,threads);self.spectral={}
        self.projection_threads = 1 if geom.n <= 768 else large_pool_blas_threads
    def project(self,fit,eps,*,workspace=None):
        index=fit['shape'];shape=self.geom.model.shapes[index]
        if self.nngp is not None:
            self.generated += eps.shape[1]
            if shape.group:
                self.spatial += eps.shape[1]
                return self.nngp.project(shape, eps, workspace=workspace)
            return eps
        if shape.group==0:z=eps
        elif self.cuda is not None:
            z = self.cuda.project(shape, eps)
        elif self.cpu_cholesky is not None:
            with self.controller.limit(limits=self.projection_threads, user_api="blas"):
                z = self.cpu_cholesky.project(shape, eps)
        else:
            if index not in self.spectral:self.spectral[index]=(self.geom.model.bases[shape.group],np.sqrt(shape.eigenvalues))
            basis,root=self.spectral[index]
            # Small native matrix products use one BLAS thread; fit quadrature rows use four.
            with self.controller.limit(limits=self.projection_threads, user_api="blas"):z=basis@(root[:,None]*eps)
        return z
    def bootstrap(self,fit,eps):
        t=time.perf_counter();z=self.project(fit,eps)
        labels=np.searchsorted(fit['cumulative'][1:],ndtr(z),side='left');result=fit['values'][np.minimum(labels,len(fit['values'])-1)]
        self.bootstrap_seconds+=time.perf_counter()-t;return result
