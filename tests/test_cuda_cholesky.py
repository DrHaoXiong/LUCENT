import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import cholesky
from scipy.spatial.distance import cdist

from lucent.calibration.backend import CPUBackend
from lucent.calibration.copula import CountGeometry
from lucent.calibration.geometry import LazyGeometryModel
from lucent.calibration.refit import innovations
from lucent.calibration.stratified import StratifiedBackend
from lucent import CountCalibrationConfig, SpatialData, test_hypothesis as run_hypothesis


class CholeskySamplerChecks:
    def test_covariance_cache_and_batching(self):
        for repeated in (False, True):
            xy = np.indices((4, 4)).reshape(2, -1).T.copy()
            if repeated:
                xy[1] = xy[0]
            model = LazyGeometryModel(xy, (.25, .999), (.5, 8.))
            backend = CPUBackend(CountGeometry(xy, model), threads=1, sampler=self.sampler)
            self.addCleanup(backend.close)
            n = len(xy)
            for i, shape in enumerate(model.shapes):
                width = 2*n if i else n
                transform = backend.project({"shape": i}, np.eye(width))
                expected = np.eye(n)
                if i:
                    kernel = np.exp(-cdist(xy, xy) / (shape.range_multiplier * model.scale))
                    expected = (1-shape.fraction)*expected + shape.fraction*kernel
                np.testing.assert_allclose(transform @ transform.T, expected, atol=2e-13, rtol=0)
            self.assertEqual(len(getattr(backend, self.backend_attr).factors), 2)
            self.assertFalse(model._decompositions)

            stratified = StratifiedBackend(backend, np.arange(n) % 2)
            fit = {"shape": 2}
            rng = np.random.default_rng(417)
            pieces = [innovations(stratified, fit, rng, n, m) for m in (3, 5)]
            all_draws = innovations(backend, fit, np.random.default_rng(417), n, 8)
            np.testing.assert_array_equal(np.column_stack(pieces), all_draws)
            np.testing.assert_allclose(np.column_stack([backend.project(fit, e) for e in pieces]),
                                       backend.project(fit, all_draws), atol=2e-13, rtol=0)

    def test_refit_and_tier2_replay_against_scipy_cholesky(self):
        xy = np.indices((6, 6)).reshape(2, -1).T
        counts = np.column_stack((xy[:, 1], xy[:, 1] // 2))
        rows = np.arange(len(xy))
        data = SpatialData(counts, ["L", "R"], xy, ["pool"] * len(xy), rows,
                           (rows + 6) % len(xy), anatomy=np.where(xy[:, 0] < 3, "a", "b"))
        settings = dict(seed=78, threads=1, sampler=self.sampler, tier2={"platform": "xenium"},
                        config=CountCalibrationConfig(inner_draws=15, outer_draws=9, inner_batch=4))
        observed = run_hypothesis(data, "L", "R", "pool", "pool", **settings)

        def scipy_projection(sampler, shape, eps):
            n = sampler.model.n
            kernel = np.exp(-cdist(xy, xy) / (sampler.model.scale * shape.range_multiplier))
            spatial = cholesky(kernel, lower=True) @ eps[:n]
            return np.sqrt(shape.fraction)*spatial + np.sqrt(1-shape.fraction)*eps[n:]

        with patch(self.project_path,
                   autospec=True, side_effect=scipy_projection) as project:
            expected = run_hypothesis(data, "L", "R", "pool", "pool", **settings)
        self.assertGreater(project.call_count, 0)
        self.assertEqual(observed, expected)


class CpuSamplerTest(CholeskySamplerChecks, unittest.TestCase):
    sampler = "cpu-cholesky"
    backend_attr = "cpu_cholesky"
    project_path = "lucent.calibration.cholesky.CPUCholesky.project"


class CudaSamplerTest(CholeskySamplerChecks, unittest.TestCase):
    sampler = "cuda-cholesky"
    backend_attr = "cuda"
    project_path = "lucent.calibration.cuda_cholesky.CudaCholesky.project"

    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
        except ModuleNotFoundError as exc:
            if exc.name != "cupy":
                raise
            raise unittest.SkipTest("CuPy unavailable")
        try:
            devices = cp.cuda.runtime.getDeviceCount()
        except cp.cuda.runtime.CUDARuntimeError as exc:
            raise unittest.SkipTest(f"CUDA unavailable: {exc}") from exc
        if not devices:
            raise unittest.SkipTest("CUDA device unavailable")
