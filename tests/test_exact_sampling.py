"""Exact sampling, grouped refit and early-stop regression tests."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.linalg import eigh
from scipy.linalg.blas import dtrmm
from scipy.spatial.distance import cdist, pdist
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from lucent.calibration import refit
from lucent.calibration.cholesky import CPUCholesky
from lucent.calibration.copula import CountGeometry
from lucent.calibration.geometry import LazyGeometryModel
from lucent.calibration.optimized.field_kernel import FieldKernel
from lucent.calibration.pair_selection import ranked_pairs
from lucent.calibration.threaded import grouped_pair_indices


class ExactSamplingTests(unittest.TestCase):
    def test_distance_bins_match_stable_sort_and_radix_fallback(self):
        rng = np.random.default_rng(483)
        # Off-grid, repeated sites and a distant point concentrating almost
        # every remaining pair in the first bin. Include both end ranks.
        xy = rng.normal(size=(811, 2))
        xy[8:12] = xy[0]
        for extent in (1., 1.e10):
            xy[-1] = extent
            d = pdist(xy)
            ranks = np.r_[0, len(d)-1, 1, 0, rng.integers(len(d), size=73)]
            ids = np.argsort(d, kind="stable")[ranks]
            for limit in (1 << 19, 512):
                with patch("lucent.calibration.pair_selection._MAX_CANDIDATES", limit):
                    actual, distances = ranked_pairs(xy, ranks)
                np.testing.assert_array_equal(actual, ids)
                np.testing.assert_array_equal(distances, d[ids])

    def test_innovations_replay_and_next_draw(self):
        for split, shape in ((False, 0), (False, 2), (True, 0), (True, 2)):
            backend = SimpleNamespace(split_innovations=split)
            width = 42 if split and shape else 21
            baseline = np.random.default_rng(311)
            rng = np.random.default_rng(311)
            expected = baseline.normal(size=(65, width)).T
            actual = np.column_stack([refit.innovations(backend, {"shape": shape}, rng, 21, m)
                                      for m in (16, 48, 1)])
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
            self.assertEqual(rng.bit_generator.state, baseline.bit_generator.state)

    def test_outer_column_replays_counts_and_preserves_input(self):
        rng = np.random.default_rng(175)
        for repeated in (False, True):
            xy = rng.normal(size=(91, 2))
            if repeated:
                xy[[29, 32, 81]] = xy[5]
            n = len(xy)
            sampler = CPUCholesky(LazyGeometryModel(xy, (.25, .999), (.5, 8.)))
            for shape in sampler.model.shapes[1:]:
                for step in (1, 3, -1):
                    noise = rng.normal(size=(2*n*abs(step), 1))[::step]
                    before = noise.copy()
                    noise.flags.writeable = False
                    z = sampler.project(shape, noise)
                    self.assertEqual(z.shape, (n, 1))
                    self.assertFalse(np.shares_memory(z, noise))
                    np.testing.assert_array_equal(noise, before)
                    left = noise[:n] if not repeated else noise[sampler.first]
                    ref = dtrmm(np.sqrt(shape.fraction), sampler.factors[shape.group],
                                 left, lower=1)
                    if repeated:
                        ref = ref[sampler.inverse]
                    ref += np.sqrt(1-shape.fraction)*noise[n:]
                    np.testing.assert_allclose(z, ref, rtol=0, atol=2e-13)
                    thresholds = [.01, .2, .5, .98]
                    np.testing.assert_array_equal(np.searchsorted(thresholds, ndtr(z)),
                                                  np.searchsorted(thresholds, ndtr(ref)))
            self.assertEqual(len(sampler.factors), 2)
            for invalid in (noise[:n], noise[:, 0]):
                with self.assertRaises(ValueError):
                    sampler.project(shape, invalid)

    def test_eigen_replay_with_in_place_kernel(self):
        xy = np.random.default_rng(738).normal(size=(62, 2))
        xy[1] = xy[4]
        model = LazyGeometryModel(xy, (.5,), (.5, 8.))
        for group, multiplier in enumerate(model.ranges, 1):
            kernel = np.exp(-cdist(xy, xy)/(model.scale*multiplier))
            with threadpool_limits(limits=1):
                expected = eigh(kernel, overwrite_a=True)
            values, vectors = model.decompose(group)
            np.testing.assert_array_equal(values, expected[0])
            np.testing.assert_array_equal(vectors, expected[1])
            self.assertIs(model.decompose(group)[1], vectors)

    def test_distinct_pairs_preserve_likelihood_order_across_refits(self):
        rng = np.random.default_rng(401)
        for xy in (rng.normal(size=(105, 2)), np.indices((10, 10)).reshape(2, -1).T):
            geom = CountGeometry(xy, LazyGeometryModel(xy, (.2, .8), (1., 2.)))
            layout = geom.distinct_pair_layout
            self.assertIs(geom.distinct_pair_layout, layout)
            if len(xy) == 100:
                self.assertIsNone(layout)
                continue
            i, j, weights, rho = layout
            self.assertTrue(rho.flags.c_contiguous)
            distance_ids = np.unique(geom.distance, return_inverse=True)[1]
            for categories in (2, 4, 19):
                labels = rng.integers(categories, size=len(xy))
                left, right = labels[geom.pairs].T
                first, w = grouped_pair_indices(distance_ids, left, right, categories)
                np.testing.assert_array_equal(geom.pairs[first], np.column_stack((i, j)))
                np.testing.assert_array_equal(w, weights)
                np.testing.assert_array_equal(geom.rho[:, first], rho)


class CholeskyPrefixTests(unittest.TestCase):
    def test_terminal_hit_and_prefix_continuation(self):
        # Emulate a surviving contrast in a group. Exactly one inner score
        # ties its outer score, or no score reaches it. All other scores lose.
        raw = np.arange(12)
        outside = np.zeros_like(raw)
        coeff = np.zeros((1, len(raw)))
        coeff[0, [0, -1]] = [-1, 1]
        t = refit._score(coeff[0], refit.positive_ecdf(raw[:, None], raw, outside))[0]
        fit = {"shape": 1}
        backend = SimpleNamespace(split_innovations=True, fit=lambda raw: fit,
                                  bootstrap=lambda fit, noise: raw[:, None])

        def run(first, budget, cutoff=0):
            draws = []

            def project(be, fitted, noise):
                start = sum(x.shape[1] for x in draws)
                draws.append(noise)
                return np.where(np.arange(noise.shape[1])+start == first, t, -1.)

            kernel = FieldKernel(None, project, raw, outside)
            kernel.transform = lambda fit, scores, contrast: scores
            result = kernel.rounds(raw, raw, outside, coeff, backend, fit, 241, [cutoff],
                                   budget, 0, 1, refit, kernel.score)
            width = len(raw)*(2 if backend.split_innovations else 1)
            reference = refit._rng(241, "inner", 0).normal(size=(budget, width)).T
            np.testing.assert_array_equal(np.column_stack(draws), reference[:, :result[-1]])
            return result

        for first, used in ((0, 16), (15, 16), (16, 64), (63, 64), (64, 127), (126, 127)):
            self.assertEqual(run(first, 127), ([0], [0], [int(used == 127)], used))
        self.assertEqual(run(-1, 127), ([1], [1], [1], 127))
        self.assertEqual(run(5, 64), ([0], [0], [1], 64))
        self.assertEqual(run(5, 127, cutoff=1), ([1], [1], [1], 127))
        backend.split_innovations = False
        # An eigen sampler still draws a single length-n innovation per field.
        with self.subTest(sampler="eigen"):
            result = run(5, 127)
            self.assertEqual(result, ([0], [0], [0], 64))
