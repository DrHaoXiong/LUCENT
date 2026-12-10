import hashlib
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from lucent.calibration.copula import CountGeometry, GRID_FRACTIONS, GRID_RANGES
from lucent.calibration.geometry import LazyGeometryModel
from lucent.calibration.optimized import _Session
from lucent.calibration.pair_selection import ranked_pairs


class ReceiverGeometryTests(unittest.TestCase):
    def test_streamed_distance_ranks_match_stable_ties_across_blocks(self):
        from scipy.spatial.distance import pdist
        rng = np.random.default_rng(81)
        for xy in (rng.integers(0, 50, (1500, 2)), np.zeros((1026, 2))):
            distances = pdist(xy)
            ranks = np.r_[np.arange(1024), rng.choice(len(distances), 1024, replace=False)]
            expected = np.argsort(distances, kind='stable')[ranks]
            ids, sampled = ranked_pairs(xy, ranks)
            np.testing.assert_array_equal(ids, expected)
            np.testing.assert_array_equal(sampled, distances[expected])

    def test_replay_dense_receiver_geometry(self):
        rng = np.random.default_rng(65)
        for xy in (rng.normal(size=(9, 2)), rng.normal(size=(120, 2)),
                   np.indices((10, 10)).reshape(2, -1).T.astype(float)):
            xy[0] = xy[1]
            dist = cdist(xy, xy)
            model = LazyGeometryModel(xy, GRID_FRACTIONS, GRID_RANGES)
            geom = CountGeometry(xy, model)
            self.assertEqual(model.scale, np.median(np.partition(dist, 8, axis=1)[:, 8]))
            i, j = np.triu_indices(len(xy), 1)
            chosen = np.arange(len(i))
            if len(i) > 2048:
                order = np.argsort(dist[i, j], kind="stable")
                digest = hashlib.sha256(xy.astype("<f8").tobytes()).digest()
                draws = np.random.Generator(np.random.PCG64DXSM(int.from_bytes(digest[:16], "little")))
                chosen = np.r_[order[:1024], draws.choice(order[1024:], 1024, replace=False)]
            np.testing.assert_array_equal(geom.pairs, np.column_stack((i[chosen], j[chosen])))
            np.testing.assert_array_equal(geom.distance, dist[i[chosen], j[chosen]])

    def test_pool_identity_and_eviction(self):
        session = _Session.__new__(_Session)
        session.geometry = session.geometry_section = None
        section = object()
        xy = np.indices((4, 4)).reshape(2, -1).T.astype(float)
        first = session._receiver_geometry(section, xy)
        basis = first.model.decompose(1)[1]
        from types import SimpleNamespace
        first.cpu_sampler = SimpleNamespace(factors={1: basis})
        first.cuda_sampler = SimpleNamespace(factors={1: basis})
        reused = session._receiver_geometry(section, xy.copy())
        self.assertIs(reused.model.decompose(1)[1], basis)
        self.assertIs(reused.cpu_sampler.factors[1], basis)
        self.assertIs(reused.cuda_sampler.factors[1], basis)
        reordered = session._receiver_geometry(section, xy[::-1])
        self.assertIsNot(first, reordered)
        self.assertFalse(first.model._decompositions)
        self.assertFalse(first.cpu_sampler.factors)
        self.assertFalse(first.cuda_sampler.factors)
        self.assertIsNot(reordered, session._receiver_geometry(object(), xy[::-1]))
