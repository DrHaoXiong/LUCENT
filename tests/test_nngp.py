"""Independent numerical checks for the optional NNGP64 batch backend."""

import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

from lucent.spatial import SpatialData
from lucent.calibration import refit
from lucent.calibration.geometry import LazyGeometryModel
from lucent.calibration.optimized import optimized_session
from lucent.calibration.optimized.nngp import NNGP64, predecessors, select_pairs
from lucent.calibration.optimized.sequential import two_stage
from lucent.calibration.pair_selection import ranked_pairs


@unittest.skipUnless(
    platform.system() == "Linux" and platform.machine() == "x86_64",
    "Linux native kernels",
)
class TestNNGP64(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.session = cls.enterClassContext(
            optimized_session(sampler="nngp64", workers=3)
        )
        cls.lib = cls.session.nngp

    def test_predecessors_including_distance_ties(self):
        xy = np.indices((18, 17)).reshape(2, -1).T.astype(float)
        xy = np.random.default_rng(815).permutation(xy)
        ids = predecessors(xy, 64, 3)
        for i in range(1, len(xy)):
            expected = np.argsort(cdist(xy[i : i + 1], xy[:i])[0], kind="stable")[:64]
            np.testing.assert_array_equal(ids[i, : len(expected)], expected)

    def test_stable_rank_selection(self):
        xy = np.indices((128, 64)).reshape(2, -1).T.astype(float)
        size = len(xy) * (len(xy) - 1) // 2
        ranks = np.array([size - 1, 0, 313, size // 3, size // 2, 15000, 1, 808001])
        for coords in (xy, np.random.default_rng(2).normal(size=xy.shape)):
            origin = ranked_pairs(coords, ranks)
            current = select_pairs(self.lib, 3, coords, ranks)
            for x, y in zip(origin, current):
                np.testing.assert_array_equal(x, y)

    def test_covariance_exact_when_all_predecessors_fit(self):
        rng = np.random.default_rng(312)
        xy = rng.normal(size=(52, 2))
        xy[[2, 5]] = xy[0]
        m = LazyGeometryModel(xy, [0.75], [1.5])
        s = NNGP64(m, self.lib, 3)
        eye = np.eye(2 * m.n)
        z = s.project(m.shapes[1], eye)
        target = 0.75 * np.exp(-cdist(xy, xy) / (1.5 * m.scale)) + 0.25 * np.eye(m.n)
        np.testing.assert_allclose(z @ z.T, target, rtol=0, atol=5e-14)
        np.testing.assert_array_equal(eye, np.eye(len(eye)))

    def test_conditional_solve_and_fixed_widths(self):
        rng = np.random.default_rng(12)
        xy = rng.uniform(size=(141, 2))
        m = LazyGeometryModel(xy, [0.9], [2.0])
        s = NNGP64(m, self.lib, 1)
        shape = m.shapes[1]
        s.prepare(shape)
        b, sd = s.factors[1]
        K = np.exp(-cdist(s.xy, s.xy) / (m.scale * 2))
        for i in (1, 12, 64, 80, 140):
            j = s.ids[i, : min(i, 64)]
            expected = np.linalg.solve(K[np.ix_(j, j)], K[j, i])
            np.testing.assert_allclose(b[i, : len(j)], expected, atol=1e-12)
            self.assertAlmostEqual(sd[i] ** 2, 1 - K[i, j] @ expected, places=12)
        z = rng.normal(size=(2 * m.n, 65))
        ref = s.project(shape, z)
        for w in (1, 8, 16, 32, 64):
            np.testing.assert_array_equal(s.project(shape, z[:, :w]), ref[:, :w])

    def test_group_order_stopping_resume_and_ultra(self):
        rng = np.random.default_rng(71)
        xy = rng.normal(size=(110, 2))
        rows = np.arange(len(xy))
        dest = np.roll(rows, -1)
        raw = (xy[:, 0] > 0).astype(int) + rng.poisson(0.4, size=len(xy))
        ligand = raw[dest]
        partial = ligand + rng.poisson(3, size=len(xy))
        a = SpatialData(
            np.column_stack([ligand, partial, raw]),
            ["x", "y", "r"],
            xy,
            ["g"] * len(xy),
            rows,
            dest,
        )
        h = {9: ("x", "g"), 2: ("y", "g")}
        key = ("test", "r", "g")
        session = self.session
        settings = dict(shallow=(11, 21), deep=(19, 23), target=3, cutoff=1.0)
        with session._prepare(a, *key[1:], h, 1) as group:
            raw, v, o, c, be, fit, f = group
            base = two_stage(
                raw,
                v,
                o,
                c,
                list(h),
                key,
                be,
                fit,
                refit,
                f.score,
                round_sampler=f.rounds,
                **settings,
            )

        def run(**kwargs):
            return session.calibrate_group(
                a, *key, h, ultra=(21, 19), ultra_cutoff=1.0, **settings, **kwargs
            )

        def results(rs):
            return [
                (
                    r["id"],
                    r["shallow"],
                    r["deep"],
                    r["family_input"],
                    r["ultra"],
                    r["ultra_family_input"],
                )
                for r in rs
            ]

        with TemporaryDirectory() as d:
            first = run(block_size=4, checkpoint_dir=d)
            self.assertEqual(
                [z[:4] for z in results(first)],
                [(x["id"], x["shallow"], x["deep"], x["family_input"]) for x in base],
            )
            for x in first:
                self.assertEqual(x["ultra_family_input"], x["ultra"].p)
            with patch.object(session, "workers", 1):
                serial = run(block_size=1)
                cached = run(checkpoint_dir=d)
            self.assertEqual(results(first), results(serial))
            self.assertEqual(results(first), results(cached))
            for one, other, saved in zip(first, serial, cached):
                for stage in ("screen", "deep", "ultra"):
                    info = one["diagnostics"][stage]
                    self.assertEqual(
                        info["hit_indices"], other["diagnostics"][stage]["hit_indices"]
                    )
                    self.assertEqual(
                        saved["diagnostics"][stage]["group_work"]["generated"], 0
                    )
            file = next(Path(d).glob("*/screen.json"))
            rec = json.loads(file.read_text())
            rec["data"]["done"] = 2
            file.write_text(json.dumps(rec))
            with self.assertRaisesRegex(ValueError, "checksum"):
                run(checkpoint_dir=d)

    def test_single_tail_blocks_retire_in_order(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from lucent.calibration.optimized.parallel import _outer_blocks

        release = Event()

        def task(i):
            if i == 0:
                self.assertTrue(release.wait(timeout=10))
            if i == 6:
                release.set()
            return [[int(i in (0, 6, 9))]]

        with ThreadPoolExecutor(3) as pool:
            blocks = list(_outer_blocks(pool, task, range(21), 3, 2))
            self.assertEqual([i for i, x in enumerate(blocks) if x[0][0]][:2], [0, 6])
            self.assertLess(len(blocks), 21)
            clean = list(_outer_blocks(pool, lambda i: [[0]], range(11), 3, 4))
            self.assertEqual(len(clean), 11)

    def test_nonpromotion_and_validation(self):
        with self.assertRaises(ValueError):
            with optimized_session(sampler="nngp64", workers=0):
                pass
        from lucent.calibration.optimized import calibrate_batch

        with self.assertRaises(ValueError):
            calibrate_batch("unused", "x", {}, sampler="eigen", ultra=(99, 99))


if __name__ == "__main__":
    unittest.main()
