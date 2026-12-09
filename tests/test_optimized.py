"""Replay the public optimized entry point against the reference count backend."""
import ctypes
import platform
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import ndtri

from lucent.calibration import refit
from lucent.calibration.backend import CPUBackend
from lucent.calibration.copula import CountGeometry, GRID_FRACTIONS, GRID_RANGES
from lucent.calibration.geometry import LazyGeometryModel
from lucent.calibration.optimized import adjust_family, optimized_session
from lucent.calibration.optimized.sequential import two_stage
from lucent.calibration.optimized.batch import _deep_results
from lucent.calibration.optimized.fit import make_fit, ptr
from lucent.cli import main
from lucent.spatial import SpatialData, prepare_hypothesis


@unittest.skipUnless(platform.system() == "Linux" and platform.machine() == "x86_64"
                     and "avx2" in Path("/proc/cpuinfo").read_text().split(),
                     "Linux x86-64 AVX2 kernels")
class OptimizedReplay(unittest.TestCase):
    def test_tail_pruning_preserves_refit_diagnostics(self):
        rng = np.random.default_rng(4817)
        xy = np.indices((15, 15)).reshape(2, -1).T.astype(float)
        xy += rng.uniform(-.02, .02, size=xy.shape)
        rows = np.arange(len(xy))
        neighbours = np.roll(rows, -1)
        raw = rng.poisson(3., size=len(rows))
        data = SpatialData(np.column_stack((raw[neighbours], raw)), ["L", "R"], xy,
                           ["pool"] * len(rows), rows, neighbours)
        with optimized_session() as session:
            def open_tail_bounds(rows, cells, categories, *arrays):
                ok = session.row_bounds(rows, cells, categories, *arrays)
                if ok:
                    low, high = (np.ctypeslib.as_array(ctypes.cast(p, ctypes.POINTER(ctypes.c_double)),
                                                       shape=(rows,)) for p in arrays[6:8])
                    high[np.isneginf(low)] = np.inf
                return ok

            with session._prepare(data, "R", "pool", {"pair": ("L", "pool")}, 1) as group:
                backend = group[4]
                old = dict(fits=0, evaluated=0, rechecks=0)
                new = old.copy()
                reference = make_fit(open_tail_bounds, old)(backend, raw)
                result = make_fit(session.row_bounds, new)(backend, raw)
                np.testing.assert_equal(result, reference)
                self.assertLess(new["evaluated"], old["evaluated"])

    def test_tail_bounds_preserve_best_two_on_an_exhaustive_grid(self):
        # The rare opposite-tail pair needs quadrature at high correlation.
        # Change the other weights so that high correlation can either lose or win.
        cdf = np.array([0., .002, .15, .65, .85, .998, 1.])
        left = np.array([0, 1, 4], dtype=np.int64)
        right = np.array([5, 3, 4], dtype=np.int64)
        rho = np.repeat(np.array([0., .1, .3, .6, .75, .8, .88, .92])[:, None], 3, axis=1)
        intervals = (cdf[left], cdf[left+1], cdf[right], cdf[right+1])
        z = ndtri(cdf)
        with optimized_session() as session:
            exact_log_cells = np.log(session.grid_prob(None, *intervals, rho))
            for weights in ([1, 400, 2], [1, 1, 2000]):
                weights = np.array(weights, dtype=np.int64)
                low, high = np.empty(len(rho)), np.empty(len(rho))
                ok = session.row_bounds(*rho.shape, len(cdf)-1, *map(ptr, (
                    z, cdf, left, right, weights, rho, low, high, cdf, cdf)), 0)
                self.assertTrue(ok)
                full = exact_log_cells @ weights
                self.assertTrue(np.all((low <= full) & (full <= high)))
                rare = np.isneginf(low)
                self.assertTrue(np.any(rare))
                self.assertTrue(np.isfinite(high[rare]).all())
                keep = high >= np.partition(low, -2)[-2]
                self.assertTrue(keep[np.argsort(-full)[:2]].all())
                if weights[1] == 400:
                    self.assertTrue(np.any(rare & ~keep))
                else:
                    self.assertTrue(rare[np.argmax(full)])

    def test_batch_restores_input_order_across_receiver_labels(self):
        from lucent.calibration.optimized.batch import calibrate_batch
        x = np.tile(np.arange(6), 12)
        rows = np.arange(len(x))
        labels = np.where(rows < 36, "Z", "A")
        data = SpatialData(np.column_stack((x, x//2, x)), ["L", "R", "R2"],
                           np.column_stack((x, rows//6)), labels, rows,
                           (rows//36)*36 + (rows+6)%36)
        groups = {("R","Z"): {12:("L","Z")}, ("R","A"): {3:("L","A")},
                  ("R2","Z"): {9:("L","Z")}}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"pool.npz"
            np.savez(path, **vars(data))
            settings = dict(shallow=(7,5), deep=(7,5), target=1, cutoff=1.)
            serial = calibrate_batch(path, "section", groups, **settings)
            parallel = calibrate_batch(path, "section", groups, workers=2, **settings)
        self.assertEqual([row["id"] for row in serial], [12,3,9])
        self.assertEqual(serial, parallel)

    def test_retirement_invalidates_lookahead_in_the_same_block(self):
        # Deliberately make the second contrast's score depend on the active set.
        # Its valid hits occur only after the first contrast has stopped.
        def block(key, indices, k, r, begin, end):
            flags = [int(i == 0 or len(indices) == 1) for i in indices]
            return np.tile(flags, (end-begin, 1))

        with ThreadPoolExecutor(2) as pool, patch("lucent.calibration.optimized.batch._block", block):
            results = _deep_results(pool, ("R", "region"), np.array([0, 1]), np.array([0, 0]),
                                    [], (15, 9), 2, 2, 4)
        self.assertEqual([(r.hits, r.draws) for r in results], [(2, 2), (2, 4)])

    def test_batch_cli_matches_serial_with_short_final_block(self):
        n = 36
        x = np.arange(n) % 6
        labels = ["region"]*n
        data = SpatialData(np.column_stack((x, x//2, x, x//2)), ["L1", "L2", "R", "R2"],
                           np.column_stack((x, np.arange(n)//6)), labels,
                           np.arange(n), (np.arange(n)+6) % n)
        groups = {"R": {3: ("L1", "region"), 4: ("L2", "region")}, "R2": {7: ("L1", "region")}}
        settings = dict(shallow=(15, 19), deep=(31, 39), target=3, cutoff=1.)
        with optimized_session() as session:
            reference = [row for receptor, hs in groups.items() for row in session.calibrate_group(
                data, "test", receptor, "region", hs, **settings)]
        config = dict(section="test", **settings, hypotheses=[
            dict(id=i, receptor=r, receiver_label="region", ligand=l, sender_label=s)
            for r, hs in groups.items() for i, (l, s) in hs.items()])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root/"data.npz", **vars(data))
            (root/"config.json").write_text(json.dumps(config))
            self.assertEqual(main(["batch","--input",str(root/"data.npz"),"--config",str(root/"config.json"),
                                   "--output",str(root/"rows.json"),"--workers","2","--block-size","4"]), 0)
            rows = json.loads((root/"rows.json").read_bytes())["rows"]
        self.assertEqual(rows, [dict(r, shallow=asdict(r["shallow"]), deep=asdict(r["deep"])) for r in reference])

    def test_two_stage_group(self):
        n = 36
        x = np.arange(n) % 6
        y = np.arange(n) // 6
        data = SpatialData(np.column_stack((x, x//2, x)), ["L1", "L2", "R"],
                           np.column_stack((x, y)), ["region"]*n,
                           np.arange(n), (np.arange(n)+6) % n)
        settings = dict(shallow=(15, 19), deep=(31, 39), target=4, cutoff=1.)
        with optimized_session() as session:
            for ids in (["L1"], ["L1", "L2"]):
                rows = [prepare_hypothesis(data, i, "R", "region", "region") for i in ids]
                first = rows[0]
                raw, v, o, xy = (first[k] for k in ("raw", "values", "outside", "coordinates"))
                model = LazyGeometryModel(xy, GRID_FRACTIONS, GRID_RANGES)
                be = CPUBackend(CountGeometry(xy, model), threads=1)
                def score(backend, fit, eps, values, outside, c):
                    return refit._score(c, refit.positive_ecdf(backend.bootstrap(fit, eps), values, outside))
                try:
                    ref = two_stage(raw, v, o, np.stack([row["contrast"] for row in rows]),
                                    ids, ("test", "R", "region"), be, be.fit(raw), refit, score, **settings)
                finally:
                    be.close()
                out = session.calibrate_group(data, "test", "R", "region",
                                              {i: (i, "region") for i in ids}, **settings)
                self.assertEqual(out, ref)
                family = adjust_family([*ids, "unavailable"], ids, out)
                self.assertEqual(family["p"][-1], 1.)
