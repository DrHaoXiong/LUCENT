"""Replay the public optimized entry point against the reference count backend."""
import ctypes
import platform
import json
import os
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


@unittest.skipUnless(platform.system() == "Linux", "Linux native field kernel")
class BinningReplay(unittest.TestCase):
    def test_native_cache_reuse_corruption_disable_and_modes(self):
        from lucent.calibration import optimized
        from lucent.calibration.optimized import native_cache

        with tempfile.TemporaryDirectory() as folder, patch.dict(
                os.environ, LUCENT_KERNEL_CACHE=folder):
            root = Path(folder)
            with patch.object(native_cache, "_key", return_value="test"):
                def build():
                    (root/"grid.so").write_bytes(b"\x7fELFtest")

                with patch.object(native_cache, "_entry", return_value=root/"test.zip"):
                    native_cache.cached_build(root, ["grid"], True, build)
                    (root/"grid.so").unlink()
                    native_cache.cached_build(root, ["grid"], True,
                                              lambda: self.fail("cache miss"))
                    self.assertEqual((root/"grid.so").read_bytes(), b"\x7fELFtest")
                    (root/"test.zip").write_bytes(b"truncated")
                    native_cache.cached_build(root, ["grid"], True, build)
                    native_cache.cached_build(root, ["grid"], True,
                                              lambda: self.fail("cache was not repaired"))
            self.assertNotEqual(native_cache._key(["grid"], True),
                                native_cache._key(["grid"], False))
            with patch.dict(os.environ, LUCENT_KERNEL_CACHE="off"), patch.object(
                    optimized, "_compile_library") as compile_lib, patch.object(
                    optimized.field_kernel, "build"):
                for options, expected in (({}, True), ({"multiprocess": True}, False),
                                          ({"nngp": True}, False)):
                    compile_lib.reset_mock()
                    optimized._compile_kernels(root, **options)
                    self.assertTrue(compile_lib.called)
                    self.assertTrue(all(x.kwargs["openmp"] == expected
                                        for x in compile_lib.call_args_list))

    def test_sparse_active_sets_match_einsum_bitwise(self):
        from lucent.calibration.optimized import field_kernel as fk

        rng = np.random.default_rng(205)
        n = 1237
        coeff = np.zeros((7, n))
        coeff[:, ::5] = rng.normal(size=coeff[:, ::5].shape)
        coeff[2] = 0
        self.assertIsNone(fk._sparse_plan(np.ones_like(coeff)))
        with optimized_session() as session:
            for levels in (3, 65, 128, 129):
                v = np.arange(levels)
                f = fk.FieldKernel(session.fields, None, v, rng.integers(0, 100, levels))
                fit = dict(values=v, cumulative=np.linspace(0, 1, levels+1))
                cuts = fk.Cutoffs(session.fields, fit["cumulative"][1:-1])
                edge = np.r_[cuts.lo, cuts.hi, ndtri(fit["cumulative"]), np.nan]
                for width in (1, 7, 8, 16, 32, 48, 63, 64):
                    z = rng.normal(size=(n, width))
                    z.flat[:len(edge)] = edge
                    if width == 16:
                        z = np.asfortranarray(z)
                    ranks = f.transform(fit, z)
                    for c in (coeff, coeff[[0, 2, 5]], coeff[[1, 4]]):
                        plan = fk._sparse_plan(c)
                        self.assertIsNotNone(plan)
                        expected = np.einsum("ij,jk->ik", c, ranks, optimize=False)
                        got = f._multi(fit, z, c, plan)
                        np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64))

    def test_batched_scores_and_ranks_match_scalar_fields(self):
        from lucent.calibration.optimized import field_kernel

        rng = np.random.default_rng(784)
        with tempfile.TemporaryDirectory() as tmp:
            field_kernel.build(tmp)
            library = field_kernel.load(tmp)
            for n, width, levels, ncut in [(25, 3, 9, 2), (31, 4, 9, 2),
                                            (1024, 7, 64, 16), (1025, 5, 64, 16),
                                            (1025, 8, 64, 63), (1025, 9, 65, 17),
                                            (1025, 9, 103, 99), (1025, 8, 128, 127),
                                            (1041, 17, 128, 64), (1025, 9, 129, 128),
                                            (1300, 17, 8, 6), (1300, 15, 10, 4),
                                            (2300, 64, 22, 17), (2300, 64, 22, 1),
                                            (63, 8, 65, 16), (35, 11, 60, 17),
                                            (31, 6, 9, 0), (33, 64, 10, 4)]:
                with self.subTest(n=n, width=width, levels=levels, ncut=ncut):
                    values = np.arange(levels)
                    support = values[np.linspace(0, levels-1, ncut+1, dtype=int)]
                    prob = np.linspace(0, 1, ncut+2)
                    if ncut == 4:
                        # Extreme and repeated cutoffs also exercise the rounded-CDF fallback.
                        prob[1:5] = [1e-16, .5, .5, 1-1e-16]
                    if ncut == 6:
                        # Coincident/nearby cutoffs share the same lookup bucket.
                        prob[1:7] = [.1, .5, .5, .50000000001, .50001, .999]
                    fit = {"values": support, "cumulative": prob}
                    kernel = field_kernel.FieldKernel(library, None, values, rng.integers(0, 10, levels))
                    cuts = field_kernel.Cutoffs(library, prob[1:-1])
                    probes = np.concatenate([cuts.lo, cuts.hi, np.nextafter(cuts.lo, -np.inf),
                                             np.nextafter(cuts.hi, np.inf), ndtri(prob),
                                             [-10., -8., 8., 10., np.nan]])
                    z = rng.normal(size=(n, width))
                    z.flat[:len(probes)] = probes
                    for contrast in (None, rng.normal(size=n)):
                        single = [kernel.transform(fit, z[:, i:i+1], contrast) for i in range(width)]
                        expected = np.concatenate(single, axis=-1).view(np.uint64)
                        for layout in (z, np.asfortranarray(z), z[::-1].copy()[::-1],
                                       z[:, ::-1].copy()[:, ::-1]):
                            actual = kernel.transform(fit, layout, contrast)
                            np.testing.assert_array_equal(actual.view(np.uint64), expected)


@unittest.skipUnless(platform.system() == "Linux" and platform.machine() == "x86_64"
                     and "avx2" in Path("/proc/cpuinfo").read_text().split(),
                     "Linux x86-64 AVX2 kernels")
class OptimizedReplay(unittest.TestCase):
    def test_dense_samplers_replay_generic_fit(self):
        rng = np.random.default_rng(16)
        n = 192
        labels = np.arange(65)
        for sampler in ("eigen", "cpu-cholesky"):
            with optimized_session(sampler=sampler) as session:
                for xy in (rng.normal(size=(n, 2)), np.indices((12, 16)).reshape(2, -1).T):
                    geom = session._receiver_geometry(object(), xy)
                    generic = make_fit(session.row_bounds, dict(fits=0, evaluated=0, rechecks=0))
                    with session._state(geom, labels, np.zeros_like(labels), 2) as (be, _):
                        for levels in (3, 65, 9, 64, 2):
                            raw = rng.permutation(np.arange(n) % levels)
                            actual = be.fit(raw)
                            expected = generic(be, raw)
                            self.assertEqual(actual.keys(), expected.keys())
                            for k in expected:
                                self.assertEqual(np.asarray(actual[k]).tobytes(),
                                                 np.asarray(expected[k]).tobytes(), k)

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
            # A closed group releases its backend before cyclic GC, while the
            # session can keep the same geometry for the next receptor.
            import weakref
            closed_backend = weakref.ref(backend)
            del backend, group
            self.assertIsNone(closed_backend())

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
            with patch.dict("os.environ", {"LUCENT_TASK_TRACE_DIR": tmp}):
                parallel = calibrate_batch(path, "section", groups, workers=2, **settings)
            trace, = Path(tmp).glob("batch-*")
            run = json.loads((trace/"run.json").read_text())
            events = [json.loads(line) for file in trace.glob("*.jsonl")
                      for line in file.read_text().splitlines()]
            self.assertEqual({tuple(e["group"]) for e in events}, set(groups))
            self.assertTrue(all(e["ok"] and run["start_ns"] <= e["start_ns"] <= e["end_ns"]
                                <= run["end_ns"] for e in events))
            cpu = calibrate_batch(path, "section", groups, sampler="cpu-cholesky", **settings)
            cpu_parallel = calibrate_batch(path, "section", groups, workers=2,
                                           sampler="cpu-cholesky", **settings)
            self.assertEqual(cpu, cpu_parallel)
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

    def test_non_singleton_retirement_discards_pending_blocks(self):
        from concurrent.futures import Future
        pending = []

        class Pool:
            def submit(self, fn, key, ids, cutoffs, budget, begin, end):
                future = Future()
                # Stale blocks beyond the first must be cancelled, not awaited.
                if begin == 0 or len(ids) == 2:
                    flags = [int(i == 0 or len(ids) == 2) for i in ids]
                    future.set_result(np.tile(flags, (end-begin, 1)))
                else:
                    pending.append(future)
                    future.result = unexpected_result
                return future

        def unexpected_result():
            self.fail("Consumed a block from the retired three-member set")

        rows = _deep_results(Pool(), ('R', 'pool'), np.arange(3), np.zeros(3, int),
                             [], (7, 11), 2, 2, 3)
        self.assertEqual([(r.hits, r.draws) for r in rows], [(2, 2), (2, 4), (2, 4)])
        self.assertTrue(pending and all(f.cancelled() for f in pending))

    def test_certain_hit_shortcut_preserves_mixed_active_sets(self):
        from lucent.calibration.optimized.sequential import certain_hits, sample
        calls = []

        def event(u, active):
            calls.append((u, tuple(active)))
            return np.array([int(i == 0 or u < 2) for i in active])

        # The first contrast has k0=R. Both contrasts stay grouped while
        # active together, so neither contrast's scoring path is altered.
        wrapped = certain_hits(event, np.array([15, 14]), 15)
        expected = sample(2, event, 7, 3)
        calls.clear()
        self.assertEqual(sample(2, wrapped, 7, 3), expected)
        self.assertEqual(calls[0], (0, (0, 1)))
        calls.clear()
        np.testing.assert_array_equal(wrapped(5, np.array([0])), [1])
        self.assertFalse(calls)

    def test_multicontrast_iid_refit_short_block_preserves_outer_event(self):
        from types import SimpleNamespace
        from lucent.calibration.optimized.field_kernel import FieldKernel
        raw = np.arange(12)
        values, outside = raw.copy(), np.zeros_like(raw)
        coeff = np.zeros((2, len(raw)))
        coeff[0, [0, -1]] = [-1, 1]
        coeff[1] = -coeff[0]
        def constant_field(fit, eps):
            return np.tile(raw[:, None], (1, eps.shape[1]))
        with optimized_session() as session:
            # Choose an interior normal quantile for each observed category,
            # giving an exact tie to the outer score on every inner draw.
            z = ndtri((raw + .5) / len(raw))
            kernel = FieldKernel(session.fields, lambda be, fit, eps: np.tile(z[:, None], (1, eps.shape[1])),
                                 values, outside)
            def run(shape, budget):
                fit = {"shape": shape, "values": values,
                       "cumulative": np.linspace(0, 1, len(values) + 1)}
                backend = SimpleNamespace(bootstrap=constant_field, fit=lambda _: fit)
                return kernel.rounds(raw, values, outside, coeff, backend, fit, 17,
                                     [0, 0], budget, 0, 1, refit, kernel.score)
            short, full = run(0, 127), run(1, 127)
            self.assertEqual(short[:3], full[:3])
            self.assertEqual((short[3], full[3]), (8, 64))
            self.assertEqual(run(0, 31), run(1, 31))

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
