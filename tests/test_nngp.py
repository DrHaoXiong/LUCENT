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


class TestOuterScheduling(unittest.TestCase):
    def test_tail_shares_only_unassigned_slots(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier, Event, local
        from lucent.calibration.optimized.parallel import _InnerTail, _outer_blocks

        # Both owners stay live until the coordinator has exhausted its input.
        # Each can then borrow two slots. No worker waits on another owner.
        gate = Barrier(4, timeout=5)
        ready = Event()
        with ThreadPoolExecutor(6) as pool:
            tail = _InnerTail(pool, local())
            self.assertEqual(tail.helpers, 0)
            share = tail.share

            def allocate(workers, outstanding):
                share(workers, outstanding)
                ready.set()

            def owner(i):
                self.assertTrue(ready.wait(5))
                self.assertEqual(tail.helpers, 2)
                jobs = [pool.submit(gate.wait) for _ in range(tail.helpers)]
                for job in jobs:
                    job.result(timeout=6)
                return [[i]]

            with patch.object(tail, "share", allocate):
                rows = list(_outer_blocks(pool, owner, range(2), 6, 2, tail))
            self.assertEqual(rows, [[[0]], [[1]]])
            tail.share(16, 1)
            self.assertEqual(tail.helpers, 4)

    def test_tail_stops_on_original_batch_and_preserves_ties(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import local
        from types import SimpleNamespace
        from lucent.calibration.optimized.parallel import _InnerTail
        from lucent.calibration.optimized.field_kernel import FieldKernel

        raw = np.arange(12)
        outside = np.zeros_like(raw)
        coeff = np.zeros((1, len(raw)))
        coeff[0, [0, -1]] = [-1, 1]
        t = refit._score(coeff[0], refit.positive_ecdf(raw[:, None], raw, outside))[0]
        fit = {"shape": 1}
        state = local()
        budget = 5261  # A short last batch after a 4096-draw refill.
        reference = refit._rng(241, "inner", 0).standard_normal((budget, 24))

        def init():
            state.backend = SimpleNamespace(
                split_innovations=True, fit=lambda y: fit,
                bootstrap=lambda fitted, eps: raw[:, None],
            )
            state.fields = FieldKernel(None, lambda be, f, eps: eps[0], raw, outside,
                                       small_first=True)
            state.fields.transform = lambda f, z, c: np.where(np.isin(z, ties), t, -1.)

        def run(tail):
            f = state.fields
            return f.rounds(raw, raw, outside, coeff, state.backend, fit, 241,
                            [cutoff], budget, 0, 1, refit, f.score, tail=tail)

        with ThreadPoolExecutor(4, initializer=init) as pool:
            tail = _InnerTail(pool, state)
            tail.share(4, 1)
            for cutoff, where in [(0, []), (0, [3]), (0, [1080]), (0, [5260]),
                                  (1, [2110]), (1, [4060, 5150])]:
                ties = reference[where, 0]
                expected = pool.submit(run, None).result(timeout=5)
                with patch.object(tail, "scores", wraps=tail.scores) as stream:
                    actual = pool.submit(run, tail).result(timeout=5)
                    self.assertEqual(stream.called, where != [3])
                self.assertEqual(expected, actual)

    def test_group_stops_submitting_on_second_contrast(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from lucent.calibration.optimized.parallel import _outer_blocks

        release = Event()

        def task(i):
            if i == 0:
                self.assertTrue(release.wait(timeout=10))
            if i == 2:
                release.set()
            return [[int(i == 0), 1]]

        # Only one more hit is needed for the second contrast. Any completed
        # job establishes that a retirement is imminent, even if ID 0 lags.
        with ThreadPoolExecutor(3) as pool:
            blocks = list(_outer_blocks(pool, task, range(100), 3, [4, 1]))
            self.assertEqual(blocks, [[[1, 1]], [[0, 1]], [[0, 1]]])
            zeros = list(_outer_blocks(pool, lambda i: [[0, 0]], range(19), 3, [1, 1]))
            self.assertEqual(len(zeros), 19)

    def test_cancel_queue_before_waiting(self):
        from concurrent.futures import Future
        from lucent.calibration.optimized.parallel import _drain

        started, queued = Future(), Future()
        started.set_result(None)

        def check_queue():
            self.assertTrue(queued.cancelled())

        with patch.object(started, "result", side_effect=check_queue):
            _drain([started, queued])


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

    def test_factor_callers_share_rows_and_retry_after_failure(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier, Lock, get_ident
        from types import SimpleNamespace

        n = 1089
        model = LazyGeometryModel(np.random.default_rng(101).normal(size=(n, 2)),
                                  [0.75], [1.5])
        s = NNGP64(model, self.lib, 4)
        shape = model.shapes[1]
        s.prepare(shape)
        expected = s.factors.pop(shape.group)
        gate = Barrier(4, timeout=10)
        lock = Lock()
        visits = np.zeros(n, dtype=int)
        callers = set()

        def instrument(lo, hi, *args):
            with lock:
                first = get_ident() not in callers
                callers.add(get_ident())
                visits[lo:hi] += 1
            if first:
                gate.wait()
            return self.lib.factor(lo, hi, *args)

        s.lib = SimpleNamespace(factor=instrument)
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(s.prepare, shape) for _ in range(4)]
            for job in jobs:
                job.result(timeout=15)
        np.testing.assert_array_equal(visits, np.ones(n))
        self.assertFalse(s._pending)
        for x, y in zip(expected, s.factors.pop(shape.group), strict=True):
            self.assertEqual(x.tobytes(), y.tobytes())

        s.lib = SimpleNamespace(factor=lambda *args: 17)
        with self.assertRaisesRegex(ArithmeticError, "row 17"):
            s.prepare(shape)
        self.assertFalse(s._pending)
        self.assertNotIn(shape.group, s.factors)
        s.lib = self.lib
        s.prepare(shape, parallel=True)
        for x, y in zip(expected, s.factors[shape.group], strict=True):
            self.assertEqual(x.tobytes(), y.tobytes())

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
        # Exercise the 64-field kernel with coincident sites and m < 64.
        batch = s.project(m.shapes[1], eye[:, :64])
        np.testing.assert_array_equal(batch.view(np.uint64), z[:, :64].view(np.uint64))
        np.testing.assert_array_equal(eye, np.eye(len(eye)))

    def test_packed_execution_preserves_graph_factors_and_draws(self):
        from lucent.calibration.optimized import nngp

        # Tied distances, repeated locations and a fixed seeded graph. Compare
        # against its original layout without doing a second neighbor search.
        xy = np.indices((128, 64)).reshape(2, -1).T.astype(float)
        model = LazyGeometryModel(np.vstack((xy, xy[[0, 13]])), [0.9], [1.5])
        n = len(xy)
        with patch.object(nngp, "_local_order", return_value=np.arange(n)):
            old = NNGP64(model, self.lib, 2)
        with patch.object(nngp, "predecessors", return_value=old.ids):
            packed = NNGP64(model, self.lib, 2)
        layout = old.restore[packed.order]
        self.assertFalse(np.array_equal(layout, np.arange(n)))
        np.testing.assert_array_equal(layout[:64], np.arange(64))
        np.testing.assert_array_equal(packed.ids[:64], old.ids[:64])
        np.testing.assert_array_equal(layout[packed.ids[64:]], old.ids[layout[64:]])
        self.assertTrue(np.all(packed.ids < np.arange(n)[:, None]))
        shape = model.shapes[1]
        old.prepare(shape, parallel=True)
        packed.prepare(shape, parallel=True)
        for x, y in zip(old.factors[1], packed.factors[1]):
            np.testing.assert_array_equal(x[layout].view(np.uint64), y.view(np.uint64))
        eps = np.random.default_rng(120).normal(size=(64, 2 * model.n)).T
        reference = old.project(shape, eps)
        workspace = []
        for width in (8, 64, 1, 13, 32, 64):
            batch = packed.project(shape, eps[:, :width], workspace=workspace)
            self.assertTrue(np.shares_memory(batch, workspace[0]))
            self.assertFalse(np.shares_memory(batch, reference))
            np.testing.assert_array_equal(batch.view(np.uint64), reference[:, :width].view(np.uint64))
        self.assertEqual(len(workspace), 1)
        for e in (eps, eps[:, :8], eps[:, :11].copy(order="C")):
            got = packed.project(shape, e)
            np.testing.assert_array_equal(got.view(np.uint64), reference[:, :e.shape[1]].view(np.uint64))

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
            actual = s.project(shape, z[:, :w])
            np.testing.assert_array_equal(actual.view(np.uint64), ref[:, :w].view(np.uint64))

    def test_fused_projection_preserves_noise_and_duplicate_sites(self):
        rng = np.random.default_rng(902)
        for duplicate in (False, True):
            xy = rng.normal(size=(103, 2))
            if duplicate:
                xy[[0, 3, 19]] = xy[88]
            model = LazyGeometryModel(xy, [0.25, 0.9], [1.5])
            sampler = NNGP64(model, self.lib, 1)
            eps = rng.normal(size=(65, 2 * model.n)).T
            original = eps.copy()
            for shape in model.shapes[1:]:
                # A C-layout matrix uses the original gather/apply/restore path.
                expected = sampler.project(shape, eps.copy(order="C"))
                for width in (1, 7, 8, 16, 32, 39, 48, 64):
                    got = sampler.project(shape, eps[:, :width])
                    np.testing.assert_array_equal(
                        got.view(np.uint64), expected[:, :width].view(np.uint64)
                    )
            np.testing.assert_array_equal(eps, original)

    def test_tiled_scores_and_reused_innovations(self):
        from queue import SimpleQueue
        from types import SimpleNamespace

        rng = np.random.default_rng(901)
        # Include the partial 128-row slab and all supported batch widths.
        n = 8195
        model = LazyGeometryModel(rng.normal(size=(n, 2)), [0.75], [1.5])
        sampler = NNGP64(model, self.lib, 3)
        sampler.prepare(model.shapes[1], parallel=True)
        geom = SimpleNamespace(n=n, model=model, nngp_sampler=sampler,
                               distance=np.array([0.25]), distinct_pair_layout=None)
        values = np.arange(128)
        outside = rng.integers(0, 20, len(values))
        c = rng.normal(size=n)
        fit = dict(shape=1, values=values[[0, 2, 8, 120, 127]],
                   cumulative=np.array([0., 0.5, 0.50001, 0.75, 0.9, 1.]))
        stream = np.random.default_rng(482)
        reference = np.random.default_rng(482)
        with self.session._state(geom, values, outside, 1) as (be, field):
            field.noise_pool = SimpleQueue()
            for width in (64, 8, 16, 32, 48, 64, 7, 63):
                eps = field.draw(be, fit, stream, n, width)
                expected = refit.innovations(be, fit, reference, n, width)
                self.assertEqual(stream.bit_generator.state, reference.bit_generator.state)
                self.assertEqual(eps.tobytes(), expected.tobytes())
                z = sampler.project(model.shapes[1], expected)
                truth = field.transform(fit, z, c)
                before = be.generated, be.spatial
                with patch.object(field, "transform", wraps=field.transform) as full:
                    actual = field.score(be, fit, eps, values, outside, c)
                    self.assertEqual(full.called, width % 8 != 0)
                self.assertEqual(actual.tobytes(), truth.tobytes())
                self.assertEqual((be.generated, be.spatial), tuple(x+width for x in before))
                self.assertEqual(eps.tobytes(), expected.tobytes())
                field.release(eps, n)
            # Two in-flight jobs cannot share a buffer. Match rounded cutoff
            # ties at zero, and fall back for unbounded extreme guards.
            a = field.draw(be, fit, stream, n, 64)
            b = field.draw(be, fit, stream, n, 64)
            self.assertFalse(np.shares_memory(a, b))
            a.fill(0.)
            a[0, 1] = 1.
            for p in (0.5, 1e-17):
                alt = dict(fit, cumulative=np.array([0., p, 0.50001, 0.75, 0.9, 1.]))
                truth = field.transform(alt, sampler.project(model.shapes[1], a), c)
                got = field.score(be, alt, a, values, outside, c)
                self.assertEqual(got.tobytes(), truth.tobytes())

    def test_empirical_pair_scratch_matches_generic_refits(self):
        from lucent.calibration.optimized.fit import make_fit

        rng = np.random.default_rng(84)
        n = 128
        values = np.arange(65)
        for xy in (rng.normal(size=(n, 2)), np.indices((8, 16)).reshape(2, -1).T.astype(float)):
            geom = self.session._receiver_geometry(object(), xy)
            fixed = geom.distinct_pair_layout is not None
            generic = make_fit(self.session.row_bounds, dict(fits=0, evaluated=0, rechecks=0))
            with patch.object(self.session, "empirical_bounds", wraps=self.session.empirical_bounds) as fast:
                with self.session._state(geom, values, np.zeros_like(values), 3) as (be, _):
                    # Change the support in both directions across the 64-level
                    # limit and exercise equal spans with exactly tied counts.
                    for levels in (4, 64, 65, 2, 7):
                        raw = rng.permutation(np.arange(n) % levels)
                        fast.reset_mock()
                        result = be.fit(raw)
                        self.assertEqual(fast.called, fixed and levels <= 64)
                        np.testing.assert_equal(result, generic(be, raw))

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

    def test_parallel_observed_streams_match_serial_checkpoints(self):
        from lucent.calibration.optimized.checkpoint import Checkpoint

        n = 48
        rng = np.random.default_rng(5397)
        rows = np.arange(n)
        dest = np.roll(rows, -1)
        raw = rng.poisson(1.4, n)
        genes = ["a", "b", "c", "d"]
        ligands = [raw[dest] + rng.poisson(0.2, n) for _ in genes]
        data = SpatialData(np.column_stack([*ligands, raw]), genes + ["r"],
                           rng.normal(size=(n, 2)), ["g"]*n, rows, dest)
        hypotheses = {g: (g, "g") for g in genes}

        def run(workers, folder):
            with patch.object(self.session, "workers", workers):
                return self.session.calibrate_group(
                    data, "streams", "r", "g", hypotheses, shallow=(4103, 2),
                    target=2, cutoff=0, checkpoint_dir=folder,
                )

        save = Checkpoint.save
        prefixes = {}

        def partial(cp, name, **data):
            if "observed" in name and data["done"] == 4096:
                prefixes[name] = data
            if name in prefixes and data["done"] > 4096:
                return  # Simulate an interrupted write after a valid chunk.
            save(cp, name, **data)

        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            with patch.object(Checkpoint, "save", partial):
                a = run(3, first)
            resumed = run(2, first)
            b = run(1, second)
            self.assertEqual(len(prefixes), 4)
            for row in resumed:
                self.assertEqual(row["diagnostics"]["screen"]["reused_observed"], 4096)
            def read(folder, name):
                return json.loads(next(Path(folder).glob("*/" + name + ".json")).read_text())

            for name in prefixes:
                self.assertEqual(read(first, name), read(second, name))
            for row, ref in zip(a, b, strict=True):
                self.assertEqual(row["shallow"], ref["shallow"])
                self.assertEqual(row["diagnostics"]["screen"]["hit_indices"],
                                 ref["diagnostics"]["screen"]["hit_indices"])

    def test_grouped_resume_after_retirement(self):
        from lucent.calibration.optimized.checkpoint import Checkpoint

        # Equal prevalence, different overlaps with receptor-positive cells.
        rows = np.arange(84)
        dest = np.roll(rows, -1)
        xy = np.random.default_rng(12).normal(size=(len(rows), 2))
        ligands = [((dest >= 42 - k) & (dest < 84 - k)) for k in (22, 23, 24, 42)]
        genes = ["a", "b", "c", "d"]
        data = SpatialData(
            np.column_stack([*ligands, rows < 42]).astype(int),
            genes + ["r"], xy, ["g"] * len(rows), rows, dest,
        )
        hypotheses = {gene: (gene, "g") for gene in genes}
        stages = ("screen", "deep", "ultra")
        budget = (73, 65)
        target = 4
        save = Checkpoint.save
        stops = {}

        def save_prefix(cp, name, **data):
            if name in stages:
                trace = data["trace"]
                stop = min(h[-1] + 1 for h in trace if len(h) == target)
                self.assertLess(stop, data["done"])
                stops[name] = data["done"] = stop
                data["trace"] = [[u for u in h if u < stop] for h in trace]
            save(cp, name, **data)

        with TemporaryDirectory() as directory:

            def run():
                return self.session.calibrate_group(
                    data, "resume", "r", "g", hypotheses, checkpoint_dir=directory,
                    shallow=budget, deep=budget, ultra=budget, target=target,
                    cutoff=1.0, ultra_cutoff=1.0,
                )

            with patch.object(self.session, "workers", 1), patch.object(
                Checkpoint, "save", save_prefix
            ):
                serial = run()
            resumed = run()
        for one, other in zip(serial, resumed, strict=True):
            for key in ("id", "shallow", "deep", "ultra", "family_input", "ultra_family_input"):
                self.assertEqual(one[key], other[key])
            for name in stages:
                info = other["diagnostics"][name]
                self.assertEqual(info["reused_outer"], stops[name])
                self.assertEqual(info["hit_indices"], one["diagnostics"][name]["hit_indices"])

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
