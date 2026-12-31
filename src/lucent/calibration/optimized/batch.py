"""Process-parallel calibration of positive hypotheses on one complete section."""
import multiprocessing as mp
import json
import os
from functools import partial
from pathlib import Path
from tempfile import mkdtemp
from time import monotonic_ns
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack, nullcontext
from multiprocessing.util import Finalize

import numpy as np

from ...spatial import SpatialData
from .. import refit
from .core import observed, seed
from .sequential import certain_hits, sample, two_stage


def _timed_task(directory, fn, args):
    start = monotonic_ns()
    ok = False
    try:
        result = fn(*args)
        ok = True
        return result
    finally:
        end = monotonic_ns()
        pid = os.getpid()
        event = dict(task=fn.__name__, group=args[0], pid=pid, start_ns=start, end_ns=end, ok=ok)
        if fn is _block:
            event.update(begin=args[-2], end=args[-1])
        with (directory / f"{pid}.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")


class _TracingPool(ProcessPoolExecutor):
    def __init__(self, *args, trace_parent, **kwargs):
        parent = Path(trace_parent)
        parent.mkdir(parents=True, exist_ok=True)
        self.directory = Path(mkdtemp(prefix="batch-", dir=parent))
        self.started = monotonic_ns()
        super().__init__(*args, **kwargs)

    def submit(self, fn, *args):
        return super().submit(_timed_task, self.directory, fn, args)

    def __exit__(self, *exc):
        super().__exit__(*exc)
        (self.directory / "run.json").write_text(json.dumps(dict(
            start_ns=self.started, end_ns=monotonic_ns(), workers=self._max_workers,
            ok=exc[0] is None)), encoding="utf-8")


def _initialize(path, section, groups, threads, sampler, directory, ready):
    from . import _Session, _ReferenceSession
    global _data, _section, _groups, _threads, _session, _contexts, _key, _prepared
    _data = SpatialData.load(path)
    _section, _groups, _threads = section, groups, threads
    resources = ExitStack()
    Finalize(None, resources.close, exitpriority=10)
    ready.wait()
    _session = _ReferenceSession(sampler) if directory is None else _Session(directory, sampler)
    resources.callback(_session._release_geometry)
    _contexts = resources.enter_context(ExitStack())
    _key = None


def _group(key):
    global _key, _prepared
    if key != _key:
        _contexts.close()
        _prepared = None
        _key = None
        _prepared = _contexts.enter_context(_session._prepare(_data, *key, _groups[key], _threads))
        _key = key
    return _prepared


def _cutoffs(key, indices, r, name):
    raw, v, o, coeff, be, fit, fields = _group(key)
    ids = list(_groups[key])
    return np.array([observed(raw, v, o, coeff[i], be, fit,
                              seed("bc-observed", name, _section, *key, ids[i]),
                              r, refit, fields.score)[1] for i in indices])


def _events(key, indices, k, r, name):
    raw, v, o, coeff, be, fit, fields = _group(key)
    contrasts = coeff[indices]
    gs = seed("bc-group", name, _section, *key)

    def event(u, active):
        return fields.rounds(raw, v, o, contrasts[active], be, fit, gs, k[active],
                             r, u, u+1, refit, fields.score)[0]
    return certain_hits(event, k, r)


def _complete(key, shallow, deep, target, cutoff):
    raw, values, outside, coeff, backend, fitted, fields = _group(key)
    return two_stage(raw, values, outside, coeff, list(_groups[key]), (_section, *key),
                     backend, fitted, refit, fields.score, shallow, deep, target, cutoff,
                     round_sampler=fields.rounds)


def _screen(key, shallow, deep, target, cutoff, block_size):
    indices = np.arange(len(_groups[key]))
    k = _cutoffs(key, indices, shallow[0], "screen")
    first = sample(len(indices), _events(key, indices, k, shallow[0], "screen"), shallow[1], target)
    promoted = np.array([i for i, row in enumerate(first) if row.p <= cutoff], dtype=int)
    deep_k = _cutoffs(key, promoted, deep[0], "deep")
    event = _events(key, promoted, deep_k, deep[0], "deep")
    # Finish short deep trajectories in the process that already holds the group.
    hits = np.zeros(len(promoted), dtype=int)
    prefix = []
    for u in range(min(block_size, deep[1])):
        active = np.flatnonzero(hits < target)
        if not len(active):
            break
        values = event(u, active)
        prefix.append(values)
        hits[active] += values
    return first, promoted, deep_k, prefix


def _block(key, indices, k, r, begin, end):
    event = _events(key, indices, k, r, "deep")
    active = np.arange(len(k))
    return np.asarray([event(u, active) for u in range(begin, end)], dtype=np.uint8)


def _deep_results(pool, key, promoted, k, prefix, deep, target, workers, block_size):
    # Consume in outer-index order. A retirement can change scalar vs. grouped
    # floating-point scoring, so invalidate all lookahead made for the old set.
    pending = deque()
    batch = ()
    start = next_start = 0
    members = None

    def event(u, active):
        nonlocal batch, start, next_start, members
        if u < len(prefix):
            return prefix[u]
        if not np.array_equal(active, members):
            for _, future in pending:
                future.cancel()
            pending.clear()
            members, next_start, batch = active.copy(), u, ()
        if not len(batch) or u >= start + len(batch):
            while len(pending) < workers and next_start < deep[1]:
                end = min(deep[1], next_start + block_size)
                future = pool.submit(_block, key, promoted[active], k[active],
                                     deep[0], next_start, end)
                pending.append((next_start, future))
                next_start = end
            start, future = pending.popleft()
            batch = future.result()
        return batch[u-start]

    try:
        return sample(len(promoted), event, deep[1], target)
    finally:
        for _, future in pending:
            future.cancel()


def calibrate_batch(section_path, section, groups, *, workers=1, large_pool_blas_threads=1,
                    block_size=128, shallow=(999, 1999), deep=(39999, 19999),
                    target=20, cutoff=.005, sampler="eigen", ultra=None, ultra_cutoff=.0001,
                    checkpoint_dir=None, backend="auto"):
    """Return ordered two-stage rows for {(receptor, region): {id: (ligand, sender)}}.

    CPU batches use the native kernels when available or the reference
    implementation on unsupported hosts. Set backend="native" to require
    acceleration, or backend="reference" to avoid native compilation.
    Workers load the same full-section NPZ. Positive hypothesis IDs must be
    unique across this section. block_size counts outer draws per work unit.
    """
    from . import _compile_kernels, _kernel_directory, optimized_session, _ReferenceSession
    from .compat import resolve_backend
    if not isinstance(section, str) or not section.strip():
        raise ValueError("Supply a nonempty section name")
    if any(not isinstance(budget, (tuple, list)) or len(budget) != 2 for budget in (shallow, deep)):
        raise ValueError("Supply an inner and an outer draw budget for each stage")
    sizes = (workers, large_pool_blas_threads, block_size, target, *shallow, *deep)
    if any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("Budgets, block size and thread/process counts must be positive integers")
    if target > min(shallow[1], deep[1]) or not 0 <= cutoff <= 1:
        raise ValueError("Invalid sequential calibration settings")
    ids = [i for hypotheses in groups.values() for i in hypotheses]
    if any(not h for h in groups.values()) or len(set(ids)) != len(ids):
        raise ValueError("Supply nonempty receiver groups and distinct section-wide hypothesis IDs")
    if checkpoint_dir is not None and sampler != "nngp64":
        raise ValueError("Checkpoints require nngp64")
    if ultra is not None and sampler != "nngp64":
        raise ValueError("Optional third stage is only supported by nngp64")
    backend = resolve_backend(backend, sampler)
    if not ids:
        return []
    # Schedule nearby work on the same receiver pool, then restore caller order.
    ordered_keys = sorted(groups, key=lambda key: key[1])
    if sampler == "nngp64":
        if large_pool_blas_threads != 1:
            raise ValueError("Use workers with nngp64 and leave large_pool_blas_threads=1")
        from threadpoolctl import threadpool_limits
        data = SpatialData.load(section_path)
        with optimized_session(sampler=sampler, workers=workers) as session, threadpool_limits(1):
            by_id = {row["id"]: row for key in ordered_keys for row in session.calibrate_group(
                data, section, *key, groups[key], block_size=block_size, shallow=shallow, deep=deep,
                target=target, cutoff=cutoff, ultra=ultra, ultra_cutoff=ultra_cutoff,
                checkpoint_dir=checkpoint_dir)}
            return [by_id[i] for i in ids]
    if workers == 1:
        data = SpatialData.load(section_path)
        with ExitStack() as stack:
            if backend == "reference":
                session = _ReferenceSession(sampler)
                stack.callback(session._release_geometry)
            else:
                session = stack.enter_context(optimized_session(sampler=sampler))
            by_id = {row["id"]: row for key in ordered_keys for row in session.calibrate_group(
                data, section, *key, groups[key], large_pool_blas_threads=large_pool_blas_threads,
                shallow=shallow, deep=deep, target=target, cutoff=cutoff)}
            return [by_id[i] for i in ids]
    # With enough independent groups, keep both stages on the worker holding
    # the fitted geometry. Split the final groups into blocks for the tail.
    bulk, tail = ordered_keys[:-workers], ordered_keys[-workers:]
    ctx = mp.get_context("spawn")
    ready = ctx.Event()
    # Set LUCENT_TASK_TRACE_DIR to record monotonic task intervals per process.
    trace_parent = os.environ.get("LUCENT_TASK_TRACE_DIR")
    pool_type = partial(_TracingPool, trace_parent=trace_parent) if trace_parent else ProcessPoolExecutor
    kernels = _kernel_directory() if backend == "native" else nullcontext()
    with kernels as directory, ThreadPoolExecutor(1) as compiler, pool_type(
            workers, mp_context=ctx, initializer=_initialize,
            initargs=(section_path, section, groups, large_pool_blas_threads, sampler, directory, ready)) as pool:
        # Overlap compilation in the parent with interpreter startup and section I/O.
        build = None
        if directory is None:
            ready.set()
        else:
            build = compiler.submit(_compile_kernels, directory, multiprocess=True)
        try:
            completed = [pool.submit(_complete, key, shallow, deep, target, cutoff) for key in bulk]
            tasks = {pool.submit(_screen, key, shallow, deep, target, cutoff, block_size): key
                     for key in tail}
            if build is not None:
                build.result()
        finally:
            ready.set()
        by_id = {}
        for task in as_completed(tasks):
            key = tasks[task]
            first, promoted, k, prefix = task.result()
            second = {}
            if len(promoted):
                results = _deep_results(pool, key, promoted, k, prefix, deep, target, workers, block_size)
                second = dict(zip(promoted, results, strict=True))
            for i, identity in enumerate(groups[key]):
                result = second.get(i)
                by_id[identity] = dict(id=identity, shallow=first[i], deep=result,
                                       family_input=result.p if result else 1.)
        for future in completed:
            for row in future.result():
                by_id[row["id"]] = row
    return [by_id[i] for i in ids]
