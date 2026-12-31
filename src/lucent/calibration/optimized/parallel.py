"""Bounded shared-memory scheduling of ordered NNGP64 calibration draws."""

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from queue import SimpleQueue
from threading import local
from time import perf_counter
import logging

import numpy as np

from .. import refit
from .checkpoint import Checkpoint
from .core import seed
from .sequential import sample
from .nngp import ORDER_SEED, NEIGHBORS, _factor_worker

log = logging.getLogger(__name__)


def _drain(pending):
    # Cancel the whole queue before waiting. Otherwise later jobs can start
    # while the first running job is finishing.
    started = [future for future in pending if not future.cancel()]
    for future in started:
        future.result()


def _ordered(pool, function, items, limit):
    """Bound live innovations and retire jobs in submission order."""
    pending = deque()
    try:
        for item in items:
            pending.append(pool.submit(function, item))
            if len(pending) >= limit:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        _drain(pending)


class _InnerTail:
    """Lend idle slots in this pool, only after the last outer submission."""

    def __init__(self, pool, state):
        self.pool = pool
        self.state = state
        self.helpers = 0

    def share(self, workers, outstanding):
        # Each outstanding outer future already owns (or still needs) one
        # worker. Reserve those first. No new outer jobs can enter this pool
        # until the current generator is drained, so this limit only grows.
        if outstanding:
            self.helpers = min(4, (workers - outstanding) // outstanding)

    def scores(self, fit, rng, n, contrast, remaining):
        owner = self.state.backend

        def project(eps):
            worker, field = self.state.backend, self.state.fields
            result = field._single(worker, fit, eps, contrast)
            field.release(eps, n)
            return result

        # The outer worker alone consumes its private RNG. Recheck the fair
        # share periodically and never materialize more than a few batches.
        for start in range(0, remaining, 4096):
            end = min(remaining, start + 4096)
            stream = (
                self.state.fields.draw(owner, fit, rng, n, min(64, end - i))
                for i in range(start, end, 64)
            )
            yield from _ordered(self.pool, project, stream, self.helpers)


def _outer_blocks(pool, function, items, workers, target, tail=None):
    """Submit ascending blocks and retire them in order.

    target is the remaining hit count for each active contrast. If even one
    reaches it among completed blocks, the first retirement must lie within
    the submitted prefix. Only ordered retirement determines the actual stop.
    """
    pending = {}
    ready = {}
    remaining = np.array(target, dtype=np.int64, ndmin=1)
    # A grouped suffix must be replayed when the active set changes. Bound
    # both running and buffered work, but keep the long single-contrast tail.
    ready_limit = workers if remaining.size > 1 else 32768
    enough = False
    cursor = 0
    completed = 0
    source = enumerate(items)
    exhausted = False
    try:
        while True:
            while (
                not exhausted
                and not enough
                and len(pending) < workers
                and len(ready) < ready_limit
            ):
                item = next(source, None)
                if item is None:
                    exhausted = True
                    break
                index, args = item
                pending[pool.submit(function, args)] = index
            if tail is not None and (exhausted or enough):
                tail.share(workers, len(pending))
            while cursor in ready:
                yield ready.pop(cursor)
                cursor += 1
            if not pending:
                if exhausted or enough:
                    break
                continue
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                result = future.result()
                remaining -= result[0] if len(result) == 1 else np.sum(result, axis=0)
                enough = np.any(remaining <= 0)
                completed += len(result)
                if completed % 1024 == 0:
                    log.info(
                        "Outer jobs finished %d, including pending prefix", completed
                    )
                ready[pending.pop(future)] = result
    finally:
        _drain(pending)


def run_group(
    session,
    group,
    ids,
    key,
    *,
    shallow=(999, 1999),
    deep=(39999, 19999),
    target=20,
    cutoff=0.005,
    ultra=None,
    ultra_cutoff=0.0001,
    block_size=128,
    checkpoint_dir=None,
):
    """Keep the original deep adjustment input even if an ultra stage is requested."""
    raw, values, outside, coeff, backend, fit, fields = group
    budgets = [shallow, deep] + ([] if ultra is None else [ultra])
    if (
        any(type(x) is not int or x < 1 for x in (target, block_size))
        or any(
            not isinstance(pair, (list, tuple))
            or len(pair) != 2
            or any(type(x) is not int or x < 1 for x in pair)
            or pair[1] < target
            for pair in budgets
        )
        or not (0 <= cutoff <= 1 and 0 <= ultra_cutoff <= 1)
    ):
        raise ValueError("Invalid NNGP64 calibration settings")

    workers = session.workers
    checkpoint = Checkpoint(
        checkpoint_dir,
        [
            key,
            ids,
            budgets,
            target,
            cutoff,
            ultra_cutoff,
            fit["shape"],
            ORDER_SEED,
            NEIGHBORS,
        ],
        [backend.geom.coordinates, backend.geom.pairs, raw, values, outside, coeff],
    )
    state = local()
    slots = SimpleQueue()

    def init():
        state.backend, state.fields = slots.get_nowait()
        _factor_worker.pool = pool

    def work():
        return (
            sum(b.generated for b, _ in states),
            sum(b.spatial for b, _ in states),
            sum(b.fits for b, _ in states),
        )

    def stage(indices, budget, name):
        r, b = budget
        gs = seed("bc-group", name, *key)
        before = work()
        start = perf_counter()
        y = refit.positive_ecdf(raw[:, None], values, outside)
        # Reserve one producer per stream and leave the other slots to
        # consume batches. There are no other jobs in this pool at this point.
        streams = len(indices)
        share = (2 <= streams <= 3 and workers >= 3 * streams
                 and len(raw) >= 8192 and fit["shape"] != 0 and r > 64)
        by_contrast = share or (workers > 1 and streams >= min(workers, 4))

        def observed(item):
            slot, i = item
            if share:
                per_stream, extra = divmod(workers - streams, streams)
                limit = per_stream + (slot < extra)
            else:
                limit = workers
            contrast = coeff[i]
            score = float(refit._score(contrast, y)[0])
            if score <= 1.0e-12:
                raise ValueError("Expected a positive contrast")
            rng = refit._rng(seed("bc-observed", name, *key, ids[i]), "observed_inner")

            def count(eps):
                draws = state.fields.score(
                    state.backend, fit, eps, values, outside, contrast
                )
                state.fields.release(eps, len(raw))
                return int(np.count_nonzero(draws >= score))

            obs_name = f"{name}-observed-{i}"
            old = checkpoint.load(obs_name)
            done = old.get("done", 0)
            total = old.get("hits", 0)
            prefix = done
            if old:
                rng.bit_generator.state = old["rng"]
            # Save only once this stream has consumed the entire chunk.
            while done < r:
                end = min(done + 4096, r)
                stream = (
                    fields.draw(backend, fit, rng, len(raw), min(64, end - t))
                    for t in range(done, end, 64)
                )
                if by_contrast and not share:
                    total += sum(map(count, stream))
                else:
                    total += sum(_ordered(pool, count, stream, limit))
                done = end
                checkpoint.save(
                    obs_name, done=done, hits=total, rng=rng.bit_generator.state
                )
                if r > 4096:
                    log.info("%s inner %d/%d in %.3fs", obs_name, done, r, perf_counter() - start)
            return total, score, prefix

        records = (
            _ordered(pool, observed, enumerate(indices), workers) if by_contrast
            else map(observed, enumerate(indices))
        )
        cutoffs, observed_scores, observed_prefixes = map(list, zip(*records))
        observed_s = perf_counter() - start
        log.info("%s observed %s in %.3fs", name, cutoffs, observed_s)
        k = np.array(cutoffs)
        contrasts = coeff[indices]
        trace = [[] for _ in indices]
        # Use one outer ID per grouped job, even for the final survivor:
        # a nearly complete contrast may need only one more hit.
        width = min(block_size, 4 if len(raw) >= 8192 else 16) if len(indices) == 1 else 1
        lend = workers >= 3 and len(raw) >= 8192 and r >= 4096
        tail = None

        def block(args):
            a, c, q = args
            worker, field = state.backend, state.fields
            out = []
            for u in range(a, min(a + width, b)):
                if np.all(q == r):
                    out.append([1] * len(q))
                else:
                    out.append(
                        field.rounds(
                            raw,
                            values,
                            outside,
                            c,
                            worker,
                            fit,
                            gs,
                            q,
                            r,
                            u,
                            u + 1,
                            refit,
                            field.score,
                            tail=tail,
                        )[0]
                    )
            return out

        # If a grouped contrast retires, replay any outstanding suffix with the
        # new active set. This preserves single-contrast vs grouped arithmetic.
        prefix = checkpoint.load(name)
        if prefix and prefix["cutoffs"] != cutoffs:
            raise ValueError("NNGP checkpoint cutoffs changed")
        skip = prefix.get("done", 0)
        prior_hits = [set(h) for h in prefix.get("trace", [])]
        previous = None
        batches = None
        chunk = ()
        offset = 0

        def event(u, active):
            nonlocal previous, batches, chunk, offset, tail
            if u < skip:
                replay = [int(u in prior_hits[j]) for j in active]
                for j, h in zip(active, replay, strict=True):
                    if h:
                        trace[j].append(u)
                return replay
            if previous is None or not np.array_equal(previous, active):
                if batches is not None:
                    batches.close()
                previous = active.copy()
                # Share read-only slices until the next retirement.
                c, q = contrasts[active], k[active]
                tasks = ((a, c, q) for a in range(u, b, width))
                if workers > 1:
                    # trace includes the accepted checkpoint prefix.
                    remaining = [target - len(trace[j]) for j in active]
                    # A new active set has a new reservation. close() above
                    # finishes all previous workers before this is replaced.
                    tail = _InnerTail(pool, state) if lend else None
                    batches = _outer_blocks(pool, block, tasks, workers, remaining, tail)
                else:
                    batches = _ordered(pool, block, tasks, 1)
                chunk = ()
            if not chunk or u - offset == len(chunk):
                chunk = next(batches)
                offset = u
            hit = chunk[u - offset]
            for j, h in zip(active, hit, strict=True):
                if h:
                    trace[j].append(u)
            if (u + 1) % 256 == 0:
                checkpoint.save(name, done=u + 1, trace=trace, cutoffs=cutoffs)
                log.info(
                    "%s outer %d/%d in %.3fs", name, u + 1, b, perf_counter() - start
                )
            return hit

        try:
            result = sample(len(indices), event, b, target)
        finally:
            if batches is not None:
                batches.close()
        checkpoint.save(
            name, done=max(item.draws for item in result), trace=trace, cutoffs=cutoffs
        )
        generated, spatial, fits = (a - z for a, z in zip(work(), before))
        totals = dict(
            generated=generated,
            spatial=spatial,
            refits=fits,
            observed_s=observed_s,
            elapsed_s=perf_counter() - start,
        )
        log.info("%s ended %s %s", name, result, totals)
        for j, i in enumerate(indices):
            rows[i][name if name != "screen" else "shallow"] = result[j]
            rows[i]["diagnostics"][name] = dict(
                score=observed_scores[j],
                reused_observed=observed_prefixes[j],
                reused_outer=min(skip, result[j].draws),
                observed_hits=cutoffs[j],
                hit_indices=trace[j],
                group_work=totals,
            )
        return result

    rows = [
        dict(
            id=i,
            deep=None,
            diagnostics=dict(
                receiver_n=len(raw),
                order_seed=ORDER_SEED,
                neighbors=min(NEIGHBORS, len(backend.nngp.xy) - 1),
                fraction=float(fit["fraction"]),
                range_multiplier=float(fit["range_multiplier"]),
            ),
        )
        for i in ids
    ]
    backend.nngp.prepare(backend.geom.model.shapes[fit["shape"]], parallel=True)
    with ExitStack() as stack:
        states = [(backend, fields)]
        for _ in range(workers - 1):
            states.append(
                stack.enter_context(
                    session._state(backend.geom, values, outside, len(ids))
                )
            )
        # Exactly one group shape per queue. A batch returns to the queue
        # only after its consumer finishes reading the innovations.
        noise_pool = SimpleQueue() if len(raw) >= 8192 else None
        for item in states:
            item[1].noise_pool = noise_pool
            slots.put(item)
        pool = stack.enter_context(ThreadPoolExecutor(workers, initializer=init))
        first = stage(list(range(len(ids))), shallow, "screen")
        promote = [i for i, x in enumerate(first) if x.p <= cutoff]
        if promote:
            stage(promote, deep, "deep")
        if ultra is not None:
            for row in rows:
                row["ultra"] = None
            selected = [i for i in promote if rows[i]["deep"].p <= ultra_cutoff]
            if selected:
                stage(selected, ultra, "ultra")
            for row in rows:
                row["ultra_family_input"] = row["ultra"].p if row["ultra"] else 1.0
    for row in rows:
        row["family_input"] = row["deep"].p if row["deep"] else 1.0
    return rows
