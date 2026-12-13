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
from .nngp import ORDER_SEED, NEIGHBORS

log = logging.getLogger(__name__)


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
        for future in pending:
            if not future.cancel():
                future.result()


def _outer_blocks(pool, function, items, workers, target):
    """Keep single-contrast tail jobs busy even if an early ID is very slow.

    Submit ascending blocks. Completed hits, even out of order, provide an
    upper bound on the required prefix. After target hits no new block can
    affect that prefix. Only ordered retirement can determine the actual stop.
    """
    pending = {}
    ready = {}
    hits = cursor = 0
    completed = 0
    source = enumerate(items)
    exhausted = False
    try:
        while True:
            while (
                not exhausted
                and hits < target
                and len(pending) < workers
                and len(ready) < 32768
            ):
                item = next(source, None)
                if item is None:
                    exhausted = True
                    break
                index, args = item
                pending[pool.submit(function, args)] = index
            while cursor in ready:
                yield ready.pop(cursor)
                cursor += 1
            if not pending:
                if exhausted or hits >= target:
                    break
                continue
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                result = future.result()
                hits += sum(row[0] for row in result)
                completed += len(result)
                if completed % 1024 == 0:
                    log.info(
                        "Outer jobs finished %d, including pending prefix", completed
                    )
                ready[pending.pop(future)] = result
    finally:
        for future in pending:
            if not future.cancel():
                future.result()


def run_group(
    session,
    group,
    ids,
    key,
    *,
    shallow=(999, 1999),
    deep=(39999, 19999),
    target=20,
    cutoff=0.02,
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
        cutoffs = []
        observed_scores = []
        observed_prefixes = []
        for i in indices:
            contrast = coeff[i]
            score = float(refit._score(contrast, y)[0])
            if score <= 1.0e-12:
                raise ValueError("Expected a positive contrast")
            observed_scores.append(score)
            rng = refit._rng(seed("bc-observed", name, *key, ids[i]), "observed_inner")

            # Only the submitting thread consumes the observed RNG.
            def count(eps, contrast=contrast, score=score):
                draws = state.fields.score(
                    state.backend, fit, eps, values, outside, contrast
                )
                return int(np.count_nonzero(draws >= score))

            obs_name = f"{name}-observed-{i}"
            old = checkpoint.load(obs_name)
            done = old.get("done", 0)
            total = old.get("hits", 0)
            observed_prefixes.append(done)
            if old:
                rng.bit_generator.state = old["rng"]
            # Drain pending batches before saving the RNG at a chunk boundary.
            while done < r:
                end = min(done + 4096, r)
                stream = (
                    refit.innovations(backend, fit, rng, len(raw), min(64, end - t))
                    for t in range(done, end, 64)
                )
                total += sum(_ordered(pool, count, stream, workers))
                done = end
                checkpoint.save(
                    obs_name, done=done, hits=total, rng=rng.bit_generator.state
                )
                if r > 4096:
                    log.info(
                        "%s inner %d/%d in %.3fs", name, done, r, perf_counter() - start
                    )
            cutoffs.append(total)
        observed_s = perf_counter() - start
        log.info("%s observed %s in %.3fs", name, cutoffs, observed_s)
        k = np.array(cutoffs)
        contrasts = coeff[indices]
        trace = [[] for _ in indices]
        # Modest chunks limit speculative work for early stopping. Each outer ID
        # and its inner stream are independent of completion order.
        width = min(block_size, 4 if len(raw) >= 8192 else 16)

        def block(args):
            a, active = args
            c, q = contrasts[active], k[active]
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
            nonlocal previous, batches, chunk, offset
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
                tasks = ((a, previous) for a in range(u, b, width))
                # Buffer compact binary events to keep threads busy on long tails.
                window = workers * (8 if len(raw) >= 8192 and workers > 1 else 1)
                if len(indices) == 1 and workers > 1:
                    batches = _outer_blocks(pool, block, tasks, workers, target)
                else:
                    batches = _ordered(pool, block, tasks, window)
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
        for item in states:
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
