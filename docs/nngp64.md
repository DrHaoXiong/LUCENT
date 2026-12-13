# Parallel NNGP64 calibration

## Statistical contract

The sampler approximates the exponential spatial component by conditioning each
distinct site on up to 64 nearest **earlier** sites under a reproducible
permutation (NumPy default_rng, seed 7171). This ordering is internal to the
projection. The receiver graph, count fit and scores remain in input order.
Ties use predecessor index. Coincident locations share the spatial component.
Each observation keeps its own independent noise. An independent fit bypasses
the spatial projection. Nonpositive conditional variances raise an error.

This approximation can change tail probabilities and advancement decisions.
Assess the sensitivity to the sampler and Monte Carlo variation on representative
pools before adopting it. The full-predecessor special case recovers the target
covariance up to rounding. Larger pools may have long-range dependence that
the local approximation does not capture.

## Execution and costs

The native implementation uses float64 conditional solves. With n distinct
sites and m at most 64, each spatial range uses O(n m) factor storage and
O(n m³) local factorization work. A projection uses O(n m) work per field.
The code constructs exact directed predecessor sets with growing-prefix
trees. Tied or pathological geometries may require wider searches. The
fit still scans O(n²) pair distances, with bounded memory, to preserve the
original stable ranks. A parallel histogram locates candidate bins, then
selects the original distances and indices in condensed order. Very large
candidate sets fall back to the existing rank selector.

Groups are processed in receiver order. Workers share the current geometry,
predecessors and cached weights. Each worker owns its mutable fit, rank
and quadrature buffers. Native likelihood kernels run without nested OpenMP
in this mode. The coordinator generates observed innovations in their
original sequence. Outer random streams use the global draw index, independent
of worker assignment. Results retire in index order. At a change in the
active contrast set, pending computations for the previous set are discarded
or replayed with the remaining contrasts. Only the stopped prefix affects
the reported result. The block-size argument is an upper bound.

## Interpreting rows

- `shallow`, `deep` and optional `ultra` report hits, draws and the stopped
  probability. Gates use inclusive comparisons with the configured thresholds.
  The observed and outer score comparisons include ties.
- `family_input` always refers to deep. `adjust_family` applies to this field.
  With ultra enabled, `ultra_family_input` is a separate input. Adjust each
  stage over the entire predeclared family, including excluded and
  nonadvanced hypotheses at 1. Check that every required positive contrast
  has completed before adjustment. The batch result alone is not a family.
- `diagnostics` includes receiver count, fit, order seed, maximum neighbor
  count, observed score, observed inner hit count and zero-based outer hit
  indices. `group_work` is repeated for each contrast in the same stage and
  group. Count it once. It includes speculative computation, fits on outer
  draws, and actual generated fields including the spatial subset. Times
  are in seconds and exclude session setup, geometry and the initial fit.

## Restart

Use a dedicated `--checkpoint-dir` or Python `checkpoint_dir` for each run.
Store only trusted local checkpoints and avoid concurrent writers to the same
directory. Validated JSON snapshots retain the observed RNG state every 4096
draws and the ordered outer hit prefix every 256 draws and at stage end.
Keys incorporate the prepared arrays, contrast identities, model, budgets,
code and NumPy/SciPy versions. Keep the machine, compiler and numerical
environment fixed. Changing the number of workers is supported. A checksum
mismatch stops the run. Start in a new directory to recompute from scratch.

A restart rebuilds geometry and initial fits. Check `reused_observed` and
`reused_outer` per contrast. Physical work counters and elapsed times cover
only the current invocation. For a cold benchmark use a fresh directory
and time the entire command, including import, input verification, native
compilation, fit, sampling and output.
