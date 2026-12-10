# LUCENT

**Locus-traceable and Uncertainty-calibrated Cell–cell communication Evidence in Native Tissue**

LUCENT connects trait-associated loci to ligand–receptor channels and ordered tissue interfaces. It preserves genetic provenance, measures centered spatial coordination, and calibrates association evidence with a fitted count-and-spatial reference.

## Install

Python 3.11 or later:

```bash
python -m pip install .
lucent --help
```

`requirements-tested.txt` records the dependency versions used to verify the frozen numerical example.

## Run the example

```bash
python examples/synthetic.py --output outputs/example
```

Open `outputs/example/report/index.html` to explore the spatial map, association result and variant-to-endpoint links. The example generates its own synthetic inputs and uses small bootstrap budgets for a quick run.

The offline report combines the supplied tissue map and annotations, candidate channels, genetic provenance and cross-sample evidence. It uses a white background, Times New Roman and italic gene symbols.

The spatial toolbar exports **SVG**, **PDF** and **PNG**. SVG retains editable vectors. PDF opens a figure-only view: choose **Save as PDF**, select the browser's PDF destination and disable headers and footers. Exports retain the current zoom, channel, color mode and legends. Points, edges and text remain vectors; an optional tissue image retains its original raster representation.

## Use your data

1. Prepare GWAS variants that pass the chosen QC and locus/LD qualification rules, gene coordinates on the same assembly, and a direct ligand–receptor catalogue.
2. Construct the genetic ledger:

```bash
lucent map --variants qualified_variants.tsv --genes genes.tsv \
  --catalogue channels.tsv --output outputs/provenance.json
```

   See [locus selection and external functional evidence](docs/map-selection.md) to select your own loci, import signal-to-gene or variant-to-gene links, and export a reproducible nomination rule.

3. Supply whole-section counts, coordinates, annotations and directed neighbour edges. Calibrate an ordered hypothesis:

```bash
lucent test --input section.npz --config hypothesis.json --output outputs/result.json
```

4. Export an assembled evidence bundle as an offline interactive report:

```bash
lucent report --input report_bundle.json --output outputs/report
```

Follow the [practical tutorial](docs/tutorial.md) for an end-to-end example and spatial input preparation. See [input formats](docs/inputs.md) for the complete input requirements. The Python API exposes the same mapping and calibration routines.

For an annotated H5AD section and an existing whole-section graph, install `.[h5ad]` and use `lucent prepare-spatial` to create `section.npz`. Prepared NPZ inputs do not require this optional dependency.

For a selected interface, use the optional [stratified receiver reference](docs/stratified-reference.md) to assess coordination after accounting for measured tissue gradients.

## Statistical workflow

The coordination score subtracts the product of edge-weighted marginal means from the mean ligand–receptor product. Calibration holds the ligand field and spatial geometry fixed, fits the receiver count distribution and spatial dependence, and refits the reference in outer bootstrap fields. Expression ranks are calculated over the whole section, retaining zero counts and the complete receiver-label pool.

`inner_draws` and `outer_draws` are configurable; defaults are 999 and 1,999. Each result records its seed, score, calibrated probability and simulation counts. Optional fine-mapping PIPs remain annotations on the genetic ledger. Cross-sample evidence can be supplied to the report alongside the association results.

## Repository contents

- `src/lucent/calibration`: count reference, spatial covariance and refit calibration.
- `src/lucent/spatial.py`: full-section input and ordered hypothesis preparation.
- `src/lucent/provenance.py`: positional Core mapping and endpoint provenance.
- `src/lucent/report`: offline interactive report and downloadable tables.
- `examples`: small synthetic workflow.
- `tests`: numerical and data-contract regression checks.

Paper-specific benchmarks, figure scripts and research datasets belong to the accompanying reproducibility archive. This repository contains the reusable analysis software.

## Citation

The LUCENT manuscript is in preparation. A link and full citation for the preprint or published article will be added here when available. `CITATION.cff` currently uses a collective project name until the author list is available.

## License

LUCENT software is released under the [MIT License](LICENSE). Third-party inputs retain their own terms; see [THIRD_PARTY.md](THIRD_PARTY.md).

## Tests

```bash
python -m unittest discover -s tests -v
```

## Optional CPU and CUDA Cholesky sampling

Use `--sampler cpu-cholesky` with `lucent test` or `lucent batch` to sample
with SciPy on a CPU. The Python APIs below accept `sampler="cpu-cholesky"`.
Each worker caches one dense triangular factor per visited spatial range.
On large pools, the batch option `--large-pool-blas-threads` controls both
factorization and projection for this sampler. The Cholesky and eigen
samplers target the same covariance but produce different draws for a given
seed. Use the default `eigen` to replay results obtained with that sampler.

With a CUDA 12 runtime, cuBLAS, cuSOLVER and an NVIDIA GPU, install
`pip install '.[cuda12]'` and append `--sampler cuda-cholesky` to a
`lucent test` or `lucent batch` command. Start with `--workers 1` for a
single GPU. Each worker holds its own device factors. In Python, pass
`sampler="cuda-cholesky"` to `test_hypothesis`, `optimized_session` or
`calibrate_batch`.

The GPU factors the exponential spatial kernel once per visited range in a
receiver group and applies it to batches of independent normal draws in
float64. An independent site-level draw adds the fitted nugget variance.
Count fitting, scoring and stopping rules run on the CPU. The default CPU
eigensampler and CUDA sampler target the same covariance and use different
Monte Carlo realizations for the same seed. Record the sampler along with
the seed to reproduce a run.

## Grouped two-stage calibration

The optional Python API builds the four optimized RC1 kernels and routines on x86-64 Linux or WSL2. Install GCC with OpenMP and glibc development libraries on an AVX2-capable CPU. The standard CLI uses the fixed-budget reference implementation.

This example takes a whole-section NPZ in the [input format](docs/inputs.md). Replace the example names with positive hypotheses from your section. Open one session per worker and reuse it across receiver groups.

```python
from lucent.spatial import SpatialData
from lucent.calibration.optimized import optimized_session, adjust_family

data = SpatialData.load("section.npz")
with optimized_session() as session:
    rows = session.calibrate_group(
        data, section="section1", receptor="ITGB1", receiver_label="tumour",
        hypotheses={"h1": ("FN1", "stroma"), "h2": ("COL4A1", "stroma")},
        shallow=(999, 1999), deep=(39999, 19999), target=20, cutoff=0.02,
    )
```

Each budget gives the inner and maximum outer draws. Hypotheses sharing a receptor and receiving region reuse simulated fields and outer refits. The native kernels accelerate likelihood-grid evaluation, the 256-node check, discretization and positive-rank scoring. Each row records shallow and, on promotion, independently seeded deep tail counts, draws and sequential p-value. To compute BH and BY across a section, collect rows for every eligible positive hypothesis and call `adjust_family(full_family_ids, eligible_positive_ids, rows)` with the complete original family. Nonpromoted and ineligible entries contribute 1 to adjustment.

### Parallel section batches

Batch calibration schedules receptor groups by receiver label. Each worker
reuses the most recent pool's fitting pairs and spatial factors when the
section and ordered coordinates match. Each receptor keeps its own count
fit and bootstrap refits. Output follows the original hypothesis-group order.

On the same supported Linux platforms, `lucent batch` accepts a full-section NPZ and a JSON list of eligible positive hypotheses. Use the original section, labels, gene identifiers and hypothesis ID types to reproduce the corresponding grouped random streams.

```json
{
  "section": "section1",
  "hypotheses": [
    {"id": "h1", "ligand": "FN1", "receptor": "ITGB1", "sender_label": "stroma", "receiver_label": "tumour"},
    {"id": "h2", "ligand": "COL4A1", "receptor": "ITGB1", "sender_label": "stroma", "receiver_label": "tumour"}
  ],
  "shallow": [999, 1999], "deep": [39999, 19999], "target": 20, "cutoff": 0.02
}
```

```bash
OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  lucent batch --input section.npz --config hypotheses.json --output rows.json \
  --workers 8 --large-pool-blas-threads 1 --block-size 128
```

In a multiprocess batch the native kernels are compiled once and loaded by each worker. With more receiver groups than workers, the earlier groups run both stages on the worker holding their geometry. For the final groups (up to one group per worker), the worker runs screening and the first deep block, and the coordinator distributes the remaining deep draws in blocks. Stopping decisions use draw order. A larger block amortizes dispatch overhead but can compute more unused draws near a stopping boundary.

Each worker loads the section and keeps its current receiver group in memory. Choose the worker count for the available memory and physical cores. The example limits OpenMP integration to one thread per worker. Pools above 768 points use the requested BLAS projection budget. For a few concurrent large pools, benchmark a larger BLAS budget within the available cores. The batch defaults are one worker and one projection thread. The single-group Python interface also accepts `large_pool_blas_threads` and retains its default of eight for large pools.
