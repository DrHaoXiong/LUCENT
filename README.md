# LUCENT

[![bioRxiv](https://img.shields.io/badge/bioRxiv-2026.12.17.773848-b31b1b)](https://www.biorxiv.org/content/10.64898/2026.12.17.773848v1)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25603097.svg)](https://doi.org/10.5281/zenodo.25603097)

**Locus-traceable and Uncertainty-calibrated Cell–cell communication Evidence in Native Tissue**

LUCENT connects trait-associated loci to ligand–receptor channels and ordered tissue interfaces. It preserves genetic provenance, measures centered spatial coordination, and calibrates association evidence with a fitted count-and-spatial reference.

For large receiver pools, see [parallel NNGP64 sampling](#optional-parallel-nngp64-sampling-for-large-pools) and the [100,000-location benchmark](#scaling-check-with-100000-receiver-locations).

## Install

Release [v0.2.0](https://github.com/DrHaoXiong/LUCENT/releases/tag/v0.2.0) includes the [multi-sample workflow](docs/workflow.md) and R8 acceleration. The [original bioRxiv v1 archive](https://doi.org/10.5281/zenodo.25295626) preserves the earlier software snapshot.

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

### Start from annotated H5AD files

Put your qualified genetic inputs and QC-passed sections in a study directory.
With one independent donor per file, the following example uses a source named
`S1.h5ad`, cell labels in `obs["region"]` and raw counts in `layers["counts"]`.

```bash
python -m pip install '.[h5ad]'
lucent init --input study --out project --trait CAD --build GRCh37 \
  --source S1 --one-section-per-donor --label-key region --layer counts --k 8
lucent run project/project.toml --plan --out preview
lucent run project/project.toml --out results
```

Review the generated sample sheet before calibration. For a combined file,
use `--section-key sample` to build each graph within a single section.
If section and donor IDs differ, provide a sample sheet with the verified
relationships. See [input discovery and preflight](docs/workflow.md#initialize-a-project)
for naming conventions, raw layers, gene ID matching and saved graphs.

### Whole-section scan and matched targets

On Linux x86-64 or WSL2 with AVX2, GCC and OpenMP, `lucent run` reads a project
file and a section manifest. It generates the provenance ledger, enumerates the
full source family, runs grouped calibration, adjusts across the entire family
and tracks frozen candidates in independent target sections. It assembles and
checks the offline report automatically. Targets are optional.

Try a small project from the repository root. Its simulation budgets are for
software checks only.

```bash
python examples/workflow/make_inputs.py --out outputs/demo
lucent run outputs/demo/project.toml --plan --out outputs/plan
lucent run outputs/demo/project.toml --out outputs/study
```

Open `outputs/study/report/index.html`. See the [workflow guide](docs/workflow.md)
for prepared inputs, target matching, statistical denominators, sampler choices
and source reuse. The default source analysis uses screening and deep stages.
Use a new destination for each run.

### Individual hypotheses and custom analyses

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

## Reproducibility and archived data

The [Zenodo archive](https://doi.org/10.5281/zenodo.25603097) contains [the archived software](https://github.com/DrHaoXiong/LUCENT/tree/v0.2.0), selected GWAS and spatial inputs, the CAD tutorial and supplementary results. To restore split archives, download their numbered parts with `restore_archives.py` and `SHA256SUMS.txt` and run `python restore_archives.py` (Python 3.11 or later). See the archived README for source terms and verification instructions.

## Citation

For the method, please cite the [bioRxiv preprint](https://www.biorxiv.org/content/10.64898/2026.12.17.773848v1).

Xiong H, Lv Y, Wang X, Zhong L, Yang S, Yan J, Wu Z. Tracing genetic risk loci to spatially resolved ligand-receptor hypotheses. *bioRxiv* (2026). https://doi.org/10.64898/2026.12.17.773848

For the archived data and software, cite Xiong, H. (2026). LUCENT — Data and software for "Tracing genetic risk loci to spatially resolved ligand–receptor hypotheses". Zenodo. https://doi.org/10.5281/zenodo.25603097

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

CPU Cholesky uses a triangular matrix–vector product for a single field and
a triangular matrix–matrix product for a batch. When a single active
contrast had zero exceedances in the observed inner simulation, the first
exceedance in a refitted simulation settles that outer draw. The grouped
sampler can stop the inner batch there. Each outer draw and its inner
simulation have separate random streams. Shortening the inner batch
leaves the next draw's seed unchanged. BLAS kernels can differ in their last
floating-point bits, so record the code revision, sampler and thread settings
when replaying an analysis.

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

The grouped Python API and the `run` and `batch` commands build the four optimized RC1 kernels and routines on x86-64 Linux or WSL2. Install GCC with OpenMP and glibc development libraries on an AVX2-capable CPU. The single-hypothesis `test` command uses the fixed-budget reference implementation.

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

For CPU Cholesky, add `--sampler cpu-cholesky` to the batch command above.
The relevant size is the number of sites in a receiver pool. A dense
float64 factor for 20,000 distinct sites occupies about 3 GiB per spatial
range per worker, plus workspace. The sampler caches up to five ranges on
the standard grid. Allow for these copies when increasing the worker count.
The initial dense factorization still takes cubic time in the number of
distinct sites. Geometry preparation scans pairwise distances in blocks and
uses the original float64 distances and stable tie order to select pairs.

## Optional parallel NNGP64 sampling for large pools

Use `--sampler nngp64` with `lucent batch` on Linux x86-64 with AVX2
(including WSL2). This opt-in approximation changes how correlated latent
fields are drawn. Eigen remains the default. The single-hypothesis
`lucent test` and Tier 2 interfaces retain their existing samplers.

```bash
OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  lucent batch --input section.npz --config hypotheses.json --output rows.json \
    --sampler nngp64 --workers 8 --checkpoint-dir run-checkpoints
```

The Python entry points are `calibrate_batch(..., sampler="nngp64", workers=8)`
and `optimized_session(sampler="nngp64", workers=8)` in
`lucent.calibration.optimized`. The batch path uses shared-memory threads.
Keep the batch BLAS setting at one. Start with a few physical cores and
measure on your data. Each active worker needs its own innovation and
rank buffers. Setup, warm sampling and complete workflow time can differ
substantially.

The same batch JSON works with all samplers for two-stage calibration.
For a three-stage NNGP64 run, the following settings can be added alongside
`section` and `hypotheses`. Specify `cutoff` explicitly for this protocol.
The two-stage API default is 0.02.

```json
{
  "shallow": [999, 1999],
  "deep": [39999, 19999],
  "ultra": [249999, 99999],
  "target": 20,
  "cutoff": 0.005,
  "ultra_cutoff": 0.0001
}
```

See [NNGP64 implementation, reporting and restart guidance](docs/nngp64.md).

### Scaling check with 100,000 receiver locations

With [R8 (067b304)](https://github.com/DrHaoXiong/LUCENT/commit/067b3046b87b846149eb519eb659598dff97aa6d),
one cold-start NNGP64 query completed all three stages in **1 h 00 min 05 s**
with **4.23 GiB peak process RSS** on an Intel Core i9-10980XE using 16 CPU
threads under WSL2. The run generated 5,257,980 spatial fields and performed
60,942 outer refits. The fitted spatial fraction was 0.90.

| Stage | Outer draws | Spatial fields generated | Stage time (s) | p |
| --- | ---: | ---: | ---: | ---: |
| Screen | 1,999 | 34,047 | 28.23 | 0.004 |
| Deep | 19,999 | 456,069 | 351.54 | 0.0001 |
| Ultra | 99,999 | 4,767,864 | 3,188.58 | 0.00007 |

Total elapsed time was 3,605.41 s, including 37.06 s outside the three stages.
With the same inputs, simulation budgets and CPU affinity, the original run
took 17,585.59 s (4.88-fold speedup, one run per implementation). Scores,
outer hit indices, stopping counts and p values matched at every stage.

The benchmark pooled 50,000 distinct receiver locations from each of two
SEA-AD MTG MERFISH sections. All 126,493 cells contributed to pooled ranks.
Directed eight-neighbor graphs were built separately within each section,
with no cross-section edges. The SOX6 and RBFOX3 measurements served as a
computational probe. The pooled result has no cell-type-specific interpretation.

The cold run used a monotonic timer from script startup through result writing,
including input loading, native compilation, geometry preparation and checkpoint
writes. Data preparation and graph construction preceded timing. This is one
query on one machine. Whole-family runtime depends on receiver groups, spatial
fits and how many hypotheses advance. Ultra accounted for about 88% of this run.
