# From qualified variants to a multi-sample spatial report

`lucent run` analyses one source section and optionally tracks its nominated
interfaces in one or more independent target sections. Each donor contributes
one section. The command uses the common-marginal spatial reference. Use
[`lucent test`](stratified-reference.md) separately for stratified diagnostics.

## Try the complete workflow

Install the package from this checkout in Python 3.11 or later. Grouped
calibration requires x86-64 Linux or WSL2 with AVX2, GCC, OpenMP and glibc
development libraries. Run the example from the repository root.

```bash
python -m pip install .
python examples/workflow/make_inputs.py --out outputs/demo
lucent run outputs/demo/project.toml --plan --out outputs/preview
lucent run outputs/demo/project.toml --out outputs/study --workers 2
python -m lucent.report.verify outputs/study/report
```

Open `outputs/study/report/index.html`. Select a source candidate and open
**Donor evidence**. The first target has an explicitly renamed tissue label.
The second target lacks one of the source labels. Its missing contexts remain
in the tracking matrix. In **Source deep calibration**, open **Statistical
details** to inspect the source BH adjustment.

The example deliberately uses tiny simulation budgets and follows all eight
evaluable hypotheses, including four nonpositive controls. Never reuse these
budgets for research. The family contains 20 records, four of which require
simulation. The tracking matrix contains 16 rows, including six missing
contexts. The integrity verifier checks files and cross-references only.

## Initialize a project

Start with QC-passed sections, tissue or cell labels and qualified variants.
For H5AD install `python -m pip install '.[h5ad]'`. With one section per file
and independent donors, use the file stem as the source ID. The example
expects `S1.h5ad`, counts in `layers["counts"]`, labels in `obs["region"]`
and native coordinates in `obsm["spatial"]`.

```bash
lucent init --input study --out project --trait CAD --build GRCh37 \
  --source S1 --one-section-per-donor --label-key region --layer counts --k 8
lucent run project/project.toml --plan --out preview
lucent run project/project.toml --out results --workers 4
```

**Discovery.** Place the files below in the study directory. The project
directory must be new. Initialization writes references to the originals
and leaves the source files unchanged.

| Contents | Names |
|---|---|
| Qualified variants | `qualified_variants.tsv` or `variants.tsv` |
| Gene intervals | `genes.tsv` |
| Directed catalogue | `channels.tsv` or `catalogue.tsv` |
| Alternative to all three genetic tables | `provenance.json` |
| Spatial inputs | `*.h5ad` and section `*.npz` at the top level or directly inside `spatial/` |
| Optional saved graph | `<section_id>.graph.npz` beside the spatial input |
| Optional design tables | `samples.tsv`, `aliases.tsv` |

When both genetic input types exist, specify `--genetics tables` or
`--genetics provenance`. If the study already has a sample sheet, the
sheet controls discovery, roles, donors and section selections. Input
paths on that sheet are relative to the study directory. Initialization
rewrites them for the new project. Avoid role and split flags in this case.

You can also run `lucent init --input study --out project` without completing
all fields. Review `init.json` for discovered fields and unresolved items,
then fill in `project.toml` and `samples.tsv`. For a single section the
role defaults to source. With several sections, explicitly designate the
source. Supply real or pseudonymous donor IDs. Use `--one-section-per-donor`
only when the section IDs identify independent donors. The preflight
is the full input validation step.

### Multiple sections in one H5AD

For a combined file, pass `--section-key sample` if `obs["sample"]` uniquely
identifies physical sections. Each value becomes a section ID. To analyse
a subset, edit the generated sheet before running or supply a study sheet.
This example specifies two sections from one file.

```tsv
section_id	donor_id	role	spatial	section_key	section_value
S1	D1	source	combined.h5ad	sample	S1
S2	D2	target	combined.h5ad	sample	S2
```

Selections of the same input must use different values of one column.
Counts, labels, ranks and graphs are section-specific. LUCENT checks
common sample, donor and slide ID columns for mixed sections. Inspect
your own metadata for nonstandard identifiers. Use a single physical
section per row. The workflow currently supports one section per donor.

### Counts, gene IDs and graph choice

You can set defaults in `project.toml` and override them in identically
named sample columns. Nonempty row values take precedence.

```toml
[spatial]
layer = "raw.X"
label_key = "region_cluster"
coordinates_key = "spatial"
gene_key = "auto"
k = 8
```

- Confirm the raw count source explicitly with `X`, `raw.X` or the name
  of an expression layer. `raw.X` uses its own `raw.var` axis. Confirm that
  this matrix really stores counts. Integer-valued data alone cannot
  establish the correct preprocessing history. Selected entries must be
  finite, nonnegative and integer-valued. Dense, CSR and CSC inputs are
  read in blocks. The prepared endpoint matrix is dense.
- In auto mode the workflow compares exact endpoint IDs with `var_names`
  and standard identifier columns (`gene_id`, `gene_ids`, `gene_symbol`,
  `gene_symbols`, `symbol`, `ensembl_id`). It uses one column whose
  matches include all other matches at the same positions. For conflicts,
  choose `--gene-key` explicitly. Duplicate matched IDs are rejected.
  There is no case folding, version stripping or summing of duplicates.
  Missing endpoints remain unmeasured. Measured all-zero genes are
  retained and listed separately.
- A prepared NPZ keeps its existing edges. A separate graph in the
  `graph` column takes precedence over the global k. Graph observation IDs
  must match the selected section in order. For a graph-free NPZ include
  `counts`, `genes`, `coordinates` and `labels`. Add `unit_ids` when
  providing an external graph. Otherwise supply a positive k smaller than
  the section size for directed nearest neighbours, with self-edges excluded.
- Optional H5AD fields `anatomy_key`, `depth_key`, `composition_key`
  and `coordinates_um_key` carry aligned metadata into the prepared NPZ.
  They do not change the statistical reference.

### Inspect the plan before spending simulation time

The plan includes `sections` with feature coverage, absent IDs, measured
all-zero genes, label sizes, graph origin and directed edge counts. Compare
these with the assay panel. A zero overlap often indicates divergent gene
identifiers. Review warnings before interpreting an empty discovery set.
Converted sections are saved as `prepared/section_0000.npz`, and so on,
with their identities and checksums in `inputs.json`. A prepared input can
be used directly in a new sample sheet. Keep one copy of the raw input and
only populate output directories with data you can store locally.

`plan.json` also records available logical CPUs, Linux memory information
when readable, a single dense-matrix size for the largest eligible source
pool and largest possible target pool, free disk, output and cache paths,
AVX2, compiler and CuPy presence. These checks do not compile kernels or
probe a GPU, predict runtime, reserve resources or switch samplers.

## Write the configuration manually

A project needs the following files. All input paths, including paths in the
sample sheet, are relative to the project TOML directory unless absolute.
Use a fresh output directory for each command. Output paths are relative to
your working directory.

```toml
trait = "Coronary artery disease"
build = "GRCh37"
samples = "samples.tsv"

[genetics]
variants = "qualified_variants.tsv"
genes = "genes.tsv"
catalogue = "channels.tsv"
```

Use the [existing TSV input formats](inputs.md). The workflow starts from
your quality-controlled, LD-qualified variants and aligned gene coordinates.
Use `window_bp` in the genetics table to override the default 50,000 bp.
If you have already run [map](map-selection.md), replace the entire
`[genetics]` table with the following.

```toml
[genetics]
provenance = "provenance.json"
```

Multiple mapping records can support the same channel. The family counts
that channel once per ordered interface. Channel IDs and directed gene pairs
must be unique. Imported mappings must agree with the declared genome build
where specified. Full provenance is saved even when the report groups
several evidence records under a single mapping.

Provide a tab-separated sample sheet with a unique section ID and donor ID
per row. Use an H5AD or [spatial NPZ](inputs.md). The source row is required.
Omit target rows for a source-only report.

```tsv
section_id	donor_id	role	spatial
source_A	donor_A	source	source.npz
target_B	donor_B	target	target.npz
```

Optional sample columns `coordinates_unit` and `y_direction` control map
display. The defaults are `native` and `up`. Use `down` for image coordinates
with a top-left origin. Use truthful donor identifiers. The command rejects
duplicate IDs and byte-identical input files but cannot verify independence
from biological metadata.

Matching requires the same genes and ordered sender and receiver labels.
To rename a target label, add `aliases = "aliases.tsv"` at the **top level**
of the TOML before any table header. Supply only explicit one-to-one
equivalences. An alias cannot merge two receiver pools. Scoring uses original
target labels, counts, coordinates and edges. Maps use source terminology.

```tsv
section_id	target_label	source_label
target_B	Connective	Stroma
```

## Plan, scan and reuse a completed source

```bash
lucent run project.toml --plan --out plan
lucent run project.toml --until scan --out source_results --workers 4
lucent run project.toml --reuse-scan source_results --out results --workers 4
```

The plan computes scores and eligibility without simulation. Review
`plan.json` for family size, active receiver groups, target label gaps, the
size of one dense matrix, the minimum attainable deep p and the first BH
threshold. A single matrix is only a memory reference. Peak use depends on
backend, concurrent pools and work buffers.

Omit `--until` to run all stages. Use `--until track` to retain all numerical
tables without rendering the report. With `--reuse-scan`, the source family
is deterministically reconstructed and checked against the previous run.
Saved source simulations must match the implementation and versions,
source identity, file digest, genetic ledger, family and scan settings
(including workers). LUCENT verifies the staged results and recomputes
the full-family adjustment. You can add targets or change tracking settings.
Target calculations run again. Only a completed workflow with `complete.json`
is eligible. An interrupted scan cannot be resumed by this option.

## Analysis settings

Omit these blocks to accept the defaults shown here.

```toml
[scan]
sampler = "eigen"
workers = 1
large_pool_blas_threads = 1
block_size = 128
shallow = [999, 1999]
deep = [39999, 19999]
target = 20
cutoff = 0.02

[tracking]
selection = "screen_nominal"
mode = "calibrated"
sampler = "eigen"
budget = [999, 1999]
```

**Source.** Each pair of budgets gives inner draws and maximum outer draws.
The sequential hit target is 20. Screening p at or below the cutoff qualifies
a positive contrast for fresh deep simulation. The source supports `eigen`,
`cpu-cholesky`, `cuda-cholesky` and [`nngp64`](nngp64.md). NNGP64 is opt-in
and requires one BLAS thread per worker. The CLI worker override applies to
the source. The workflow uses two stages. It does not replay the publication's
section-specific ultra-deep rules or reproduce historical random keys.

**Targets.** Select `screen_nominal` for source sequential screening p < 0.05,
`deep_bh` for source deep BH q < 0.05, or `all_evaluable` for descriptive
tracking of every evaluable source record. The sequential screen is distinct
from a fixed-budget source analysis. Selection is frozen before target scoring.
`calibrated` runs the existing fixed-budget test on each positive target
contrast. Choose an exact target sampler from `eigen`, `cpu-cholesky` or
`cuda-cholesky`. Target sampling is independent of the source backend, even
with NNGP64 on the source. A dense target pool can be expensive. Choose
`mode = "scores"` for target scoring alone. This leaves all target p values
empty. Target p values, when present, are nominal and unadjusted.

## Interpret the output

| File | Interpretation |
|---|---|
| `inputs.json`, `provenance.json` | Software and file identities, resolved settings, original mappings and genetic links |
| `family.tsv`, `batch.json` | Complete ordered family and the eligible positive subset for grouped calibration |
| `stages.json`, `association.tsv` | Stage results, source scores, eligibility, reasons, screening p, deep p, correction input and BH/BY values |
| `nominations.json` | Source selection rule and fixed IDs |
| `tracking.tsv` | One row per candidate and target, including local labels, direction, score, p and seed when simulated |
| `consistency.tsv`, `candidates.tsv` | Summaries by target and by source candidate |
| `report/index.html`, `report/downloads/bundle.json` | Offline report and its complete input bundle |
| `verification.json`, `complete.json` | Report integrity check and completed-run manifest |

The family includes every channel times every ordered source-label pair,
including within-label pairs. An unmeasured endpoint, identical endpoint
genes, fewer than nine receivers, absent edges or degeneracy leave the
hypothesis unavailable. An evaluable score at or below 1e-12 has screening
p = 1. Only eligible positive contrasts enter simulation. Every record
without a deep test contributes 1 solely to the deep family adjustment.
A missing required result stops the run. No deep p is imputed for display.
The report shows BH q on deep-tested records. The association table retains
all adjustment inputs and outputs, including placeholders.

For each summary let N be the number nominated, E the number evaluable and
P the number with score above 1e-12. Coverage is E/N, positive yield is P/N
and the positive fraction among evaluable records is P/E. Scores with absolute
value at most 1e-12 count as zero. Concordance compares each nonzero source
direction with evaluable targets. The nominal fraction uses only rows with
a target p. Undefined ratios are blank. No independent-donor count is
inferred from repeated sections.

Reports contain location coordinates, labels, directed edges, donor identifiers
and transformed endpoint expression. Review data-sharing permissions before
distributing a report. For large datasets, `--until track` avoids constructing
the in-memory report bundle.
