# Practical tutorial: from genetic inputs to a spatial report

This walkthrough runs one synthetic ligand–receptor hypothesis through the command-line interface. It then shows how to prepare your own spatial section. Run commands from the repository root in a Unix-like shell; Windows users can use WSL. The example is synthetic and its small simulation budgets are for testing the workflow only.

## 1. Install and create example inputs

Download or clone the repository, enter its root directory, then run:

```bash
python -m pip install .
lucent --help
python examples/synthetic.py --output outputs/example
```

The example generates `variants.tsv`, `genes.tsv`, `catalogue.tsv`, `section.npz`, `hypothesis.json`, `result.json`, `report_bundle.json` and an offline report under `outputs/example/`. The script also runs the Python API; the steps below repeat mapping, testing and reporting with the CLI so you can inspect their hand-offs.

## 2. Map qualified variants to channels

```bash
lucent map --variants outputs/example/variants.tsv \
  --genes outputs/example/genes.tsv \
  --catalogue outputs/example/catalogue.tsv \
  --output outputs/example/cli_provenance.json
```

The JSON contains `mapping_records`, deduplicated `channels`, and endpoint-level `genetic_links`. The example nominates `demo_channel`, connecting `DEMO_L` to `DEMO_R`. Inspect them with:

```bash
python -c "import json; p=json.load(open('outputs/example/cli_provenance.json')); print(json.dumps(p['channels'], indent=2)); print(json.dumps(p['genetic_links'], indent=2))"
```

For your data, GWAS harmonization, QC, LD reference matching and locus qualification must be completed upstream. The mapper accepts the qualifying genome-wide significant variants and the optional PIP values you supply; it does not perform fine-mapping or LD qualification. Gene and endpoint IDs, genome assembly and chromosome naming must agree across tables. See [input formats](inputs.md) for columns and mapping rules. An empty `channels` list warrants checking ID and chromosome conventions before proceeding.

## 3. Test one ordered spatial hypothesis

Inspect `outputs/example/hypothesis.json`. Its ligand and receptor match the nominated channel; `sender_label` and `receiver_label` specify the ordered tissue context. Then run:

```bash
lucent test --input outputs/example/section.npz \
  --config outputs/example/hypothesis.json \
  --output outputs/example/cli_result.json
```

Inspect `hypothesis.centered_score`, `hypothesis.n_edges`, and `calibration.evaluable`, `calibration.p` and `calibration.reason` where present:

```bash
python -c "import json; r=json.load(open('outputs/example/cli_result.json')); print(json.dumps(r, indent=2))"
```

`p` is the calibrated one-sided spatial association probability for this hypothesis, not a PIP. A non-evaluable result has a reason and no spatial p value. The example uses 39 inner and 49 outer draws; for real analyses choose budgets appropriate to the desired Monte Carlo resolution and computational resources (the defaults are 999 and 1,999). Keep a seed for reproducibility.

Use `test` for one ordered interface or a stratified sensitivity analysis. For every mapped channel and label pair, see [complete families](#6-calibrate-a-complete-section-family). For matched target scores, see [section tracking](#7-track-selected-interfaces-across-sections).

## 4. Connect the CLI outputs to a report

The report exporter accepts an assembled JSON bundle; it does not automatically combine a provenance file with test results. For this one-unit example, `examples/synthetic.py` has already prepared the sections and metadata in `report_bundle.json`. Save the following as `outputs/example/assemble_cli_bundle.py`, then run `python outputs/example/assemble_cli_bundle.py` from the repository root:

```python
import json
from pathlib import Path

root = Path('outputs/example')
bundle = json.loads((root / 'report_bundle.json').read_text(encoding='utf-8'))
provenance = json.loads((root / 'cli_provenance.json').read_text(encoding='utf-8'))
result = json.loads((root / 'cli_result.json').read_text(encoding='utf-8'))

# This demonstration has exactly one channel, one unit and one version.
channel = provenance['channels'][0]
unit = bundle['units'][0]
assert channel['channel_id'] == unit['channel_id']
assert (channel['ligand'], channel['receptor']) == (
    result['hypothesis']['ligand'], result['hypothesis']['receptor'])
assert (unit['sender_state'], unit['receiver_state']) == (
    result['hypothesis']['sender'], result['hypothesis']['receiver'])

cal = result['calibration']
unit['versions']['lucent'].update(
    score=cal['score'], p=cal['p'], q=None,
    status='complete' if cal['evaluable'] else 'not evaluable',
    evaluable=cal['evaluable'])
bundle['genetic_links'] = [
    {**link, 'gwas_p': link['p_value'],
     'pip_status': 'Provided PIP' if link.get('pip') is not None else 'Not provided',
     'build': 'synthetic'}
    for link in provenance['genetic_links']
    if link['channel_id'] == unit['channel_id']
]
(root / 'cli_bundle.json').write_text(json.dumps(bundle, indent=2) + '\n', encoding='utf-8')
```

Export and check the report:

```bash
lucent report --input outputs/example/cli_bundle.json --output outputs/example/cli_report
python -m lucent.report.verify outputs/example/cli_report
```

Open `outputs/example/cli_report/index.html`. The verification command checks the report bundle and output hashes; it does not rerun statistical inference or perform browser visual validation. The bundle's `donor_evidence` is empty in this example. For multiple sections, see [step 7](#7-track-selected-interfaces-across-sections).

For real data, create an explicit unit for each channel and ordered context, link genetic records to the correct channel and endpoint, and provide section coordinates, labels, edges and expression in the bundle. The assembly snippet above is specific to the single synthetic unit; it is not a general multi-sample report builder. See the `bundle` construction in [the example](../examples/synthetic.py) and the [bundle overview](inputs.md#reports) for the required structure.

## 5. Prepare a spatial section from your own data

Create a `section.npz` containing aligned arrays: raw integer `counts` (observations × genes), `genes`, `coordinates`, `labels`, and directed zero-based `sender`/`receiver` edge indices. Keep all QC-passed section observations, including zero counts, and build the graph before selecting a sender or receiver label. An annotated spot remains a spot; it should not automatically be interpreted as a single cell.

For example, if you already have aligned NumPy arrays in memory:

```python
import numpy as np
from lucent.spatial import directed_knn

# Supply counts, genes, coordinates and labels from your own prepared data.
# Row i of counts, coordinates and labels must describe the same observation;
# column j of counts must match genes[j]. Coordinates have shape (n, 2).
sender, receiver = directed_knn(coordinates, k=8)
np.savez_compressed('section.npz', counts=counts, genes=genes,
                    coordinates=coordinates, labels=labels,
                    sender=sender, receiver=receiver)
```

For an existing QC-passed H5AD file, install the optional H5AD reader. To reuse a previously constructed graph, supply `--graph`. `genes.txt` contains one requested gene identifier per line without a header. The graph NPZ contains `unit_ids` in H5AD observation order and `sender`/`receiver` directed edge indices (the historical names `sender_index`/`receiver_index` are also accepted):

```bash
python -m pip install '.[h5ad]'
lucent prepare-spatial --h5ad clean_section.h5ad --genes-file genes.txt \
  --graph whole_section_graph.npz --label-key cell_type \
  --coordinates-key spatial --output section.npz
```

When a saved graph is available, reuse it for exact edge membership and tie handling. Otherwise, build directed edges over one complete section. For example, select one section from a multi-section object and request all mapped endpoints.

```bash
python - <<'PY'
import json
from pathlib import Path
channels = json.loads(Path("provenance.json").read_text())["channels"]
genes = sorted({c[k] for c in channels for k in ("ligand", "receptor")})
Path("genes.txt").write_text("\n".join(genes) + "\n")
PY
lucent prepare-spatial --h5ad atlas.h5ad --section-key slide --section-id S1 \
  --genes-file genes.txt --label-key cell_type --k 8 --layer counts \
  --allow-missing-genes --output section.npz
```

Omit both section options only for a single-section H5AD. The default count matrix is X. Choose `--raw` for raw.X or `--layer` for a saved layer. Verify that it contains integer counts. Only selected measured columns are stored densely. By default a missing gene stops conversion. With the flag above, missing genes are recorded separately and their hypotheses remain in the family as `UNMEASURED_ENDPOINT`. A directly requested single `test` still requires both endpoints.

Depth defaults to the sum before endpoint selection. If the matrix has already lost features, use `--depth-key` with the original whole-assay totals. Also supply `--composition-key` for Visium stratification. See [input fields](inputs.md#spatial-input).

## 6. Calibrate a complete section family

The default CPU batch runs on Linux, macOS and Windows. Use `--backend reference` to bypass native compilation or `--backend native` to require [Linux acceleration](../README.md#parallel-section-batches). Check the selected backend in the results JSON. These small budgets exercise the example from steps 1 and 2 only.

```bash
echo '{"shallow":[19,19],"deep":[39,39],"target":3,"cutoff":1}' > quick.json
lucent prepare-batch --input outputs/example/section.npz --section demo \
  --provenance outputs/example/cli_provenance.json --settings quick.json --output plan
lucent batch --input outputs/example/section.npz --config plan/batch.json --output rows.json
lucent adjust --family plan/family.tsv --results rows.json --stage deep --output adjusted.tsv
```

Check the channel list, section, labels and budgets before calibration. The family contains every mapped channel times every ordered pair of observed labels, including equal labels. Only evaluable positive contrasts enter the batch. Missing and nonpositive hypotheses and unpromoted rows stay in the correction denominator with input 1. Blank stage p values indicate that the stage was not run. The adjustment checks the frozen family and expected positive results before computing BH and BY. Keep the original files. Edited or truncated families, unrelated results and legacy unpaired batches are rejected.

Omit `--settings` for the two-stage budgets (999, 1999) and (39999, 19999), a 20-hit stopping rule and screening cutoff 0.005. The older direct batch API defaults to 0.02. Preserve the settings and the recorded sampler alongside the result. For three stages, pass `--settings` with `{"ultra":[249999,99999],"ultra_cutoff":0.0001}` and use `--sampler nngp64` in `batch`. The public grouped third stage requires NNGP64. Published primary analyses used exact sampling. Newly generated IDs, graph ties and sampler choice can change Monte Carlo realizations.

| Required reporting choice | Input for eligible rows |
| --- | --- |
| `--stage deep` | Saved deep p for rows promoted at the configured screening cutoff |
| `--stage ultra` | Saved ultra p for rows reaching that stage |
| `--stage cad-combined` | Restrict to screening p ≤ 0.005. Substitute ultra p when deep p ≤ 0.0001, otherwise retain deep p |

CRC, AD and AMD used stage-specific adjustment. Earlier CAD runs advanced at 0.02 for additional calibration, but only rows at or below 0.005 entered the combined CAD rule. The additional UKB rows used 0.005 directly. Use a separate output path for each reporting rule.

## 7. Track selected interfaces across sections

For your own data, use the same section ID and file paths as in your full-family run. The optional [tracking script](../examples/track_sections.py) takes a complete adjusted table and an explicit list of positive source hypothesis IDs, one per line in `ids.txt`. Specify the source first in `samples.json`, then your targets. Paths are relative to this file. Aliases translate target labels to source labels one-to-one. Unlisted names match literally. Check the biological correspondence before using aliases.

```json
[
  {"section":"S1","donor":"D1","npz":"section.npz"},
  {"section":"S2","donor":"D2","npz":"second.npz","aliases":{"Mes":"Stroma"}},
  {"section":"S3","donor":"D2","npz":"third.npz"}
]
```

```bash
python examples/track_sections.py --adjusted adjusted.tsv --provenance provenance.json \
  --samples samples.json --ids ids.txt --output tracked
lucent report --input tracked/report_bundle.json --output tracked/report
```

The script carries over source genetic links, scores and the selected reporting stage. It scores the same hypotheses over each full target section without target calibration. `coverage.tsv` reports evaluable and positive counts per target section and the positive fraction among evaluable sections. For the positive source list, positive target scores indicate directional agreement. Missing labels and endpoints remain in the denominator. Sections can share a donor. These descriptive fractions do not establish independent-donor replication or target significance.
