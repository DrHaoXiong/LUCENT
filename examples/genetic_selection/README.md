# Optional genetic selection

All values here are synthetic. Copy the header-only files in [templates](templates/) to enter **aligned results**. The four completed TSVs are examples, not native-output parsers. No upstream model is run. From this directory with LUCENT installed, run the following in Bash, using a fresh output directory.

```bash
mkdir demo
inputs=(--variants variants.tsv --genes genes.tsv --catalogue catalogue.tsv --build GRCh37)
lucent map "${inputs[@]}" --mapping-mode functional --evidence coloc.tsv \
  --min-score COLOC:PP.H4=0.8 --output demo/coloc.json
lucent map "${inputs[@]}" --mapping-mode intersection --evidence susie.tsv \
  --min-pip 0.9 --output demo/susie.json
lucent map "${inputs[@]}" --mapping-mode functional --evidence fusion.tsv \
  --max-score FUSION:TWAS.P=1e-6 --export-rule demo/fusion.rule.json --output demo/fusion.json
python filter_smr.py smr.tsv demo/accepted.tsv --smr-below 0.05 --heidi-above 0.05
lucent map "${inputs[@]}" --mapping-mode functional --evidence demo/accepted.tsv \
  --output demo/smr.json
```

Expected channels in order are A, A, B and A. The SuSiE intersection retains both witnesses for G1. The COLOC, FUSION and SMR examples leave the variant and PIP unset. To filter only by qualified variant PIP using positional gene assignments, use `lucent map "${inputs[@]}" --min-pip 0.9 --output demo/pip.json` without external evidence.

## Preparing real inputs

Use the same genome assembly, qualified locus IDs and gene IDs across inputs. Record actual dataset versions and the tested tissue or model. Retain native identifiers and extra columns for auditing. Align signals upstream. Never substitute a lead SNP for an unknown causal variant. Blank scores fail active numeric filters. Check probability ranges and remove missing-value sentinels before import. Example cutoffs are illustrative and should be specified before spatial testing.

| Template | What goes into score | Scope and precautions |
| --- | --- | --- |
| [COLOC](templates/coloc.tsv) | Shared-signal posterior PP.H4 | Identify the trait–QTL comparison and retain its signal ID. Shared association alone does not establish mediation. |
| [SuSiE](templates/susie.tsv) | Variant PIP | Supply a separately justified gene assignment and exact allele-aware ID. Copy PIP from the qualified variants table for this example. `--min-pip` reads that table exclusively. `--min-score SuSiE:PIP=0.9` instead reads the external score. Neither converts PIP into gene probability. |
| [FUSION](templates/fusion.tsv) | TWAS.P | Map the model to a gene and qualified locus upstream. Preserve signed TWAS.Z as metadata. Choose a threshold appropriate to the tested models. A model ID alone cannot establish signal identity. |
| [SMR](templates/smr.tsv) | Multiplicity-adjusted SMR P | Use the matching HEIDI.P on the same row. The helper excludes blank, NA and dot values and requires strict inequalities. Never relabel raw P as adjusted P. Passing HEIDI does not prove causation. |

Archive the original SMR table, filtering command and accepted table. Rule export hashes only inputs passed directly to map. Passing unfiltered SMR rows directly to map does not apply HEIDI. See [selection and replay](../../docs/map-selection.md).
