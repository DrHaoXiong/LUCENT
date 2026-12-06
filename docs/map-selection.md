# Selecting loci and functional evidence

`lucent map` accepts the same prepared variant, gene and Direct-channel tables as the positional workflow. Each variant must have passed upstream GWAS and LD qualification. Gene coordinates and external evidence must already be harmonized to the variant assembly. External genes are keyed by stable gene ID.

### Start from your loci

```bash
lucent map --variants variants.tsv --genes genes.tsv --catalogue catalogue.tsv \
  --loci-file my_loci.txt --build GRCh37 --export-rule loci.rule.json --output loci.json
```

Use one locus ID per line, or repeat `--locus ID`. `--region 19:8428000-8430000 --build GRCh37` selects whole loci containing a qualified input variant in that 1-based closed interval. `--variant rs116843064` selects mappings of that exact variant. An ambiguous rsID requires an allele-aware variant ID. Multiple locus, region and exact-variant requests form a union. With no selectors the scope is all qualified input loci. Positional fallback is determined on the complete locus before projecting to specific variants.

### Start from an evidence rule

```bash
lucent map --variants variants.tsv --genes genes.tsv --catalogue catalogue.tsv \
  --build GRCh37 --evidence functional.tsv --mapping-mode functional \
  --source GTEx --tissue AOR --export-rule artery.rule.json --output artery.json
```

Prepare a TSV with `locus_id`, `gene_id`, `build`, `source`, `version` and `metric`. Optional columns include `variant_id`, `tissue`, `score` and `signal_id`. Additional columns are retained with the original evidence. Use one row per supporting relationship. A variant-level assignment needs the exact qualified variant in the named locus. Leave the variant blank for credible-set-to-gene or signal-to-gene evidence and retain the native signal identifier. Use source-specific tissue names. Record missing scores as blank. Input alignment is the caller's responsibility.

`functional` retains accepted external links. `union` also retains all eligible Core links. Combine either with the locus selectors. Repeated sources or tissues are alternatives within their respective filter. To select on numerical support, use e.g. `--min-score coloc:PP.H4=0.8`; only rows matching a specified source and metric and reaching its cutoff are accepted. Higher scores must represent stronger evidence. Multiple such rules are alternatives. A separate `--min-pip 0.5` requires a qualifying PIP from the exact variant row, excluding missing PIPs and signal-only links. Use upstream qualified PIPs and document their fit coverage. A channel enters once whenever either endpoint qualifies; all accepted witnesses retain their endpoint roles.

### Export and replay

```bash
lucent map --variants variants.tsv --genes genes.tsv --catalogue catalogue.tsv \
  --evidence functional.tsv --rule artery.rule.json --output artery-replayed.json
```

The export contains resolved selectors and per-file SHA-256 hashes. Replaying checks content rather than machine-specific paths. Edited inputs require a new rule export. The result includes the original scope as `selected_loci` (including loci yielding zero channels), accepted mapping records, unique channels and endpoint-resolved evidence. Genetic nomination precedes spatial scoring. Freeze a prospective family before using spatial outcomes to interpret selection; downstream adjustment is performed on that defined family.
