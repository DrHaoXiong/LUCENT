# Stratified receiver reference

Add `"tier2": {"platform": "visium"}` or `"tier2": {"platform": "xenium"}` to the hypothesis JSON for `lucent test`. The top-level calibration reports regional coordination. Under `tier2.readouts`, `full` tests the full-interface score against stratum-specific count marginals and `within` centres ligand expression within ordered stratum pairs using the same reference. Each simulated field spans all receivers. Both the marginals and the shared residual spatial parameters are re-estimated at each outer refit.

- **Visium** uses `full` as its primary conditional readout. Install with `python -m pip install ".[visium]"` or select `".[h5ad,visium]"` for H5AD conversion. Pass `--composition-key` (nonnegative abundance matrix in H5AD obsm) and `--depth-key` (whole-assay raw count totals in obs) to `prepare-spatial`. Within each region the first three composition PCs and endpoint-excluded log depth define up to four clusters. Small regions and clusters with fewer than ten observations use fewer strata.
- **Xenium** uses `within` as its primary readout. Supply `--anatomy-key` (obs). For same-type interfaces, `within_own_ligand` additionally conditions on receiver-cell ligand detection. Each readout lists the complete receiver and incoming-edge counts by stratum.
- To obtain `tier2.distance.delta`, supply `--coordinates-um-key` (obsm, micrometres). Near and annular scores have the same receiver opportunities and, for Xenium, sender anatomy. The default annuli are 300–500 µm for Visium and 80–150 µm for Xenium. Override with `"annulus_um": [lower, upper]` inside `tier2` to suit the tissue. The difference describes spatial scale and can reflect local cell-state clustering as well as signalling.

Prepared NPZ inputs may instead carry row-aligned `composition`, `total_depth`, `anatomy` and `coordinates_um` arrays as applicable. Tier 2 uses the single-hypothesis refit budgets from `test`. The grouped two-stage `batch` command uses the common-marginal reference.

This command reports individual hypothesis p-values. Whole-section stratified BH adjustment requires a separate run over the registered family.
