# Microbial function

This analysis covers functional coordination, bile-acid and short-chain fatty-acid pathways, and longitudinal associations. Upstream feature matrices and species-level inputs require separate access and provenance checks. See [Data Availability](../DATA_AVAILABILITY.md).

## December cross-lag test family

Set EMSA_DATA_DIR to a private scratch root. Use EMSA_SHARED_FUNCTION_DIR for the directory containing 10_MBX_selected_metabolites_by_sample.csv and EMSA_SPECIES_OUTPUT_DIR for the directory containing 05_MGX_species_scores_by_sample.csv and 06_MTX_species_scores_by_sample.csv. See [source access](../DATA_AVAILABILITY.md). Run the following scripts in order.

1. `python run_crosslag_bascfa.py`
2. `python run_ba_substrate_product_crosslag.py`
3. `python finalize_crosslag_results.py`

The result is written below EMSA_DATA_DIR in BA_SCFA_crosslag_directionality_20261202. The first two scripts also write coded sample-level pairs. The finalizer retains 36 butyrate, propionate and succinate rows from the base run and adds 44 rows from the expanded bile-acid panel. Benjamini–Hochberg correction is applied separately by direction to available p-values (34 of 40 function-to-metabolite and 37 of 40 metabolite-to-function). Rows without a p-value retain missing q-values. The original 80-row CSV was preserved. The rerun reproduced all columns, with a maximum absolute difference of 6.72e-14 in the joint q-values.

The bile-acid script comes from the December 2 cross-lag analysis. Its original SHA-256 is d9db12d9cd3c8f7c3d5cdd14eb49f3c8a736f57aac13e3c51d7a0fb8d311e5c5. The root and input locations are configurable in this version. The finalizer retains the statistical assembly from finalize_crosslag_report.py (original SHA-256 30e5fb9e668002466c69515e08d628e54faf644f3e4d3eb5a084c1e9d54b7b89). Figure generation and internal report writing were omitted.
