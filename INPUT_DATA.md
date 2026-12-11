# Required inputs and access

[Data availability](DATA_AVAILABILITY.md) identifies the source studies and accessions. Download the public deposit files under their source terms. For derived participant-level extracts, joins, fold assignments, and any missing or controlled data, use the source study's access process and request the analysis-ready extract from the corresponding author or data custodian. An accession provides access to source assays. The exact derived windows, filters and joins may require the author's extract or upstream preparation code. [Input schemas](INPUT_SCHEMAS.tsv) describes the withheld archive CSVs without their data values.

## Locked model and trajectories

- Run the Figure 3D check using the exact October member documented in the [analysis directory](01_Locked_model_and_trajectory/README.md).
- For `reproduce_item22.py`, place the five CSVs named below in `01_source_data/` alongside a scratch copy of the script. Supply the canonical sample scores, stratified sample-score table, within-subject visit scores, locked cross-validated prediction table, and canonical transitions. The October archive has an `EMSA_HI_multilevel_delta_prediction_cv_predictions.csv` member under `Fig3C/audit/`. Confirm its schema and provenance for this December analysis before using it.
  - `EMSA_HI_axis_sample_scores_with_metadata_and_strata.csv`
  - `EMSA_HI_axis_canonical_sample_scores.csv`
  - `EMSA_within_subject_visit_level_scores.csv`
  - `EMSA_HI_multilevel_delta_prediction_cv_predictions.csv`
  - `EMSA_HI_within_subject_state_shift.csv`

## Transition metabolomics

- `02_analysis.py` reads `raw_data/EMSA_HI_within_subject_state_shift.csv`, `raw_data/EMSA_HI_axis_canonical_sample_scores.csv` and `raw_data/EMSA_module_scores_wide_by_branch_module.csv`. The last file is byte-identical to the October member under `fig4/Fig4C/source/`.
- `03_reproduce_key_statistics_fixed.py` and `04_reproduce_microbial_feature_results.py` read `inputs/` under the script directory. Supply the matching abundance, annotation, metadata and bridge files for each branch that the script loads. Preserve the assay feature IDs, author feature mapping, sample keys and exact interval filters. The MBX metadata is byte-identical to October's `lockedpipeline/data/MBX_546_metadata.csv`.
- `analyze.py` also requires the canonical transitions in `inputs/`. Run it before `supplement.py`, which uses its interval audit and fold assignments. Run in a private scratch copy because prediction and fold outputs contain coded IDs.

## Microbial function

Use the archived versions of the source matrices and mappings. The species and taxon-adjustment scripts read aligned `<branch>_X.npz`, `<branch>_metadata.csv`, and `<branch>_features.csv` files under `EMSA_DATA_DIR`. Matrix rows and columns must follow the metadata and feature order exactly. Use only trusted, authorised NPZ inputs. The species script also reads the species crosswalk and selected MBX scores under `EMSA_SHARED_FUNCTION_DIR`, plus `EMSA_optimized_high_information_fusion_sample_scores.csv` under `EMSA_DATA_DIR`. Taxon adjustments and cross-lag analysis use the per-sample MGX/MTX species scores under `EMSA_SPECIES_OUTPUT_DIR`. The taxon-adjustment script also needs the selected MBX and HI inputs. Run in a private workspace because these scripts generate sample-level files and some package their output into ZIPs.

## Clinical alignment

Stage the three scripts at `<scratch>/scripts/clinical/` and their source files in `<scratch>/data/source/`. Outputs are written under `<scratch>/data/analysis/`. Obtain `01_visit_database_308.csv`, `02_window_state_risk_152.csv`, `Item1_expected_locked_predictions.csv`, and for the module script `Item1_EMSA_module_scores_wide_by_branch_module.csv`. The archived matched visit and window tables are analytic outputs. Verify the input schema before making any filename substitution. Use the October locked prediction table where the byte identity is documented. Keep fold-specific scores and thresholds paired to their held-out folds. Confirm the FC unit against the source assay and the manuscript before interpreting the 150 and 250 cutoffs.

## External projection and flare

The external AUROC check requires the locked cross-sectional projection table with one row per participant. The October archive contains `fig2/Fig2G/data/source_step61_external_MBX_projected_HI_scores.csv` and the accompanying performance table. Use the December-authorised extract for the December result and verify cohort and score definitions when using the October files. For the Levhar analysis, request the exact visit-order, future-flare definition, sample-type filter, locked projection scores and held-out predictions. The December staging archive contains analytical tables but no original Step 61 or Step 63 analysis script.

## Key fields

| Field or family | Meaning and required handling |
| --- | --- |
| `participant_id` | Coded person key. Use for grouped splits, pairing and clustered inference. |
| `sample_id`, `sample_t*`, `from_sample_id`, `to_sample_id` | Coded assay or visit keys. Keep original join conventions and window ordering. |
| `from_branch_sample_id`, `to_branch_sample_id` | Assay-specific endpoints paired to the transition table. Preserve missing joins. |
| `time_t*`, `week_num`, `dt12`, `dt23` | Visit positions and elapsed gaps. Use the archived time scale and verify ordering. |
| `from_state`, `to_state`, `transition` | Canonical longitudinal state and transition labels for the exploratory transition models. |
| `score_t*`, `outer_fold`, `high_threshold`, `event_label` | Held-out scores and thresholds in locked prediction tables. Keep the corresponding fold and event definition. |
| `FC`, `FC_t*`, `hbi`, `sccai` | Recorded faecal calprotectin and clinical activity index values. Preserve assay units, visit pairing and missingness. |
| `feature_id`, `module_name`, `compound_label` | Stable assay identifier, analytic module and harmonised compound label. Preserve original annotation versions. |
| `disease_group_binary`, `future_flare` | Distinct endpoint fields for cross-sectional disease grouping and longitudinal flare. Use the cohort-specific definition. |
