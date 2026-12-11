# Reproducibility

Verify the candidate files with `sha256sum -c SHA256SUMS.txt` from the repository root. Install the analysis scripts' direct dependencies with `python -m pip install -r requirements.txt`. Transitive packages and the historical manuscript environment are not locked.

The Figure 3D check requires authorised locked window-level scores. See the locked-model directory for arguments and expected outputs. End-to-end reproduction requires additional upstream matrices, fold definitions, model-search diagnostics, and figure and table inputs. This candidate has not been validated end to end.

Use canonical HI for the pooled exploratory transition analysis. Keep the fold-specific HI values, thresholds, and held-out predictions tied to their outer folds. Use the source assay scale for faecal calprotectin (FC). Confirm the exact manuscript unit against the assay documentation before publication. The 150 and 250 cutoffs in archived filenames are insufficient to establish a unit.

AI assistance was used to draft the repository documentation and support the packaging audit. Any manuscript-level disclosure should reflect separately confirmed author practices.

## Expanded candidate

The candidate includes all 13 archived analysis scripts and 18 unchanged archived aggregate tables. Run archived scripts in a separate private workspace so their generated files cannot overwrite the checked-in references. [Required inputs and access](INPUT_DATA.md) describes the file layout for each analysis. The pinned direct dependencies record the Python 3.12 environment used for this packaging and verification pass. The full manuscript pipeline remains unverified in this environment.

The external projection directory includes a new aggregate-only check of the locked cross-sectional scores. AI assistance also supported this packaging update, input documentation and implementation of the external AUROC check.


## Checks performed

The two transition GEE reruns reproduced the 90 compound and 191 microbial-feature rows, with numeric fields matching the archived tables at relative tolerance 1e-6 and absolute tolerance 1e-9. The archived cross-lag script ran but produced 60 directional rows, whereas the archived joint-FDR table has 80. The original 80 rows are retained for provenance. The assembly and correction of that full test family remain to be reproduced. Other scripts were syntax-checked. The Figure 3D and external score checks recompute metrics from fixed predictions; refitting the underlying models is outside those checks.
