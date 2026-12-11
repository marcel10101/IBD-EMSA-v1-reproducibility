# Reproducibility

Verify the candidate files with `sha256sum -c SHA256SUMS.txt` from the repository root. Install the analysis scripts' direct dependencies with `python -m pip install -r requirements.txt`. Transitive packages and the historical manuscript environment are not locked.

The Figure 3D check requires authorised locked window-level scores. See the locked-model directory for arguments and expected outputs. End-to-end reproduction requires additional upstream matrices, fold definitions, model-search diagnostics, and figure and table inputs. This candidate has not been validated end to end.

Use canonical HI for the pooled exploratory transition analysis. Keep the fold-specific HI values, thresholds, and held-out predictions tied to their outer folds. Use the source assay scale for faecal calprotectin (FC). Confirm the exact manuscript unit against the assay documentation before publication. The 150 and 250 cutoffs in archived filenames are insufficient to establish a unit.

AI assistance was used to draft the repository documentation and support the packaging audit. Any manuscript-level disclosure should reflect separately confirmed author practices.

## Expanded candidate

The candidate includes all 13 archived analysis scripts and 18 unchanged archived aggregate tables. Run archived scripts in a separate private workspace so their generated files cannot overwrite the checked-in references. [Required inputs and access](INPUT_DATA.md) describes the file layout for each analysis. The pinned direct dependencies record the Python 3.12 environment used for this packaging and verification pass. The full manuscript pipeline remains unverified in this environment.

The external projection directory includes a new aggregate-only check of the locked cross-sectional scores. AI assistance also supported this packaging update, input documentation and implementation of the external AUROC check.


## Checks performed

The two transition GEE reruns reproduced the 90 compound and 191 microbial-feature rows, with numeric fields matching the archived tables at relative tolerance 1e-6 and absolute tolerance 1e-9. The complete December cross-lag chain reproduced the 80-row joint-FDR table. See the microbial-function directory for inputs, the correction groups and provenance. Other scripts were syntax-checked. The Figure 3D and external score checks recompute metrics from fixed predictions; refitting the underlying models is outside those checks.

## Final audit of remaining components

- October downstream replay. The deposited script completed using the deposited fold-specific branch scores and fold definitions, with 152 windows, 66 participants, 47 events and zero outer test participant overlap. Maximum absolute differences from the deposited locked predictions were 0.442 for predicted HI and 0.454 for event probability in the candidate environment. The deposited replay notes report smaller historical differences. Exact replay remains unresolved, and the branch models still require refitting from the upstream matrices.
- External analyses. The locked ST001000 cross-sectional score check returned AUROC 0.741834 for 220 participants. The archived Step 63 Levhar held-out table contains 67 windows from 44 participants and 20 positive windows. At the window level, its probabilities give AUROC 0.563830 and average precision 0.376359. These checks use fixed predictions. The complete external projection and flare model generation workflows remain unverified.
- Exploratory viromics. The private archive passed a ZIP integrity check and was inventoried. Its analytical outputs remain unverified, and data custodian clearance is pending.
- Clinical units. The archived clinical prediction figure legend labels the 150 and 250 cutoffs in µg/g. The matched input fields and analysis constants are unitless labels. The source assay unit and the final submission text and tables have not been reconciled. No values or thresholds were converted.
- AI assistance supported the audit, adaptation of script paths, validation and repository documentation. The manuscript disclosure requires author confirmation.
