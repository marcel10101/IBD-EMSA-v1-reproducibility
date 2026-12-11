# Reproducibility

Verify the candidate files with `sha256sum -c SHA256SUMS.txt` from the repository root. Install the analysis script's direct dependencies with `python -m pip install -r requirements.txt`. This list does not lock the full manuscript environment.

The Figure 3D check requires authorised locked window-level scores. See the locked-model directory for arguments and expected outputs. End-to-end reproduction requires additional upstream matrices, fold definitions, model-search diagnostics, and figure and table inputs. This candidate has not been validated end to end.

Use canonical HI for the pooled exploratory transition analysis. Keep the fold-specific HI values, thresholds, and held-out predictions tied to their outer folds. Use the source assay scale for faecal calprotectin (FC). Confirm the exact manuscript unit against the assay documentation before publication. The 150 and 250 cutoffs in archived filenames are insufficient to establish a unit.

AI assistance was used to draft the repository documentation and support the packaging audit. Any manuscript-level disclosure should reflect separately confirmed author practices.
