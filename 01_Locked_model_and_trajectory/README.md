# Locked model and trajectory

The Figure 3D audit script computes AUROC estimates and paired participant-cluster bootstrap intervals from locked held-out scores. From this directory, run `python reproduce_auroc_bootstrap_20261210.py --source /path/to/authorised-windows.csv --crosscheck /path/to/authorised-locked-predictions.csv`. The cross-check is optional in the script. The generated draws contain coded participant identifiers and should be kept with the authorised inputs.

The October Zenodo archive contains the verified input at lockedpipeline/data/ordered_152_windows.csv within its top-level directory. Use this file with --source. The December staging copy has the same SHA-256 digest. The accompanying Figure 3D summary records the two paired AUROC differences.
