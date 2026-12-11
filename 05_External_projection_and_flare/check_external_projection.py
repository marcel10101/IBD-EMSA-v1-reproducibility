"""Check the cross-sectional AUROC from authorised locked projection scores."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path, help="Locked external projection CSV")
    args = parser.parse_args()
    scores = pd.read_csv(args.scores)
    outcome = scores["disease_group_binary"]
    prediction = scores["EMSA_HI_external_primary_weighted_modules"]
    if (
        set(outcome) != {0, 1}
        or scores["participant_id"].isna().any()
        or not scores["participant_id"].is_unique
        or prediction.isna().any()
    ):
        parser.error("Expected one complete prediction per participant and both binary classes.")
    print(json.dumps({
        "participants": len(scores),
        "auroc": roc_auc_score(outcome, prediction),
    }, indent=2))


if __name__ == "__main__":
    main()
