#!/usr/bin/env python3
"""Reproduce Fig. 3D AUROC point estimates and paired participant-cluster bootstrap CIs.

Inputs:
  02_window_state_risk_152.csv
  Item1_expected_locked_predictions.csv (optional independent cross-check)

The script does not refit prediction models. It bootstraps the locked held-out
prediction scores by sampling 66 participants with replacement and retaining
all prediction windows belonging to each sampled participant.
"""
from pathlib import Path
import argparse, json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source", default="02_window_state_risk_152.csv")
    ap.add_argument("--crosscheck", default="Item1_expected_locked_predictions.csv")
    ap.add_argument("--outdir", default="verified_output")
    ap.add_argument("--n-bootstrap", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=3486)
    args=ap.parse_args()
    out=Path(args.outdir); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(args.source)
    assert len(df)==152 and df["participant_id"].nunique()==66
    assert df["window_index"].nunique()==152
    assert not df.duplicated(["participant_id","sample_t1","sample_t2","sample_t3"]).any()
    assert np.array_equal(df["event_label"].astype(int).to_numpy(),
                          (df["score_t3"].to_numpy()>df["high_threshold"].to_numpy()).astype(int))
    assert np.allclose(df["linear"],df["score_t2"]+(df["score_t2"]-df["score_t1"]),atol=1e-12,rtol=0)
    if Path(args.crosscheck).exists():
        lock=pd.read_csv(args.crosscheck)
        m=df.merge(lock,on="window_index",suffixes=("_main","_lock"),validate="one_to_one")
        fields=["participant_id","sample_t1","sample_t2","sample_t3","time_t1","time_t2","time_t3",
                "dt12","dt23","score_t1","score_t2","score_t3","outer_fold","pred_HI",
                "persistence","linear","event_probability","event_label","high_threshold"]
        for c in fields:
            a,b=m[f"{c}_main"],m[f"{c}_lock"]
            if pd.api.types.is_numeric_dtype(a):
                assert np.allclose(a,b,atol=1e-12,rtol=0,equal_nan=True), c
            else:
                assert a.fillna("NA").astype(str).equals(b.fillna("NA").astype(str)), c
    y=df["event_label"].astype(int).to_numpy()
    score_cols={"History-based model":"event_probability",
                "Current-state persistence":"score_t2",
                "Equal-step continuation":"linear"}
    point={k:roc_auc_score(y,df[v]) for k,v in score_cols.items()}
    ids=sorted(df["participant_id"].unique())
    groups={pid:g.copy() for pid,g in df.groupby("participant_id",sort=False)}
    rng=np.random.default_rng(args.seed)
    draws=[]
    for rep in range(1,args.n_bootstrap+1):
        sampled=rng.choice(ids,size=len(ids),replace=True)
        boot=pd.concat([groups[pid] for pid in sampled],ignore_index=True)
        by=boot["event_label"].astype(int).to_numpy()
        a=[roc_auc_score(by,boot[c]) for c in ["event_probability","score_t2","linear"]]
        draws.append({"replicate":rep,"auroc_history":a[0],"auroc_current":a[1],
                      "auroc_equal_step":a[2],"delta_history_current":a[0]-a[1],
                      "delta_history_equal_step":a[0]-a[2],
                      "sampled_participant_ids":";".join(sampled.tolist())})
    b=pd.DataFrame(draws); b.to_csv(out/"bootstrap_draws.csv",index=False)
    rows=[]
    for name,est,col in [
        ("History-based model",point["History-based model"],"auroc_history"),
        ("Current-state persistence",point["Current-state persistence"],"auroc_current"),
        ("Equal-step continuation",point["Equal-step continuation"],"auroc_equal_step"),
        ("History-based model − Current-state persistence",point["History-based model"]-point["Current-state persistence"],"delta_history_current"),
        ("History-based model − Equal-step continuation",point["History-based model"]-point["Equal-step continuation"],"delta_history_equal_step")]:
        vals=b[col].to_numpy()
        rows.append({"metric":name,"estimate":est,"bootstrap_mean":vals.mean(),
                     "bootstrap_sd":vals.std(ddof=1),"ci_lower":np.quantile(vals,.025),
                     "ci_upper":np.quantile(vals,.975),"n_windows":len(df),
                     "n_participants":len(ids),"n_events":int(y.sum()),
                     "n_non_events":int((1-y).sum()),"valid_replicates":len(vals)})
    summary=pd.DataFrame(rows); summary.to_csv(out/"auroc_summary.csv",index=False)
    audit={"n_windows":len(df),"n_participants":len(ids),"n_events":int(y.sum()),
           "n_non_events":int((1-y).sum()),"bootstrap_replicates":args.n_bootstrap,
           "seed":args.seed,"method":"participant-cluster paired percentile bootstrap",
           "auroc":point,
           "paired_delta_history_current":{"estimate":point["History-based model"]-point["Current-state persistence"],
               "ci_lower":float(summary.iloc[3].ci_lower),"ci_upper":float(summary.iloc[3].ci_upper)},
           "paired_delta_history_equal_step":{"estimate":point["History-based model"]-point["Equal-step continuation"],
               "ci_lower":float(summary.iloc[4].ci_lower),"ci_upper":float(summary.iloc[4].ci_upper)}}
    (out/"validation.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
    print(json.dumps(audit,indent=2))
if __name__=="__main__": main()
