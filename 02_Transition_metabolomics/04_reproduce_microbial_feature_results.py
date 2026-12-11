from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

BASE = Path(__file__).resolve().parent
INP = BASE / "inputs"
OUT = BASE / "recomputed"
OUT.mkdir(exist_ok=True)

def gee_group_model(d):
    d = d.dropna().copy()
    d["transition"] = pd.Categorical(
        d["transition"], categories=["Maintenance", "Upgrade", "Downgrade"])
    d["diagnosis"] = pd.Categorical(d["diagnosis"])
    d["from_state"] = pd.Categorical(d["from_state"])
    formula = ("delta ~ C(transition, Treatment(reference='Maintenance'))"
               " + baseline + delta_time + C(diagnosis) + C(from_state)")
    fit = smf.gee(formula, groups="participant_id", data=d,
                  family=sm.families.Gaussian(),
                  cov_struct=sm.cov_struct.Independence()).fit(maxiter=100, cov_type="robust")
    names = list(fit.params.index)
    up = "C(transition, Treatment(reference='Maintenance'))[T.Upgrade]"
    down = "C(transition, Treatment(reference='Maintenance'))[T.Downgrade]"
    iu, idn = names.index(up), names.index(down)
    R = np.zeros((2, len(names)))
    R[0, iu], R[1, idn] = 1, 1
    wald = fit.wald_test(R, scalar=True)
    cov = np.asarray(fit.cov_params())
    pars = np.asarray(fit.params)
    out = {"n_intervals": len(d), "n_participants": d.participant_id.nunique(),
           "omnibus_chi2": float(wald.statistic), "omnibus_p": float(wald.pvalue)}
    for label, c in [
        ("Upgrade_vs_Maintenance", np.eye(len(names))[iu]),
        ("Downgrade_vs_Maintenance", np.eye(len(names))[idn]),
        ("Upgrade_vs_Downgrade", np.eye(len(names))[iu] - np.eye(len(names))[idn])
    ]:
        est = float(c @ pars)
        se = float(np.sqrt(c @ cov @ c))
        p = float(2 * norm.sf(abs(est / se))) if se > 0 else np.nan
        out[label + "_estimate"] = est
        out[label + "_se"] = se
        out[label + "_ci_low"] = est - 1.96 * se
        out[label + "_ci_high"] = est + 1.96 * se
        out[label + "_p"] = p
    return out

branches = [
    ("MGX_pathway", "MGX_pathway"),
    ("MGX_EC", "MGX_EC"),
    ("MTX_pathway", "MTX_pathway"),
    ("MTX_EC", "MTX_EC"),
]
rows = []
for prefix, _ in branches:
    abund = pd.read_csv(INP / f"{prefix}_selected_feature_abundance.csv").set_index("sample_id")
    bridge = pd.read_csv(INP / f"{prefix}_unique_sample_bridge.csv")
    ann = pd.read_csv(INP / f"{prefix}_unstratified_module_annotation.csv")
    ann = ann[ann.module_name.ne("pathobiont_inflammatory_potential")].copy()
    endpoint_ids = pd.unique(pd.concat([bridge.from_branch_sample_id, bridge.to_branch_sample_id]))
    for r in ann.itertuples(index=False):
        feature = str(r.feature_id)
        prevalence = float((abund.loc[endpoint_ids, feature] > 0).mean())
        if prevalence < 0.10:
            continue
        logx = np.log1p(abund[feature].clip(lower=0))
        z = (logx - logx.mean()) / logx.std(ddof=1)
        interval_rows = []
        for b in bridge.itertuples(index=False):
            base = float(logx.loc[b.from_branch_sample_id])
            follow = float(logx.loc[b.to_branch_sample_id])
            interval_rows.append({
                "participant_id": b.participant_id,
                "from_sample_id": b.from_sample_id,
                "to_sample_id": b.to_sample_id,
                "from_state": b.from_state,
                "transition": b.transition,
                "diagnosis": b.diagnosis,
                "delta_time": b.delta_time,
                "baseline": base,
                "delta": follow - base,
            })
        d = pd.DataFrame(interval_rows)
        model = gee_group_model(d)
        rows.append({
            "branch": prefix,
            "feature_id": feature,
            "module_name": r.module_name,
            "compound_label": np.nan,
            "annotation_source": r.annotation_source,
            "hmdb_id": getattr(r, "hmdb_id", np.nan),
            "matched_terms": r.matched_terms,
            "pooled_qc_cv": np.nan,
            "endpoint_prevalence": prevalence,
            "endpoint_nonzero_n": int((abund.loc[endpoint_ids, feature] > 0).sum()),
            "status": "tested",
            **model
        })

res = pd.DataFrame(rows)
res["omnibus_q_by_branch"] = np.nan
res["omnibus_q_by_branch_module"] = np.nan
res["Upgrade_vs_Downgrade_q_by_branch"] = np.nan
for branch in res.branch.unique():
    ix = res.branch.eq(branch)
    res.loc[ix, "omnibus_q_by_branch"] = multipletests(res.loc[ix, "omnibus_p"], method="fdr_bh")[1]
    res.loc[ix, "Upgrade_vs_Downgrade_q_by_branch"] = multipletests(
        res.loc[ix, "Upgrade_vs_Downgrade_p"], method="fdr_bh")[1]
    for module in res.loc[ix, "module_name"].unique():
        ixm = ix & res.module_name.eq(module)
        res.loc[ixm, "omnibus_q_by_branch_module"] = multipletests(
            res.loc[ixm, "omnibus_p"], method="fdr_bh")[1]
res["omnibus_q_global_microbial"] = multipletests(res.omnibus_p, method="fdr_bh")[1]
res["pair_q_global_microbial"] = multipletests(res.Upgrade_vs_Downgrade_p, method="fdr_bh")[1]
res.to_csv(OUT / "microbial_feature_transition_GEE_reconstructed.csv", index=False)
print("Microbial features tested:", len(res))
