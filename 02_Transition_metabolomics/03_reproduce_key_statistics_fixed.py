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
    d["transition"] = pd.Categorical(d["transition"],
        categories=["Maintenance", "Upgrade", "Downgrade"])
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
        out[label + "_ci_low"] = est - 1.96 * se
        out[label + "_ci_high"] = est + 1.96 * se
        out[label + "_p"] = p
    return out

def gee_cross_model(d):
    d = d.dropna().copy()
    d["transition"] = pd.Categorical(d["transition"],
        categories=["Maintenance", "Upgrade", "Downgrade"])
    d["diagnosis"] = pd.Categorical(d["diagnosis"])
    d["from_state"] = pd.Categorical(d["from_state"])
    formula = ("delta_microbe ~ delta_compound + baseline_microbe + baseline_compound"
               " + delta_time + C(diagnosis) + C(from_state) + C(transition)")
    fit = smf.gee(formula, groups="participant_id", data=d,
        family=sm.families.Gaussian(),
        cov_struct=sm.cov_struct.Independence()).fit(maxiter=100, cov_type="robust")
    beta = float(fit.params["delta_compound"])
    se = float(fit.bse["delta_compound"])
    return {"n_intervals": len(d), "n_participants": d.participant_id.nunique(),
            "beta": beta, "ci_low": beta - 1.96 * se, "ci_high": beta + 1.96 * se,
            "p": float(fit.pvalues["delta_compound"])}

def read_branch(prefix):
    abund = pd.read_csv(INP / f"{prefix}_selected_feature_abundance.csv").set_index("sample_id")
    meta = pd.read_csv(INP / f"{prefix}_sample_metadata.csv")
    ann = pd.read_csv(INP / f"{prefix}_unstratified_module_annotation.csv")
    ann = ann[ann.module_name.ne("pathobiont_inflammatory_potential")].copy()
    bridge = pd.read_csv(INP / f"{prefix}_unique_sample_bridge.csv")
    return abund, meta, ann, bridge

def interval_feature(abund, bridge, feature_id):
    rows = []
    for r in bridge.itertuples(index=False):
        x0 = float(abund.loc[r.from_branch_sample_id, feature_id])
        x1 = float(abund.loc[r.to_branch_sample_id, feature_id])
        b, f = np.log1p(max(x0, 0)), np.log1p(max(x1, 0))
        rows.append({
            "participant_id": r.participant_id, "from_sample_id": r.from_sample_id,
            "to_sample_id": r.to_sample_id, "from_state": r.from_state,
            "transition": r.transition, "diagnosis": r.diagnosis,
            "delta_time": r.delta_time, "baseline": b, "delta": f - b
        })
    return pd.DataFrame(rows)

# 1) MBX compound-level transition tests, QC CV <= 0.30
mbx = pd.read_csv(INP / "MBX_199_annotated_feature_abundance.csv").set_index("sample_id")
mbx_ann = pd.read_csv(INP / "MBX_FINAL_199_feature_annotation.csv")
mbx_bridge = pd.read_csv(INP / "MBX_unique_sample_bridge.csv")
low = mbx_ann[mbx_ann.pooled_qc_cv.le(0.30)].copy()
logx = np.log1p(mbx[low.feature_id.astype(str)].clip(lower=0))
mbx_z = (logx - logx.mean()) / logx.std(ddof=1)
compound_rows = []
for compound, g in low.groupby("compound_label"):
    score = mbx_z[g.feature_id.astype(str)].mean(axis=1)
    rows = []
    for r in mbx_bridge.itertuples(index=False):
        b, f = float(score.loc[r.from_branch_sample_id]), float(score.loc[r.to_branch_sample_id])
        rows.append({
            "participant_id": r.participant_id, "from_sample_id": r.from_sample_id,
            "to_sample_id": r.to_sample_id, "from_state": r.from_state,
            "transition": r.transition, "diagnosis": r.diagnosis,
            "delta_time": r.delta_time, "baseline": b, "delta": f - b
        })
    d = pd.DataFrame(rows)
    model = gee_group_model(d)
    compound_rows.append({"compound_label": compound, "n_features": len(g), **model})
compound_res = pd.DataFrame(compound_rows)
compound_res["omnibus_q_BH"] = multipletests(compound_res.omnibus_p, method="fdr_bh")[1]
compound_res["Upgrade_vs_Downgrade_q_BH"] = multipletests(
    compound_res.Upgrade_vs_Downgrade_p, method="fdr_bh")[1]
compound_res.to_csv(OUT / "MBX_compound_transition_GEE.csv", index=False)

# 2) Microbial unstratified module composite indices
branch_prefixes = ["MGX_pathway", "MGX_EC", "MTX_pathway", "MTX_EC"]
module_scores = {}
module_models = []
for prefix in branch_prefixes:
    abund, meta, ann, bridge = read_branch(prefix)
    endpoint_ids = pd.unique(pd.concat([bridge.from_branch_sample_id, bridge.to_branch_sample_id]))
    for module, g in ann.groupby("module_name"):
        cols = g.feature_id.astype(str).tolist()
        prev = (abund.loc[endpoint_ids, cols] > 0).mean(axis=0)
        cols = prev[prev >= 0.10].index.tolist()
        if not cols:
            continue
        logx = np.log1p(abund[cols].clip(lower=0))
        micro_z = (logx - logx.mean()) / logx.std(ddof=1)
        score = micro_z.mean(axis=1)
        module_scores[(prefix, module)] = score
        rows = []
        for r in bridge.itertuples(index=False):
            b, f = float(score.loc[r.from_branch_sample_id]), float(score.loc[r.to_branch_sample_id])
            rows.append({
                "participant_id": r.participant_id, "from_sample_id": r.from_sample_id,
                "to_sample_id": r.to_sample_id, "from_state": r.from_state,
                "transition": r.transition, "diagnosis": r.diagnosis,
                "delta_time": r.delta_time, "baseline": b, "delta": f - b
            })
        d = pd.DataFrame(rows)
        model = gee_group_model(d)
        module_models.append({"branch": prefix, "module_name": module,
                              "n_features": len(cols), **model})
pd.DataFrame(module_models).to_csv(OUT / "microbial_module_transition_GEE.csv", index=False)

# 3) Cross-omics association: low-QC MBX bile-acid compounds vs microbial SCFA modules
cross_rows = []
ba_low = low[low.module_name.eq("bile_acid")].copy()
for prefix in branch_prefixes:
    if (prefix, "SCFA_butyrate") not in module_scores:
        continue
    abund, meta, ann, bridge = read_branch(prefix)
    scfa_score = module_scores[(prefix, "SCFA_butyrate")]
    micro_rows = []
    for r in bridge.itertuples(index=False):
        micro_rows.append({
            "participant_id": r.participant_id, "from_sample_id": r.from_sample_id,
            "to_sample_id": r.to_sample_id, "from_state": r.from_state,
            "transition": r.transition, "diagnosis": r.diagnosis,
            "delta_time": r.delta_time,
            "baseline_microbe": float(scfa_score.loc[r.from_branch_sample_id]),
            "delta_microbe": float(scfa_score.loc[r.to_branch_sample_id] - scfa_score.loc[r.from_branch_sample_id])
        })
    micro_df = pd.DataFrame(micro_rows)
    for compound, g in ba_low.groupby("compound_label"):
        cols = g.feature_id.astype(str).tolist()
        score = mbx_z[cols].mean(axis=1)
        compound_rows = []
        for r in mbx_bridge.itertuples(index=False):
            b, f = float(score.loc[r.from_branch_sample_id]), float(score.loc[r.to_branch_sample_id])
            compound_rows.append({
                "participant_id": r.participant_id, "from_sample_id": r.from_sample_id,
                "to_sample_id": r.to_sample_id, "from_state": r.from_state,
                "transition": r.transition, "diagnosis": r.diagnosis,
                "delta_time": r.delta_time, "baseline_compound": b, "delta_compound": f - b
            })
        comp_df = pd.DataFrame(compound_rows)
        d = comp_df.merge(micro_df, on=[
            "participant_id", "from_sample_id", "to_sample_id", "from_state",
            "transition", "diagnosis", "delta_time"])
        model = gee_cross_model(d)
        cross_rows.append({"microbial_branch": prefix, "compound_label": compound, **model})
cross = pd.DataFrame(cross_rows)
cross["q_BH_global_220"] = multipletests(cross.p, method="fdr_bh")[1]
cross.to_csv(OUT / "BA_compound_to_microbial_SCFA_cross_omics_GEE.csv", index=False)

print("Recomputed compound models:", len(compound_res))
print("Recomputed microbial module models:", len(module_models))
print("Recomputed cross-omics associations:", len(cross))