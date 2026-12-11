from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.genmod.cov_struct import Independence
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

BASE = Path(__file__).resolve().parent
RAW = BASE / "raw_data"
RES = BASE / "results"
FIG = BASE / "figures"
RES.mkdir(exist_ok=True)
FIG.mkdir(exist_ok=True)

shift = pd.read_csv(RAW / "EMSA_HI_within_subject_state_shift.csv")
hi = pd.read_csv(RAW / "EMSA_HI_axis_canonical_sample_scores.csv")
module = pd.read_csv(RAW / "EMSA_module_scores_wide_by_branch_module.csv")

# ---------------------------
# 1. Construct and validate the transition cohort
# ---------------------------
rank = {"HI_low_state": 0, "HI_intermediate_state": 1, "HI_high_state": 2}
a = shift["from_state"].map(rank)
b = shift["to_state"].map(rank)
shift["transition"] = np.select(
    [a.eq(b), b.gt(a), b.lt(a)],
    ["Maintenance", "Upgrade", "Downgrade"],
    default="Unclassified"
)
shift["diagnosis"] = shift["from_diagnosis_label"].astype(str)
shift["computed_delta_HI"] = shift["to_HI_score"] - shift["from_HI_score"]

if module["sample_id"].duplicated().any():
    raise ValueError("Duplicate sample_id in module score matrix; resolve before joining.")
module_idx = module.set_index("sample_id", drop=False)
meta_cols = {"sample_id", "participant_id", "diagnosis_label", "disease_group_binary"}
module_cols = [c for c in module.columns if c not in meta_cols]

# Exact endpoint joins; no fuzzy or participant/time-only matching.
from_ids = shift["from_sample_id"]
to_ids = shift["to_sample_id"]
shift["from_module_row_present"] = from_ids.isin(module_idx.index)
shift["to_module_row_present"] = to_ids.isin(module_idx.index)

# ---------------------------
# 2. Module coverage and dynamic interval dataset
# ---------------------------
coverage_rows = []
long_rows = []
for m in module_cols:
    base_score = from_ids.map(module_idx[m])
    follow_score = to_ids.map(module_idx[m])
    complete = base_score.notna() & follow_score.notna()
    delta = follow_score - base_score
    n_complete = int(complete.sum())
    n_participants = int(shift.loc[complete, "participant_id"].nunique())
    n_unique_delta = int(delta[complete].nunique()) if n_complete else 0
    delta_sd = float(delta[complete].std()) if n_complete > 1 else np.nan
    is_primary = m.startswith("MBX_metabolomics_branch__")
    if n_complete == 0:
        status = "No exact paired interval coverage"
    elif n_unique_delta <= 1 or (np.isfinite(delta_sd) and delta_sd < 1e-10):
        status = "Constant paired change; excluded from inference"
    elif n_complete < 50:
        status = "Below 50 paired intervals; descriptive only"
    elif is_primary:
        status = "Primary MBX module"
    else:
        status = "Secondary module eligible"
    coverage_rows.append({
        "module": m,
        "branch": m.split("__")[0],
        "domain": m.split("__")[-1],
        "sample_nonmissing_in_matrix": int(module[m].notna().sum()),
        "paired_intervals": n_complete,
        "paired_participants": n_participants,
        "unique_delta_values": n_unique_delta,
        "delta_sd": delta_sd,
        "status": status
    })
    if n_complete:
        valid_idx = np.flatnonzero(complete.to_numpy())
        for i in valid_idx:
            r = shift.iloc[i]
            bs = float(base_score.iloc[i])
            fs = float(follow_score.iloc[i])
            ds = fs - bs
            long_rows.append({
                "participant_id": r["participant_id"],
                "from_sample_id": r["from_sample_id"],
                "to_sample_id": r["to_sample_id"],
                "from_time": r["from_time"],
                "to_time": r["to_time"],
                "delta_time": r["delta_time"],
                "from_HI_score": r["from_HI_score"],
                "to_HI_score": r["to_HI_score"],
                "delta_HI_score": r["delta_HI_score"],
                "from_state": r["from_state"],
                "to_state": r["to_state"],
                "transition": r["transition"],
                "diagnosis": r["diagnosis"],
                "module": m,
                "branch": m.split("__")[0],
                "domain": m.split("__")[-1],
                "baseline_module_score": bs,
                "followup_module_score": fs,
                "delta_module_score": ds,
                "velocity_module_score_per_week": ds / float(r["delta_time"])
            })

coverage = pd.DataFrame(coverage_rows)
long = pd.DataFrame(long_rows)
primary_modules = [m for m in module_cols if m.startswith("MBX_metabolomics_branch__")]
secondary_modules = coverage.loc[
    coverage["status"].eq("Secondary module eligible"), "module"
].tolist()
included_modules = primary_modules + secondary_modules

long_included = long[long["module"].isin(included_modules)].copy()
long_included.to_csv(RES / "transition_module_long.csv", index=False)
coverage.to_csv(RES / "module_coverage_audit.csv", index=False)

# ---------------------------
# 3. Data quality audit
# ---------------------------
hi_exact = int(hi["sample_id"].isin(module_idx.index).sum())
quality = [
    ("transition_rows", len(shift), "226 adjacent-visit intervals expected from Step 51"),
    ("unique_transition_keys", int(shift[["participant_id","from_sample_id","to_sample_id"]].drop_duplicates().shape[0]), "Must equal transition_rows"),
    ("duplicate_transition_rows", int(shift.duplicated(["participant_id","from_sample_id","to_sample_id"]).sum()), "Must be zero"),
    ("participants_with_intervals", int(shift["participant_id"].nunique()), "Repeated intervals clustered by participant"),
    ("HI_canonical_samples", len(hi), "Canonical HI score table"),
    ("HI_samples_exactly_matched_to_module_matrix", hi_exact, "Exact sample_id match"),
    ("HI_sample_match_rate", hi_exact / len(hi) if len(hi) else np.nan, "Expected 100%"),
    ("missing_from_endpoint_in_module_matrix", int((~from_ids.isin(module_idx.index)).sum()), "Must be zero for primary MBX analysis"),
    ("missing_to_endpoint_in_module_matrix", int((~to_ids.isin(module_idx.index)).sum()), "Must be zero for primary MBX analysis"),
    ("max_abs_delta_HI_recalculation_error", float((shift["delta_HI_score"] - shift["computed_delta_HI"]).abs().max()), "Should be numerical zero"),
    ("diagnosis_mismatch_intervals", int((shift["from_diagnosis_label"] != shift["to_diagnosis_label"]).sum()), "Diagnosis is stable within interval"),
    ("min_interval_gap", float(shift["delta_time"].min()), "Time interval in source week units"),
    ("median_interval_gap", float(shift["delta_time"].median()), "Time interval in source week units"),
    ("max_interval_gap", float(shift["delta_time"].max()), "Time interval in source week units"),
    ("module_matrix_rows", len(module), "Source module score matrix"),
    ("module_matrix_unique_sample_ids", int(module["sample_id"].nunique()), "Must equal module_matrix_rows"),
    ("primary_MBX_modules", len(primary_modules), "Complete five-module primary set"),
    ("secondary_modules_eligible", len(secondary_modules), "At least 50 complete paired intervals and non-constant change"),
]
quality_df = pd.DataFrame(quality, columns=["check","value","interpretation"])
quality_df.to_csv(RES / "data_quality_audit.csv", index=False)

# Transition counts, participants overlap across groups.
transition_counts = (
    shift.groupby("transition", observed=False)
    .agg(intervals=("participant_id","size"),
         participants=("participant_id","nunique"),
         mean_gap=("delta_time","mean"),
         median_gap=("delta_time","median"),
         min_gap=("delta_time","min"),
         max_gap=("delta_time","max"))
    .reset_index()
)
transition_counts.to_csv(RES / "transition_group_counts.csv", index=False)
pd.crosstab(shift["from_state"], shift["to_state"]).to_csv(RES / "state_transition_matrix.csv")
pd.crosstab(shift["transition"], shift["diagnosis"]).to_csv(RES / "transition_by_diagnosis.csv")

# ---------------------------
# 4. GEE with participant-cluster robust standard errors
# ---------------------------
def fit_gee(d, outcome="delta_module_score"):
    d = d.copy()
    if d[outcome].nunique() <= 1:
        raise ValueError("Outcome has zero variance.")
    d["transition"] = pd.Categorical(
        d["transition"], categories=["Maintenance","Upgrade","Downgrade"]
    )
    d["from_state"] = pd.Categorical(
        d["from_state"], categories=["HI_low_state","HI_intermediate_state","HI_high_state"]
    )
    terms = [
        "C(transition, Treatment(reference='Maintenance'))",
        "baseline_module_score",
        "delta_time",
        "C(diagnosis)"
    ]
    if d["from_state"].nunique() > 1:
        terms.append("C(from_state)")
    formula = outcome + " ~ " + " + ".join(terms)
    model = smf.gee(
        formula, groups="participant_id", data=d,
        family=sm.families.Gaussian(), cov_struct=Independence()
    )
    result = model.fit(maxiter=100, cov_type="robust")
    return result

def summarize_model(d, outcome="delta_module_score"):
    result = fit_gee(d, outcome)
    names = list(result.params.index)
    up_name = "C(transition, Treatment(reference='Maintenance'))[T.Upgrade]"
    down_name = "C(transition, Treatment(reference='Maintenance'))[T.Downgrade]"
    ix_up, ix_down = names.index(up_name), names.index(down_name)
    R = np.zeros((2, len(names)))
    R[0, ix_up] = 1
    R[1, ix_down] = 1
    wald = result.wald_test(R, scalar=True)
    cov = np.asarray(result.cov_params())
    params = np.asarray(result.params)
    contrasts = {
        "Upgrade_vs_Maintenance": np.eye(len(names))[ix_up],
        "Downgrade_vs_Maintenance": np.eye(len(names))[ix_down],
        "Upgrade_vs_Downgrade": np.eye(len(names))[ix_up] - np.eye(len(names))[ix_down]
    }
    out = {
        "n_intervals": len(d),
        "n_participants": int(d["participant_id"].nunique()),
        "n_maintenance": int((d["transition"]=="Maintenance").sum()),
        "n_upgrade": int((d["transition"]=="Upgrade").sum()),
        "n_downgrade": int((d["transition"]=="Downgrade").sum()),
        "omnibus_chi2": float(wald.statistic),
        "omnibus_df": 2,
        "omnibus_p": float(wald.pvalue),
        "converged": bool(getattr(result, "converged", True))
    }
    for name, c in contrasts.items():
        est = float(c @ params)
        se = float(np.sqrt(c @ cov @ c))
        z = est / se if se > 0 else np.nan
        p = float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan
        out[name + "_estimate"] = est
        out[name + "_se"] = se
        out[name + "_ci_low"] = est - 1.96 * se
        out[name + "_ci_high"] = est + 1.96 * se
        out[name + "_p"] = p
    return out, result

def descriptive_rows(d, module_name):
    rows = []
    for group in ["Maintenance","Upgrade","Downgrade"]:
        x = d.loc[d["transition"]==group, "delta_module_score"].dropna()
        rows.append({
            "module": module_name,
            "group": group,
            "n_intervals": len(x),
            "n_participants": int(d.loc[d["transition"]==group, "participant_id"].nunique()),
            "mean_delta": float(x.mean()) if len(x) else np.nan,
            "sd_delta": float(x.std()) if len(x)>1 else np.nan,
            "median_delta": float(x.median()) if len(x) else np.nan,
            "q1": float(x.quantile(.25)) if len(x) else np.nan,
            "q3": float(x.quantile(.75)) if len(x) else np.nan,
            "positive_delta_pct": float((x>0).mean()*100) if len(x) else np.nan,
            "negative_delta_pct": float((x<0).mean()*100) if len(x) else np.nan
        })
    return rows

primary_results = []
primary_desc = []
for m in primary_modules:
    d = long_included[long_included["module"]==m].copy()
    out, model_result = summarize_model(d)
    out["module"] = m
    primary_results.append(out)
    primary_desc.extend(descriptive_rows(d,m))
primary = pd.DataFrame(primary_results)
primary["omnibus_q_BH"] = multipletests(primary["omnibus_p"], method="fdr_bh")[1]
pair_cols = ["Upgrade_vs_Maintenance","Downgrade_vs_Maintenance","Upgrade_vs_Downgrade"]
pair_p = np.concatenate([primary[f"{c}_p"].values for c in pair_cols])
pair_q = multipletests(pair_p, method="fdr_bh")[1]
for j,c in enumerate(pair_cols):
    primary[f"{c}_q_BH"] = pair_q[j*len(primary):(j+1)*len(primary)]
primary.to_csv(RES / "primary_MBX_GEE_results.csv", index=False)
primary_desc_df = pd.DataFrame(primary_desc)
primary_desc_df.to_csv(RES / "primary_MBX_group_descriptives.csv", index=False)

secondary_results = []
secondary_desc = []
for m in secondary_modules:
    d = long_included[long_included["module"]==m].copy()
    try:
        out, model_result = summarize_model(d)
        out["module"] = m
        secondary_results.append(out)
        secondary_desc.extend(descriptive_rows(d,m))
    except Exception as exc:
        secondary_results.append({"module":m,"error":str(exc)})
secondary = pd.DataFrame(secondary_results)
if "omnibus_p" in secondary:
    valid = secondary["omnibus_p"].notna()
    secondary.loc[valid,"omnibus_q_BH"] = multipletests(secondary.loc[valid,"omnibus_p"],method="fdr_bh")[1]
    # Correct the complete family of all secondary pairwise contrasts together.
    pair_ps = np.concatenate([secondary[f"{c}_p"].to_numpy(dtype=float) for c in pair_cols])
    pair_q = np.full(pair_ps.shape, np.nan, dtype=float)
    valid_pair = np.isfinite(pair_ps)
    pair_q[valid_pair] = multipletests(pair_ps[valid_pair], method="fdr_bh")[1]
    for j,c in enumerate(pair_cols):
        secondary[c+"_q_BH"] = pair_q[j*len(secondary):(j+1)*len(secondary)]
secondary.to_csv(RES / "secondary_multomics_GEE_results.csv", index=False)
pd.DataFrame(secondary_desc).to_csv(RES / "secondary_multomics_group_descriptives.csv", index=False)

# Independent ecological layers only: MGX and MTX, not the HI input layers MBX/MPX.
independent = secondary[secondary["module"].str.startswith(("MGX_","MTX_"))].copy()
valid = independent["omnibus_p"].notna()
if valid.any():
    independent.loc[valid,"omnibus_q_BH_MGX_MTX_only"] = multipletests(independent.loc[valid,"omnibus_p"],method="fdr_bh")[1]
independent.to_csv(RES / "independent_MGX_MTX_results.csv", index=False)

# ---------------------------
# 5. Sensitivity analyses for the five primary MBX modules
# ---------------------------
sensitivity_rows = []
for m in primary_modules:
    d0 = long_included[long_included["module"]==m].copy()
    sensitivity_specs = [
        ("Intermediate-origin only", d0["from_state"].eq("HI_intermediate_state"), "delta_module_score"),
        ("IBD only (CD + UC)", d0["diagnosis"].isin(["CD","UC"]), "delta_module_score"),
        ("Weekly velocity", pd.Series(True,index=d0.index), "velocity_module_score_per_week")
    ]
    for label, mask, outcome in sensitivity_specs:
        ds = d0.loc[mask].copy()
        try:
            out, _ = summarize_model(ds, outcome=outcome)
            out.update({"module":m,"sensitivity":label})
            sensitivity_rows.append(out)
        except Exception as exc:
            sensitivity_rows.append({"module":m,"sensitivity":label,"error":str(exc)})
sensitivity = pd.DataFrame(sensitivity_rows)
if "omnibus_p" in sensitivity:
    for label in sensitivity["sensitivity"].dropna().unique():
        ix = sensitivity["sensitivity"].eq(label) & sensitivity["omnibus_p"].notna()
        sensitivity.loc[ix,"omnibus_q_BH_within_sensitivity"] = multipletests(sensitivity.loc[ix,"omnibus_p"],method="fdr_bh")[1]
sensitivity.to_csv(RES / "primary_MBX_sensitivity_analyses.csv", index=False)

# ---------------------------
# 6. Figures
# ---------------------------
short_names = {
    "MBX_metabolomics_branch__SCFA_butyrate":"SCFA / butyrate",
    "MBX_metabolomics_branch__aromatic_amino_acid_indole":"Aromatic AA / indole",
    "MBX_metabolomics_branch__bile_acid":"Bile acid",
    "MBX_metabolomics_branch__mucin_carbohydrate":"Mucin / carbohydrate",
    "MBX_metabolomics_branch__oxidative_stress_lipid":"Oxidative lipid"
}
groups = ["Maintenance","Upgrade","Downgrade"]
rng = np.random.default_rng(20261202)

fig, axes = plt.subplots(1,5,figsize=(19,4.8),sharey=False)
for ax,m in zip(axes,primary_modules):
    d = long_included[long_included["module"]==m]
    vals = [d.loc[d["transition"]==g,"delta_module_score"].dropna().to_numpy() for g in groups]
    ax.boxplot(vals, tick_labels=["Maintain","Upgrade","Downgrade"], showfliers=False)
    for i,x in enumerate(vals, start=1):
        if len(x):
            jitter = rng.normal(i,0.055,size=len(x))
            ax.scatter(jitter,x,s=12,alpha=.45)
    ax.axhline(0,linestyle="--",linewidth=.8)
    ax.set_title(short_names.get(m,m.split("__")[-1]))
    ax.set_ylabel("Change in module score (t+1 − t)")
    ax.tick_params(axis="x",labelrotation=25)
fig.suptitle("Within-subject MBX module-score changes by HI-state transition",y=1.02)
fig.tight_layout()
fig.savefig(FIG/"Figure1_MBX_delta_by_transition.png",dpi=300,bbox_inches="tight")
plt.close(fig)

# Forest plot: adjusted GEE contrasts
fig, axes = plt.subplots(1,3,figsize=(16,5.2),sharey=True)
contrast_titles = [
    ("Upgrade_vs_Maintenance","Upgrade vs maintenance"),
    ("Downgrade_vs_Maintenance","Downgrade vs maintenance"),
    ("Upgrade_vs_Downgrade","Upgrade vs downgrade")
]
y = np.arange(len(primary_modules))
for ax,(key,title) in zip(axes,contrast_titles):
    est = primary.set_index("module")[key+"_estimate"].reindex(primary_modules).to_numpy()
    lo = primary.set_index("module")[key+"_ci_low"].reindex(primary_modules).to_numpy()
    hi = primary.set_index("module")[key+"_ci_high"].reindex(primary_modules).to_numpy()
    ax.errorbar(est,y,xerr=[est-lo,hi-est],fmt="o",capsize=3)
    ax.axvline(0,linestyle="--",linewidth=.8)
    ax.set_title(title)
    ax.set_xlabel("Adjusted difference in Δ module score\n(95% CI)")
    ax.set_yticks(y)
    ax.set_yticklabels([short_names.get(m,m.split("__")[-1]) for m in primary_modules])
    ax.invert_yaxis()
fig.suptitle("Participant-clustered GEE contrasts, adjusted for baseline score, baseline HI state, diagnosis and interval gap",y=1.02)
fig.tight_layout()
fig.savefig(FIG/"Figure2_MBX_adjusted_contrasts_forest.png",dpi=300,bbox_inches="tight")
plt.close(fig)

# Group mean-change heatmap (descriptive, not adjusted)
mean_pivot = primary_desc_df.pivot(index="group",columns="module",values="mean_delta").reindex(groups)
mean_pivot = mean_pivot.reindex(columns=primary_modules)
fig,ax=plt.subplots(figsize=(10,3.8))
im=ax.imshow(mean_pivot.to_numpy(),aspect="auto")
ax.set_xticks(np.arange(len(primary_modules)))
ax.set_xticklabels([short_names.get(m,m.split("__")[-1]) for m in primary_modules],rotation=25,ha="right")
ax.set_yticks(np.arange(len(groups)))
ax.set_yticklabels(groups)
for i in range(mean_pivot.shape[0]):
    for j in range(mean_pivot.shape[1]):
        ax.text(j,i,f"{mean_pivot.iloc[i,j]:.2f}",ha="center",va="center")
ax.set_title("Mean within-subject change in MBX module scores")
fig.colorbar(im,ax=ax,label="Mean Δ module score")
fig.tight_layout()
fig.savefig(FIG/"Figure3_MBX_group_mean_delta_heatmap.png",dpi=300,bbox_inches="tight")
plt.close(fig)

# Secondary independent ecological layers: top nominal findings, with FDR labels in table
if len(independent):
    top = independent.sort_values("omnibus_p").head(10).copy()
    top["short"] = top["module"].str.replace("_branch","",regex=False).str.replace("__"," | ",regex=False)
    fig,ax=plt.subplots(figsize=(10,5.5))
    yy=np.arange(len(top))
    ax.scatter(top["omnibus_p"],yy)
    ax.axvline(.05,linestyle="--",linewidth=.8)
    ax.set_xscale("log")
    ax.set_yticks(yy)
    ax.set_yticklabels(top["short"])
    ax.invert_yaxis()
    ax.set_xlabel("Nominal omnibus p value (log scale)")
    ax.set_title("Independent MGX/MTX modules: nominal transition-group signals")
    fig.tight_layout()
    fig.savefig(FIG/"Figure4_MGX_MTX_nominal_signals.png",dpi=300,bbox_inches="tight")
    plt.close(fig)

print("Analysis complete.")
print("Primary modules:", len(primary_modules))
print("Secondary modules:", len(secondary_modules))
print("Transition rows:", len(shift), "participants:", shift["participant_id"].nunique())