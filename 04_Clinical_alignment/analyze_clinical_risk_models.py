from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'data' / 'source'
RES = ROOT / 'data' / 'analysis' / 'results'
RES.mkdir(parents=True, exist_ok=True)

PRIMARY_FC_CUTOFF = 150.0
SENSITIVITY_FC_CUTOFF = 250.0
N_SPLITS = 5
RANDOM_STATE = 20261128
N_BOOT = 800
C_FIXED = 1.0

MODELS = {
    'M0': ['logFC_t2', 'is_UC'],
    'M1': ['logFC_t1', 'logFC_t2', 'dt12', 'dt23', 'is_UC'],
    'M2': ['logFC_t1', 'logFC_t2', 'dt12', 'dt23', 'is_UC', 'symptom_z'],
    'M3': ['logFC_t1', 'logFC_t2', 'dt12', 'dt23', 'is_UC', 'symptom_z', 'HI_t2'],
    'M4': ['logFC_t1', 'logFC_t2', 'dt12', 'dt23', 'is_UC', 'symptom_z', 'HI_t2', 'delta_HI12'],
}
MODEL_LABELS = {
    'M0': 'Current FC + diagnosis',
    'M1': 'FC history + intervals',
    'M2': 'M1 + current symptom score',
    'M3': 'M2 + current HI',
    'M4': 'M3 + ΔHI',
}
PAIRWISE = [('M1','M0'), ('M2','M1'), ('M3','M2'), ('M4','M3')]


def wilson_ci(s, n, alpha=0.05):
    from scipy.stats import norm
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf(1-alpha/2)
    p = s/n
    den = 1 + z*z/n
    center = (p + z*z/(2*n))/den
    half = z*np.sqrt((p*(1-p) + z*z/(4*n))/n)/den
    return center-half, center+half


def make_base_data():
    w = pd.read_csv(SRC / '02_window_state_risk_152.csv')
    d = w[w['diagnosis'].isin(['CD','UC']) & w[['FC_t2','FC_t3']].notna().all(axis=1)].copy()
    # Disease-specific symptom scale, retained on its native scale before fold-wise standardization.
    d['symptom_t2_raw'] = np.where(d['diagnosis'].eq('CD'), d['hbi_t2'], d['sccai_t2'])
    d['symptom_t3_raw'] = np.where(d['diagnosis'].eq('CD'), d['hbi_t3'], d['sccai_t3'])
    d['is_UC'] = d['diagnosis'].eq('UC').astype(int)
    d['logFC_t1'] = np.log1p(d['FC_t1'])
    d['logFC_t2'] = np.log1p(d['FC_t2'])
    d['HI_t2'] = d['score_t2']
    d['delta_HI12'] = d['delta12']
    d['symptom_active_t2'] = np.where(d['diagnosis'].eq('CD'), d['hbi_t2'] > 4, d['sccai_t2'] > 2)
    d['symptom_active_t3'] = np.where(d['diagnosis'].eq('CD'), d['hbi_t3'] > 4, d['sccai_t3'] > 2)
    # Main model common complete-case set: all candidate predictors M0-M4 available.
    required = ['FC_t1','FC_t2','FC_t3','dt12','dt23','symptom_t2_raw','HI_t2','delta_HI12']
    d = d[d[required].notna().all(axis=1)].copy().reset_index(drop=True)
    d['event_FC150'] = (d['FC_t3'] > PRIMARY_FC_CUTOFF).astype(int)
    d['event_FC250'] = (d['FC_t3'] > SENSITIVITY_FC_CUTOFF).astype(int)
    return d


def add_foldwise_symptom_z(train_df, test_df):
    tr = train_df.copy()
    te = test_df.copy()
    tr['symptom_z'] = np.nan
    te['symptom_z'] = np.nan
    stats = {}
    for diagnosis in ['CD','UC']:
        vals = tr.loc[tr['diagnosis'] == diagnosis, 'symptom_t2_raw'].astype(float)
        mu = float(vals.mean()) if len(vals) else 0.0
        sd = float(vals.std(ddof=0)) if len(vals) else 1.0
        if not np.isfinite(sd) or sd == 0:
            sd = 1.0
        stats[diagnosis] = {'mean_train': mu, 'sd_train': sd, 'n_train': int(len(vals))}
        mask_tr = tr['diagnosis'] == diagnosis
        mask_te = te['diagnosis'] == diagnosis
        tr.loc[mask_tr, 'symptom_z'] = (tr.loc[mask_tr, 'symptom_t2_raw'].astype(float) - mu) / sd
        te.loc[mask_te, 'symptom_z'] = (te.loc[mask_te, 'symptom_t2_raw'].astype(float) - mu) / sd
    return tr, te, stats


def cv_predictions(d, outcome_col, seed=RANDOM_STATE):
    X_dummy = np.zeros((len(d), 1))
    y = d[outcome_col].astype(int).to_numpy()
    groups = d['participant_id'].astype(str).to_numpy()
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    splits = list(cv.split(X_dummy, y, groups))
    fold_rows = []
    pred = pd.DataFrame({
        'participant_id': d['participant_id'].astype(str),
        'diagnosis': d['diagnosis'],
        'sample_t1': d['sample_t1'], 'sample_t2': d['sample_t2'], 'sample_t3': d['sample_t3'],
        'FC_t1': d['FC_t1'], 'FC_t2': d['FC_t2'], 'FC_t3': d['FC_t3'],
        'outcome': y,
        'fold': np.nan,
    })
    for fold, (tr_idx, te_idx) in enumerate(splits, start=1):
        tr0 = d.iloc[tr_idx].copy()
        te0 = d.iloc[te_idx].copy()
        tr, te, sym_stats = add_foldwise_symptom_z(tr0, te0)
        fold_rows.append({
            'fold': fold,
            'train_windows': int(len(tr_idx)),
            'test_windows': int(len(te_idx)),
            'train_participants': int(tr['participant_id'].nunique()),
            'test_participants': int(te['participant_id'].nunique()),
            'train_events': int(tr[outcome_col].sum()),
            'test_events': int(te[outcome_col].sum()),
            'train_participant_ids': json.dumps(sorted(tr['participant_id'].astype(str).unique().tolist())),
            'test_participant_ids': json.dumps(sorted(te['participant_id'].astype(str).unique().tolist())),
            'symptom_standardization': json.dumps(sym_stats),
        })
        pred.loc[te_idx, 'fold'] = fold
        for model_name, feature_cols in MODELS.items():
            model = Pipeline([
                ('scale', StandardScaler()),
                ('logistic', LogisticRegression(C=C_FIXED, l1_ratio=0, solver='lbfgs', max_iter=3000, random_state=seed)),
            ])
            model.fit(tr[feature_cols].astype(float), tr[outcome_col].astype(int))
            p = model.predict_proba(te[feature_cols].astype(float))[:, 1]
            pred.loc[te_idx, model_name] = p
    pred['outcome_name'] = outcome_col
    return pred, pd.DataFrame(fold_rows)


def _fast_weighted_auc(y,p,w):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=float); w=np.asarray(w,dtype=float)
    keep=w>0; y,p,w=y[keep],p[keep],w[keep]
    pos_total=float(w[y==1].sum()); neg_total=float(w[y==0].sum())
    if pos_total<=0 or neg_total<=0: return np.nan
    order=np.argsort(p,kind='mergesort')
    ps,ys,ws=p[order],y[order],w[order]
    _,starts=np.unique(ps,return_index=True)
    ends=list(starts[1:])+[len(ps)]
    numerator=0.0; cum_neg=0.0
    for st,en in zip(starts,ends):
        yy=ys[st:en]; ww=ws[st:en]
        pos_w=float(ww[yy==1].sum()); neg_w=float(ww[yy==0].sum())
        numerator += pos_w*(cum_neg+0.5*neg_w)
        cum_neg += neg_w
    return numerator/(pos_total*neg_total)


def metric_bundle(y, p):
    y=np.asarray(y,dtype=int); p=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6)
    auc=_fast_weighted_auc(y,p,np.ones(len(y),dtype=float))
    brier=float(np.mean((y-p)**2))
    ll=float(np.mean(-(y*np.log(p)+(1-y)*np.log(1-p))))
    return {'auc':float(auc),'brier':brier,'log_loss':ll,'mean_predicted_risk':float(np.mean(p)),'observed_event_rate':float(np.mean(y))}


def _weighted_metric_bundle(y, p, weights):
    y=np.asarray(y,dtype=int); p=np.clip(np.asarray(p,dtype=float),1e-6,1-1e-6); weights=np.asarray(weights,dtype=float)
    keep=weights>0
    y,p,weights=y[keep],p[keep],weights[keep]
    auc=_fast_weighted_auc(y,p,weights)
    den=float(weights.sum())
    brier=float(np.sum(weights*(y-p)**2)/den)
    ll=float(np.sum(weights*(-(y*np.log(p)+(1-y)*np.log(1-p))))/den)
    return {'auc':float(auc),'brier':brier,'log_loss':ll}


def _cluster_weight_draws(pred, n_boot, seed):
    rng=np.random.default_rng(seed)
    codes, uniques=pd.factorize(pred['participant_id'], sort=False)
    n_groups=len(uniques)
    draws=[]
    for _ in range(n_boot):
        sampled=rng.integers(0,n_groups,size=n_groups)
        counts=np.bincount(sampled,minlength=n_groups)
        draws.append(counts[codes].astype(float))
    return draws


def cluster_bootstrap_metrics(pred, model_names, n_boot=N_BOOT, seed=RANDOM_STATE):
    draws=_cluster_weight_draws(pred,n_boot,seed)
    y=pred['outcome'].to_numpy(dtype=int)
    rows=[]
    for m in model_names:
        p=pred[m].to_numpy(dtype=float)
        vals={'auc':[],'brier':[],'log_loss':[]}
        for weights in draws:
            mb=_weighted_metric_bundle(y,p,weights)
            for metric in vals:
                if np.isfinite(mb[metric]): vals[metric].append(mb[metric])
        row={'model':m}
        for metric,arr in vals.items():
            a=np.asarray(arr,dtype=float)
            row[f'{metric}_ci_low']=float(np.quantile(a,0.025)) if len(a) else np.nan
            row[f'{metric}_ci_high']=float(np.quantile(a,0.975)) if len(a) else np.nan
            row[f'{metric}_bootstrap_draws']=int(len(a))
        rows.append(row)
    return pd.DataFrame(rows)


def cluster_bootstrap_gains(pred, pairwise=PAIRWISE, n_boot=N_BOOT, seed=RANDOM_STATE):
    draws=_cluster_weight_draws(pred,n_boot,seed+1)
    y=pred['outcome'].to_numpy(dtype=int)
    rows=[]
    for new,base in pairwise:
        pnew=pred[new].to_numpy(dtype=float); pbase=pred[base].to_numpy(dtype=float)
        vals={'delta_auc':[],'brier_improvement':[],'log_loss_improvement':[]}
        for weights in draws:
            mn=_weighted_metric_bundle(y,pnew,weights); mb=_weighted_metric_bundle(y,pbase,weights)
            if np.isfinite(mn['auc']) and np.isfinite(mb['auc']): vals['delta_auc'].append(mn['auc']-mb['auc'])
            vals['brier_improvement'].append(mb['brier']-mn['brier'])
            vals['log_loss_improvement'].append(mb['log_loss']-mn['log_loss'])
        row={'comparison':f'{new} vs {base}','new_model':new,'base_model':base}
        for metric,arr in vals.items():
            a=np.asarray(arr,dtype=float); a=a[np.isfinite(a)]
            row[metric]=float(np.mean(a)) if len(a) else np.nan
            row[f'{metric}_ci_low']=float(np.quantile(a,0.025)) if len(a) else np.nan
            row[f'{metric}_ci_high']=float(np.quantile(a,0.975)) if len(a) else np.nan
            row[f'{metric}_bootstrap_draws']=int(len(a))
        rows.append(row)
    return pd.DataFrame(rows)


def calibration_bins(pred, model_names, n_bins=5, n_boot=400, seed=RANDOM_STATE):
    rng=np.random.default_rng(seed+2)
    codes, uniques=pd.factorize(pred['participant_id'],sort=False)
    n_groups=len(uniques)
    y=pred['outcome'].to_numpy(dtype=float)
    rows=[]
    for model in model_names:
        p=pred[model].to_numpy(dtype=float)
        edges=np.unique(np.quantile(p,np.linspace(0,1,n_bins+1)))
        if len(edges)<3: continue
        internal=edges[1:-1]
        bins=np.searchsorted(internal,p,side='right')
        for b in sorted(np.unique(bins)):
            mask=bins==b
            obs=float(y[mask].mean()); predmean=float(p[mask].mean())
            boot_rates=[]
            for _ in range(n_boot):
                sampled=rng.integers(0,n_groups,size=n_groups)
                counts=np.bincount(sampled,minlength=n_groups)
                weights=counts[codes]
                wb=weights*mask
                denom=wb.sum()
                if denom>0: boot_rates.append(float(np.sum(wb*y)/denom))
            rows.append({'model':model,'bin':int(b)+1,'n_windows':int(mask.sum()),'n_participants':int(pred.loc[mask,'participant_id'].nunique()),'mean_predicted':predmean,'observed_rate':obs,'cluster_boot_ci_low':float(np.quantile(boot_rates,0.025)) if boot_rates else np.nan,'cluster_boot_ci_high':float(np.quantile(boot_rates,0.975)) if boot_rates else np.nan})
    return pd.DataFrame(rows)


def main():
    d = make_base_data()
    # Preserve the exact analysis set and derived features for inspection.
    d.to_csv(RES / 'primary_analysis_dataset_107_windows.csv', index=False)
    all_preds=[]; all_folds=[]; metrics=[]; metric_cis=[]; gains=[]; calibration=[]
    for outcome_col, tag in [('event_FC150','FC150_primary'), ('event_FC250','FC250_sensitivity')]:
        pred, folds = cv_predictions(d, outcome_col, seed=RANDOM_STATE + (0 if tag=='FC150_primary' else 100))
        pred.to_csv(RES / f'oof_predictions_{tag}.csv', index=False)
        folds.insert(0,'analysis',tag)
        all_folds.append(folds)
        model_names=list(MODELS.keys())
        metric_rows=[]
        for m in model_names:
            mb=metric_bundle(pred['outcome'],pred[m])
            metric_rows.append({'analysis':tag,'model':m,'model_description':MODEL_LABELS[m],'n_windows':int(len(pred)),'n_participants':int(pred['participant_id'].nunique()),'events':int(pred['outcome'].sum()),'event_participants':int(pred.loc[pred['outcome']==1,'participant_id'].nunique()),'n_predictors_including_diagnosis':len(MODELS[m]),**mb})
        mdf=pd.DataFrame(metric_rows)
        mci=cluster_bootstrap_metrics(pred,model_names)
        mdf=mdf.merge(mci,on='model',how='left')
        metrics.append(mdf)
        gdf=cluster_bootstrap_gains(pred)
        gdf.insert(0,'analysis',tag)
        gains.append(gdf)
        # Primary calibration curves for M0, M2, M4; sensitivity curves also stored.
        cdf=calibration_bins(pred,['M0','M2','M4'],n_bins=5,n_boot=1000,seed=RANDOM_STATE + (0 if tag=='FC150_primary' else 100))
        cdf.insert(0,'analysis',tag)
        calibration.append(cdf)
        all_preds.append(pred)
    pd.concat(all_folds,ignore_index=True).to_csv(RES/'cross_validation_fold_audit.csv',index=False)
    metrics_df=pd.concat(metrics,ignore_index=True)
    metrics_df.to_csv(RES/'oof_model_performance_metrics.csv',index=False)
    gains_df=pd.concat(gains,ignore_index=True)
    gains_df.to_csv(RES/'paired_patient_bootstrap_model_gains.csv',index=False)
    calibration_df=pd.concat(calibration,ignore_index=True)
    calibration_df.to_csv(RES/'calibration_curve_data.csv',index=False)

    primary_pred=pd.read_csv(RES/'oof_predictions_FC150_primary.csv')
    # Secondary outcome counts and event transitions; no model is fit where event counts are too sparse.
    sym = d[d['symptom_t3_raw'].notna()].copy()
    sym['symptom_active_t2'] = np.where(sym['diagnosis'].eq('CD'), sym['hbi_t2'] > 4, sym['sccai_t2'] > 2)
    sym['symptom_active_t3'] = np.where(sym['diagnosis'].eq('CD'), sym['hbi_t3'] > 4, sym['sccai_t3'] > 2)
    symptom_summary = {
        'n_windows_with_current_and_next_symptom': int(len(sym)),
        'n_participants': int(sym['participant_id'].nunique()),
        'next_visit_symptom_active_n': int(sym['symptom_active_t3'].sum()),
        'next_visit_symptom_active_participants': int(sym.loc[sym['symptom_active_t3'],'participant_id'].nunique()),
        'inactive_to_active_n': int(((~sym['symptom_active_t2']) & sym['symptom_active_t3']).sum()),
        'inactive_to_active_participants': int(sym.loc[(~sym['symptom_active_t2']) & sym['symptom_active_t3'], 'participant_id'].nunique()),
        'inactive_at_current_n': int((~sym['symptom_active_t2']).sum()),
        'active_to_inactive_n': int((sym['symptom_active_t2'] & (~sym['symptom_active_t3'])).sum()),
        'active_to_inactive_participants': int(sym.loc[sym['symptom_active_t2'] & (~sym['symptom_active_t3']), 'participant_id'].nunique()),
        'active_at_current_n': int(sym['symptom_active_t2'].sum()),
        'operational_cutoffs': {'CD_HBI_active_if_gt':4,'UC_SCCAI_active_if_gt':2},
    }
    lowfc = d[d['FC_t2'] <= PRIMARY_FC_CUTOFF].copy()
    low_to_high_n=int((lowfc['FC_t3']>PRIMARY_FC_CUTOFF).sum())
    low_to_high_summary={
        'n_current_low_FC_windows':int(len(lowfc)),
        'participants':int(lowfc['participant_id'].nunique()),
        'low_to_high_FC_events':low_to_high_n,
        'event_participants':int(lowfc.loc[lowfc['FC_t3']>PRIMARY_FC_CUTOFF,'participant_id'].nunique()),
        'event_rate':float(low_to_high_n/len(lowfc)) if len(lowfc) else np.nan,
        'decision':'Not modelled: too few incident events for stable participant-held-out predictive modelling.'
    }
    secondary={'symptom_activity':symptom_summary,'incident_FC_elevation_from_low_baseline':low_to_high_summary}
    (RES/'secondary_endpoint_event_counts.json').write_text(json.dumps(secondary,indent=2),encoding='utf-8')

    # M5 feasibility: count independent event-bearing participants, not just repeated event windows.
    event_participants=int(d.loc[d['event_FC150']==1,'participant_id'].nunique())
    m5_info={
        'n_windows':int(len(d)),
        'n_independent_participants':int(d['participant_id'].nunique()),
        'n_event_windows':int(d['event_FC150'].sum()),
        'n_event_bearing_participants':event_participants,
        'm5_additional_module_predictors':4,
        'decision':'M5 not fitted as a confirmatory model. Four additional module predictors on top of FC history, symptom score, HI and ΔHI are not adequately supported by 45 independent participants and 23 event-bearing participants. M5 is retained as a prespecified future/exploratory extension.'
    }
    (RES/'M5_feasibility_assessment.json').write_text(json.dumps(m5_info,indent=2),encoding='utf-8')

    # Overall audit and written summary
    audit={
        'source_window_rows':152,
        'ibd_complete_FC_windows_before_predictor_complete_case':114,
        'primary_common_complete_case_windows':int(len(d)),
        'primary_common_complete_case_participants':int(d['participant_id'].nunique()),
        'primary_endpoint':'FC_t3 > 150',
        'primary_events':int(d['event_FC150'].sum()),
        'primary_event_bearing_participants':event_participants,
        'sensitivity_endpoint':'FC_t3 > 250',
        'sensitivity_events':int(d['event_FC250'].sum()),
        'sensitivity_event_bearing_participants':int(d.loc[d['event_FC250']==1,'participant_id'].nunique()),
        'validation':'5-fold StratifiedGroupKFold; all windows from a participant held out together',
        'model':'L2-regularized logistic regression, C=1.0 fixed a priori; fold-specific standardization; no hyperparameter tuning',
        'bootstrap':'participant-cluster bootstrap of out-of-fold predictions; paired for model differences',
        'common_adjustment':'diagnosis (UC vs CD) included in every model; disease-specific symptom score standardized within diagnosis using training-fold statistics',
        'decision_curve':'Not produced: no prespecified clinical action threshold and event-bearing cluster count is limited; decision-curve estimates would be unstable.',
        'M5':'Not fitted confirmatorily due predictor-to-independent-event-cluster limitation.'
    }
    (RES/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')

    pmet=metrics_df[metrics_df['analysis']=='FC150_primary'].set_index('model')
    pgain=gains_df[gains_df['analysis']=='FC150_primary'].set_index('comparison')
    lines=['# Figure 12 — Clinical inflammation risk prediction model gain analysis\n']
    lines.append(f"- Primary common complete-case set: **{len(d)} windows from {d['participant_id'].nunique()} participants**.")
    lines.append(f"- Primary outcome: next-visit FC >150; **{int(d['event_FC150'].sum())} event windows from {event_participants} participants**.")
    lines.append(f"- Sensitivity outcome: next-visit FC >250; **{int(d['event_FC250'].sum())} events from {int(d.loc[d['event_FC250']==1,'participant_id'].nunique())} participants**.")
    lines.append('- Validation: 5-fold stratified group cross-validation; all windows from the same participant were kept in one fold.')
    lines.append('- Model: fixed L2-regularized logistic regression (C=1.0); no tuning; diagnosis included as a common adjustment variable. Disease-specific symptom scores were standardized within diagnosis using training-fold statistics.\n')
    lines.append('## Primary endpoint performance (FC >150)')
    for m in MODELS:
        r=pmet.loc[m]
        lines.append(f"- {m} ({MODEL_LABELS[m]}): AUC {r['auc']:.3f} (cluster-bootstrap 95% CI {r['auc_ci_low']:.3f}–{r['auc_ci_high']:.3f}); Brier {r['brier']:.3f} (95% CI {r['brier_ci_low']:.3f}–{r['brier_ci_high']:.3f}).")
    lines.append('\n## Paired incremental gains')
    for comp in ['M1 vs M0','M2 vs M1','M3 vs M2','M4 vs M3']:
        r=pgain.loc[comp]
        lines.append(f"- {comp}: ΔAUC {r['delta_auc']:.3f} (95% CI {r['delta_auc_ci_low']:.3f} to {r['delta_auc_ci_high']:.3f}); Brier improvement {r['brier_improvement']:.3f} (95% CI {r['brier_improvement_ci_low']:.3f} to {r['brier_improvement_ci_high']:.3f}).")
    lines.append('\n## Sensitivity endpoint (FC >250)')
    smet=metrics_df[metrics_df['analysis']=='FC250_sensitivity'].set_index('model')
    sgain=gains_df[gains_df['analysis']=='FC250_sensitivity'].set_index('comparison')
    for m in MODELS:
        r=smet.loc[m]
        lines.append(f"- {m}: AUC {r['auc']:.3f}; Brier {r['brier']:.3f}.")
    for comp in ['M1 vs M0','M2 vs M1','M3 vs M2','M4 vs M3']:
        r=sgain.loc[comp]
        lines.append(f"- {comp}: ΔAUC {r['delta_auc']:.3f} (95% CI {r['delta_auc_ci_low']:.3f} to {r['delta_auc_ci_high']:.3f}).")
    lines.append('\n## Secondary endpoint counts')
    lines.append(f"- Incident FC elevation from current FC ≤150: {low_to_high_n}/{len(lowfc)} windows from {low_to_high_summary['event_participants']} participants; not modelled due sparse events.")
    lines.append(f"- Next-visit symptom activity (HBI >4 for CD; SCCAI >2 for UC): {symptom_summary['next_visit_symptom_active_n']} windows from {symptom_summary['next_visit_symptom_active_participants']} participants. Inactive-to-active: {symptom_summary['inactive_to_active_n']} transitions.")
    lines.append('\n## Model scope decisions')
    lines.append('- M5 was not fitted as a confirmatory model: four additional module predictors would be added to an already expanded model, while there are only 45 independent participants and 23 event-bearing participants.')
    lines.append('- Incident FC elevation among participants/windows with current FC ≤150 was not modelled because the event count is too small for stable grouped cross-validation.')
    lines.append('- Symptom activity at the next visit was summarized as a secondary endpoint using HBI >4 for CD and SCCAI >2 for UC; it was not used as a separate predictive model because the event-bearing participant count is limited.')
    lines.append('- Decision-curve analysis was not produced because no clinical action threshold or decision scenario was prespecified and the number of independent event-bearing participants is limited.')
    lines.append('\n## Interpretation boundary')
    lines.append('- These are exploratory participant-held-out predictions in a small longitudinal cohort. They do not establish clinical utility, relapse prediction, or treatment decision benefit.')
    lines.append('- The next-visit FC threshold is an operational endpoint and does not equal a validated clinical relapse definition.')
    (RES/'analysis_summary.md').write_text('\n'.join(lines),encoding='utf-8')

    print('Analysis complete:', RES)

if __name__=='__main__':
    warnings.filterwarnings('ignore', category=UserWarning)
    main()
