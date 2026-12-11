from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'data' / 'source'
OUT = ROOT / 'data' / 'analysis' / 'results'
OUT.mkdir(parents=True, exist_ok=True)

visits = pd.read_csv(SRC / '01_visit_database_308.csv')
windows = pd.read_csv(SRC / '02_window_state_risk_152.csv')
pred = pd.read_csv(SRC / 'Item1_expected_locked_predictions.csv')

# Locked fold-specific thresholds are read from the 152-window OOF data.
threshold_cols = ['low_threshold', 'high_threshold']
thresholds = windows.groupby('outer_fold')[threshold_cols].nunique(dropna=False)
if (thresholds > 1).any().any():
    raise ValueError('Thresholds are not constant within outer fold; inspect the lock.')
threshold_map = windows.groupby('outer_fold')[threshold_cols].first().reset_index()
threshold_map.to_csv(OUT / 'state_thresholds_by_fold.csv', index=False)

# Check that the sample-level fold assignment is consistent.
if not (visits['axis_outer_fold'].astype(int) == visits['global_outer_fold'].astype(int)).all():
    raise ValueError('axis_outer_fold and global_outer_fold do not match for all visits.')
visits = visits.merge(threshold_map, left_on='axis_outer_fold', right_on='outer_fold', how='left', validate='many_to_one')
if visits[['low_threshold', 'high_threshold']].isna().any().any():
    raise ValueError('At least one visit lacks a fold-specific locked threshold.')

visits['HI_state'] = np.select(
    [visits['HI_score'] <= visits['low_threshold'], visits['HI_score'] <= visits['high_threshold']],
    ['Low', 'Intermediate'], default='High'
)
state_order = ['Low', 'Intermediate', 'High']
visits['HI_state'] = pd.Categorical(visits['HI_state'], categories=state_order, ordered=True)
visits['state_ord'] = visits['HI_state'].cat.codes

# Validate reconstructed labels against the locked t2/current-state labels.
t2 = windows[['sample_t2', 'score_t2', 'outer_fold', 'current_state', 'low_threshold', 'high_threshold']].copy()
recalc = visits.set_index('sample_id').reindex(t2['sample_t2']).reset_index()
validation = pd.DataFrame({
    'sample_t2': t2['sample_t2'],
    'score_t2_locked': t2['score_t2'],
    'HI_score_visit_table': recalc['HI_score'],
    'outer_fold_window': t2['outer_fold'],
    'axis_outer_fold_visit': recalc['axis_outer_fold'],
    'locked_current_state': t2['current_state'],
    'recalculated_state': recalc['HI_state'].astype(str),
})
validation['score_abs_diff'] = (validation['score_t2_locked'] - validation['HI_score_visit_table']).abs()
validation['state_match'] = validation['locked_current_state'] == validation['recalculated_state']
validation.to_csv(OUT / 'locked_current_state_validation_152_t2_samples.csv', index=False)
if not validation['state_match'].all() or validation['score_abs_diff'].max() > 1e-10:
    raise ValueError('Reconstructed states do not exactly match locked current_state for t2 samples.')

# IBD-only clinical visit dataset.
ibd = visits[visits['diagnosis'].isin(['CD', 'UC'])].copy()
ibd['FC_elevated_150'] = np.where(ibd['FC'].notna(), (ibd['FC'] > 150).astype(float), np.nan)
ibd['FC_elevated_250'] = np.where(ibd['FC'].notna(), (ibd['FC'] > 250).astype(float), np.nan)
ibd.to_csv(OUT / 'IBD_229_visits_with_locked_HI_state.csv', index=False)

# Descriptive summaries by HI state.
summary_rows = []
for outcome, data, col in [
    ('FC', ibd[ibd['FC'].notna()], 'FC'),
    ('HBI_CD', ibd[(ibd['diagnosis'] == 'CD') & ibd['hbi'].notna()], 'hbi'),
    ('SCCAI_UC', ibd[(ibd['diagnosis'] == 'UC') & ibd['sccai'].notna()], 'sccai'),
]:
    for state in state_order:
        s = data[data['HI_state'] == state]
        x = s[col].astype(float)
        summary_rows.append({
            'outcome': outcome, 'HI_state': state, 'n_visits': int(x.notna().sum()),
            'n_participants': int(s['participant_id'].nunique()),
            'median': float(x.median()) if len(x) else np.nan,
            'q1': float(x.quantile(.25)) if len(x) else np.nan,
            'q3': float(x.quantile(.75)) if len(x) else np.nan,
            'mean': float(x.mean()) if len(x) else np.nan,
            'sd': float(x.std()) if len(x) > 1 else np.nan,
        })
summary = pd.DataFrame(summary_rows)

# FC elevated visit proportions.
fc = ibd[ibd['FC'].notna()].copy()
fc_prop_rows = []
for state in state_order:
    s = fc[fc['HI_state'] == state]
    for cut, col in [(150, 'FC_elevated_150'), (250, 'FC_elevated_250')]:
        num = int((s[col] == 1).sum())
        den = int(s[col].notna().sum())
        fc_prop_rows.append({'cutoff_ug_g': cut, 'HI_state': state, 'elevated_n': num, 'total_n': den,
                             'proportion': num/den if den else np.nan,
                             'n_participants': int(s.loc[s[col].notna(), 'participant_id'].nunique())})
fc_prop = pd.DataFrame(fc_prop_rows)

# GEE trend models with participant-clustered exchangeable working correlation.
model_specs = [
    ('FC_log1p', fc.copy(), 'np.log1p(FC)', sm.families.Gaussian(), 'primary_continuous'),
    ('HBI_CD', ibd[(ibd['diagnosis'] == 'CD') & ibd['hbi'].notna()].copy(), 'hbi', sm.families.Gaussian(), 'primary_continuous'),
    ('SCCAI_UC', ibd[(ibd['diagnosis'] == 'UC') & ibd['sccai'].notna()].copy(), 'sccai', sm.families.Gaussian(), 'primary_continuous'),
    ('FC_gt_150', fc.copy(), 'FC_elevated_150', sm.families.Binomial(), 'secondary_binary'),
    ('FC_gt_250', fc.copy(), 'FC_elevated_250', sm.families.Binomial(), 'secondary_binary'),
]
model_rows = []
for name, data, outcome, family, family_group in model_specs:
    data = data.copy()
    data['state_ord'] = data['HI_state'].cat.codes
    data = data[data['state_ord'] >= 0]
    model = sm.GEE.from_formula(
        f'{outcome} ~ state_ord', groups='participant_id', data=data,
        cov_struct=sm.cov_struct.Exchangeable(), family=family
    ).fit()
    beta = float(model.params['state_ord'])
    lo, hi = model.conf_int().loc['state_ord'].astype(float).tolist()
    p = float(model.pvalues['state_ord'])
    is_logit = family_group == 'secondary_binary'
    model_rows.append({
        'outcome': name, 'model': 'GEE_exchangeable_participant_clustered',
        'n_visits': int(len(data)), 'n_participants': int(data['participant_id'].nunique()),
        'effect': 'OR_per_state_step' if is_logit else 'beta_per_state_step',
        'estimate': float(np.exp(beta)) if is_logit else beta,
        'ci_low': float(np.exp(lo)) if is_logit else lo,
        'ci_high': float(np.exp(hi)) if is_logit else hi,
        'beta_logit_or_identity': beta, 'p_value': p, 'fdr_family': family_group,
        'interpretation': 'Per one-step increase in ordered HI state (Low=0, Intermediate=1, High=2).'
    })
models = pd.DataFrame(model_rows)
for group in models['fdr_family'].unique():
    ix = models.index[models['fdr_family'] == group]
    models.loc[ix, 'q_value_within_family'] = multipletests(models.loc[ix, 'p_value'], method='fdr_bh')[1]
models['q_value_global_all5'] = multipletests(models['p_value'], method='fdr_bh')[1]

# Patient-level paired median comparisons. FC is tested on log1p of patient-state median.
pair_rows = []
paired_fc_rows = []
for outcome, data, col, transform in [
    ('FC', fc.copy(), 'FC', 'log1p'),
    ('HBI_CD', ibd[(ibd['diagnosis'] == 'CD') & ibd['hbi'].notna()].copy(), 'hbi', 'identity'),
    ('SCCAI_UC', ibd[(ibd['diagnosis'] == 'UC') & ibd['sccai'].notna()].copy(), 'sccai', 'identity'),
]:
    pivot = data.pivot_table(index='participant_id', columns='HI_state', values=col, aggfunc='median', observed=False)
    for a, b in [('Low', 'Intermediate'), ('Intermediate', 'High'), ('Low', 'High')]:
        if a not in pivot.columns or b not in pivot.columns:
            continue
        pp = pivot[[a, b]].dropna()
        n = len(pp)
        if n < 2:
            p = np.nan
        else:
            av = np.log1p(pp[a]) if transform == 'log1p' else pp[a]
            bv = np.log1p(pp[b]) if transform == 'log1p' else pp[b]
            try:
                p = float(wilcoxon(bv, av, zero_method='wilcox', alternative='two-sided', method='auto').pvalue)
            except ValueError:
                p = 1.0
        pair_rows.append({
            'outcome': outcome, 'comparison': f'{b} minus {a}', 'n_paired_participants': int(n),
            'median_patient_value_lower_state': float(pp[a].median()) if n else np.nan,
            'median_patient_value_higher_state': float(pp[b].median()) if n else np.nan,
            'median_of_patient_level_differences_raw_scale': float((pp[b]-pp[a]).median()) if n else np.nan,
            'test_scale': transform, 'wilcoxon_p': p,
        })
    if outcome == 'FC':
        pp = pivot[['Low', 'High']].dropna()
        for participant, row in pp.iterrows():
            paired_fc_rows.append({
                'participant_id': participant, 'median_FC_Low': float(row['Low']),
                'median_FC_High': float(row['High']), 'difference_High_minus_Low': float(row['High']-row['Low'])
            })

pairs = pd.DataFrame(pair_rows)
valid_pair_p = pairs['wilcoxon_p'].notna()
pairs.loc[valid_pair_p, 'q_value_BH_all_pairwise_tests'] = multipletests(pairs.loc[valid_pair_p, 'wilcoxon_p'], method='fdr_bh')[1]
paired_fc = pd.DataFrame(paired_fc_rows)
if len(paired_fc):
    # Paired Wilcoxon on patient-specific log1p median FC.
    p_low_high = float(wilcoxon(np.log1p(paired_fc['median_FC_High']), np.log1p(paired_fc['median_FC_Low']),
                                zero_method='wilcox', alternative='two-sided', method='auto').pvalue)
else:
    p_low_high = np.nan
paired_fc.to_csv(OUT / 'within_patient_paired_FC_low_high.csv', index=False)

# Participant-cluster bootstrap for FC elevated proportions (preserves all visits per resampled participant).
parts = fc['participant_id'].drop_duplicates().tolist()
agg = fc.groupby(['participant_id', 'HI_state'], observed=False).agg(
    n=('FC', 'size'), e150=('FC_elevated_150', 'sum'), e250=('FC_elevated_250', 'sum')
).reset_index()
by_participant = {p: agg[agg['participant_id'] == p].set_index('HI_state') for p in parts}
rng = np.random.default_rng(20261127)
B = 5000
boot = np.full((B, 8), np.nan)
for b in range(B):
    sampled = rng.choice(parts, size=len(parts), replace=True)
    sums = {s: [0, 0, 0] for s in state_order}
    for p in sampled:
        tab = by_participant[p]
        for st in state_order:
            if st in tab.index:
                row = tab.loc[st]
                sums[st][0] += int(row['n'])
                sums[st][1] += int(row['e150'])
                sums[st][2] += int(row['e250'])
    for j, st in enumerate(state_order):
        den, e150, e250 = sums[st]
        if den:
            boot[b, j] = e150 / den
            boot[b, j+3] = e250 / den
    if np.isfinite(boot[b, :3]).all():
        boot[b, 6] = boot[b, 2] - boot[b, 0]
    if np.isfinite(boot[b, 3:6]).all():
        boot[b, 7] = boot[b, 5] - boot[b, 3]
boot_cols = ['FC_gt150_Low', 'FC_gt150_Intermediate', 'FC_gt150_High',
             'FC_gt250_Low', 'FC_gt250_Intermediate', 'FC_gt250_High',
             'FC_gt150_High_minus_Low', 'FC_gt250_High_minus_Low']
boot_df = pd.DataFrame(boot, columns=boot_cols)
boot_df.to_csv(OUT / 'FC_elevated_cluster_bootstrap_5000_draws.csv', index=False)

for cut, col in [(150, 'FC_elevated_150'), (250, 'FC_elevated_250')]:
    for j, st in enumerate(state_order):
        s = fc[fc['HI_state'] == st]
        pcol = f'FC_gt{cut}_{st}'
        idx = state_order.index(st) + (0 if cut == 150 else 3)
        fc_prop.loc[(fc_prop['cutoff_ug_g'] == cut) & (fc_prop['HI_state'] == st), 'cluster_boot_ci_low'] = np.nanpercentile(boot[:, idx], 2.5)
        fc_prop.loc[(fc_prop['cutoff_ug_g'] == cut) & (fc_prop['HI_state'] == st), 'cluster_boot_ci_high'] = np.nanpercentile(boot[:, idx], 97.5)

# Write tables.
summary.to_csv(OUT / 'clinical_distribution_summary_by_HI_state.csv', index=False)
fc_prop.to_csv(OUT / 'FC_elevated_visit_proportions.csv', index=False)
models.to_csv(OUT / 'GEE_ordered_HI_state_trend_models.csv', index=False)
pairs.to_csv(OUT / 'within_patient_pairwise_state_comparisons.csv', index=False)
contrast_rows = []
for cut, col, idx in [(150, 'FC_elevated_150', 6), (250, 'FC_elevated_250', 7)]:
    low_p = float(fc_prop.loc[(fc_prop.cutoff_ug_g == cut) & (fc_prop.HI_state == 'Low'), 'proportion'].iloc[0])
    high_p = float(fc_prop.loc[(fc_prop.cutoff_ug_g == cut) & (fc_prop.HI_state == 'High'), 'proportion'].iloc[0])
    ci = np.nanpercentile(boot[:, idx], [2.5, 97.5])
    contrast_rows.append({'cutoff_ug_g': cut, 'contrast': 'High minus Low', 'difference': high_p-low_p,
                          'cluster_boot_ci_low': float(ci[0]), 'cluster_boot_ci_high': float(ci[1]),
                          'unit': 'absolute proportion difference'})
pd.DataFrame(contrast_rows).to_csv(OUT / 'FC_elevated_high_low_cluster_bootstrap_contrasts.csv', index=False)

# Audit and exact counts.
audit = {
    'source_visit_rows': int(len(visits)), 'source_participants': int(visits['participant_id'].nunique()),
    'IBD_visits': int(len(ibd)), 'IBD_participants': int(ibd['participant_id'].nunique()),
    'CD_visits': int((ibd['diagnosis'] == 'CD').sum()), 'CD_participants': int(ibd.loc[ibd['diagnosis'] == 'CD', 'participant_id'].nunique()),
    'UC_visits': int((ibd['diagnosis'] == 'UC').sum()), 'UC_participants': int(ibd.loc[ibd['diagnosis'] == 'UC', 'participant_id'].nunique()),
    'FC_nonmissing_visits': int(ibd['FC'].notna().sum()), 'HBI_nonmissing_CD_visits': int(ibd.loc[ibd['diagnosis'] == 'CD', 'hbi'].notna().sum()),
    'SCCAI_nonmissing_UC_visits': int(ibd.loc[ibd['diagnosis'] == 'UC', 'sccai'].notna().sum()),
    'IBD_state_counts': {str(k): int(v) for k, v in ibd['HI_state'].value_counts().reindex(state_order).items()},
    't2_locked_state_validation_n': int(len(validation)), 't2_locked_state_validation_matches': int(validation['state_match'].sum()),
    't2_locked_state_validation_max_score_abs_diff': float(validation['score_abs_diff'].max()),
    'FC_elevated_cutoff_primary_ug_g': 150, 'FC_elevated_cutoff_sensitivity_ug_g': 250,
    'FC_low_high_paired_participants': int(len(paired_fc)), 'FC_low_high_paired_wilcoxon_p_log1p': p_low_high,
    'bootstrap_replicates': B, 'bootstrap_seed': 20261127,
    'state_assignment': 'Fold-specific locked low/high thresholds from 152 OOF windows, mapped to each visit by axis_outer_fold; exact state agreement with all 152 locked t2 current_state labels.'
}
(OUT / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
print(json.dumps(audit, indent=2))
print('\nGEE models:\n', models.to_string(index=False))
print('\nFC prevalence:\n', fc_prop.to_string(index=False))
print('\nPaired comparisons:\n', pairs.to_string(index=False))
