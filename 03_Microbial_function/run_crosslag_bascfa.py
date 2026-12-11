import os, warnings, json
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get('EMSA_DATA_DIR', SCRIPT_DIR)
OUT=os.path.join(BASE,'BA_SCFA_crosslag_directionality_20261202')
os.makedirs(OUT,exist_ok=True)
SP = os.environ.get('EMSA_SPECIES_OUTPUT_DIR', os.path.join(BASE, 'BA_SCFA_next_step_species_longitudinal_20261202'))
SH = os.environ.get('EMSA_SHARED_FUNCTION_DIR', os.path.join(BASE, 'BA_SCFA_shared_function_analysis_20261202'))
if not os.path.isdir(SP):
    SP = SCRIPT_DIR
if not os.path.isdir(SH):
    SH = SCRIPT_DIR

mbx=pd.read_csv(os.path.join(SH,'10_MBX_selected_metabolites_by_sample.csv'))
mgx=pd.read_csv(os.path.join(SP,'05_MGX_species_scores_by_sample.csv'))
mtx=pd.read_csv(os.path.join(SP,'06_MTX_species_scores_by_sample.csv'))

# exact raw sample_id matching only; participant and week cross-checks are mandatory
meta=['sample_id','participant_id','week_num','visit_num','diagnosis_label','disease_group_binary']
met_cols=['glycochenodeoxycholate','taurochenodeoxycholate','glycocholate','taurocholate','butyrate','propionate','succinate']
mb=mbx[meta+met_cols].copy()

# Helpers
def build_exact(branch, func_df, func_vars):
    f=func_df[meta+func_vars].copy()
    m=f.merge(mb,on='sample_id',suffixes=('_func','_mbx'),how='inner',validate='one_to_one')
    for c in ['participant_id','week_num','visit_num']:
        a=m[f'{c}_func']; b=m[f'{c}_mbx']
        mismatch=(a.astype(str)!=b.astype(str)) & ~(a.isna()&b.isna())
        if mismatch.any():
            raise ValueError(f'{branch} metadata mismatch in {c}: {int(mismatch.sum())}')
    # retain a single canonical metadata set
    out=pd.DataFrame({
        'sample_id':m['sample_id'], 'participant_id':m['participant_id_func'],
        'week_num':m['week_num_func'], 'visit_num':m['visit_num_func'],
        'diagnosis_label':m['diagnosis_label_func'], 'disease_group_binary':m['disease_group_binary_func']})
    for c in func_vars+met_cols: out[c]=m[c]
    out['branch']=branch
    return out

mgx_vars=['Shared18_BSH','Top3_Bacteroides_BSH','Top3_Bacteroides_strict_butyrate','Anaerostipes_hadrus_BSH','Anaerostipes_hadrus_PWY5676']
mtx_vars=['Anaerostipes_hadrus_BSH','Anaerostipes_hadrus_PWY5676']
mg=build_exact('MGX',mgx,mgx_vars)
mt=build_exact('MTX',mtx,mtx_vars)

# make consecutive observed matched-sample pairs per participant; skip zero/negative time intervals
def make_pairs(df, branch, xvar, yvar, max_gap=None):
    d=df[['sample_id','participant_id','week_num','visit_num','diagnosis_label',xvar,yvar]].copy()
    d=d.dropna(subset=['participant_id','week_num',xvar,yvar])
    d=d.sort_values(['participant_id','week_num','visit_num','sample_id'])
    rows=[]
    for pid,g in d.groupby('participant_id',sort=False):
        g=g.drop_duplicates(['week_num'],keep='last')
        arr=g.to_dict('records')
        for a,b in zip(arr[:-1],arr[1:]):
            dt=float(b['week_num']-a['week_num'])
            if dt<=0: continue
            if max_gap is not None and dt>max_gap: continue
            rows.append({'branch':branch,'function':xvar,'metabolite':yvar,
                         'participant_id':pid,'sample_t':a['sample_id'],'sample_t1':b['sample_id'],
                         'week_t':float(a['week_num']),'week_t1':float(b['week_num']),'dt_weeks':dt,
                         'diagnosis':a['diagnosis_label'],
                         'x_t':float(a[xvar]),'x_t1':float(b[xvar]),
                         'y_t':float(a[yvar]),'y_t1':float(b[yvar])})
    return pd.DataFrame(rows)

# Each pair represents t -> next available matched visit. Exact sample_id only.
configs=[
 ('MGX',mg,'Shared18_BSH',met_cols),
 ('MGX',mg,'Top3_Bacteroides_strict_butyrate',['butyrate','propionate','succinate']),
 ('MGX',mg,'Anaerostipes_hadrus_BSH',met_cols),
 ('MGX',mg,'Anaerostipes_hadrus_PWY5676',['butyrate','propionate','succinate']),
 ('MTX',mt,'Anaerostipes_hadrus_BSH',met_cols),
 ('MTX',mt,'Anaerostipes_hadrus_PWY5676',['butyrate','propionate','succinate']),
]
all_pairs=[]
for branch,df,xvar,ys in configs:
    for yvar in ys:
        p=make_pairs(df,branch,xvar,yvar)
        if len(p): all_pairs.append(p)
pairs=pd.concat(all_pairs,ignore_index=True) if all_pairs else pd.DataFrame()

# transformation and standardization parameters are estimated on the exact matched visit table per branch

def zlog_series(s):
    v=np.log1p(np.clip(pd.to_numeric(s,errors='coerce'),a_min=0,a_max=None))
    sd=v.std(ddof=1)
    return (v-v.mean())/(sd if sd and np.isfinite(sd) else 1.0)

results=[]
for (branch,func,met),g in pairs.groupby(['branch','function','metabolite']):
    # use same branch matched-visit distribution for scaling
    src=mg if branch=='MGX' else mt
    xdist=zlog_series(src[func])
    ydist=zlog_series(src[met])
    xmap=dict(zip(src.sample_id,xdist)); ymap=dict(zip(src.sample_id,ydist))
    q=g.copy()
    q['x_t_z']=q.sample_t.map(xmap); q['x_t1_z']=q.sample_t1.map(xmap)
    q['y_t_z']=q.sample_t.map(ymap); q['y_t1_z']=q.sample_t1.map(ymap)
    q=q.replace([np.inf,-np.inf],np.nan).dropna(subset=['x_t_z','x_t1_z','y_t_z','y_t1_z','week_t','dt_weeks'])
    n=len(q); npid=q.participant_id.nunique()
    # Need at least 20 transitions and 10 participants; otherwise report as descriptive/underpowered
    for direction in ['function_to_metabolite','metabolite_to_function']:
        predictor='x_t_z' if direction=='function_to_metabolite' else 'y_t_z'
        baseline='y_t_z' if direction=='function_to_metabolite' else 'x_t_z'
        outcome='y_t1_z' if direction=='function_to_metabolite' else 'x_t1_z'
        row={'branch':branch,'function':func,'metabolite':met,'direction':direction,'n_transitions':n,'n_participants':npid,
             'median_gap_weeks':float(q.dt_weeks.median()) if n else np.nan,
             'gap_iqr_weeks':float(q.dt_weeks.quantile(.75)-q.dt_weeks.quantile(.25)) if n else np.nan,
             'n_participants_with_predictor_variation':int((q.groupby('participant_id')[predictor].nunique()>1).sum()) if n else 0}
        if n<20 or npid<10 or row['n_participants_with_predictor_variation']<5:
            row.update({'beta_std':np.nan,'ci_low':np.nan,'ci_high':np.nan,'p':np.nan,'model_status':'insufficient longitudinal information'})
        else:
            q['week_t_z']=(q.week_t-q.week_t.mean())/(q.week_t.std(ddof=1) or 1)
            q['dt_z']=(q.dt_weeks-q.dt_weeks.mean())/(q.dt_weeks.std(ddof=1) or 1)
            q['yout']=q[outcome]
            q['pred']=q[predictor]
            q['base']=q[baseline]
            try:
                fit=smf.ols('yout ~ pred + base + week_t_z + dt_z + C(participant_id)',data=q).fit(cov_type='cluster',cov_kwds={'groups':q['participant_id'],'use_correction':True})
                ci=fit.conf_int().loc['pred']
                row.update({'beta_std':float(fit.params['pred']),'ci_low':float(ci.iloc[0]),'ci_high':float(ci.iloc[1]),'p':float(fit.pvalues['pred']),
                            'model_status':'participant fixed effects; baseline outcome adjusted; week and interval adjusted'})
            except Exception as e:
                row.update({'beta_std':np.nan,'ci_low':np.nan,'ci_high':np.nan,'p':np.nan,'model_status':'model_failed: '+str(e)[:160]})
        results.append(row)
res=pd.DataFrame(results)
# FDR per direction, globally across all tested pairs (conservative)
res['q_global']=np.nan
for direction,g in res.groupby('direction'):
    m=g.p.notna()
    if m.any(): res.loc[g.index[m],'q_global']=multipletests(g.loc[m,'p'],method='fdr_bh')[1]
# Also family-level q per branch x direction, for transparent exploratory interpretation
res['q_branch_direction']=np.nan
for (br,di),g in res.groupby(['branch','direction']):
    m=g.p.notna()
    if m.any(): res.loc[g.index[m],'q_branch_direction']=multipletests(g.loc[m,'p'],method='fdr_bh')[1]

# sensitivity: restrict interval <= 12 weeks, rerun same model
sens=[]
for (branch,func,met),g in pairs[pairs.dt_weeks<=12].groupby(['branch','function','metabolite']):
    src=mg if branch=='MGX' else mt
    xdist=zlog_series(src[func]); ydist=zlog_series(src[met])
    xmap=dict(zip(src.sample_id,xdist)); ymap=dict(zip(src.sample_id,ydist))
    q=g.copy(); q['x_t_z']=q.sample_t.map(xmap); q['x_t1_z']=q.sample_t1.map(xmap); q['y_t_z']=q.sample_t.map(ymap); q['y_t1_z']=q.sample_t1.map(ymap)
    q=q.replace([np.inf,-np.inf],np.nan).dropna(subset=['x_t_z','x_t1_z','y_t_z','y_t1_z'])
    for direction in ['function_to_metabolite','metabolite_to_function']:
        pred='x_t_z' if direction=='function_to_metabolite' else 'y_t_z'
        base='y_t_z' if direction=='function_to_metabolite' else 'x_t_z'
        outc='y_t1_z' if direction=='function_to_metabolite' else 'x_t1_z'
        rr={'branch':branch,'function':func,'metabolite':met,'direction':direction,'n_transitions_gap_le12':len(q),'n_participants_gap_le12':q.participant_id.nunique()}
        if len(q)>=20 and q.participant_id.nunique()>=10 and (q.groupby('participant_id')[pred].nunique()>1).sum()>=5:
            q['week_t_z']=(q.week_t-q.week_t.mean())/(q.week_t.std(ddof=1) or 1)
            q['dt_z']=(q.dt_weeks-q.dt_weeks.mean())/(q.dt_weeks.std(ddof=1) or 1)
            q['yout']=q[outc];q['pred']=q[pred];q['base']=q[base]
            try:
                fit=smf.ols('yout ~ pred + base + week_t_z + dt_z + C(participant_id)',data=q).fit(cov_type='cluster',cov_kwds={'groups':q['participant_id'],'use_correction':True})
                ci=fit.conf_int().loc['pred']
                rr.update({'beta_std_gap_le12':float(fit.params['pred']),'ci_low':float(ci.iloc[0]),'ci_high':float(ci.iloc[1]),'p_gap_le12':float(fit.pvalues['pred'])})
            except: rr.update({'beta_std_gap_le12':np.nan,'ci_low':np.nan,'ci_high':np.nan,'p_gap_le12':np.nan})
        else: rr.update({'beta_std_gap_le12':np.nan,'ci_low':np.nan,'ci_high':np.nan,'p_gap_le12':np.nan})
        sens.append(rr)
sens=pd.DataFrame(sens)

# Save outputs
pairs.to_csv(os.path.join(OUT,'01_exact_match_adjacent_visit_pairs.csv'),index=False)
res.to_csv(os.path.join(OUT,'02_crosslagged_directional_models.csv'),index=False)
sens.to_csv(os.path.join(OUT,'03_sensitivity_gap_le12_weeks.csv'),index=False)
# matching summary
match_summary=pd.DataFrame([
 {'branch':'MGX','exact_matched_visits':len(mg),'participants':mg.participant_id.nunique(),'participants_ge2_visits':int((mg.groupby('participant_id').size()>=2).sum()),'adjacent_transitions':int(pairs[pairs.branch.eq('MGX')][['participant_id','sample_t','sample_t1']].drop_duplicates().shape[0])},
 {'branch':'MTX','exact_matched_visits':len(mt),'participants':mt.participant_id.nunique(),'participants_ge2_visits':int((mt.groupby('participant_id').size()>=2).sum()),'adjacent_transitions':int(pairs[pairs.branch.eq('MTX')][['participant_id','sample_t','sample_t1']].drop_duplicates().shape[0])},
])
match_summary.to_csv(os.path.join(OUT,'04_longitudinal_sample_summary.csv'),index=False)

# Detailed descriptive pair coverage per branch-function-metabolite
coverage=pairs.groupby(['branch','function','metabolite']).agg(n_transitions=('sample_t','size'),n_participants=('participant_id','nunique'),median_gap_weeks=('dt_weeks','median'),max_gap_weeks=('dt_weeks','max')).reset_index()
coverage.to_csv(os.path.join(OUT,'05_transition_coverage.csv'),index=False)

# Compact readme
with open(os.path.join(OUT,'README_crosslag_analysis.md'),'w') as f:
    f.write('# 胆汁酸—SCFA纵向方向性分析（交叉滞后）\n\n')
    f.write('分析日期：2026-12-02\n\n')
    f.write('## 目的\n检验微生物功能在t时点是否预测下一次匹配访视t+1的代谢物水平，并检验反向方向；模型调整t时点结局基线、起始week、访视间隔，并纳入参与者固定效应。\n\n')
    f.write('## 样本与匹配\n仅采用跨组学原始sample_id完全相同的样本；participant_id、week_num、visit_num必须一致。按每位参与者的week排序，取下一次可用匹配访视，排除week相同或倒序。\n\n')
    f.write(match_summary.to_markdown(index=False)+'\n\n')
    f.write('## 变量与变换\n功能评分和代谢物强度均采用log1p后z标准化。功能评分包含MGX Shared18_BSH、Top3_Bacteroides严格丁酸酶、A. hadrus BSH/PWY5676；MTX A. hadrus BSH/PWY5676。代谢物包括四种结合型胆汁酸及butyrate、propionate、succinate。\n\n')
    f.write('## 统计模型\nForward: Y(t+1) ~ X(t) + Y(t) + 起始week + 间隔week + participant fixed effects。Reverse: X(t+1) ~ Y(t) + X(t) + 起始week + 间隔week + participant fixed effects。标准误按参与者聚类。FDR分别按方向全局校正，并另给branch×direction家族校正。\n\n')
    f.write('## 解释边界\n该模型是观察性、非随机的滞后关联，不证明因果；下一次可用匹配访视间隔不等，已调整间隔并另做≤12周敏感性分析。精确ID匹配可能减少样本量。稀疏MTX A. hadrus BSH/PWY5676需特别注意功效不足。EMSA-HI评分包含MBX输入，因此本阶段不把它作为独立下游结局，避免循环验证。\n\n')
    f.write('## 主要模型结果\n\n')
    f.write(res.sort_values(['direction','q_global']).head(40).to_markdown(index=False)+'\n')

print('MATCH SUMMARY\n',match_summary.to_string(index=False))
print('\nTOP RESULTS\n',res.sort_values('q_global').head(40).to_string(index=False))
print('\nSENSITIVITY\n',sens.sort_values('p_gap_le12').head(25).to_string(index=False))
print('\nOUTPUT',OUT)
