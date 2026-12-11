from pathlib import Path
import hashlib, json, sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

BASE=Path(__file__).resolve().parents[2]
SRC=BASE/'data/source'; OUT=BASE/('data/analysis/results_initial' if '--initial' in sys.argv else 'data/analysis/results'); OUT.mkdir(exist_ok=True,parents=True)
V=pd.read_csv(SRC/'01_visit_database_308.csv')
W=pd.read_csv(SRC/'02_window_state_risk_152.csv')
L=pd.read_csv(SRC/'Item1_expected_locked_predictions.csv')
M=pd.read_csv(SRC/'Item1_EMSA_module_scores_wide_by_branch_module.csv')
BRANCHES={'MBX_metabolomics_branch':'MBX','MGX_EC_function_branch':'EC','MGX_pathway_function_branch':'PWY','MGX_taxonomy_branch':'TAX'}
LABELS={'SCFA_butyrate':'SCFA','aromatic_amino_acid_indole':'AA / indole','bile_acid':'Bile acid','mucin_carbohydrate':'Mucin / CHO','oxidative_stress_lipid':'Oxidative lipid','pathobiont_inflammatory_potential':'Pathobiont'}
cols=[c for c in M if '__' in c and c.split('__')[0] in BRANCHES]
assert len(cols)==19
mods=pd.DataFrame([{'module_key':c,'branch':BRANCHES[c.split('__')[0]],'module':LABELS[c.split('__')[1]],'label':BRANCHES[c.split('__')[0]]+' | '+LABELS[c.split('__')[1]]} for c in cols])
mods.to_csv(OUT/'module_dictionary.csv',index=False)
assert V.sample_id.is_unique and M.sample_id.is_unique and W.window_index.is_unique and L.window_index.is_unique
# Align archived prediction table to clinical window table, preserving source precision.
keys=['participant_id','sample_t1','sample_t2','sample_t3','window_index']
C=W[keys+['score_t1','score_t2','score_t3','event_label','target_delta23','outer_fold']].merge(L[keys+['score_t1','score_t2','score_t3','event_label','target_delta23','outer_fold']],on=keys,validate='one_to_one',suffixes=('_w','_l'))
assert len(C)==152
for c in ['score_t1','score_t2','score_t3','event_label','target_delta23','outer_fold']:
    assert np.allclose(C[c+'_w'],C[c+'_l'],rtol=0,atol=1e-12)
# All sample identifiers and participant identities must match.
v=V[['sample_id','participant_id','diagnosis','FC','hbi','sccai','week_num','HI_score','global_outer_fold']].merge(M[['sample_id','participant_id','diagnosis_label']+cols],on='sample_id',validate='one_to_one',suffixes=('','_module'))
assert len(v)==308 and (v.participant_id==v.participant_id_module).all() and (v.diagnosis==v.diagnosis_label).all()
v=v.drop(columns=['participant_id_module','diagnosis_label'])
# Join modules to exact observed sample IDs at each time, not nearest date or participant mean.
w=W[keys+['diagnosis','outer_fold','time_t1','time_t2','time_t3','dt12','dt23','score_t1','score_t2','score_t3','event_label','target_delta23']+[f'{c}_t{t}' for c in ['FC','hbi','sccai'] for t in [1,2,3]]].copy()
for t in [1,2,3]:
    a=M[['sample_id','participant_id','diagnosis_label']+cols].rename(columns={'sample_id':f'sample_t{t}','participant_id':f'module_participant_t{t}','diagnosis_label':f'module_diagnosis_t{t}',**{c:f'{c}_t{t}' for c in cols}})
    w=w.merge(a,on=f'sample_t{t}',how='left',validate='many_to_one')
    assert (w.participant_id==w[f'module_participant_t{t}']).all() and (w.diagnosis==w[f'module_diagnosis_t{t}']).all()
    w=w.drop(columns=[f'module_participant_t{t}',f'module_diagnosis_t{t}'])
    check=w[[f'sample_t{t}', 'participant_id',f'score_t{t}',*[f'{c}_t{t}' for c in ['FC','hbi','sccai']]]].merge(V[['sample_id','participant_id','HI_score','FC','hbi','sccai']],left_on=[f'sample_t{t}','participant_id'],right_on=['sample_id','participant_id'],validate='many_to_one')
    assert len(check)==152 and np.allclose(check[f'score_t{t}'],check.HI_score,atol=1e-12,rtol=0)
    for c in ['FC','hbi','sccai']: assert np.allclose(check[f'{c}_t{t}'],check[c],equal_nan=True,rtol=0,atol=1e-12)
assert len(w)==152 and not w[['sample_t2','sample_t3']].duplicated().any()
v.to_csv(OUT/'matched_HI308_visits.csv',index=False); w.to_csv(OUT/'matched_152_windows.csv',index=False)
# Reproduce ALL Table S7 point estimates, reported to three decimals.
reported=[(.222,-.176),(.242,-.119),(.456,-.195),(-.036,-.045),(.265,-.158),(.004,-.162),(.057,-.027),(-.056,-.028),(.038,-.055),(.011,-.230),(.030,-.066),(.032,-.172),(.057,-.136),(-.018,-.012),(.038,-.183),(-.070,-.129),(-.052,-.245),(.045,-.001),(.102,-.135)]
checks=[]
for c,(r1,r2) in zip(cols,reported):
    a=w.dropna(subset=[c+'_t2']); exp_n={'MBX':152,'EC':112,'PWY':111,'TAX':112}[BRANCHES[c.split('__')[0]]]; exp_g=66 if exp_n==152 else 63
    for y,ref in [('event_label',r1),('target_delta23',r2)]:
        rho=float(spearmanr(a[c+'_t2'],a[y]).statistic)
        checks.append(dict(module_key=c,outcome=y,n=len(a),participants=a.participant_id.nunique(),reported_rho=ref,recomputed_rho=rho,match=round(rho,3)==ref and len(a)==exp_n and a.participant_id.nunique()==exp_g))
audit=pd.DataFrame(checks); audit.to_csv(OUT/'Table_S7_version_check.csv',index=False); assert audit.match.all()

markers={'FC':('FC',['CD','UC']),'HBI':('hbi',['CD']),'SCCAI':('sccai',['UC'])}
layers=['Concurrent','Within participant','Change','Lagged','Adjusted lagged']
rows=[]; inputs=[]
def transform(y,marker):
    if marker=='FC':
        assert (y.dropna()>=0).all(); return np.log1p(y)
    return y

def z(a):
    a=np.asarray(a,float); sd=a.std(ddof=0); return (a-a.mean())/sd if sd>0 else np.full(len(a),np.nan)

def fit(d,layer):
    # Each test has its own complete-case set. Ranks are average ranks for ties.
    x=d.x.rank().to_numpy(); y=d.y.rank().to_numpy()
    if layer=='Within participant':
        a=pd.DataFrame({'x':x,'y':y,'id':d.participant_id.to_numpy()}); a[['x','y']]=a[['x','y']]-a.groupby('id')[['x','y']].transform('mean'); x=a.x.to_numpy(); y=a.y.to_numpy()
    x=z(x); y=z(y)
    if not (np.isfinite(x).all() and np.isfinite(y).all()): return None,'zero rank variance'
    X=np.column_stack([np.ones(len(d)),x]); scale=1.
    if layer=='Adjusted lagged':
        c=z(d.control.rank());
        if not np.isfinite(c).all(): return None,'zero baseline variance'
        Z=np.column_stack([np.ones(len(d)),c]); rx=x-Z@np.linalg.lstsq(Z,x,rcond=None)[0]; ry=y-Z@np.linalg.lstsq(Z,y,rcond=None)[0]
        if min(np.std(rx),np.std(ry))<1e-10: return None,'collinear or no residual variance'
        # Convert adjusted standardized rank slope to partial rank correlation.
        scale=np.std(rx)/np.std(ry); X=np.column_stack([X,c])
    if np.linalg.matrix_rank(X)<X.shape[1]: return None,'singular design'
    fit=sm.OLS(y,X).fit(cov_type='cluster',cov_kwds={'groups':d.participant_id.to_numpy(),'use_correction':True,'df_correction':True},use_t=True)
    ci=fit.conf_int()[1]*scale
    result=(float(fit.params[1]*scale),float(fit.pvalues[1]),float(ci[0]),float(ci[1]))
    return (result,'ok') if np.isfinite(result).all() else (None,'nonfinite fit')

for c in cols:
    for marker,(mc,diags) in markers.items():
        for layer in layers:
            if layer in ['Concurrent','Within participant']:
                a=v[v.diagnosis.isin(diags)]; d=a[['participant_id','sample_id',c,mc]].rename(columns={c:'x',mc:'y'}).copy(); d['y']=transform(d.y,marker); d['control']=np.nan; d['sample_t2']=d.sample_id; d['sample_t3']=''; d['window_index']=np.nan
            else:
                a=w[w.diagnosis.isin(diags)]; d=a[['participant_id','sample_t2','sample_t3','window_index']].copy(); d['x']=a[c+'_t2']; d['y']=transform(a[mc+'_t3'],marker); d['control']=transform(a[mc+'_t2'],marker)
                if layer=='Change': d['x']=a[c+'_t3']-a[c+'_t2']; d['y']=d.y-d.control
            d=d.dropna(subset=['x','y']+(['control'] if layer=='Adjusted lagged' else []))
            if layer=='Within participant': d=d[d.groupby('participant_id').participant_id.transform('size')>=2]
            n=len(d); g=d.participant_id.nunique(); base=dict(module_key=c,marker=marker,layer=layer,n=n,participants=g,effect_type='partial rank correlation' if layer=='Adjusted lagged' else ('Pearson of participant-centred ranks' if layer=='Within participant' else 'Spearman rho'))
            # Guard against unstable rank inference dominated by a handful of informative clusters.
            # Introduced after initial QC identified a 38/39 tied delta vector.
            def nonmodal_support(field):
                return int(d.loc[d[field].ne(d[field].mode().iloc[0]),'participant_id'].nunique()) if n else 0
            sx,sy=nonmodal_support('x'),nonmodal_support('y')
            sc=nonmodal_support('control') if layer=='Adjusted lagged' and n else None
            joint=None
            if layer=='Within participant':
                variation=d.groupby('participant_id')[['x','y']].nunique(); joint=int(((variation.x>1)&(variation.y>1)).sum())
            base.update(nonmodal_x_participants=sx,nonmodal_y_participants=sy,nonmodal_control_participants=sc,joint_within_variation_participants=joint)
            status='insufficient data (n<20 or participants<10)' if n<20 or g<10 else 'ok'
            if '--initial' not in sys.argv and status=='ok' and (min(sx,sy)<5 or (sc is not None and sc<5) or (joint is not None and joint<5)):
                status='insufficient variability support (fewer than 5 informative participants)'
            result=None
            if status=='ok': result,status=fit(d,layer)
            r,p,lo,hi=result if result else (np.nan,)*4
            rows.append(dict(**base,effect=r,p=p,ci_low=lo,ci_high=hi,status=status))
            if n:
                b=d[['participant_id','sample_t2','sample_t3','window_index','x','y','control']].copy(); b['module_key']=c;b['marker']=marker;b['layer']=layer;inputs.append(b)
R=pd.DataFrame(rows).merge(mods,on='module_key',validate='many_to_one'); assert len(R)==285
# One conservative BH family: all 285 planned cells; unestimable tests count as p=1, q left NA.
ok=R.status.eq('ok'); R['q_global']=multipletests(R.p.fillna(1),method='fdr_bh')[1]; R.loc[~ok,'q_global']=np.nan
R['significant_global']=R.q_global.lt(.05)
R.to_csv(OUT/'module_clinical_associations_285.csv',index=False)
R.sort_values(['q_global','p']).to_csv(OUT/'module_clinical_associations_ranked.csv',index=False)
R[R.significant_global].to_csv(OUT/'significant_global_BH.csv',index=False)
pd.concat(inputs,ignore_index=True).to_csv(OUT/'per_test_input_rows.csv.gz',index=False,compression='gzip')
coverage=R.groupby(['layer','marker'],sort=False).agg(planned=('module_key','size'),estimable=('p','count'),significant=('significant_global','sum'),n_min=('n','min'),n_max=('n','max'),participants_min=('participants','min'),participants_max=('participants','max')).reset_index();coverage.to_csv(OUT/'coverage_summary.csv',index=False)
summary={'visits':len(v),'visit_participants':v.participant_id.nunique(),'windows':len(w),'window_participants':w.participant_id.nunique(),'S7_version_matches':int(audit.match.sum()),'planned':len(R),'estimable':int(ok.sum()),'global_BH_significant':int(R.significant_global.sum()),'nominal_p_lt_05':int(R.p.lt(.05).sum()),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in SRC.glob('*.csv')}}
(OUT/'audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2)); print(coverage.to_string(index=False)); print(R.sort_values('p')[['label','marker','layer','n','participants','effect','p','q_global','status']].head(15).to_string(index=False))
