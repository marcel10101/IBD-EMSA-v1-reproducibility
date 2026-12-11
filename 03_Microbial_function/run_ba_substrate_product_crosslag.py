import os, warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
BASE = os.environ.get("EMSA_DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
SP = os.environ.get("EMSA_SPECIES_OUTPUT_DIR", os.path.join(BASE, "BA_SCFA_next_step_species_longitudinal_20261202"))
SH = os.environ.get("EMSA_SHARED_FUNCTION_DIR", os.path.join(BASE, "BA_SCFA_shared_function_analysis_20261202"))
OUT = os.path.join(BASE, "BA_SCFA_crosslag_directionality_20261202")
os.makedirs(OUT, exist_ok=True)
mbx=pd.read_csv(SH+'/10_MBX_selected_metabolites_by_sample.csv')
mgx=pd.read_csv(SP+'/05_MGX_species_scores_by_sample.csv')
mtx=pd.read_csv(SP+'/06_MTX_species_scores_by_sample.csv')
meta=['sample_id','participant_id','week_num','visit_num','diagnosis_label','disease_group_binary']
BA=['chenodeoxycholate','cholate','deoxycholate','glycochenodeoxycholate','glycocholate','glycodeoxycholate','lithocholate','taurochenodeoxycholate','taurocholate','taurodeoxycholate','ursodeoxycholate']
# exact id only

def make_exact(funcdf, funcvar):
 f=funcdf[meta+[funcvar]].copy(); m=mbx[meta+BA].copy()
 z=f.merge(m,on='sample_id',suffixes=('_f','_m'),how='inner',validate='one_to_one')
 for c in ['participant_id','week_num','visit_num']:
  if not (z[c+'_f'].astype(str).values==z[c+'_m'].astype(str).values).all(): raise ValueError(c+' mismatch')
 out=z[['sample_id']].copy(); out['participant_id']=z.participant_id_f; out['week_num']=z.week_num_f; out['visit_num']=z.visit_num_f; out['diagnosis_label']=z.diagnosis_label_f
 out[funcvar]=z[funcvar]
 for y in BA: out[y]=z[y]
 return out

def zlog(s):
 v=np.log1p(pd.to_numeric(s,errors='coerce').clip(lower=0)); sd=v.std(ddof=1); return (v-v.mean())/(sd if sd else 1)
rows=[]; pairs_all=[]
for branch,funcdf,funcvar in [('MGX',mgx,'Shared18_BSH'),('MTX',mtx,'Anaerostipes_hadrus_BSH')]:
 d=make_exact(funcdf,funcvar).sort_values(['participant_id','week_num','visit_num'])
 # adjacent exact matched visits
 pp=[]
 for pid,g in d.groupby('participant_id'):
  g=g.drop_duplicates('week_num',keep='last')
  a=g.to_dict('records')
  for x,y in zip(a[:-1],a[1:]):
   dt=float(y['week_num']-x['week_num'])
   if dt<=0: continue
   for met in BA:
    pp.append({'branch':branch,'function':funcvar,'metabolite':met,'participant_id':pid,'sample_t':x['sample_id'],'sample_t1':y['sample_id'],'week_t':x['week_num'],'dt_weeks':dt,'x_t':x[funcvar],'x_t1':y[funcvar],'y_t':x[met],'y_t1':y[met]})
 p=pd.DataFrame(pp)
 pairs_all.append(p)
 xdist=zlog(d[funcvar]); xmap=dict(zip(d.sample_id,xdist))
 for met,g in p.groupby('metabolite'):
  ydist=zlog(d[met]); ymap=dict(zip(d.sample_id,ydist))
  q=g.copy(); q['x_t_z']=q.sample_t.map(xmap);q['x_t1_z']=q.sample_t1.map(xmap);q['y_t_z']=q.sample_t.map(ymap);q['y_t1_z']=q.sample_t1.map(ymap)
  q=q.dropna(subset=['x_t_z','x_t1_z','y_t_z','y_t1_z'])
  for direction in ['function_to_metabolite','metabolite_to_function']:
   pred='x_t_z' if direction=='function_to_metabolite' else 'y_t_z'; base='y_t_z' if direction=='function_to_metabolite' else 'x_t_z'; outc='y_t1_z' if direction=='function_to_metabolite' else 'x_t1_z'
   inf=int((q.groupby('participant_id')[pred].nunique()>1).sum())
   r={'branch':branch,'function':funcvar,'metabolite':met,'direction':direction,'n_transitions':len(q),'n_participants':q.participant_id.nunique(),'n_informative_predictor_participants':inf,'median_gap_weeks':q.dt_weeks.median()}
   if len(q)>=20 and q.participant_id.nunique()>=10 and inf>=5:
    q2=q.copy(); q2['week_z']=(q2.week_t-q2.week_t.mean())/(q2.week_t.std(ddof=1) or 1);q2['dt_z']=(q2.dt_weeks-q2.dt_weeks.mean())/(q2.dt_weeks.std(ddof=1) or 1);q2['pred']=q2[pred];q2['base']=q2[base];q2['out']=q2[outc]
    try:
     fit=smf.ols('out ~ pred + base + week_z + dt_z + C(participant_id)',data=q2).fit(cov_type='cluster',cov_kwds={'groups':q2.participant_id,'use_correction':True})
     ci=fit.conf_int().loc['pred'];r.update({'beta_std':fit.params['pred'],'ci_low':ci.iloc[0],'ci_high':ci.iloc[1],'p':fit.pvalues['pred'],'status':'estimated'})
    except Exception as e:r.update({'beta_std':np.nan,'ci_low':np.nan,'ci_high':np.nan,'p':np.nan,'status':'failed '+str(e)[:100]})
   else:r.update({'beta_std':np.nan,'ci_low':np.nan,'ci_high':np.nan,'p':np.nan,'status':'insufficient within-person variation'})
   rows.append(r)
res=pd.DataFrame(rows)
res['q_branch_direction']=np.nan;res['q_global_direction']=np.nan
for (br,di),g in res.groupby(['branch','direction']):
 m=g.p.notna()
 if m.any():res.loc[g.index[m],'q_branch_direction']=multipletests(g.loc[m,'p'],method='fdr_bh')[1]
for di,g in res.groupby('direction'):
 m=g.p.notna()
 if m.any():res.loc[g.index[m],'q_global_direction']=multipletests(g.loc[m,'p'],method='fdr_bh')[1]
res.to_csv(OUT+'/08_BA_substrate_product_crosslag.csv',index=False)
pd.concat(pairs_all,ignore_index=True).to_csv(OUT+'/09_BA_crosslag_pairs.csv',index=False)
print(res.sort_values(['branch','direction','q_branch_direction']).to_string(index=False))
