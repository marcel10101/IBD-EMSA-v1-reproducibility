import os, re, zipfile
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get('EMSA_DATA_DIR', SCRIPT_DIR)
OUT = os.environ.get('EMSA_SPECIES_OUTPUT_DIR', os.path.join(BASE, 'BA_SCFA_next_step_species_longitudinal_20261202'))
os.makedirs(OUT, exist_ok=True)
SHARED = os.environ.get('EMSA_SHARED_FUNCTION_DIR', os.path.join(BASE, 'BA_SCFA_shared_function_analysis_20261202'))
if not os.path.isdir(SHARED):
    SHARED = SCRIPT_DIR
SPECIES = OUT if os.path.isfile(os.path.join(OUT, '05_MGX_species_scores_by_sample.csv')) else SCRIPT_DIR

def load(prefix):
 z=np.load(os.path.join(BASE,prefix+'_X.npz'))
 X=csr_matrix((z['data'],z['indices'],z['indptr']),shape=tuple(z['shape']))
 m=pd.read_csv(os.path.join(BASE,prefix+'_metadata.csv')); f=pd.read_csv(os.path.join(BASE,prefix+'_features.csv'))
 return X,m,f

def z(x):
 x=np.asarray(x,float); sd=np.nanstd(x,ddof=1)
 return (x-np.nanmean(x))/sd if sd and np.isfinite(sd) else np.zeros_like(x)

def fit_fe(d,y,x,covars=None,minn=40,minp=15):
 covars=covars or []
 cols=['participant_id','week_num',y,x]+covars
 d=d[cols].dropna().copy()
 if len(d)<minn or d.participant_id.nunique()<minp: return None
 d['yz']=z(np.log1p(np.clip(d[y].astype(float),0,None)))
 d['xz']=z(np.log1p(np.clip(d[x].astype(float),0,None)))
 d['weekz']=z(d.week_num.fillna(d.week_num.median()).astype(float))
 for c in covars: d[c+'_z']=z(np.log1p(np.clip(d[c].astype(float),0,None)))
 formula='yz ~ xz + weekz + C(participant_id)' + ''.join(' + '+c+'_z' for c in covars)
 try:
  r=ols(formula,d).fit(cov_type='cluster',cov_kwds={'groups':d.participant_id})
  ci=r.conf_int().loc['xz']
  return {'n':len(d),'participants':d.participant_id.nunique(),'beta':r.params['xz'],'se':r.bse['xz'],'lo':ci.iloc[0],'hi':ci.iloc[1],'p':r.pvalues['xz'],'formula':formula}
 except Exception as e: return {'error':str(e)}

def delta_corr(d,x,y):
 d=d.sort_values(['participant_id','week_num','visit_num']).copy()
 d['dx']=d.groupby('participant_id')[x].diff(); d['dy']=d.groupby('participant_id')[y].diff()
 d=d.dropna(subset=['dx','dy'])
 if len(d)<10 or d.dx.nunique()<2 or d.dy.nunique()<2: return {'n_pairs':len(d),'n_participants':d.participant_id.nunique(),'rho':np.nan,'p':np.nan}
 r,p=spearmanr(d.dx,d.dy)
 return {'n_pairs':len(d),'n_participants':d.participant_id.nunique(),'rho':r,'p':p}

# Load relevant branches
mgx,mgxm,mgxf=load('MGX_EC_function_branch')
tax,taxm,taxf=load('MGX_taxonomy_branch')
mtx,mtxm,mtxf=load('MTX_EC_activity_branch')
mtxp,mtxpm,mtxpf=load('MTX_pathway_activity_branch')
mbx,mbxm,mbxf=load('MBX_metabolomics_branch')

# Load species scores already generated
mgxs=pd.read_csv(os.path.join(SPECIES,'05_MGX_species_scores_by_sample.csv'))
mtxs=pd.read_csv(os.path.join(SPECIES,'06_MTX_species_scores_by_sample.csv'))

# taxonomic abundance proxy: exact species if available, otherwise genus
species_taxon={'Bacteroides ovatus':('Bacteroides genus',20),'Bacteroides xylanisolvens':('Bacteroides genus',20),'Bacteroides faecis':('Bacteroides genus',20),'Anaerostipes hadrus':('Anaerostipes hadrus species',55)}
tax_scores=taxm.copy()
for sp,(label,ix) in species_taxon.items():
 tax_scores[sp.replace(' ','_')+'_taxon_abundance']=np.asarray(tax[:,ix].toarray()).ravel()

# merge taxon abundance with MGX function scores by exact sample_id
mgx_tax=mgxs.merge(tax_scores[['sample_id']+[sp.replace(' ','_')+'_taxon_abundance' for sp in species_taxon]],on='sample_id',how='inner',validate='one_to_one')

# For each top species, compare naive vs adjusted co-function association
rows=[]
for sp in ['Bacteroides ovatus','Bacteroides xylanisolvens','Bacteroides faecis','Anaerostipes hadrus']:
 k=sp.replace(' ','_'); b=k+'_BSH'; t=k+'_butyrate_strict'; taxcol=k+'_taxon_abundance'
 # only model if terminal feature exists and nonzero
 if mgx_tax[t].sum()==0: continue
 naive=fit_fe(mgx_tax,t,b,[],minn=50,minp=20)
 adj=fit_fe(mgx_tax,t,b,[taxcol],minn=50,minp=20)
 rows.append({'branch':'MGX','species':sp,'taxon_proxy':species_taxon[sp][0],'same_sample_codetection':int(((mgx_tax[b]>0)&(mgx_tax[t]>0)).sum()),'taxon_positive_samples':int((mgx_tax[taxcol]>0).sum()),'naive_beta':naive.get('beta') if naive else np.nan,'naive_p':naive.get('p') if naive else np.nan,'taxon_adjusted_beta':adj.get('beta') if adj else np.nan,'taxon_adjusted_p':adj.get('p') if adj else np.nan,'taxon_adjusted_ci_low':adj.get('lo') if adj else np.nan,'taxon_adjusted_ci_high':adj.get('hi') if adj else np.nan,'n_samples':adj.get('n') if adj else np.nan,'n_participants':adj.get('participants') if adj else np.nan})

# A.hadrus MTX pathway co-activity adjusted for species abundance proxy
# Align MTX pathway PWY-5676 with MTX EC sample table, then with MGX taxonomy by sample_id
pidx=mtxpf[mtxpf.feature_id.str.startswith('PWY-5676:',na=False) & mtxpf.feature_id.map(lambda s: isinstance(s,str) and s.split('|')[-1].endswith('s__Anaerostipes_hadrus'))].feature_index.astype(int).tolist()
if pidx:
 pwy=np.asarray(mtxp[:,pidx].sum(axis=1)).ravel()
 pwy_df=mtxpm[['sample_id','participant_id','week_num','visit_num']].copy(); pwy_df['A_hadrus_PWY5676']=pwy
 # MTX BSH abundance
 bsh_ix=mtxf[mtxf.feature_id.str.startswith('3.5.1.24:',na=False) & mtxf.feature_id.map(lambda s: isinstance(s,str) and s.split('|')[-1].endswith('s__Anaerostipes_hadrus'))].feature_index.astype(int).tolist()
 bsh=np.asarray(mtx[:,bsh_ix].sum(axis=1)).ravel()
 mtxd=mtxm[['sample_id','participant_id','week_num','visit_num']].copy(); mtxd['A_hadrus_BSH']=bsh
 mtxd=mtxd.merge(pwy_df[['sample_id','A_hadrus_PWY5676']],on='sample_id',how='inner',validate='one_to_one')
 mtxd=mtxd.merge(tax_scores[['sample_id','Anaerostipes_hadrus_taxon_abundance']],on='sample_id',how='inner',validate='one_to_one')
 naive=fit_fe(mtxd,'A_hadrus_PWY5676','A_hadrus_BSH',[],minn=50,minp=20)
 adj=fit_fe(mtxd,'A_hadrus_PWY5676','A_hadrus_BSH',['Anaerostipes_hadrus_taxon_abundance'],minn=50,minp=20)
 rows.append({'branch':'MTX pathway','species':'Anaerostipes hadrus','taxon_proxy':'Anaerostipes hadrus species','same_sample_codetection':int(((mtxd.A_hadrus_BSH>0)&(mtxd.A_hadrus_PWY5676>0)).sum()),'taxon_positive_samples':int((mtxd.Anaerostipes_hadrus_taxon_abundance>0).sum()),'naive_beta':naive.get('beta') if naive else np.nan,'naive_p':naive.get('p') if naive else np.nan,'taxon_adjusted_beta':adj.get('beta') if adj else np.nan,'taxon_adjusted_p':adj.get('p') if adj else np.nan,'taxon_adjusted_ci_low':adj.get('lo') if adj else np.nan,'taxon_adjusted_ci_high':adj.get('hi') if adj else np.nan,'n_samples':adj.get('n') if adj else np.nan,'n_participants':adj.get('participants') if adj else np.nan})

adjdf=pd.DataFrame(rows)
# FDR across taxon-adjusted tests
if len(adjdf): adjdf['taxon_adjusted_q']=multipletests(adjdf.taxon_adjusted_p.fillna(1),method='fdr_bh')[1]
adjdf.to_csv(os.path.join(OUT,'11_species_cofunction_adjusted_for_taxon_abundance.csv'),index=False)

# First differences across matched omics
mbx_sel=pd.read_csv(os.path.join(SHARED,'10_MBX_selected_metabolites_by_sample.csv'))

def norm(s): return re.sub(r'_P$','',str(s))
def match(a,b):
 # This supplementary workflow uses exact raw sample_id matches only.
 m=a.merge(b,on='sample_id',suffixes=('_a','_b'),how='inner',validate='one_to_one')
 m['sample_id_a']=m['sample_id']; m['sample_id_b']=m['sample_id']; m['match_type']='exact'
 for c in ['participant_id','week_num','visit_num']:
  if c+'_a' in m: m[c]=m[c+'_a']
 return m

# use only exact matches as primary for metabolite and HI4
hi=pd.read_csv(os.path.join(BASE,'EMSA_optimized_high_information_fusion_sample_scores.csv'))
hi=hi[hi.model_name.eq('EMSA_HI4_MBX_HostTX_Serology_MPX_ge2')][['sample_id','participant_id','EMSA_HI_state_score']].copy()
hi['week_num']=np.nan;hi['visit_num']=np.nan
# attach week/visit from MBX metadata for HI
hi=hi.drop(columns=['week_num','visit_num']).merge(mbxm[['sample_id','week_num','visit_num']],on='sample_id',how='left',validate='one_to_one')

# Create sample tables with functions and outcomes
mgx_mbx=match(mgxs,mbx_sel); mgx_mbx=mgx_mbx[mgx_mbx.match_type.eq('exact')].copy()
mtx_mbx=match(mtxs,mbx_sel); mtx_mbx=mtx_mbx[mtx_mbx.match_type.eq('exact')].copy()
mgx_hi=match(mgxs,hi); mgx_hi=mgx_hi[mgx_hi.match_type.eq('exact')].copy()
mtx_hi=match(mtxs,hi); mtx_hi=mtx_hi[mtx_hi.match_type.eq('exact')].copy()

# first-difference correlations
fd=[]
def add_fd(df,branch,x,y,label):
 if x not in df or y not in df: return
 r=delta_corr(df,x,y)
 fd.append({'branch':branch,'function_score':label,'outcome':y,'n_pairs':r['n_pairs'],'n_participants':r['n_participants'],'delta_spearman_rho':r['rho'],'delta_p':r['p']})

# MGX BSH scores vs conjugated BA changes; Bacteroides and pooled BSH
for x,label in [('Shared18_BSH','All18_BSH'),('Top3_Bacteroides_BSH','Top3_Bacteroides_BSH'),('Anaerostipes_hadrus_BSH','Anaerostipes_hadrus_BSH'),('Bacteroides_ovatus_BSH','Bacteroides_ovatus_BSH')]:
 for y in ['taurocholate','taurochenodeoxycholate','glycocholate','glycochenodeoxycholate']:
  add_fd(mgx_mbx,'MGX',x,y,label)
# MTX A.hadrus PWY pathway and BSH vs metabolites
for x,label in [('Anaerostipes_hadrus_PWY5676','A_hadrus_PWY5676'),('Anaerostipes_hadrus_BSH','A_hadrus_BSH'),('Shared18_BSH','All18_BSH')]:
 for y in ['butyrate','taurocholate','taurochenodeoxycholate']:
  add_fd(mtx_mbx,'MTX',x,y,label)
# Microbial function changes vs HI4 state score
for x,label in [('Shared18_BSH','All18_BSH'),('Top3_Bacteroides_BSH','Top3_Bacteroides_BSH'),('Anaerostipes_hadrus_BSH','A_hadrus_BSH')]:
 add_fd(mgx_hi,'MGX',x,'EMSA_HI_state_score',label)
for x,label in [('Anaerostipes_hadrus_PWY5676','A_hadrus_PWY5676'),('Anaerostipes_hadrus_BSH','A_hadrus_BSH'),('Shared18_BSH','All18_BSH')]:
 add_fd(mtx_hi,'MTX',x,'EMSA_HI_state_score',label)

fddf=pd.DataFrame(fd)
if len(fddf):
 fddf['delta_q']=multipletests(fddf.delta_p.fillna(1),method='fdr_bh')[1]
fddf.to_csv(os.path.join(OUT,'12_patient_within_person_first_difference_correlations.csv'),index=False)

# Update report addendum
lines=[]
lines.append('# 补充分析：控制菌体丰度后的双功能关联与患者内差值分析\n')
lines.append('## 1. 为什么增加菌体丰度调整\n')
lines.append('同一物种的BSH与丁酸相关酶丰度可能只是随该菌本身丰度共同升降。为避免把“菌量变化”误判为“功能协同”，使用MGX taxonomy矩阵中的Bacteroides属丰度作为3种Bacteroides候选的近似菌量代理，使用Anaerostipes hadrus物种级丰度作为该物种代理，在参与者固定效应模型中调整该丰度。该调整仍有局限：属水平代理不是对应Bacteroides种的绝对丰度，且不同组学丰度的测量尺度不同。\n')
lines.append(adjdf.to_markdown(index=False))
lines.append('\n## 2. 患者内相邻访视差值关联\n')
lines.append('按患者和week/visit排序，计算相邻访视的功能变化量与代谢物/HI4状态变化量之间的Spearman相关。仅使用精确sample ID匹配的跨组学样本。\n')
lines.append(fddf.to_markdown(index=False))
lines.append('\n## 3. 解释边界\n')
lines.append('- 物种丰度调整是敏感性分析，不能完全消除菌量混杂。\n- 一阶差分分析仍是观察性关联，不能确定方向性或因果。\n- HI4分数包含MBX组学输入，HI4变化与MBX胆汁酸/SCFA变化的关联不是独立验证；与MGX/MTX功能的关系也需考虑模型构成。\n')
with open(os.path.join(OUT,'补充分析_菌量调整与患者内差值.md'),'w',encoding='utf-8') as f: f.write('\n'.join(lines))

# rebuild zip including all files
zip_path=os.path.join(BASE,'BA_SCFA_next_step_species_longitudinal_20261202.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as zf:
 for fn in os.listdir(OUT): zf.write(os.path.join(OUT,fn),arcname=os.path.join(os.path.basename(OUT),fn))
print('TAXON ADJUSTED\n',adjdf.to_string(index=False))
print('\nFIRST DIFFERENCES\n',fddf.to_string(index=False))
print('\nZIP',zip_path,os.path.getsize(zip_path))

# Additional taxon-adjusted patient-level models and interval-normalized first differences
# Rebuild cross-modal tables with taxon abundance proxy

def fit_fe_taxon(d,y,x,taxon,minn=50,minp=20):
    cols=['participant_id','week_num',y,x,taxon]
    d=d[cols].dropna().copy()
    if len(d)<minn or d.participant_id.nunique()<minp: return None
    # require within-person variation in x and y
    if (d.groupby('participant_id')[x].nunique()>1).sum()<10 or (d.groupby('participant_id')[y].nunique()>1).sum()<10: return None
    d['yz']=z(np.log1p(np.clip(d[y].astype(float),0,None)))
    d['xz']=z(np.log1p(np.clip(d[x].astype(float),0,None)))
    d['tz']=z(np.log1p(np.clip(d[taxon].astype(float),0,None)))
    d['weekz']=z(d.week_num.fillna(d.week_num.median()).astype(float))
    r=ols('yz ~ xz + tz + weekz + C(participant_id)',d).fit(cov_type='cluster',cov_kwds={'groups':d.participant_id})
    ci=r.conf_int().loc['xz']
    return {'n_samples':len(d),'n_participants':d.participant_id.nunique(),'n_var_x_participants':int((d.groupby('participant_id')[x].nunique()>1).sum()),'n_var_y_participants':int((d.groupby('participant_id')[y].nunique()>1).sum()),'beta_std':r.params['xz'],'se':r.bse['xz'],'ci_low':ci.iloc[0],'ci_high':ci.iloc[1],'p':r.pvalues['xz']}

# Cross-modal exact-only matches for candidate-specific BSH and metabolite associations
adj_assoc=[]
for branch, func_df, mbx_df, bsh_name_map, taxcol_map in [
    ('MGX',mgxs,mbx_sel,{'Bacteroides_ovatus_BSH':'Bacteroides_ovatus_BSH','Bacteroides_xylanisolvens_BSH':'Bacteroides_xylanisolvens_BSH','Anaerostipes_hadrus_BSH':'Anaerostipes_hadrus_BSH'}, {'Bacteroides_ovatus_BSH':'Bacteroides_ovatus_taxon_abundance','Bacteroides_xylanisolvens_BSH':'Bacteroides_xylanisolvens_taxon_abundance','Anaerostipes_hadrus_BSH':'Anaerostipes_hadrus_taxon_abundance'}),
    ('MTX',mtxs,mbx_sel,{'Anaerostipes_hadrus_BSH':'Anaerostipes_hadrus_BSH','Anaerostipes_hadrus_PWY5676':'Anaerostipes_hadrus_PWY5676'}, {'Anaerostipes_hadrus_BSH':'Anaerostipes_hadrus_taxon_abundance','Anaerostipes_hadrus_PWY5676':'Anaerostipes_hadrus_taxon_abundance'})
]:
    m=match(func_df,mbx_df); m=m[m.match_type.eq('exact')].copy()
    m=m.merge(tax_scores[['sample_id']+list(set(taxcol_map.values()))],on='sample_id_a',how='left',left_on='sample_id_a',right_on='sample_id',suffixes=('','_tax')) if False else m
    # Add taxon abundance by normalized sample key; avoid ambiguous IDs
    tax_temp=tax_scores.copy()
    m=m.merge(tax_temp[['sample_id']+list(set(taxcol_map.values()))],left_on='sample_id_a',right_on='sample_id',how='left',validate='one_to_one',suffixes=('','_tax'))
    for fname,x in bsh_name_map.items():
        taxcol=taxcol_map[fname]
        targets=['taurocholate','taurochenodeoxycholate','glycocholate','glycochenodeoxycholate'] if 'BSH' in fname else ['butyrate','deoxycholate','lithocholate']
        for y in targets:
            if x not in m or taxcol not in m: continue
            res=fit_fe_taxon(m,y,x,taxcol,minn=50,minp=20)
            if res:
                adj_assoc.append({'branch':branch,'function_score':fname,'metabolite':y,'taxon_covariate':taxcol,**res})
adj_assoc=pd.DataFrame(adj_assoc)
if len(adj_assoc): adj_assoc['q']=multipletests(adj_assoc.p,method='fdr_bh')[1]
adj_assoc.to_csv(os.path.join(OUT,'13_taxon_adjusted_function_metabolite_associations.csv'),index=False)

# Interval-normalized first differences, with adjustment for taxon abundance changes

def delta_rate_table(d,x,y,taxon=None):
    cols=['participant_id','week_num','visit_num',x,y]+([taxon] if taxon else [])
    q=d[cols].dropna().sort_values(['participant_id','week_num','visit_num']).copy()
    g=q.groupby('participant_id')
    q['dt']=g.week_num.diff()
    q['dx']=g[x].diff()/q.dt
    q['dy']=g[y].diff()/q.dt
    if taxon:
        q['dtaxon']=g[taxon].diff()/q.dt
    q=q[(q.dt>0)&q.dx.notna()&q.dy.notna()]
    return q

rate_results=[]
for branch,df,items in [
    ('MGX',mgxs,[('Shared18_BSH','taurocholate',None),('Shared18_BSH','taurochenodeoxycholate',None),('Bacteroides_ovatus_BSH','taurocholate','Bacteroides_ovatus_taxon_abundance'),('Anaerostipes_hadrus_BSH','taurocholate','Anaerostipes_hadrus_taxon_abundance')]),
    ('MTX',mtxs,[('Anaerostipes_hadrus_BSH','taurocholate','Anaerostipes_hadrus_taxon_abundance'),('Anaerostipes_hadrus_BSH','taurochenodeoxycholate','Anaerostipes_hadrus_taxon_abundance'),('Anaerostipes_hadrus_PWY5676','butyrate','Anaerostipes_hadrus_taxon_abundance'),('Anaerostipes_hadrus_PWY5676','deoxycholate','Anaerostipes_hadrus_taxon_abundance'),('Anaerostipes_hadrus_PWY5676','lithocholate','Anaerostipes_hadrus_taxon_abundance')])
]:
    # exact-only matches
    m=match(df,mbx_sel); m=m[m.match_type.eq('exact')].copy()
    tax_temp=tax_scores.copy()
    m=m.merge(tax_temp[['sample_id','Bacteroides_ovatus_taxon_abundance','Anaerostipes_hadrus_taxon_abundance']],left_on='sample_id_a',right_on='sample_id',how='left',validate='one_to_one',suffixes=('','_tax'))
    for x,y,taxcol in items:
        if x not in m or y not in m: continue
        q=delta_rate_table(m,x,y,taxcol if taxcol else None)
        if len(q)<10 or q.dx.nunique()<2 or q.dy.nunique()<2: continue
        rho,p=spearmanr(q.dx,q.dy)
        # partial first-difference model with taxon abundance change if supplied
        beta=lo=hi=p_adj=np.nan
        if taxcol and 'dtaxon' in q and q.dtaxon.nunique()>1 and q.dx.nunique()>1:
            q['dxz']=z(q.dx); q['dyz']=z(q.dy); q['dtaxon_z']=z(q.dtaxon)
            fit=ols('dyz ~ dxz + dtaxon_z',q).fit(cov_type='cluster',cov_kwds={'groups':q.participant_id})
            ci=fit.conf_int().loc['dxz']; beta=fit.params['dxz'];lo=ci.iloc[0];hi=ci.iloc[1];p_adj=fit.pvalues['dxz']
        rate_results.append({'branch':branch,'function_score':x,'outcome':y,'taxon_adjusted':bool(taxcol),'n_pairs':len(q),'n_participants':q.participant_id.nunique(),'delta_per_week_spearman_rho':rho,'delta_per_week_p':p,'delta_per_week_adjusted_beta':beta,'adjusted_ci_low':lo,'adjusted_ci_high':hi,'adjusted_p':p_adj})
rate_df=pd.DataFrame(rate_results)
if len(rate_df):
    rate_df['delta_q']=multipletests(rate_df.delta_per_week_p,method='fdr_bh')[1]
    valid=rate_df.adjusted_p.notna()
    rate_df['adjusted_q']=np.nan
    if valid.any(): rate_df.loc[valid,'adjusted_q']=multipletests(rate_df.loc[valid,'adjusted_p'],method='fdr_bh')[1]
rate_df.to_csv(os.path.join(OUT,'14_interval_normalized_first_difference_taxon_adjusted.csv'),index=False)

# Patient-aggregated mean interval changes to avoid treating repeated intervals as independent evidence
patient_change_rows=[]
mtx_exact_tax=mtx_mbx.merge(tax_scores[['sample_id','Anaerostipes_hadrus_taxon_abundance']],left_on='sample_id_a',right_on='sample_id',how='left',validate='one_to_one')
for outcome in ['taurocholate','taurochenodeoxycholate','glycocholate','glycochenodeoxycholate','succinate','butyrate','propionate']:
    d=mtx_exact_tax[['participant_id','week_num','visit_num','Anaerostipes_hadrus_BSH',outcome,'Anaerostipes_hadrus_taxon_abundance']].dropna().sort_values(['participant_id','week_num','visit_num']).copy()
    g=d.groupby('participant_id')
    d['dt']=g.week_num.diff()
    d['dx']=g.Anaerostipes_hadrus_BSH.diff()/d.dt
    d['dy']=g[outcome].diff()/d.dt
    d['dtaxon']=g.Anaerostipes_hadrus_taxon_abundance.diff()/d.dt
    d=d[(d.dt>0)&d.dx.notna()&d.dy.notna()]
    pdat=d.groupby('participant_id').agg(dx=('dx','mean'),dy=('dy','mean'),dtaxon=('dtaxon','mean'),n_intervals=('dx','size')).dropna()
    pdat=pdat[pdat.dx.abs()>0]
    if len(pdat)>=5:
        rho,pv=spearmanr(pdat.dx,pdat.dy)
        pdat['dxz']=z(pdat.dx);pdat['dyz']=z(pdat.dy);pdat['dtaxon_z']=z(pdat.dtaxon)
        fit=ols('dyz ~ dxz + dtaxon_z',pdat).fit()
        ci=fit.conf_int().loc['dxz']
        patient_change_rows.append({'branch':'MTX','function_score':'Anaerostipes_hadrus_BSH','outcome':outcome,'n_participants_with_nonzero_mean_BSH_change':len(pdat),'total_exact_matched_participants':mtx_exact_tax.participant_id.nunique(),'spearman_rho_patient_mean_rates':rho,'spearman_p':pv,'taxon_adjusted_beta_std':fit.params['dxz'],'taxon_adjusted_ci_low':ci.iloc[0],'taxon_adjusted_ci_high':ci.iloc[1],'taxon_adjusted_p':fit.pvalues['dxz']})
patient_change_df=pd.DataFrame(patient_change_rows)
if len(patient_change_df):
    patient_change_df['spearman_q']=multipletests(patient_change_df.spearman_p,method='fdr_bh')[1]
    patient_change_df['adjusted_q']=multipletests(patient_change_df.taxon_adjusted_p,method='fdr_bh')[1]
patient_change_df.to_csv(os.path.join(OUT,'15_patient_aggregated_change_correlations.csv'),index=False)

# Addendum
add=[]
add.append('# 补充结果：菌体丰度调整与按时间间隔标准化的纵向变化\n')
add.append('## 1. 功能共变在调整菌体丰度后是否仍存在？\n')
add.append(adjdf.to_markdown(index=False))
add.append('\n## 2. 菌体丰度调整后的功能—代谢物患者内关联\n')
add.append(adj_assoc.to_markdown(index=False) if len(adj_assoc) else '无可估计模型。')
add.append('\n## 3. 按相邻访视时间间隔标准化的变化率相关\n')
add.append(rate_df.to_markdown(index=False) if len(rate_df) else '无可估计模型。')
add.append('\n## 4. 结论边界\n')
add.append('- Bacteroides属水平丰度只能作为三种Bacteroides候选的近似菌量代理，不等同于对应物种的绝对丰度。\n- Anaerostipes hadrus有物种级taxonomy丰度代理，但MTX的PWY-5676阳性样本仅20个、涉及17名参与者，其中与BSH同样本共检出15个样本、13名参与者；相关结果需要谨慎。\n- 纵向变化率分析仅纳入精确样本ID匹配且访视间隔大于0的相邻样本。\n')
with open(os.path.join(OUT,'补充分析2_菌量调整关联与变化率分析.md'),'w',encoding='utf-8') as f: f.write('\n'.join(add))

# Include scripts in output folder
import shutil
for script_name in ('analysis_step2_species_longitudinal.py', 'analysis_step2_taxon_adjustment_and_delta.py'):
    source = os.path.join(SCRIPT_DIR, script_name)
    destination = os.path.join(OUT, script_name)
    if os.path.isfile(source) and os.path.abspath(source) != os.path.abspath(destination):
        shutil.copy2(source, destination)
# rebuild bundle
zip_path=os.path.join(BASE,'BA_SCFA_next_step_species_longitudinal_20261202.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as zf:
    for fn in os.listdir(OUT): zf.write(os.path.join(OUT,fn),arcname=os.path.join(os.path.basename(OUT),fn))
print('\nADJUSTED ASSOCIATIONS\n',adj_assoc.to_string(index=False))
print('\nINTERVAL NORMALIZED DELTAS\n',rate_df.to_string(index=False))
print('UPDATED ZIP',zip_path,os.path.getsize(zip_path))
