import os, re, json, zipfile, shutil, warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr, pearsonr
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get('EMSA_DATA_DIR', SCRIPT_DIR)
PREV = os.environ.get('EMSA_SHARED_FUNCTION_DIR', os.path.join(BASE, 'BA_SCFA_shared_function_analysis_20261202'))
if not os.path.isdir(PREV):
    PREV = SCRIPT_DIR
OUT=os.path.join(BASE,'BA_SCFA_next_step_species_longitudinal_20261202')
os.makedirs(OUT,exist_ok=True)

# ----------------------- helpers -----------------------
def load_branch(prefix):
    z=np.load(os.path.join(BASE,prefix+'_X.npz'),allow_pickle=True)
    X=csr_matrix((z['data'],z['indices'],z['indptr']),shape=tuple(z['shape']))
    meta=pd.read_csv(os.path.join(BASE,prefix+'_metadata.csv'))
    feat=pd.read_csv(os.path.join(BASE,prefix+'_features.csv'))
    assert X.shape==(len(meta),len(feat)), (prefix,X.shape,len(meta),len(feat))
    return X,meta,feat

def normalize_sid(s):
    return re.sub(r'_P$','',str(s))

def _species_exact_mask(feature_series, species):
    sp = species.replace(' ', '_')
    def is_exact(fid):
        if pd.isna(fid) or '|' not in str(fid):
            return False
        tax = str(fid).split('|')[-1]
        return tax.endswith('s__' + sp)
    return feature_series.map(is_exact)

def find_feature(feat, ec, species=None, allow_unstrat=False):
    m=feat.feature_id.str.startswith(f'{ec}:',na=False)
    if species is not None:
        m &= _species_exact_mask(feat.feature_id, species)
    elif not allow_unstrat:
        m &= feat.feature_id.str.contains('|g__',regex=False) | feat.feature_id.str.contains('|unclassified',regex=False)
    return feat.loc[m,'feature_index'].astype(int).tolist()

def find_pathway_feature(feat, pathway, species=None):
    m=feat.feature_id.str.startswith(pathway+':',na=False)
    if species:
        m &= _species_exact_mask(feat.feature_id, species)
    return feat.loc[m,'feature_index'].astype(int).tolist()

def colsum(X, idxs):
    if not idxs: return np.zeros(X.shape[0],dtype=float)
    return np.asarray(X[:,idxs].sum(axis=1)).ravel().astype(float)

def zscore(x):
    x=np.asarray(x,dtype=float)
    sd=np.nanstd(x,ddof=1)
    if not np.isfinite(sd) or sd==0: return np.zeros_like(x)
    return (x-np.nanmean(x))/sd

def fe_fit(df, y, x, min_n=40, min_p=15):
    d=df[['participant_id','week_num',x,y]].dropna().copy()
    if len(d)<min_n or d.participant_id.nunique()<min_p:
        return None
    lx=np.log1p(np.clip(d[x].astype(float),0,None))
    ly=np.log1p(np.clip(d[y].astype(float),0,None))
    if pd.Series(lx).nunique()<2 or pd.Series(ly).nunique()<2:
        return None
    d['xz']=zscore(lx)
    d['yz']=zscore(ly)
    d['week_z']=zscore(d.week_num.fillna(d.week_num.median()).astype(float))
    n_var_x=int((d.groupby('participant_id')[x].nunique()>1).sum())
    n_var_y=int((d.groupby('participant_id')[y].nunique()>1).sum())
    if n_var_x < 10 or n_var_y < 10:
        return None
    try:
        fit=ols('yz ~ xz + week_z + C(participant_id)',data=d).fit(cov_type='cluster',cov_kwds={'groups':d['participant_id']})
        ci=fit.conf_int().loc['xz']
        return {'n_samples':len(d),'n_participants':d.participant_id.nunique(),'n_var_x_participants':n_var_x,'n_var_y_participants':n_var_y,'beta_std':fit.params['xz'],'se_cluster':fit.bse['xz'],'ci_low':ci.iloc[0],'ci_high':ci.iloc[1],'p':fit.pvalues['xz'],'r2':fit.rsquared}
    except Exception:
        return None

def within_person_delta(df,x,y):
    d=df[['participant_id','week_num','visit_num',x,y]].dropna().copy()
    d=d.sort_values(['participant_id','week_num','visit_num'])
    d['dx']=d.groupby('participant_id')[x].diff()
    d['dy']=d.groupby('participant_id')[y].diff()
    d=d.dropna(subset=['dx','dy'])
    if len(d)<10 or d.dx.nunique()<2 or d.dy.nunique()<2:
        return {'n_pairs':len(d),'n_participants':d.participant_id.nunique(),'rho':np.nan,'p':np.nan}
    r,p=spearmanr(d.dx,d.dy)
    return {'n_pairs':len(d),'n_participants':d.participant_id.nunique(),'rho':r,'p':p}

def add_q(df,pcol='p',qcol='q'):
    df=df.copy()
    df[qcol]=np.nan
    ok=df[pcol].notna()
    if ok.any(): df.loc[ok,qcol]=multipletests(df.loc[ok,pcol].values,method='fdr_bh')[1]
    return df

def match_crossomics(a,b, exact_only=False, suffix='_P'):
    # Exact raw sample_id match has priority. Only unmatched rows may enter unique suffix fallback.
    aa=a.copy(); bb=b.copy()
    exact=aa.merge(bb,on='sample_id',suffixes=('_microbe','_other'),how='inner',validate='one_to_one')
    exact['sample_id_microbe']=exact['sample_id']
    exact['sample_id_other']=exact['sample_id']
    exact['match_type']='exact'
    if exact_only:
        m=exact.copy()
    else:
        matched_a=set(exact['sample_id'])
        matched_b=set(exact['sample_id'])
        ua=aa[~aa.sample_id.isin(matched_a)].copy()
        ub=bb[~bb.sample_id.isin(matched_b)].copy()
        ua['sample_key']=ua.sample_id.map(normalize_sid)
        ub['sample_key']=ub.sample_id.map(normalize_sid)
        ac=ua.sample_key.value_counts(); bc=ub.sample_key.value_counts()
        ua=ua[ua.sample_key.map(ac).eq(1)].copy()
        ub=ub[ub.sample_key.map(bc).eq(1)].copy()
        fb=ua.merge(ub,on='sample_key',suffixes=('_microbe','_other'),how='inner',validate='one_to_one')
        fb['match_type']='suffix_normalized_fallback'
        m=pd.concat([exact,fb],ignore_index=True,sort=False)
    # metadata concordance checks; use microbiome metadata as canonical
    for col in ['participant_id','week_num','visit_num','diagnosis_label']:
        ca=col+'_microbe'; cb=col+'_other'
        if ca in m.columns and cb in m.columns:
            if col=='participant_id': m['participant_mismatch']=m[ca].astype(str).ne(m[cb].astype(str))
            if col=='week_num': m['week_mismatch']=~np.isclose(pd.to_numeric(m[ca],errors='coerce'),pd.to_numeric(m[cb],errors='coerce'),equal_nan=True)
        if ca in m.columns: m[col]=m[ca]
    return m

# ----------------------- load data -----------------------
mgx,mgx_meta,mgx_feat=load_branch('MGX_EC_function_branch')
mtx,mtx_meta,mtx_feat=load_branch('MTX_EC_activity_branch')
mgxp,mgxp_meta,mgxp_feat=load_branch('MGX_pathway_function_branch')
mtxp,mtxp_meta,mtxp_feat=load_branch('MTX_pathway_activity_branch')
mbx,mbx_meta,mbx_feat=load_branch('MBX_metabolomics_branch')

# 18 species from first-pass crosswalk
cw=pd.read_csv(os.path.join(PREV,'02_shared_species_BSH_butyrate_crosswalk.csv'))
species_list=cw.species.tolist()

# EC hierarchy: strict terminal enzymes are EC 2.7.2.7 and 2.8.3.9.
# EC 2.8.3.8 is treated as broader CoA-transferase support, not strict butyrate-specific terminal evidence.
strict_butyrate_ecs=['2.7.2.7','2.8.3.9']
broad_support_ecs=['2.8.3.8','2.3.1.19']

# Extract species-level feature vectors
species_vectors={}
feature_records=[]
for branch,X,meta,feat in [('MGX',mgx,mgx_meta,mgx_feat),('MTX',mtx,mtx_meta,mtx_feat)]:
    for sp in species_list:
        key=sp.replace(' ','_')
        bidx=find_feature(feat,'3.5.1.24',sp)
        tidx=[]
        strict_ec_used=[]
        for ec in strict_butyrate_ecs:
            ix=find_feature(feat,ec,sp)
            if ix:
                tidx += ix
                strict_ec_used.append(ec)
        broadidx=[]
        broad_ec_used=[]
        for ec in broad_support_ecs:
            ix=find_feature(feat,ec,sp)
            if ix:
                broadidx += ix
                broad_ec_used.append(ec)
        bsh=colsum(X,bidx)
        strict=colsum(X,tidx)
        broad=colsum(X,broadidx)
        species_vectors[(branch,sp)] = pd.DataFrame({
            'sample_id':meta.sample_id.values,'participant_id':meta.participant_id.values,
            'week_num':meta.week_num.values,'visit_num':meta.visit_num.values,
            'diagnosis_label':meta.diagnosis_label.values,'disease_group_binary':meta.disease_group_binary.values,
            f'{key}_BSH':bsh, f'{key}_butyrate_strict':strict, f'{key}_butyrate_broad_support':broad
        })
        for label,ixs in [('BSH_EC3.5.1.24',bidx),('strict_butyrate_EC',tidx),('broad_butyrate_support_EC',broadidx)]:
            for ix in ixs:
                feature_records.append({'branch':branch,'species':sp,'feature_role':label,'feature_index':ix,'feature_id':feat.loc[feat.feature_index.eq(ix),'feature_id'].iloc[0]})

# Pathway-level species-stratified data
pathway_vectors={}
for branch,X,meta,feat in [('MGX',mgxp,mgxp_meta,mgxp_feat),('MTX',mtxp,mtxp_meta,mtxp_feat)]:
    for sp in species_list:
        for pw in ['CENTFERM-PWY','P163-PWY','PWY-5676']:
            idx=find_pathway_feature(feat,pw,sp)
            if idx:
                pathway_vectors[(branch,sp,pw)]=pd.DataFrame({'sample_id':meta.sample_id.values,'participant_id':meta.participant_id.values,'week_num':meta.week_num.values,'visit_num':meta.visit_num.values,'diagnosis_label':meta.diagnosis_label.values,'pathway_score':colsum(X,idx)})

# Species evidence tiering
species_evidence=[]
for sp in species_list:
    row={'species':sp}
    for branch in ['MGX','MTX']:
        df=species_vectors[(branch,sp)]
        bcol=f'{sp.replace(" ","_")}_BSH'; tcol=f'{sp.replace(" ","_")}_butyrate_strict'; scol=f'{sp.replace(" ","_")}_butyrate_broad_support'
        row[f'{branch}_BSH_feature_present']=bool(df[bcol].notna().any() and df[bcol].sum()>0)
        row[f'{branch}_strict_butyrate_feature_present']=bool(df[tcol].sum()>0)
        row[f'{branch}_broad_support_feature_present']=bool(df[scol].sum()>0)
        row[f'{branch}_BSH_positive_samples']=int((df[bcol]>0).sum())
        row[f'{branch}_strict_butyrate_positive_samples']=int((df[tcol]>0).sum())
        row[f'{branch}_broad_support_positive_samples']=int((df[scol]>0).sum())
        row[f'{branch}_strict_same_sample_codetection']=int(((df[bcol]>0)&(df[tcol]>0)).sum())
        row[f'{branch}_broad_same_sample_codetection']=int(((df[bcol]>0)&((df[tcol]+df[scol])>0)).sum())
        row[f'{branch}_BSH_positive_participants']=int(df.loc[df[bcol]>0,'participant_id'].nunique())
        row[f'{branch}_strict_butyrate_positive_participants']=int(df.loc[df[tcol]>0,'participant_id'].nunique())
        row[f'{branch}_strict_codetection_participants']=int(df.loc[(df[bcol]>0)&(df[tcol]>0),'participant_id'].nunique())
        row[f'{branch}_broad_codetection_participants']=int(df.loc[(df[bcol]>0)&((df[tcol]+df[scol])>0),'participant_id'].nunique())
    for branch in ['MGX','MTX']:
        for pw in ['CENTFERM-PWY','P163-PWY','PWY-5676']:
            v=pathway_vectors.get((branch,sp,pw))
            row[f'{branch}_{pw}_feature_present']=v is not None
            row[f'{branch}_{pw}_positive_samples']=int((v.pathway_score>0).sum()) if v is not None else 0
            row[f'{branch}_{pw}_positive_participants']=int(v.loc[v.pathway_score>0,'participant_id'].nunique()) if v is not None else 0
    # evidence tiers: require MGX + MTX BSH, strict terminal enzyme, and species pathway support in at least one omics layer
    bsh_both=row['MGX_BSH_feature_present'] and row['MTX_BSH_feature_present']
    strict_both=row['MGX_strict_butyrate_feature_present'] and row['MTX_strict_butyrate_feature_present']
    pathway_support=any(row[f'{br}_{pw}_positive_samples']>0 for br in ['MGX','MTX'] for pw in ['CENTFERM-PWY','P163-PWY','PWY-5676'])
    if bsh_both and strict_both and pathway_support:
        tier='Tier 1: cross-omics enzyme + pathway support'
    elif bsh_both and strict_both:
        tier='Tier 2: cross-omics enzyme annotation only'
    elif bsh_both and (row['MGX_broad_support_feature_present'] or row['MTX_broad_support_feature_present']) and pathway_support:
        tier='Tier 2: cross-omics BSH + broad CoA-transferase/pathway support'
    elif row['MGX_BSH_feature_present'] and row['MGX_strict_butyrate_feature_present']:
        tier='Tier 3: MGX-only enzyme annotation overlap'
    else:
        tier='Tier 4: incomplete / weak overlap'
    row['evidence_tier']=tier
    species_evidence.append(row)

species_evidence=pd.DataFrame(species_evidence)
species_evidence.to_csv(os.path.join(OUT,'01_species_evidence_tiering.csv'),index=False)
pd.DataFrame(feature_records).to_csv(os.path.join(OUT,'02_species_EC_feature_manifest.csv'),index=False)

# Longitudinal co-function statistics by species and branch
cofunc=[]
for branch in ['MGX','MTX']:
    for sp in species_list:
        d=species_vectors[(branch,sp)].copy()
        k=sp.replace(' ','_'); x=f'{k}_BSH'; y=f'{k}_butyrate_strict'; yb=f'{k}_butyrate_broad_support'
        for role,yy in [('strict_butyrate_EC',y),('strict_plus_broad_support',None)]:
            if role=='strict_plus_broad_support':
                d['_butyrate_total']=d[y]+d[yb]; yy='_butyrate_total'
            valid=d[[x,yy,'participant_id','week_num']].dropna()
            if len(valid)==0 or valid[yy].sum()==0: continue
            r,p=spearmanr(valid[x],valid[yy]) if valid[x].nunique()>1 and valid[yy].nunique()>1 else (np.nan,np.nan)
            fe=fe_fit(d,yy,x,min_n=30,min_p=12)
            delta=within_person_delta(d,x,yy)
            cofunc.append({'branch':branch,'species':sp,'functional_pair':role,'n_samples':len(valid),'n_participants':valid.participant_id.nunique(),'n_samples_BSH_positive':int((valid[x]>0).sum()),'n_samples_butyrate_positive':int((valid[yy]>0).sum()),'same_sample_codetection':int(((valid[x]>0)&(valid[yy]>0)).sum()),'spearman_rho_all_samples':r,'spearman_p':p,'within_person_beta_std':fe['beta_std'] if fe else np.nan,'within_person_p':fe['p'] if fe else np.nan,'within_person_CI_low':fe['ci_low'] if fe else np.nan,'within_person_CI_high':fe['ci_high'] if fe else np.nan,'within_person_n':fe['n_samples'] if fe else 0,'within_person_participants':fe['n_participants'] if fe else 0,'delta_pair_n':delta['n_pairs'],'delta_participants':delta['n_participants'],'delta_spearman_rho':delta['rho'],'delta_spearman_p':delta['p']})
cofunc=add_q(pd.DataFrame(cofunc),'within_person_p','within_person_q')
cofunc.to_csv(os.path.join(OUT,'03_species_within_person_cofunction.csv'),index=False)

# Pathway-specific within-species co-detection and within-person relationship
pathway_species_results=[]
for (branch,sp,pw),pdat in pathway_vectors.items():
    if branch not in ['MGX','MTX']: continue
    # pair BSH and pathway in same branch, join by sample_id
    sdat=species_vectors[(branch,sp)]
    k=sp.replace(' ','_'); bcol=f'{k}_BSH'
    d=sdat.merge(pdat[['sample_id','pathway_score']],on='sample_id',how='inner',validate='one_to_one')
    cod=int(((d[bcol]>0)&(d.pathway_score>0)).sum())
    fe=fe_fit(d,'pathway_score',bcol,min_n=30,min_p=12)
    r,p=spearmanr(d[bcol],d.pathway_score) if d[bcol].nunique()>1 and d.pathway_score.nunique()>1 else (np.nan,np.nan)
    pathway_species_results.append({'branch':branch,'species':sp,'pathway':pw,'n_samples':len(d),'BSH_positive_samples':int((d[bcol]>0).sum()),'pathway_positive_samples':int((d.pathway_score>0).sum()),'same_sample_codetection':cod,'spearman_rho':r,'spearman_p':p,'within_person_beta_std':fe['beta_std'] if fe else np.nan,'within_person_p':fe['p'] if fe else np.nan,'within_person_CI_low':fe['ci_low'] if fe else np.nan,'within_person_CI_high':fe['ci_high'] if fe else np.nan,'within_person_n':fe['n_samples'] if fe else 0,'within_person_participants':fe['n_participants'] if fe else 0})
pathway_species_results=add_q(pd.DataFrame(pathway_species_results),'within_person_p','within_person_q')
pathway_species_results.to_csv(os.path.join(OUT,'04_species_BSH_vs_butyrate_pathway.csv'),index=False)

# Build selected metabolite data and matched sample tables
mbx_sel=pd.read_csv(os.path.join(PREV,'10_MBX_selected_metabolites_by_sample.csv'))
# selected species score tables
mgx_scores=mgx_meta.copy()
mtx_scores=mtx_meta.copy()
for sp in species_list:
    k=sp.replace(' ','_')
    mgx_scores[f'{k}_BSH']=species_vectors[('MGX',sp)][f'{k}_BSH'].values
    mgx_scores[f'{k}_butyrate_strict']=species_vectors[('MGX',sp)][f'{k}_butyrate_strict'].values
    mgx_scores[f'{k}_butyrate_broad_support']=species_vectors[('MGX',sp)][f'{k}_butyrate_broad_support'].values
    mtx_scores[f'{k}_BSH']=species_vectors[('MTX',sp)][f'{k}_BSH'].values
    mtx_scores[f'{k}_butyrate_strict']=species_vectors[('MTX',sp)][f'{k}_butyrate_strict'].values
    mtx_scores[f'{k}_butyrate_broad_support']=species_vectors[('MTX',sp)][f'{k}_butyrate_broad_support'].values
# sum of 18 species and top species scores
for branchdf,branch in [(mgx_scores,'MGX'),(mtx_scores,'MTX')]:
    branchdf['Shared18_BSH']=branchdf[[f'{sp.replace(" ","_")}_BSH' for sp in species_list]].sum(axis=1)
    branchdf['Top3_Bacteroides_BSH']=branchdf[[f'{sp.replace(" ","_")}_BSH' for sp in ['Bacteroides ovatus','Bacteroides xylanisolvens','Bacteroides faecis']]].sum(axis=1)
    branchdf['Top3_Bacteroides_strict_butyrate']=branchdf[[f'{sp.replace(" ","_")}_butyrate_strict' for sp in ['Bacteroides ovatus','Bacteroides xylanisolvens','Bacteroides faecis']]].sum(axis=1)
    branchdf['Anaerostipes_hadrus_BSH']=branchdf['Anaerostipes_hadrus_BSH']
    branchdf['Anaerostipes_hadrus_strict_butyrate']=branchdf['Anaerostipes_hadrus_butyrate_strict']
    branchdf['Anaerostipes_hadrus_broad_support']=branchdf['Anaerostipes_hadrus_butyrate_broad_support']

# Add pathway score for A.hadrus, if available
for branch in ['MGX','MTX']:
    target=mgx_scores if branch=='MGX' else mtx_scores
    v=pathway_vectors.get((branch,'Anaerostipes hadrus','PWY-5676'))
    if v is not None:
        pathway_map=v.set_index('sample_id').pathway_score
        target['Anaerostipes_hadrus_PWY5676']=target.sample_id.map(pathway_map).fillna(0.0).values
    else:
        target['Anaerostipes_hadrus_PWY5676']=0.0

# Save feature-score matrices
mgx_scores.to_csv(os.path.join(OUT,'05_MGX_species_scores_by_sample.csv'),index=False)
mtx_scores.to_csv(os.path.join(OUT,'06_MTX_species_scores_by_sample.csv'),index=False)

# Merge MGX/MTX with MBX metabolites, exact and all valid
metab_cols=['butyrate','propionate','succinate','valerate/isovalerate','chenodeoxycholate','cholate','deoxycholate','glycochenodeoxycholate','glycocholate','glycodeoxycholate','lithocholate','taurochenodeoxycholate','taurocholate','taurodeoxycholate','ursodeoxycholate']
mgx_mbx_all=match_crossomics(mgx_scores,mbx_sel,exact_only=False)
mgx_mbx_exact=mgx_mbx_all[mgx_mbx_all.match_type.eq('exact')].copy()
mtx_mbx_all=match_crossomics(mtx_scores,mbx_sel,exact_only=False)
mtx_mbx_exact=mtx_mbx_all[mtx_mbx_all.match_type.eq('exact')].copy()

# Validate metadata concordance; exclude discordant participants/weeks from main analysis
for df in [mgx_mbx_all,mgx_mbx_exact,mtx_mbx_all,mtx_mbx_exact]:
    if 'participant_mismatch' in df.columns:
        df.drop(df[df.participant_mismatch].index,inplace=True)
    if 'week_mismatch' in df.columns:
        df.drop(df[df.week_mismatch].index,inplace=True)

# Association models: species BSH, species strict/broad enzyme, BSH+butyrate candidate scores vs BA/SCFA metabolites
assoc=[]
function_predictors={
    'MGX':{
      'Shared18_BSH':'Shared18_BSH',
      'Top3_Bacteroides_BSH':'Top3_Bacteroides_BSH',
      'B_ovatus_BSH':'Bacteroides_ovatus_BSH',
      'B_xylanisolvens_BSH':'Bacteroides_xylanisolvens_BSH',
      'B_faecis_BSH':'Bacteroides_faecis_BSH',
      'A_hadrus_BSH':'Anaerostipes_hadrus_BSH',
      'Top3_Bacteroides_butyrate_terminal':'Top3_Bacteroides_strict_butyrate',
      'A_hadrus_butyrate_terminal':'Anaerostipes_hadrus_strict_butyrate',
    },
    'MTX':{
      'Shared18_BSH':'Shared18_BSH',
      'Top3_Bacteroides_BSH':'Top3_Bacteroides_BSH',
      'B_ovatus_BSH':'Bacteroides_ovatus_BSH',
      'B_xylanisolvens_BSH':'Bacteroides_xylanisolvens_BSH',
      'B_faecis_BSH':'Bacteroides_faecis_BSH',
      'A_hadrus_BSH':'Anaerostipes_hadrus_BSH',
      'A_hadrus_butyrate_terminal':'Anaerostipes_hadrus_strict_butyrate',
      'A_hadrus_broad_support':'Anaerostipes_hadrus_broad_support',
      'A_hadrus_PWY5676':'Anaerostipes_hadrus_PWY5676',
    }
}
metab_targets=['taurocholate','taurochenodeoxycholate','glycocholate','glycochenodeoxycholate','deoxycholate','lithocholate','butyrate','propionate','succinate']
for branch,dfall,dfexact in [('MGX',mgx_mbx_all,mgx_mbx_exact),('MTX',mtx_mbx_all,mtx_mbx_exact)]:
    for matchlabel,d in [('all_valid',dfall),('exact_only',dfexact)]:
        for pname,x in function_predictors[branch].items():
            if x not in d.columns: continue
            for y in metab_targets:
                if y not in d.columns: continue
                fe=fe_fit(d,y,x,min_n=50,min_p=20)
                if fe:
                    r,p=spearmanr(d[x],d[y]) if d[x].nunique()>1 and d[y].nunique()>1 else (np.nan,np.nan)
                    assoc.append({'branch':branch,'match_set':matchlabel,'function_score':pname,'metabolite':y,'sample_spearman_rho':r,'sample_spearman_p':p,'within_person_beta_std':fe['beta_std'],'within_person_se':fe['se_cluster'],'within_person_ci_low':fe['ci_low'],'within_person_ci_high':fe['ci_high'],'within_person_p':fe['p'],'n_samples':fe['n_samples'],'n_participants':fe['n_participants']})
assoc=pd.DataFrame(assoc)
# FDR within each branch x match set x predictor family for all target tests
assoc['within_person_q']=np.nan
for (b,m),idx in assoc.groupby(['branch','match_set']).groups.items():
    valid_idx=[i for i in idx if pd.notna(assoc.loc[i,'within_person_p'])]
    if valid_idx:
        assoc.loc[valid_idx,'within_person_q']=multipletests(assoc.loc[valid_idx,'within_person_p'],method='fdr_bh')[1]
assoc.to_csv(os.path.join(OUT,'07_species_function_vs_metabolite_within_person.csv'),index=False)

# HI4 high-information model sensitivity; score contains MBX so association is interpretive, not independent validation
hi=pd.read_csv(os.path.join(BASE,'EMSA_optimized_high_information_fusion_sample_scores.csv'))
hi=hi[hi.model_name.eq('EMSA_HI4_MBX_HostTX_Serology_MPX_ge2')].copy()
hi['sample_key']=hi.sample_id.map(normalize_sid)
hi=hi[['sample_id','sample_key','participant_id','EMSA_HI_state_score','EMSA_HI_probability','model_name']]
hi_assoc=[]
for branch,df in [('MGX',mgx_scores),('MTX',mtx_scores)]:
    m=match_crossomics(df,hi,exact_only=False)
    if 'participant_mismatch' in m.columns: m=m[~m.participant_mismatch].copy()
    if 'week_mismatch' in m.columns: m=m[~m.week_mismatch].copy()
    for matchlabel,d in [('all_valid',m),('exact_only',m[m.match_type.eq('exact')].copy())]:
        for pname,x in function_predictors[branch].items():
            if x not in d.columns: continue
            fe=fe_fit(d,'EMSA_HI_state_score',x,min_n=40,min_p=15)
            if fe:
                r,p=spearmanr(d[x],d.EMSA_HI_state_score) if d[x].nunique()>1 else (np.nan,np.nan)
                hi_assoc.append({'branch':branch,'match_set':matchlabel,'function_score':pname,'outcome':'EMSA_HI4_state_score','sample_spearman_rho':r,'sample_spearman_p':p,'within_person_beta_std':fe['beta_std'],'within_person_se':fe['se_cluster'],'within_person_ci_low':fe['ci_low'],'within_person_ci_high':fe['ci_high'],'within_person_p':fe['p'],'n_samples':fe['n_samples'],'n_participants':fe['n_participants']})
hi_assoc=pd.DataFrame(hi_assoc)
if len(hi_assoc):
    hi_assoc['within_person_q']=np.nan
    for (b,m),idx in hi_assoc.groupby(['branch','match_set']).groups.items():
        valid_idx=[i for i in idx if pd.notna(hi_assoc.loc[i,'within_person_p'])]
        if valid_idx:
            hi_assoc.loc[valid_idx,'within_person_q']=multipletests(hi_assoc.loc[valid_idx,'within_person_p'],method='fdr_bh')[1]
hi_assoc.to_csv(os.path.join(OUT,'08_species_function_vs_EMSA_HI4_within_person.csv'),index=False)

# Cross-omics sample matching audit
match_audit=[]
for name,d in [('MGX_EC-MBX',mgx_mbx_all),('MTX_EC-MBX',mtx_mbx_all),('MGX_EC-HI4',match_crossomics(mgx_scores,hi,False)),('MTX_EC-HI4',match_crossomics(mtx_scores,hi,False))]:
    match_audit.append({'comparison':name,'n_matched_samples':len(d),'n_participants':d.participant_id_microbe.nunique() if 'participant_id_microbe' in d.columns else d.participant_id.nunique(),'exact_matches':int((d.match_type=='exact').sum()),'suffix_normalized_fallback':int((d.match_type!='exact').sum()),'participant_mismatch':int(d.participant_mismatch.sum()) if 'participant_mismatch' in d.columns else 0,'week_mismatch':int(d.week_mismatch.sum()) if 'week_mismatch' in d.columns else 0})
pd.DataFrame(match_audit).to_csv(os.path.join(OUT,'09_sample_matching_audit.csv'),index=False)

# Species-level pathway and enzyme evidence: focused table for top candidates
# Create a concise prioritization table for top candidate species
prior=[]
for sp in ['Anaerostipes hadrus','Bacteroides ovatus','Bacteroides xylanisolvens','Bacteroides faecis']:
    ev=species_evidence[species_evidence.species.eq(sp)].iloc[0].to_dict()
    ev['priority_rationale']={
      'Anaerostipes hadrus':'Strong biological plausibility for butyrate production; species-stratified MTX PWY-5676 plus BSH; MTX CoA-transferase EC is broader (2.8.3.8), so not strict terminal-EC confirmation.',
      'Bacteroides ovatus':'BSH + butyrate kinase EC 2.7.2.7 in both MGX and MTX; high co-detection, but species-stratified complete butyrate pathway support not detected.',
      'Bacteroides xylanisolvens':'BSH + butyrate kinase EC 2.7.2.7 in both MGX and MTX; high co-detection, but species-stratified complete butyrate pathway support not detected.',
      'Bacteroides faecis':'BSH + butyrate kinase EC 2.7.2.7 in both MGX and MTX, but MTX co-detection is sparse (8 samples); needs independent validation.'
    }[sp]
    prior.append(ev)
pd.DataFrame(prior).to_csv(os.path.join(OUT,'10_top_species_prioritization.csv'),index=False)

# Plot evidence heatmap (prevalence/co-detection)
plot=species_evidence.set_index('species')[['MGX_strict_same_sample_codetection','MTX_strict_same_sample_codetection','MGX_broad_same_sample_codetection','MTX_broad_same_sample_codetection']]
fig,ax=plt.subplots(figsize=(10,7))
im=ax.imshow(np.log1p(plot.values),aspect='auto')
ax.set_yticks(range(len(plot))); ax.set_yticklabels(plot.index,fontsize=7)
ax.set_xticks(range(plot.shape[1])); ax.set_xticklabels(plot.columns,rotation=35,ha='right',fontsize=8)
ax.set_title('Species-level same-sample co-detection (log1p counts)')
fig.colorbar(im,ax=ax,label='log(1 + co-detected samples)')
fig.tight_layout(); fig.savefig(os.path.join(OUT,'Figure1_species_cofunction_evidence.png'),dpi=220); plt.close(fig)

# Forest plot for within-person associations with HI4
if len(hi_assoc):
    pp=hi_assoc[(hi_assoc.match_set=='exact_only')].copy()
    pp=pp.sort_values('within_person_beta_std')
    if len(pp):
        fig,ax=plt.subplots(figsize=(8,max(4,0.35*len(pp))))
        y=np.arange(len(pp))
        ax.errorbar(pp.within_person_beta_std,y,xerr=[pp.within_person_beta_std-pp.within_person_ci_low,pp.within_person_ci_high-pp.within_person_beta_std],fmt='o',capsize=3)
        ax.axvline(0,linestyle='--',linewidth=1)
        ax.set_yticks(y); ax.set_yticklabels(pp.branch+' | '+pp.function_score,fontsize=8)
        ax.set_xlabel('Within-person standardized beta (95% CI)')
        ax.set_title('Microbial function vs high-information EMSA-HI4 score')
        fig.tight_layout(); fig.savefig(os.path.join(OUT,'Figure2_within_person_HI4_associations.png'),dpi=220); plt.close(fig)

# Results report
report=[]
report.append('# 下一阶段分析：共同功能菌可信度与患者内纵向关联\n')
report.append('分析日期：2026-12-02\n')
report.append('## 1. 本轮分析定位\n')
report.append('本轮不再扩展候选菌，而是对第一轮18种候选菌进行EC功能严格分层、MetaCyc物种分层通路复核，并检验患者内BSH/丁酸功能变化与代谢物、EMSA-HI4分数的关联。所有结论均为观察性证据。\n')
report.append('## 2. 严格酶学定义的修正\n')
report.append('- BSH：EC 3.5.1.24。\n- 严格丁酸相关终末酶：EC 2.7.2.7（butyrate kinase）和EC 2.8.3.9（butyrate--acetoacetate CoA-transferase）。\n- EC 2.8.3.8（acetate CoA-transferase）不纳入严格终末酶主定义，仅作为宽口径CoA-transferase支持证据。\n- 另检查物种分层MetaCyc丁酸通路：CENTFERM-PWY、P163-PWY、PWY-5676。\n')
report.append('## 3. 候选菌可信度分层\n')
report.append(species_evidence[['species','MGX_BSH_positive_samples','MGX_strict_butyrate_positive_samples','MGX_strict_same_sample_codetection','MTX_BSH_positive_samples','MTX_strict_butyrate_positive_samples','MTX_strict_same_sample_codetection','MTX_broad_support_positive_samples','MTX_PWY-5676_positive_samples','MTX_PWY-5676_positive_participants','evidence_tier']].to_markdown(index=False))
report.append('\n\n### 优先候选的解释\n')
report.append(pd.DataFrame(prior)[['species','evidence_tier','priority_rationale']].to_markdown(index=False))
report.append('\n')
report.append('## 4. 患者内同菌双功能共变\n')
if len(cofunc):
    report.append(cofunc[['branch','species','functional_pair','n_samples','n_participants','same_sample_codetection','spearman_rho_all_samples','within_person_beta_std','within_person_p','within_person_q','delta_pair_n','delta_spearman_rho','delta_spearman_p']].to_markdown(index=False))
else: report.append('未得到可估计的物种级同菌共变模型。\n')
report.append('\n## 5. 同菌BSH与物种分层丁酸通路\n')
if len(pathway_species_results): report.append(pathway_species_results.to_markdown(index=False))
else: report.append('未发现候选菌的物种分层丁酸通路特征。\n')
report.append('\n## 6. 微生物功能与胆汁酸/SCFA代谢物的患者内关联\n')
if len(assoc):
    top=assoc.sort_values('within_person_q').head(35)
    report.append(top[['branch','match_set','function_score','metabolite','within_person_beta_std','within_person_ci_low','within_person_ci_high','within_person_p','within_person_q','n_samples','n_participants']].to_markdown(index=False))
else: report.append('没有满足样本量条件的模型。\n')
report.append('\n## 7. 与EMSA-HI4分数的患者内关联\n')
report.append('EMSA-HI4使用 `EMSA_HI4_MBX_HostTX_Serology_MPX_ge2` 的 `EMSA_HI_state_score`。该分数本身包含MBX，因此与胆汁酸/SCFA代谢物的关系不能作为独立验证；微生物功能分支不直接进入该HI4模型，但仍应将结果解释为关联。\n')
if len(hi_assoc):
    report.append(hi_assoc.sort_values('within_person_q')[['branch','match_set','function_score','within_person_beta_std','within_person_ci_low','within_person_ci_high','within_person_p','within_person_q','n_samples','n_participants']].to_markdown(index=False))
else: report.append('没有可估计的HI4关联模型。\n')
report.append('\n## 8. 样本匹配审计\n')
report.append(pd.DataFrame(match_audit).to_markdown(index=False))
report.append('\n## 9. 解释边界与结论\n')
report.append('1. 物种分层EC表示宏基因组/宏转录组功能注释归属，不等于培养菌株或代谢通量实验证据。\n2. EC 2.8.3.8 不应被当作丁酸特异性终末酶；采用严格酶定义后，部分上一轮共同候选的可信度需要下调。\n3. Bacteroides物种虽在MGX/MTX中出现BSH与butyrate kinase共注释，但缺乏物种分层完整丁酸通路支持，故仍属EC注释级候选。\n4. Anaerostipes hadrus具有MTX物种分层PWY-5676和BSH支持，但其MTX CoA-transferase注释为EC 2.8.3.8，不能作为严格EC2.8.3.9验证。\n5. HI4模型含MBX输入，关联结果不能被解释为独立预测或因果作用。\n6. 纵向模型采用参与者固定效应并调整week，控制稳定的患者间差异，但不能排除随时间变化的治疗、饮食、抗生素等混杂。\n')
report.append('**本轮最重要的结果不是得出某一种菌已经被证实同时调控两条代谢轴，而是把18种候选菌分层为：严格EC跨组学支持、宽口径酶支持、以及仅宏基因组支持；并进一步检验这些功能在患者内的动态关系。**\n')
with open(os.path.join(OUT,'README_下一阶段分析报告.md'),'w',encoding='utf-8') as f: f.write('\n'.join(report))

# Manifest
manifest=[]
for fn in sorted(os.listdir(OUT)):
    if fn=='manifest.csv': continue
    manifest.append({'file':fn,'bytes':os.path.getsize(os.path.join(OUT,fn))})
pd.DataFrame(manifest).to_csv(os.path.join(OUT,'manifest.csv'),index=False)

# Bundle
zip_path=os.path.join(BASE,'BA_SCFA_next_step_species_longitudinal_20261202.zip')
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for fn in os.listdir(OUT):
        z.write(os.path.join(OUT,fn),arcname=os.path.join(os.path.basename(OUT),fn))
print('OUT',OUT)
print('ZIP',zip_path,os.path.getsize(zip_path))
print('SPECIES EVIDENCE\n',species_evidence[['species','MGX_strict_same_sample_codetection','MTX_strict_same_sample_codetection','MTX_broad_same_sample_codetection','evidence_tier']].to_string(index=False))
print('COFUNC\n',cofunc.to_string(index=False)[:5000])
print('PATHWAY\n',pathway_species_results.to_string(index=False)[:5000])
print('ASSOC TOP\n',assoc.sort_values('within_person_q').head(15).to_string(index=False))
print('HI\n',hi_assoc.to_string(index=False)[:6000])
print('MATCH\n',pd.DataFrame(match_audit).to_string(index=False))
