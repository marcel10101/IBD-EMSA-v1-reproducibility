from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from scipy.stats import chi2_contingency
import hashlib, itertools, math, json, sklearn
P=Path(__file__).resolve().parent; S=P/'01_source_data'; R=P/'02_results'; F=P/'03_figures'; R.mkdir(exist_ok=True); F.mkdir(exist_ok=True)
SEED=1; N_INIT=20
h=pd.read_csv(S/'EMSA_HI_axis_sample_scores_with_metadata_and_strata.csv'); c=pd.read_csv(S/'EMSA_HI_axis_canonical_sample_scores.csv'); b=pd.read_csv(S/'EMSA_within_subject_visit_level_scores.csv'); w=pd.read_csv(S/'EMSA_HI_multilevel_delta_prediction_cv_predictions.csv'); intervals=pd.read_csv(S/'EMSA_HI_within_subject_state_shift.csv')
score='emsa_hi_stratification_score'; m=h.merge(c[['sample_id','participant_id','diagnosis_label',score]],on='sample_id',suffixes=('_obs','_locked'),validate='one_to_one'); assert len(m)==len(h)==len(c); assert (m.participant_id_obs==m.participant_id_locked).all() and (m.diagnosis_label_obs==m.diagnosis_label_locked).all() and np.allclose(m[score+'_obs'],m[score+'_locked']); assert not h.sample_id.duplicated().any(); assert not h.duplicated(['participant_id','week_num']).any()
def feat(df,tcol,ycol,statecol=None):
 rows=[]
 for pid,g in df.groupby('participant_id'):
  g=g.sort_values(tcol);t=g[tcol].to_numpy(float);y=g[ycol].to_numpy(float); n=len(g);d=np.diff(y);dt=np.diff(t);assert (dt>0).all(); sl,ic=np.polyfit(t,y,1) if n>=2 else (np.nan,np.nan); residual=y-(sl*t+ic); signs=np.sign(d); signs=signs[signs!=0]; states=g[statecol].to_numpy() if statecol else None
  rows.append(dict(participant_id=pid,diagnosis=g.diagnosis_label.iloc[0],n_visits=n,first_week=t[0],last_week=t[-1],span_weeks=t[-1]-t[0],first_score=y[0],last_score=y[-1],mean_score=y.mean(),net_change=y[-1]-y[0],score_range=np.ptp(y),slope_per_week=sl,residual_RMSE=np.sqrt(np.mean(residual**2)) if n>=2 else np.nan,residual_RSE=np.sqrt(np.sum(residual**2)/(n-2)) if n>=3 else np.nan,mean_abs_velocity=np.mean(abs(d)/dt) if n>=2 else np.nan,direction_reversals=np.sum(signs[1:]!=signs[:-1]),state_transitions=np.sum(states[1:]!=states[:-1]) if states is not None else np.nan))
 return pd.DataFrame(rows)
a=feat(h,'week_num',score,'HI_axis_state_stratum'); a.to_csv(R/'01_HI_patient_features_82.csv',index=False); g=feat(b,'time_numeric','EMSA_global_state_score_visit_mean'); g.to_csv(R/'02_broad_EMSA_patient_features_131.csv',index=False)
audit={'HI_visits':len(h),'HI_participants':len(a),'HI_ge2':int((a.n_visits>=2).sum()),'HI_ge3':int((a.n_visits>=3).sum()),'HI_ge4':int((a.n_visits>=4).sum()),'IBD_ge3':int(((a.n_visits>=3)&a.diagnosis.isin(['CD','UC'])).sum()),'IBD_ge4':int(((a.n_visits>=4)&a.diagnosis.isin(['CD','UC'])).sum()),'adjacent_intervals':len(intervals),'adjacent_intervals_reconstructed':int((a.n_visits-1).sum()),'canonical_max_abs_score_diff':float(abs(m[score+'_obs']-m[score+'_locked']).max()),'HI_duplicate_sample_ID':int(h.sample_id.duplicated().sum()),'HI_duplicate_patient_time':int(h.duplicated(['participant_id','week_num']).sum()),'broad_visits':len(b),'broad_participants':len(g),'broad_ge2':int((g.n_visits>=2).sum()),'broad_ge3':int((g.n_visits>=3).sum()),'windows':len(w),'window_participants':w.participant_id.nunique(),'scikit_learn':sklearn.__version__}
assert audit['adjacent_intervals']==audit['adjacent_intervals_reconstructed']; pd.DataFrame(list(audit.items()),columns=['check','value']).to_csv(R/'00_data_audit.csv',index=False); a.groupby(['diagnosis','n_visits']).size().rename('participants').reset_index().to_csv(R/'03_visit_count_distribution.csv',index=False)
cohorts={'all_ge3':a[a.n_visits>=3],'IBD_ge3':a[(a.n_visits>=3)&a.diagnosis.isin(['CD','UC'])],'all_ge4':a[a.n_visits>=4],'IBD_ge4':a[(a.n_visits>=4)&a.diagnosis.isin(['CD','UC'])]}; stats=[]; assigns=[]; draws=[]
def cluster(x,k,seed=SEED,n_init=N_INIT):return KMeans(n_clusters=k,random_state=seed,n_init=n_init).fit_predict(x)
for name,d in cohorts.items():
 for r in ['residual_RMSE','residual_RSE']:
  cols=['slope_per_week',r]; v=d[cols].to_numpy(); x=StandardScaler().fit_transform(v)
  for k in [2,3,4]:
   y=cluster(x,k); z=AgglomerativeClustering(n_clusters=k,linkage='ward').fit_predict(x); rng=np.random.default_rng(20261206); ar=[]
   for rep in range(100):
    ix=np.sort(rng.choice(len(d),size=int(.8*len(d)),replace=False)); yy=cluster(StandardScaler().fit_transform(v[ix]),k); ar.append(adjusted_rand_score(y[ix],yy)); draws.append([name,r,k,rep,ar[-1]])
   stats.append([name,r,k,len(d),silhouette_score(x,y),adjusted_rand_score(y,z),np.median(ar),np.quantile(ar,.1),np.quantile(ar,.9),min(np.bincount(y)),','.join(map(str,sorted(np.bincount(y))))]);
   for pid,yy,zz in zip(d.participant_id,y,z): assigns.append([name,r,k,pid,yy,zz])
pd.DataFrame(stats,columns=['cohort','variability','k','n','silhouette','Kmeans_Ward_ARI','subsample_ARI_median','subsample_ARI_p10','subsample_ARI_p90','min_cluster_size','cluster_sizes']).to_csv(R/'04_clustering_comparison.csv',index=False);pd.DataFrame(assigns,columns=['cohort','variability','k','participant_id','kmeans_cluster','ward_cluster']).to_csv(R/'05_all_cluster_assignments.csv',index=False); pd.DataFrame(draws,columns=['cohort','variability','k','draw','ARI']).to_csv(R/'06_subsampling_ARI_100draws.csv',index=False)
d=cohorts['IBD_ge4'].copy(); x=StandardScaler().fit_transform(d[['slope_per_week','residual_RSE']]); y=cluster(x,3); z=AgglomerativeClustering(n_clusters=3,linkage='ward').fit_predict(x); centers=d.assign(cluster=y).groupby('cluster')[['slope_per_week','residual_RSE']].mean(); high=centers.residual_RSE.idxmax(); up=centers.drop(high).slope_per_week.idxmax(); mapping={high:'B_high_variability',up:'A_upward',next(iter(set(y)-{high,up})):'C_relative_stable'};d['phenotype']=[mapping[j] for j in y];d['ward_cluster']=z; d['retrospective_only']=True;d.to_csv(R/'07_IBD_ge4_phenotype_assignments.csv',index=False)
summary=d.groupby('phenotype').agg(n=('participant_id','size'),CD=('diagnosis',lambda s:(s=='CD').sum()),UC=('diagnosis',lambda s:(s=='UC').sum()),mean_slope=('slope_per_week','mean'),mean_RSE=('residual_RSE','mean'),mean_HI=('mean_score','mean'),mean_initial_HI=('first_score','mean'),mean_visits=('n_visits','mean'),mean_span=('span_weeks','mean')).reset_index();summary.to_csv(R/'08_phenotype_summary.csv',index=False)
tab=pd.crosstab(d.phenotype,d.diagnosis).reindex(columns=['CD','UC']); obs=chi2_contingency(tab,correction=False)[0]; ns=tab.sum(axis=1).to_numpy(); cd=int(tab.CD.sum()); den=math.comb(len(d),cd); p_exact=0
for ks in itertools.product(*[range(int(n)+1) for n in ns]):
 if sum(ks)!=cd: continue
 T=np.column_stack([ks,ns-np.array(ks)]); chi=chi2_contingency(T,correction=False)[0]; prob=math.prod(math.comb(int(n),int(k)) for n,k in zip(ns,ks))/den
 if chi>=obs-1e-10:p_exact+=prob
pd.DataFrame([{'n':len(d),'chi2':obs,'exact_conditional_permutation_P':p_exact,'historical_reported_P':.806,'note':'Exact conditional test enumerating CD/UC allocations; historic Monte Carlo settings unavailable'}]).to_csv(R/'09_disease_subtype_test.csv',index=False)
# Initialization sensitivity (not a new discovery claim).
alt=cluster(x,3,42,50); alt_summary=d.assign(alt_cluster=alt).groupby('alt_cluster').agg(n=('participant_id','size'),slope=('slope_per_week','mean'),RSE=('residual_RSE','mean')).reset_index(); alt_summary['ARI_vs_historical_reconstruction']=adjusted_rand_score(y,alt);alt_summary.to_csv(R/'10_initialization_sensitivity.csv',index=False)
# Broad EMSA is the same cohort, different score and visit coverage; compare common patients on all available visits.
common=d.merge(g,on='participant_id',suffixes=('_HI','_broad'),validate='one_to_one');common=common[common.n_visits_broad>=4].copy(); bx=StandardScaler().fit_transform(common[['slope_per_week_broad','residual_RSE_broad']]);common['broad_k3_cluster']=cluster(bx,3);common.to_csv(R/'11_broad_EMSA_matched_sensitivity.csv',index=False); broad_ari=adjusted_rand_score(common.phenotype,common.broad_k3_cluster);pd.DataFrame([{'common_participants':len(common),'ARI_HI_vs_broad_EMSA':broad_ari,'note':'Same cohort, different axis and sampling coverage; not independent validation'}]).to_csv(R/'12_broad_EMSA_sensitivity_summary.csv',index=False)
# Historical out-of-fold predictions as descriptive post hoc, no prospective inference.
ww=w.merge(d[['participant_id','phenotype']],on='participant_id',how='inner',validate='many_to_one');ww['ridge_abs_error']=(ww.score_t3-ww.ridge_delta_base_pred_next_HI_score).abs();ww['persistence_abs_error']=(ww.score_t3-ww.persistence_pred_next_HI_score).abs(); ww[['participant_id','phenotype','sample_t1','sample_t2','sample_t3','score_t3','ridge_delta_base_pred_next_HI_score','persistence_pred_next_HI_score','ridge_abs_error','persistence_abs_error']].to_csv(R/'13_retrospective_prediction_error_windows.csv',index=False);ww.groupby('phenotype').agg(n_windows=('participant_id','size'),n_participants=('participant_id','nunique'),ridge_MAE=('ridge_abs_error','mean'),persistence_MAE=('persistence_abs_error','mean')).reset_index().to_csv(R/'14_retrospective_prediction_error_summary.csv',index=False)
# Figures derived from observed values only.
fig,ax=plt.subplots(1,3,figsize=(12,4),sharey=True); colors=['#296c9b','#b66a35','#4b8a69']
for j,(label,sub) in enumerate(d.groupby('phenotype')):
 for pid in sub.participant_id:
  pp=h[h.participant_id==pid].sort_values('week_num');ax[j].plot(pp.week_num-pp.week_num.iloc[0],pp[score],marker='o',ms=2.8,alpha=.65,lw=1,color=colors[j]);
 ax[j].set_title(f'{label.split("_",1)[1].replace("_"," ").title()} (n={len(sub)})');ax[j].set_xlabel('Weeks from first HI visit');ax[j].grid(alpha=.18)
ax[0].set_ylabel('Observed EMSA-HI');fig.tight_layout();fig.savefig(F/'HI_trajectory_IBD_ge4_k3_RSE_reconstructed.png',dpi=300);plt.close(fig)
all66=cohorts['all_ge3'].copy();xx=StandardScaler().fit_transform(all66[['slope_per_week','residual_RSE']]);all66['cluster']=cluster(xx,2);fig,ax=plt.subplots(figsize=(6,4.5));
for j,sub in all66.groupby('cluster'):ax.scatter(sub.slope_per_week,sub.residual_RSE,label=f'Cluster {j} (n={len(sub)})',alpha=.8)
ax.set(xlabel='HI slope per week',ylabel='Residual standard error',title='All participants with >=3 visits');ax.legend(frameon=False);fig.tight_layout();fig.savefig(F/'HI_trajectory_all_cohort_k2_RSE_reconstructed.png',dpi=300);plt.close(fig)
print(json.dumps(audit,ensure_ascii=False));print(summary.to_string(index=False));print('exact p',p_exact,'ARI',adjusted_rand_score(y,z),'broad ARI',broad_ari,'alt',alt_summary.to_string(index=False));print(pd.read_csv(R/'14_retrospective_prediction_error_summary.csv').to_string(index=False));print(pd.read_csv(R/'04_clustering_comparison.csv').query("cohort=='IBD_ge4' and variability=='residual_RSE'").to_string(index=False))
