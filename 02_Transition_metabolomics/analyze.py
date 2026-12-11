import numpy as np,pandas as pd,pathlib,sys,warnings
from scipy.stats import rankdata
def aucfast(y,p):
 n=y.sum(); m=len(y)-n
 return (rankdata(p)[y].sum()-n*(n+1)/2)/(n*m)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,accuracy_score,average_precision_score,mean_absolute_error,r2_score
warnings.filterwarnings('ignore',category=UserWarning)
O=pathlib.Path(__file__).resolve().parent; S=O/'inputs'
s=pd.read_csv(S/'EMSA_HI_within_subject_state_shift.csv'); mb=pd.read_csv(S/'MBX_199_annotated_feature_abundance.csv').set_index('sample_id'); a=pd.read_csv(S/'MBX_FINAL_199_feature_annotation.csv'); a=a[a.pooled_qc_cv.le(.30)].copy()
mp=pd.read_csv(S/'MBX_sample_metadata.csv'); gm=pd.read_csv(S/'MGX_pathway_sample_metadata.csv'); gx=pd.read_csv(S/'MGX_pathway_selected_feature_abundance.csv').set_index('sample_id')
k=['participant_id','week_num','visit_num','diagnosis_label']; m=mp[~mp.duplicated(k,False)].merge(gm[~gm.duplicated(k,False)],on=k,suffixes=('_mb','_mg'),validate='one_to_one'); mapg=m.set_index('sample_id_mb').sample_id_mg
rank={'HI_low_state':0,'HI_intermediate_state':1,'HI_high_state':2}; s['s0']=s.from_state.map(rank);s['s1']=s.to_state.map(rank);s['y']=np.sign(s.s1-s.s0).astype(int)+1;s['mgx_id']=s.from_sample_id.map(mapg);s['trp_path']=s.mgx_id.map(gx['TRPSYN-PWY: L-tryptophan biosynthesis']);assert len(s)==226 and s.participant_id.nunique()==74 and (s.to_time>s.from_time).all()
prev=s.set_index(['participant_id','to_sample_id']);s['prev_sample_id']=[prev.loc[(p,x),'from_sample_id'] if (p,x) in prev.index else None for p,x in zip(s.participant_id,s.from_sample_id)];s['prev_HI']=[prev.loc[(p,x),'from_HI_score'] if (p,x) in prev.index else np.nan for p,x in zip(s.participant_id,s.from_sample_id)]
labels=list(a.compound_label.unique());features=a.feature_id.tolist(); ix={l:np.flatnonzero(a.compound_label.to_numpy()==l) for l in labels};panel=['arachidonate','phenylacetate','Trp - Cholate']; sig=panel+['valerate/isovalerate','histidine','C24:1 Ceramide (d18:1)','C2 Ceramide (d18:1)','C16:0 Ceramide (d18:1)'];assert len(labels)==90 and len(features)==152
raw=np.log1p(mb[features].clip(lower=0));x0=raw.loc[s.from_sample_id].to_numpy();x1=raw.loc[s.to_sample_id].to_numpy();xp=raw.reindex(s.prev_sample_id).to_numpy();b=np.column_stack([s.from_HI_score,s.s0==0,s.s0==2,s.from_diagnosis_label=='CD',s.from_diagnosis_label=='UC']).astype(float);path=np.log1p(s.trp_path.to_numpy())[:,None];y=s.y.to_numpy();yr=s.to_HI_score.to_numpy();g=s.participant_id.to_numpy();pi=[labels.index(l) for l in panel]
cohorts={'MBX_all':np.ones(len(s),bool),'MGX_current_available':s.trp_path.notna().to_numpy(),'MBX_IBD':s.from_diagnosis_label.ne('nonIBD').to_numpy(),'MBX_intermediate':s.s0.eq(1).to_numpy(),'MBX_history':s.prev_sample_id.notna().to_numpy()};out=[];folds=[];selection=[];audit=[]
for cohort,mask in cohorts.items():
 ids=np.flatnonzero(mask);audit.append([cohort,len(ids),len(set(g[ids])),*np.bincount(y[ids],minlength=3)])
 for fold,(tr0,te0) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=20261206).split(ids,y[ids],g[ids])):
  tr,te=ids[tr0],ids[te0];assert not set(g[tr])&set(g[te]);assert set(y[tr])=={0,1,2};folds.extend([(cohort,fold,i,g[i]) for i in te]);sc=StandardScaler().fit(x0[tr]);z0=sc.transform(x0);z1=sc.transform(x1);zp=sc.transform(xp);comp=np.column_stack([z0[:,ix[l]].mean(1) for l in labels]);delta=np.column_stack([(z1[:,ix[l]]-z0[:,ix[l]]).mean(1) for l in labels]);past=np.column_stack([(z0[:,ix[l]]-zp[:,ix[l]]).mean(1) for l in labels]);u=delta[tr[y[tr]==2]];d=delta[tr[y[tr]==0]];sel=np.argsort(-np.abs(u.mean(0)-d.mean(0))/np.sqrt((u.var(0)+d.var(0))/2+1e-8))[:3];selection.append((cohort,fold,'; '.join(labels[j] for j in sel)))
  models={'HI_only':b[:,[0]],'HI_state_diagnosis':b,'3_metabolites_only':comp[:,pi],'HI_plus_3':np.c_[b,comp[:,pi]],'HI_plus_8':np.c_[b,comp[:,[labels.index(l) for l in sig]]],'HI_plus_train_screened_3':np.c_[b,comp[:,sel]]}
  for l in panel:
   v=comp[:,[labels.index(l)]];models[l+'_only']=v;models['HI_plus_'+l]=np.c_[b,v]
  if cohort=='MGX_current_available': models.update({'TRPSYN_only':path,'HI_plus_TRPSYN':np.c_[b,path],'4_markers_only':np.c_[comp[:,pi],path],'HI_plus_4':np.c_[b,comp[:,pi],path]})
  if cohort=='MBX_history':
   ph=(s.from_HI_score-s.prev_HI).to_numpy()[:,None];models.update({'HI_plus_history':np.c_[b,ph],'HI_plus_history_3':np.c_[b,ph,comp[:,pi],past[:,pi]],'3_current_and_prior_delta_only':np.c_[comp[:,pi],past[:,pi]]})
  for name,X in models.items():
   sc2=StandardScaler().fit(X[tr]);trX=sc2.transform(X[tr]);teX=sc2.transform(X[te]);p=LogisticRegression(C=1,max_iter=2000).fit(trX,y[tr]).predict_proba(teX);r=Ridge(alpha=1).fit(trX,yr[tr]).predict(teX);out.extend([(cohort,name,fold,i,g[i],y[i],yr[i],*p[j],r[j]) for j,i in enumerate(te)])
  out.extend([(cohort,'Persistence',fold,i,g[i],y[i],yr[i],0,1,0,s.from_HI_score.iloc[i]) for i in te])
p=pd.DataFrame(out,columns=['cohort','model','fold','interval_id','participant_id','y','next_HI','p_down','p_maintain','p_up','pred_next_HI']);p.to_csv(O/'OOF_predictions.csv',index=False);s.to_csv(O/'interval_audit.csv',index=False);pd.DataFrame(audit,columns=['cohort','n','participants','down','maintain','up']).to_csv(O/'cohort_audit.csv',index=False);pd.DataFrame(folds,columns=['cohort','fold','interval_id','participant_id']).to_csv(O/'fold_assignments.csv',index=False);pd.DataFrame(selection,columns=['cohort','fold','selected']).to_csv(O/'train_fold_feature_selection.csv',index=False)
def metrics(d):
 yy=d.y.to_numpy(); pp=d[['p_down','p_maintain','p_up']].to_numpy();non=yy!=1;return dict(macro_AUC=roc_auc_score(yy,pp,multi_class='ovr',average='macro'),BA=balanced_accuracy_score(yy,pp.argmax(1)),accuracy=accuracy_score(yy,pp.argmax(1)),upgrade_AUC=roc_auc_score(yy==2,pp[:,2]),upgrade_AP=average_precision_score(yy==2,pp[:,2]),downgrade_AUC=roc_auc_score(yy==0,pp[:,0]),up_vs_down_AUC=roc_auc_score(yy[non]==2,pp[non,2]/np.maximum(pp[non,2]+pp[non,0],1e-15)),Brier=np.mean(np.sum((pp-np.eye(3)[yy])**2,axis=1)),MAE=mean_absolute_error(d.next_HI,d.pred_next_HI),R2=r2_score(d.next_HI,d.pred_next_HI))
res=[];boots=[];rng=np.random.default_rng(20261206)
# efficient participant-resampling bootstrap of fixed OOF predictions
for cohort,t in p.groupby('cohort',sort=False):
 base=t[t.model=='HI_state_diagnosis'].sort_values('interval_id'); yy=base.y.to_numpy(); uid=base.participant_id.unique(); loc={v:np.flatnonzero(base.participant_id.to_numpy()==v) for v in uid}; draws=[np.concatenate([loc[v] for v in rng.choice(uid,len(uid),replace=True)]) for _ in range(500)];draws=[j for j in draws if len(set(yy[j]))==3]; yy2=base.next_HI.to_numpy()
 def bootval(d):
  pp=d[['p_down','p_maintain','p_up']].to_numpy();r=d.pred_next_HI.to_numpy();return np.array([[aucfast(yy[j]==2,pp[j,2]),aucfast(yy[j]==0,pp[j,0]),np.mean([aucfast(yy[j]==k,pp[j,k]) for k in range(3)]),np.mean(np.abs(yy2[j]-r[j]))] for j in draws])
 bv=bootval(base)
 for name,d in t.groupby('model',sort=False):
  d=d.sort_values('interval_id');assert np.array_equal(d.interval_id,base.interval_id);mm=metrics(d);res.append(dict(cohort=cohort,model=name,n=len(d),participants=d.participant_id.nunique(),**mm))
  if name not in ['HI_state_diagnosis','HI_plus_3','HI_plus_4','HI_plus_TRPSYN','HI_plus_train_screened_3','HI_plus_history','HI_plus_history_3','3_metabolites_only','TRPSYN_only','HI_plus_arachidonate','HI_plus_phenylacetate','HI_plus_Trp - Cholate']:continue
  v=bootval(d) if name!='HI_state_diagnosis' else bv;bm=metrics(base)
  for k,n in enumerate(['upgrade_AUC','downgrade_AUC','macro_AUC','MAE']):
   lo,hi=np.quantile(v[:,k],[.025,.975]);dl,dh=np.quantile((v-bv)[:,k],[.025,.975]);boots.append([cohort,name,n,mm[n],lo,hi,mm[n]-bm[n],dl,dh,len(draws)])
pd.DataFrame(res).to_csv(O/'model_metrics.csv',index=False);pd.DataFrame(boots,columns=['cohort','model','metric','estimate','ci_low','ci_high','delta_vs_HI','delta_ci_low','delta_ci_high','draws']).to_csv(O/'participant_bootstrap.csv',index=False)
