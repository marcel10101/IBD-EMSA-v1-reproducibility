# Supplement: all eight compounds individually, and class-weighted sensitivity.
# Reuse exact original fold assignments. No future data used in prediction.
import pandas as pd,numpy as np,pathlib
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import roc_auc_score,balanced_accuracy_score,average_precision_score,mean_absolute_error,r2_score,accuracy_score
O=pathlib.Path(__file__).resolve().parent; S=O/'inputs';s=pd.read_csv(O/'interval_audit.csv');f=pd.read_csv(O/'fold_assignments.csv');a=pd.read_csv(S/'MBX_FINAL_199_feature_annotation.csv');a=a[a.pooled_qc_cv.le(.30)];m=pd.read_csv(S/'MBX_199_annotated_feature_abundance.csv').set_index('sample_id');names=['arachidonate','phenylacetate','Trp - Cholate','valerate/isovalerate','histidine','C24:1 Ceramide (d18:1)','C2 Ceramide (d18:1)','C16:0 Ceramide (d18:1)'];fs=a[a.compound_label.isin(names)].feature_id.tolist();x=np.log1p(m.loc[s.from_sample_id,fs].clip(lower=0).to_numpy());b=np.column_stack([s.from_HI_score,s.s0==0,s.s0==2,s.from_diagnosis_label=='CD',s.from_diagnosis_label=='UC']).astype(float);y=s.y.to_numpy();r=s.to_HI_score.to_numpy();g=s.participant_id.to_numpy();out=[]
for cohort, ff in f.groupby('cohort'):
 for fold,tt in ff.groupby('fold'):
  te=tt.interval_id.to_numpy();tr=ff[ff.fold.ne(fold)].interval_id.to_numpy();assert not set(g[tr])&set(g[te]); z=StandardScaler().fit(x[tr]).transform(x);C=np.column_stack([z[:,[fs.index(k) for k in a[a.compound_label.eq(n)].feature_id]].mean(1) for n in names]);models={'HI_state_diagnosis':b,'HI_plus_3':np.c_[b,C[:,:3]],'HI_plus_8':np.c_[b,C],'3_metabolites_only':C[:,:3],'8_metabolites_only':C};models.update({n+'_only':C[:,[i]] for i,n in enumerate(names)});models.update({'HI_plus_'+n:np.c_[b,C[:,[i]]] for i,n in enumerate(names)})
  if cohort=='MGX_current_available':
   path=np.log1p(s.trp_path.to_numpy())[:,None];models.update({'TRPSYN_only':path,'HI_plus_TRPSYN':np.c_[b,path],'4_markers_only':np.c_[C[:,:3],path],'HI_plus_4':np.c_[b,C[:,:3],path]})
  for name,X in models.items():
   scale=StandardScaler().fit(X[tr]);xt=scale.transform(X[tr]);xe=scale.transform(X[te]);rr=Ridge(alpha=1).fit(xt,r[tr]).predict(xe)
   for weight in ['unweighted','balanced']:
    p=LogisticRegression(C=1,max_iter=2000,class_weight=None if weight=='unweighted' else 'balanced').fit(xt,y[tr]).predict_proba(xe);out.extend([(cohort,name,weight,fold,i,g[i],y[i],r[i],*p[j],rr[j]) for j,i in enumerate(te)])
p=pd.DataFrame(out,columns=['cohort','model','weight','fold','interval_id','participant_id','y','next_HI','p_down','p_maintain','p_up','pred_next_HI']);p.to_csv(O/'supplement_OOF.csv',index=False);rows=[]
for (c,m,w),d in p.groupby(['cohort','model','weight']):
 yy=d.y.to_numpy();pp=d[['p_down','p_maintain','p_up']].to_numpy(); rows.append(dict(cohort=c,model=m,weight=w,n=len(d),macro_AUC=roc_auc_score(yy,pp,multi_class='ovr'),upgrade_AUC=roc_auc_score(yy==2,pp[:,2]),downgrade_AUC=roc_auc_score(yy==0,pp[:,0]),BA=balanced_accuracy_score(yy,pp.argmax(1)),accuracy=accuracy_score(yy,pp.argmax(1)),upgrade_AP=average_precision_score(yy==2,pp[:,2]),MAE=mean_absolute_error(d.next_HI,d.pred_next_HI),R2=r2_score(d.next_HI,d.pred_next_HI)))
pd.DataFrame(rows).to_csv(O/'supplement_metrics.csv',index=False)
