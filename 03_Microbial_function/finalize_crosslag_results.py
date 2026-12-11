import os
import pandas as pd
import numpy as np
from statsmodels.stats.multitest import multipletests
BASE = os.environ.get("EMSA_DATA_DIR", os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "BA_SCFA_crosslag_directionality_20261202")
main=pd.read_csv(OUT+'/02_crosslagged_directional_models.csv')
ba=pd.read_csv(OUT+'/08_BA_substrate_product_crosslag.csv')
# Keep SCFA outcomes from main models and all BA endpoints from expanded panel
scfa=main[main.metabolite.isin(['butyrate','propionate','succinate'])].copy()
allres=pd.concat([scfa,ba],ignore_index=True,sort=False)
allres['q_all_hypotheses_by_direction']=np.nan
for di,g in allres.groupby('direction'):
 m=g.p.notna()
 if m.any(): allres.loc[g.index[m],'q_all_hypotheses_by_direction']=multipletests(g.loc[m,'p'],method='fdr_bh')[1]
allres.to_csv(OUT+'/10_all_crosslag_hypotheses_joint_FDR.csv',index=False)
