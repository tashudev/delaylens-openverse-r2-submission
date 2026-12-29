"""Validation-only challenger selection. Historical test has been inspected; no independent prospective set."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import json,time,hashlib,math
import numpy as np,pandas as pd,joblib
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score,brier_score_loss
from train import prep,split,pre,FEATURES,metrics
from decision_policy import cumulative
from pathlib import Path
ROOT=Path(__file__).parent
budgets=(15,20,25,30,35)
df,audit=prep(ROOT/'data_filtered.csv');t,v,h=split(df)
print('Data',audit, [len(x) for x in (t,v,h)],flush=True)
rates=t.groupby('mode').late.mean()
def baseline(d):return d['mode'].map(rates).fillna(t.late.mean()).to_numpy()
def expanded(d):
 x=d[FEATURES].copy()
 for k in ['region','market','weekday','month','items']:
  x['mode_'+k]=x['mode'].astype(str)+'|'+x[k].astype(str)
 x['value_band']=pd.cut(x.basket_value,[0,25,50,100,200,500,1000,float('inf')],include_lowest=True).astype(str)
 x['mode_value']=x['mode'].astype(str)+'|'+x['value_band']
 return x
def val_summary(d,p):
 c=cumulative(d.late,p,d.index); return {'ap':float(average_precision_score(d.late,p)), 'brier':float(brier_score_loss(d.late,p)), 'captures':{str(b):int(c[math.floor(b*len(d)/100)]) for b in budgets},'mean_capture':float(np.mean([c[math.floor(b*len(d)/100)] for b in budgets]))}
def score_model(m,d,ex=False):return m.predict_proba(expanded(d) if ex else d[FEATURES])[:,1]
original=joblib.load(ROOT/'model.joblib')
candidates=[('Original gradient boosting',original,False,False)]
for depth in (7,15,31):
 candidates.append(('Histogram booster '+str(depth)+' leaves',make_pipeline(pre(),HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=depth,learning_rate=.05,min_samples_leaf=60,l2_regularization=2,random_state=42)),False,True))
xt=expanded(t); cols=list(xt.columns); cats=list(xt.select_dtypes(include='object').columns) 
# regularized mode interactions, no post-dispatch feature
for c in (.02,.1,1):
 candidates.append(('Regularized interaction logistic C='+str(c),make_pipeline(ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore'),cats)],remainder='passthrough'),LogisticRegression(C=c,max_iter=400,random_state=42)),True,True))
results=[]; models={}
base=val_summary(v,baseline(v));print('Validation baseline',base,flush=True)
for name,m,ex,fit in candidates:
 start=time.perf_counter()
 if fit:m.fit(expanded(t) if ex else t[FEATURES],t.late)
 p=score_model(m,v,ex);rec={'name':name,'validation':val_summary(v,p),'seconds':time.perf_counter()-start}
 print(json.dumps(rec),flush=True);results.append(rec);models[name]=(m,ex)
# selection fixed before test: mean capture at five budgets; AP tie-break.
winner=max(results,key=lambda k:(k['validation']['mean_capture'],k['validation']['ap']))
print('Validation winner',winner['name'],flush=True)
m,ex=models[winner['name']]
def test_summary(p):return val_summary(h,p)
pred=score_model(m,h,ex);bo=baseline(h);orig=score_model(original,h)
test={'challenger':test_summary(pred),'original':test_summary(orig),'rule':test_summary(bo)}
# Fixed comparisons on the historically inspected audit period, not a new independent benchmark.
slices=[]
for group in ('mode','market'):
 for key,part in h.groupby(group):
  ix=h.index.get_indexer(part.index);a=part.late.to_numpy()
  if len(np.unique(a))<2:continue
  slices.append({'dimension':group,'name':key,'n':len(a),'late_rate':float(a.mean()),'challenger_ap':float(average_precision_score(a,pred[ix])),'original_ap':float(average_precision_score(a,orig[ix])),'rule_ap':float(average_precision_score(a,bo[ix]))})
out={'protocol':'Train only; rank challengers using mean validation late captures at fixed 15/20/25/30/35% budgets, AP tie-break. Historical audit period already inspected; no claims of independent generalization. No promotion unless validated and cross-section impact checked.','source':json.loads((ROOT/'report.json').read_text())['source'],'audit':audit,'budgets':budgets,'validation_rule':base,'runs':results,'selected':winner['name'],'audit_test':test,'slices':slices}
(ROOT/'challenge_report.json').write_text(json.dumps(out,indent=2));print(json.dumps(test,indent=2),flush=True)
