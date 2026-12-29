"""Research only: additional order-time non-personal features; no production schema changes."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import io, urllib.request,hashlib,json,math,time
from pathlib import Path
import pandas as pd,numpy as np,joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,brier_score_loss
from train import prep,split,FEATURES
from decision_policy import cumulative
from fetch_data import URL,OFFICIAL_SHA256
ROOT=Path(__file__).parent
d,audit=prep(ROOT/'data_filtered.csv');t,v,h=split(d)
with urllib.request.urlopen(URL,timeout=120) as f: raw=f.read()
assert hashlib.sha256(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')).hexdigest()==OFFICIAL_SHA256 or hashlib.sha256(raw).hexdigest()==OFFICIAL_SHA256
fields=['Order Id','Category Name','Department Name','Order Country','Order Item Product Price','Order Item Quantity']
x=pd.read_csv(io.BytesIO(raw),encoding='latin-1',usecols=fields);del raw
x=x.rename(columns=dict(zip(fields,['id','category','department','country','price','quantity'])))
# Canonical category first lexical value instead of unstable order-line ordering.
g=x.groupby('id').agg(category=('category','min'),department=('department','min'),country=('country','min'),distinct_categories=('category','nunique'),line_count=('category','size'),unit_price_mean=('price','mean'),unit_price_max=('price','max'))
assert d.index.isin(g.index).all()
a=d.join(g);a['order_hour']=a.order_date.dt.hour
print('Verified extra-feature subset',len(a),flush=True)
t=a.loc[t.index];v=a.loc[v.index];h=a.loc[h.index]
cats=['mode','market','region','category','department','country']
nums=['scheduled_days','items','basket_value','weekday','month','distinct_categories','line_count','unit_price_mean','unit_price_max','order_hour']
cols=cats+nums
rates=t.groupby('mode').late.mean()
budgets=[15,20,25,30,35]
def summary(part,p):
 c=cumulative(part.late,p,part.index)
 return {'ap':float(average_precision_score(part.late,p)),'brier':float(brier_score_loss(part.late,p)), 'captures':{str(b):int(c[math.floor(b*len(part)/100)]) for b in budgets},'mean_capture':float(np.mean([c[math.floor(b*len(part)/100)] for b in budgets]))}
def rule(part):return part['mode'].map(rates).fillna(t.late.mean()).to_numpy()
o=joblib.load(ROOT/'model.joblib'); orig=summary(v,o.predict_proba(v[FEATURES])[:,1])
rul=summary(v,rule(v));print('Original',orig,'Rule',rul,flush=True)
runs=[];fitted={}
for name,est in [('Feature enriched booster 15',HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,learning_rate=.06,min_samples_leaf=60,l2_regularization=2,random_state=42)),('Feature enriched booster 31',HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=31,learning_rate=.06,min_samples_leaf=60,l2_regularization=2,random_state=42)),('Feature enriched logistic',LogisticRegression(max_iter=250,C=.1,random_state=42))]:
 from sklearn.preprocessing import StandardScaler
 m=make_pipeline(ColumnTransformer([('cats',OneHotEncoder(handle_unknown='ignore',sparse_output=False),cats),('nums',StandardScaler(),nums)]),est)
 m.fit(t[cols],t.late);res=summary(v,m.predict_proba(v[cols])[:,1]);runs.append({'name':name,'validation':res});fitted[name]=m;print(name,res,flush=True)
w=max(runs,key=lambda z:(z['validation']['mean_capture'],z['validation']['ap']))
# Only the validation-selected enriched variant gets inspected on previously seen audit data. No promotion here.
p=fitted[w['name']].predict_proba(h[cols])[:,1]
chosen=fitted[w['name']]
joblib.dump(chosen, ROOT/'research_challenger.joblib', compress=3)
from decision_policy import rank
oldp=o.predict_proba(h[FEATURES])[:,1];bp=rule(h)
k=math.floor(.2*len(h)); marks={}
for nm,score in [('challenger',p),('original',oldp),('rule',bp)]:
 mask=np.zeros(len(h),dtype=bool);mask[rank(score,h.index)[:k]]=True; marks[nm]=mask
slices=[]
for dim,labels in [('month',h.order_date.dt.to_period('M')),('mode',h['mode']),('market',h['market']),('region',h['region'])]:
 for nm in sorted(labels.unique(),key=str):
  mask=np.asarray(labels==nm);y=h.late.to_numpy()[mask]; n=len(y)
  if n<100:continue
  slices.append({'dimension':dim,'name':str(nm),'n':n,'late':int(y.sum()),'challenger_ap':float(average_precision_score(y,p[mask])) if len(np.unique(y))>1 else None,'original_ap':float(average_precision_score(y,oldp[mask])) if len(np.unique(y))>1 else None,'rule_ap':float(average_precision_score(y,bp[mask])) if len(np.unique(y))>1 else None,'challenger_caught_at_global_20':int((y*marks['challenger'][mask]).sum()),'rule_caught_at_global_20':int((y*marks['rule'][mask]).sum())})
# Paired fixed allocation block bootstrap on the already-inspected test period. Not prospective inference.
days=h.order_date.dt.to_period('W');diff=(marks['challenger'].astype(int)-marks['rule'].astype(int))*h.late.to_numpy()
wk=pd.DataFrame({'week':days.astype(str),'delta':diff}).groupby('week').delta.sum().to_numpy()
rng=np.random.default_rng(42); boot=rng.choice(wk,size=(5000,len(wk)),replace=True).sum(axis=1)
out={'protocol' :'Order-time features only, fixed validation mean capture at 15/20/25/30/35% budgets; same historical audit previously inspected. No production inference schema changes. Availability of extra fields in actual use requires verification.', 'features':cols,'runs':runs,'slices':slices,'research_model_sha256':hashlib.sha256((ROOT/'research_challenger.joblib').read_bytes()).hexdigest(),'global_20_week_block_bootstrap':{'weeks':len(wk),'observed_difference':int(diff.sum()),'percentile_95_interval':[float(q) for q in np.quantile(boot,[.025,.975])],'note':'Descriptive paired weekly block resampling of already fixed selected sets; does not refit or rerank or establish prospective confidence.'},'selected':w['name'],'original_validation':orig,'rule_validation':rul,'audit_test':{'selected_enriched':summary(h,p),'original':summary(h,o.predict_proba(h[FEATURES])[:,1]),'rule':summary(h,rule(h))}}
(ROOT/'feature_challenge_report.json').write_text(json.dumps(out,indent=2));print(json.dumps(out['audit_test']),flush=True)
