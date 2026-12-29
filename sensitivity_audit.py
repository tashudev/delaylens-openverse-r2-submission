"""Retrospective robustness audit only; frozen artifacts, never tune on historical test."""
import os
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
import io,urllib.request,hashlib,json,math
from pathlib import Path
import pandas as pd,numpy as np,joblib
from train import RENAME,prep,split,FEATURES
from fetch_data import URL,OFFICIAL_SHA256
from decision_policy import cumulative
from sklearn.metrics import average_precision_score,brier_score_loss
ROOT=Path(__file__).parent
with urllib.request.urlopen(URL,timeout=120) as f: raw=f.read()
assert hashlib.sha256(raw).hexdigest()==OFFICIAL_SHA256 or hashlib.sha256(raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')).hexdigest()==OFFICIAL_SHA256
allowed=list(RENAME)+['Category Name','Department Name','Order Country','Order Status']
x=pd.read_csv(io.BytesIO(raw),encoding='latin-1',usecols=allowed);del raw
x[list(RENAME)].to_csv(ROOT/'data_filtered.csv',index=False)
d,audit=prep(ROOT/'data_filtered.csv')
t,v,h=split(d)
g=x.rename(columns={'Order Id':'id','Category Name':'category','Department Name':'department','Order Country':'country','Order Item Product Price':'price','Order Status':'status'}).groupby('id')
s=g.agg(category=('category','min'),department=('department','min'),country=('country','min'),distinct_categories=('category','nunique'),line_count=('category','size'),unit_price_mean=('price','mean'),unit_price_max=('price','max'),exclude_status=('status',lambda z:any(str(y).upper() in {'CANCELED','CANCELLED','SUSPECTED_FRAUD'} for y in z)))
a=d.join(s);a['order_hour']=a.order_date.dt.hour;t=a.loc[t.index];v=a.loc[v.index];h=a.loc[h.index]
cols=json.loads((ROOT/'feature_challenge_report.json').read_text())['features']
orig=joblib.load(ROOT/'model.joblib'); enriched=joblib.load(ROOT/'research_challenger.joblib')
rates=t.groupby('mode').late.mean()
# Stronger competing baseline: train-only mode×hour rates, 50 pseudo-observations of mode rate.
hour=t.groupby(['mode','order_hour']).late.agg(['sum','count'])
def rules(part):
 r=part['mode'].map(rates).fillna(t.late.mean()).to_numpy()
 keys=pd.MultiIndex.from_arrays([part['mode'],part.order_hour])
 sub=hour.reindex(keys).fillna(0)
 strong=(sub['sum'].to_numpy()+50*r)/(sub['count'].to_numpy()+50)
 return r,strong
def calc(part,p):
 y=part.late.to_numpy(); n=len(y); k=math.floor(.2*n);c=cumulative(y,p,part.index)
 return {'ap':float(average_precision_score(y,p)), 'brier':float(brier_score_loss(y,p)), 'review_budget_20':k,'late_caught_20':int(c[k]),'late_missed_20':int(y.sum()-c[k])}
out={}
for name,part in [('validation_all',v),('audit_all',h),('audit_excluding_cancelled_or_fraud',h[~h.exclude_status])]:
 mode,mode_hour=rules(part);out[name]={'rows':len(part),'late':int(part.late.sum()),'original_ml':calc(part,orig.predict_proba(part[FEATURES])[:,1]),'enriched_challenger':calc(part,enriched.predict_proba(part[cols])[:,1]),'mode_only_rule':calc(part,mode),'mode_hour_smoothed_rule':calc(part,mode_hour)}
 print(name,out[name],flush=True)
audit_report={'scope':'Retrospective sensitivity audit on the already inspected DataCo period, not independent prospective validation. Frozen artifacts; no model or threshold selection based on these findings. Order status used only for retrospective eligibility sensitivity, never an input. Mode/hour rule uses training-only smoothed rates; the design was motivated by known structural patterns, so results are exploratory. Not promoted.', 'source_doi':'10.17632/8gx2fvg2k6.5','source_integrity':'verified original SHA-256 with CRLF normalization','excluded_audit_cancelled_fraud':int(h.exclude_status.sum()),'fixed_models':{'original_sha256':hashlib.sha256((ROOT/'model.joblib').read_bytes()).hexdigest(),'challenger_sha256':hashlib.sha256((ROOT/'research_challenger.joblib').read_bytes()).hexdigest()},'results':out}
(ROOT/'sensitivity_report.json').write_text(json.dumps(audit_report,indent=2))
(ROOT/'data_filtered.csv').unlink()
