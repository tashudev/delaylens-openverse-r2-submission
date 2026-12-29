"""Bounded hosted custom model experiments; uploaded rows are never persisted."""
import csv, io, re, time, json, math, secrets, hashlib, threading, base64
from collections import OrderedDict
from datetime import date
from typing import Literal
import numpy as np, pandas as pd, joblib
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score,average_precision_score
from threadpoolctl import threadpool_limits
from train import ROOT, FEATURES, CAT, NUM, metrics, split, prep
from decision_policy import cumulative
router=APIRouter(prefix="/api/custom")
COLUMNS=["shipment_id","order_date","mode","market","region","scheduled_days","items","basket_value","actual_days"]
TRAINING=threading.Semaphore(1)
class HistoricalRow(BaseModel):
    model_config=ConfigDict(extra="forbid")
    shipment_id:str=Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    order_date:date
    mode:str=Field(min_length=1,max_length=60)
    market:str=Field(min_length=1,max_length=60)
    region:str=Field(min_length=1,max_length=60)
    scheduled_days:int=Field(ge=0,le=30)
    items:int=Field(ge=1,le=10000)
    basket_value:float=Field(ge=0,le=1000000,allow_inf_nan=False)
    actual_days:int=Field(ge=0,le=365)
class TrainRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    csv_text:str=Field(min_length=1,max_length=1200000)
    review_budget:int=Field(default=35,ge=5,le=95)
class PredictRow(BaseModel):
    model_config=ConfigDict(extra="forbid")
    mode:str=Field(min_length=1,max_length=60)
    market:str=Field(min_length=1,max_length=60)
    region:str=Field(min_length=1,max_length=60)
    scheduled_days:int=Field(ge=0,le=30)
    items:int=Field(ge=1,le=10000)
    basket_value:float=Field(ge=0,le=1000000,allow_inf_nan=False)
    weekday:int=Field(ge=0,le=6)
    month:int=Field(ge=1,le=12)
def parse_csv(text):
    if len(text.encode("utf-8"))>1200000:raise HTTPException(422,"Training CSV exceeds 1.2 MB.")
    if "\x00" in text:raise HTTPException(422,"Invalid CSV control bytes.")
    reader=csv.DictReader(io.StringIO(text.lstrip("\ufeff"),newline=""),strict=True)
    if not reader.fieldnames or len(reader.fieldnames)!=len(COLUMNS) or set(reader.fieldnames)!=set(COLUMNS):
        raise HTTPException(422,"Expected exactly these columns: "+", ".join(COLUMNS))
    rows=[];ids=set();errors=[]
    try:
        for i,r in enumerate(reader,2):
            if i>5001:raise HTTPException(422,"Maximum 5,000 historical rows.")
            try:
                if None in r or any(x is None for x in r.values()):raise ValueError("Missing or extra field")
                for k in ["mode","market","region","shipment_id"]:r[k]=r[k].strip()
                obj=HistoricalRow.model_validate(r)
                if obj.shipment_id in ids:raise ValueError("Duplicate shipment ID")
                ids.add(obj.shipment_id);rows.append(obj.model_dump())
            except (ValueError,ValidationError) as e:
                errors.append(f"Row {i}: {str(e).splitlines()[0]}")
                if len(errors)>=20:break
    except csv.Error:raise HTTPException(422,"Invalid CSV quoting.")
    if errors:raise HTTPException(422,errors)
    if len(rows)<300:raise HTTPException(422,"Minimum 300 historical shipments.")
    df=pd.DataFrame(rows)
    try:
        df["order_date"]=pd.to_datetime(df.order_date)
        # Ensure label maturity arithmetic is representable, not an uncaught runtime error.
        _=df.order_date+pd.to_timedelta(df.actual_days,unit="D")
    except (ValueError,OverflowError):raise HTTPException(422,"Dates or label maturity fall outside the supported calendar range.")
    df["weekday"]=df.order_date.dt.weekday;df["month"]=df.order_date.dt.month
    df["late"]=(df.actual_days>df.scheduled_days).astype(int)
    if df.order_date.nunique()<60:raise HTTPException(422,"Provide at least 60 distinct dates for chronological evaluation.")
    if any(df[k].nunique()>100 for k in CAT):raise HTTPException(422,"Too many distinct categories; use conventional non-personal category labels.")
    return df.set_index("shipment_id").sort_values("order_date")
def custom_split(df):
    days=df.order_date.drop_duplicates().sort_values().to_numpy()
    a,b=pd.Timestamp(days[int(len(days)*.65)]),pd.Timestamp(days[int(len(days)*.80)])
    # Dates on the training/validation boundaries are embargoed by seven days.
    maturity=df.order_date+pd.to_timedelta(df.actual_days,unit="D")
    t=df[(df.order_date<a-pd.Timedelta(days=7))&(maturity<a)]
    v=df[(df.order_date>=a)&(df.order_date<b-pd.Timedelta(days=7))&(maturity<b)]
    h=df[df.order_date>=b]
    if any(len(d)<30 or d.late.nunique()!=2 for d in (t,v,h)):
        raise HTTPException(422,"Each chronological split needs at least 30 orders and both outcomes after a seven-day embargo.")
    return t,v,h
def preprocess():
    return ColumnTransformer([("categorical",OneHotEncoder(handle_unknown="ignore",max_categories=32,sparse_output=False),CAT),
        ("numeric",StandardScaler(),NUM)],remainder="drop")
def portable(model):
    pre, clf = model.steps[0][1], model.steps[1][1]
    cat=pre.named_transformers_["categorical"]
    numeric=pre.named_transformers_["numeric"]
    # Preserve sklearn's real OneHotEncoder feature mapping, including infrequent
    # buckets (max_categories=32) and all-zero unknown-category fallback.
    baseline=[str(values[0]) for values in cat.categories_]
    groups=[];offset=0
    for i,(name,values,width) in enumerate(zip(CAT,cat.categories_,cat._n_features_outs)):
        labels=list(map(str,values)); rows=[]
        for label in labels:
            row=baseline.copy();row[i]=label;rows.append(row)
        encoded=cat.transform(pd.DataFrame(rows,columns=CAT))[:,offset:offset+width]
        assert np.all(encoded.sum(axis=1)==1)
        groups.append({"name":name,"values":labels,"width":int(width),"slots":encoded.argmax(axis=1).tolist()})
        offset+=int(width)
    result={"categories":groups,"numeric_names":NUM,"means":numeric.mean_.tolist(),"scales":numeric.scale_.tolist()}
    if isinstance(clf,LogisticRegression):
        result.update(kind="logistic",intercept=float(clf.intercept_[0]),coefficients=clf.coef_[0].tolist())
    else:
        trees=[]
        for group in clf._predictors:
            nodes=[]
            for node in group[0].nodes:
                if node["is_categorical"]:raise RuntimeError("Unsupported categorical tree split.")
                nodes.append(dict(value=float(node["value"]),feature=int(node["feature_idx"]),
                    threshold=float(node["num_threshold"]),left=int(node["left"]),right=int(node["right"]),
                    leaf=bool(node["is_leaf"])))
            trees.append(nodes)
        result.update(kind="gradient",intercept=float(clf._baseline_prediction[0,0]),trees=trees)
    return result
def train_custom(request):
    df=parse_csv(request.csv_text);t,v,h=custom_split(df)
    candidates={"Logistic regression":make_pipeline(preprocess(),LogisticRegression(max_iter=250,random_state=42)),
       "Gradient boosting":make_pipeline(preprocess(),HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=15,early_stopping=False,random_state=42))}
    records=[];models={};clock=time.perf_counter()
    with threadpool_limits(limits=2):
        for name,m in candidates.items():
            s=time.perf_counter();m.fit(t[FEATURES],t.late);elapsed=time.perf_counter()-s
            val=m.predict_proba(v[FEATURES])[:,1]
            thresholds=np.unique(np.r_[0.0,np.linspace(.01,.99,99),1.000001])
            feasible=[x for x in thresholds if (val>=x).mean()<=request.review_budget/100]
            th=float(max(feasible,key=lambda x:f1_score(v.late,val>=x,zero_division=0)))
            validation=metrics(v.late,val,th)
            test=m.predict_proba(h[FEATURES])[:,1]
            records.append({"name":name,"validation":validation,"test":metrics(h.late,test,th),"training_seconds":elapsed,"threshold":th})
            models[name]=m
        selected=max(records,key=lambda row:row["validation"]["pr_auc"]);model=models[selected["name"]]
        rates=t.groupby("mode").late.mean().to_dict()
        valrule=v["mode"].map(rates).fillna(t.late.mean()).to_numpy();testrule=h["mode"].map(rates).fillna(t.late.mean()).to_numpy()
        baseline={"name":"Train-only shipping-mode rate","validation_pr_auc":float(average_precision_score(v.late,valrule)),"test_pr_auc":float(average_precision_score(h.late,testrule))}
        X=h[FEATURES];sample=X.iloc[[0]];model.predict_proba(sample)
        perf=[]
        for _ in range(40):
            a=time.perf_counter();model.predict_proba(sample);perf.append((time.perf_counter()-a)*1000)
        b=time.perf_counter();model.predict_proba(X);batch_ms=(time.perf_counter()-b)*1000
    # Same fixed review capacity on the historical holdout; compare actual labels, not estimated savings.
    hold_score=model.predict_proba(h[FEATURES])[:,1]
    k=math.floor(len(h)*request.review_budget/100)
    mc=int(cumulative(h.late,hold_score,h.index)[k]);rc=int(cumulative(h.late,testrule,h.index)[k]);late=int(h.late.sum())
    model_review={"budget_percent":request.review_budget,"reviewed":k,"model_caught":mc,"rule_caught":rc,"model_missed":late-mc,"rule_missed":late-rc,"total_late":late}
    metadata={"input_sha256":hashlib.sha256(request.csv_text.encode()).hexdigest(),"rows":len(df),"excluded_by_embargo":len(df)-len(t)-len(v)-len(h),
        "review_budget":request.review_budget,"selected":selected["name"],"threshold":selected["threshold"],
        "models":records,"baseline":baseline,"p95_ms":float(np.quantile(perf,.95)),"batch_rows":len(X),"batch_rows_per_sec":len(X)/(batch_ms/1000),
        "elapsed_seconds":time.perf_counter()-clock,"model_better_than_rule_on_validation":selected["validation"]["pr_auc"]>baseline["validation_pr_auc"],
        "splits":[{"name":name,"rows":len(d),"start":str(d.order_date.min().date()),"end":str(d.order_date.max().date()),"late":int(d.late.sum())} for name,d in [("Train",t),("Validation",v),("Test",h)]],
        "example":{k:(int(sample.iloc[0][k]) if k in ["scheduled_days","items","weekday","month"] else float(sample.iloc[0][k]) if k=="basket_value" else str(sample.iloc[0][k])) for k in FEATURES},
        "options":{k:sorted(t[k].unique().tolist()) for k in CAT},
        "review_comparison":model_review,"example_actual_late":int(h.late.iloc[0]),"category_note":"Unknown categories use one-hot fallback and are flagged. Experiment only; built-in operational model is not changed."}
    buffer=io.BytesIO();joblib.dump(model,buffer,compress=3);artifact=buffer.getvalue()
    metadata["model_bytes"]=len(artifact);metadata["model_sha256"]=hashlib.sha256(artifact).hexdigest()
    metadata["portable_model"]=portable(model)
    metadata["artifact_b64"]=base64.b64encode(artifact).decode("ascii")
    return metadata
@router.get("/example")
def example():
    return StreamingResponse(iter([(ROOT/"training-example.csv").read_bytes()]),media_type="text/csv",
        headers={"Content-Disposition":"attachment; filename=delaylens-training-example.csv"})
@router.post("/preflight")
def preflight(request:TrainRequest):
    df=parse_csv(request.csv_text);t,v,h=custom_split(df)
    return {"status":"validated","rows":len(df),"distinct_dates":int(df.order_date.nunique()),
        "late_orders":int(df.late.sum()),"excluded_by_embargo":len(df)-len(t)-len(v)-len(h),
        "input_sha256":hashlib.sha256(request.csv_text.encode()).hexdigest(),
        "splits":[{"name":name,"rows":len(d),"start":str(d.order_date.min().date()),"end":str(d.order_date.max().date()),"late":int(d.late.sum())} for name,d in [("Train",t),("Validation",v),("Test",h)]],
        "checks":["Exact nine-column schema; no extra fields","Unique anonymous shipment IDs","Numeric bounds and labelled outcomes validated","60+ distinct dates","Chronological split, seven-day embargo and mature labels; both classes per split"]}

@router.post("/train")
def train_route(request:TrainRequest):
    if not TRAINING.acquire(blocking=False):raise HTTPException(409,"Another training experiment is running. Retry after completion.")
    try:return train_custom(request)
    finally:TRAINING.release()
def generate_example():
    df,_=prep(ROOT/"data_filtered.csv")
    subset=df.sample(n=2400,random_state=2027).sort_values("order_date").copy()
    subset["shipment_id"]=[f"TRAIN-{i:05d}" for i in range(len(subset))]
    subset["order_date"]=subset.order_date.dt.strftime("%Y-%m-%d")
    subset[COLUMNS].to_csv(ROOT/"training-example.csv",index=False)
    print(f"Example generated: {len(subset)} aggregate historical rows, no original order IDs.")
if __name__=="__main__":generate_example()
