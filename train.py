"""Leakage-safe shipment-risk training, with date splits and held-out metrics."""
from pathlib import Path
import json, time, platform, resource
import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,
    average_precision_score,roc_auc_score, brier_score_loss, confusion_matrix, log_loss)
from sklearn.inspection import permutation_importance

ROOT = Path(__file__).parent
CAT = ["mode","market","region"]
NUM = ["scheduled_days","items","basket_value","weekday","month"]
FEATURES = CAT+NUM
DATA_URL = "https://data.mendeley.com/datasets/8gx2fvg2k6/5"
SOURCE = {"name":"DataCo SMART Supply Chain (2019), version 5", "url":DATA_URL,
          "citation":"Constante, Fabian; Silva, Fernando; Pereira, António (2019), Mendeley Data, V5, doi:10.17632/8gx2fvg2k6.5",
          "license":"CC BY 4.0","data_type":"Published historical dataset; not live operational data",
          "source_integrity":"Mirror SHA-256 994b3c8d24049cc46bf20e8161fedece9a9b95376cc0dc929921d76cf6b9bc0d; normalized CRLF matches official SHA-256 fa6d022ed437155e1a2f0378710602848703c8a7f203f7ff5d77805bf8480aa6",
          "download_mirror":"https://github.com/Rabe3aa/DataCo-Supply-Chain/blob/master/DataCoSupplyChainDataset.csv"}
RENAME = {"Order Id":"order_id","order date (DateOrders)":"order_date",
    "Days for shipment (scheduled)":"scheduled_days","Shipping Mode":"mode","Order Region":"region",
    "Market":"market","Order Item Quantity":"quantity","Order Item Product Price":"price",
    "Late_delivery_risk":"late","Days for shipping (real)":"actual_days"}
def prep(path):
    raw=pd.read_csv(path,usecols=list(RENAME),encoding="utf-8").rename(columns=RENAME)
    raw["order_date"]=pd.to_datetime(raw.order_date,format="%m/%d/%Y %H:%M",errors="raise")
    raw["line_value"]=raw.quantity*raw.price
    consistent=["order_date","scheduled_days","mode","market","region","late","actual_days"]
    grouped=raw.groupby("order_id",sort=False)
    widths=grouped[consistent].nunique()
    good=widths.index[(widths<=1).all(axis=1)]
    agg=grouped.agg(order_date=("order_date","first"),scheduled_days=("scheduled_days","first"),
        mode=("mode","first"),market=("market","first"),region=("region","first"),
        late=("late","first"),actual_days=("actual_days","first"),items=("quantity","sum"),
        basket_value=("line_value","sum")).loc[good].sort_values("order_date")
    # Use the recorded shipping-duration outcome, not the sometimes-inconsistent risk flag.
    target=(agg.actual_days>agg.scheduled_days).astype(int)
    disagreements=int((agg.late!=target).sum())
    agg["late"]=target
    agg["weekday"]=agg.order_date.dt.weekday; agg["month"]=agg.order_date.dt.month
    return agg, {"order_lines":len(raw),"distinct_orders":len(widths),"eligible_orders":len(agg),
            "excluded_orders":len(widths)-len(agg),"source_label_disagreements":disagreements}
def split(df):
    # Dates, not rows, form split boundaries. Seven-day gap avoids overlapping short delivery horizons.
    days=df.order_date.dt.normalize().drop_duplicates().to_numpy()
    a,b=pd.Timestamp(days[int(len(days)*.65)]),pd.Timestamp(days[int(len(days)*.80)])
    t=df[df.order_date<a-pd.Timedelta(days=7)]
    v=df[(df.order_date>=a)&(df.order_date<b-pd.Timedelta(days=7))]
    h=df[df.order_date>=b]
    assert t.order_date.max()<v.order_date.min()<h.order_date.min()
    assert not(set(t.index)&set(v.index)|set(t.index)&set(h.index)|set(v.index)&set(h.index))
    assert min(len(t),len(v),len(h))>100
    return t,v,h
def pre():
    return ColumnTransformer([("categorical",OneHotEncoder(handle_unknown="ignore",sparse_output=False),CAT),
        ("numeric",StandardScaler(),NUM)],remainder="drop")
def metrics(y,p,th):
    g=p>=th; tn,fp,fn,tp=confusion_matrix(y,g,labels=[0,1]).ravel()
    top=np.argsort(-p,kind="stable")[:max(1,int(len(p)*.2))]
    top_precision=float(np.asarray(y)[top].mean())
    return dict(review_rate=float(g.mean()),top20_precision=top_precision,top20_lift=top_precision/float(np.mean(y)),accuracy=accuracy_score(y,g),precision=precision_score(y,g,zero_division=0),
        recall=recall_score(y,g,zero_division=0),f1=f1_score(y,g,zero_division=0),
        pr_auc=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),brier=brier_score_loss(y,p),
        log_loss=log_loss(y,p,labels=[0,1]),confusion=[int(tn),int(fp),int(fn),int(tp)])
def benchmark(model,X):
    row=X.iloc[[0]]; model.predict_proba(row)
    timings=[]
    for _ in range(80):
        begin=time.perf_counter();model.predict_proba(row);timings.append((time.perf_counter()-begin)*1000)
    batch=X.iloc[:min(1000,len(X))]
    start=time.perf_counter()
    for _ in range(4):model.predict_proba(batch)
    return dict(p50_ms=float(np.median(timings)),p95_ms=float(np.quantile(timings,.95)),
        batch_rows=len(batch),batch_rows_per_sec=4*len(batch)/(time.perf_counter()-start))
def main():
    df,audit=prep(ROOT/"data_filtered.csv"); t,v,h=split(df)
    print("Prepared",audit,"splits",len(t),len(v),len(h),flush=True)
    choices={
      "Logistic regression":make_pipeline(pre(),LogisticRegression(max_iter=350,random_state=42)),
      "Gradient boosting":make_pipeline(pre(),HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,learning_rate=.08,random_state=42))}
    results=[]; fitted={}
    for name,m in choices.items():
        start=time.perf_counter();m.fit(t[FEATURES],t.late)
        train_seconds=time.perf_counter()-start
        p=m.predict_proba(v[FEATURES])[:,1]; thresholds=np.unique(np.r_[np.linspace(.1,.99,90),np.quantile(p,[.65,.70,.75,.80,.85,.90])])
        feasible=[q for q in thresholds if (p>=q).mean()<=.35+1e-9]
        th=float(max(feasible,key=lambda q:f1_score(v.late,p>=q))) if feasible else 1.0
        val=metrics(v.late,p,th); fitted[name]=(m,th)
        rec=dict(name=name,threshold=th,validation=val,train_seconds=train_seconds)
        results.append(rec); print(name, "validation F1",round(val["f1"],4),flush=True)
    # Selection and threshold fixed using validation only; report test once.
    champion=max(results,key=lambda r:r["validation"]["pr_auc"])
    for rec in results:
        m,th=fitted[rec["name"]]; p=m.predict_proba(h[FEATURES])[:,1]
        rec["test"]=metrics(h.late,p,th); rec.update(benchmark(m,h[FEATURES]))
    model,threshold=fitted[champion["name"]]; joblib.dump(model,ROOT/"model.joblib",compress=3)
    p=model.predict_proba(h[FEATURES])[:,1]
    curve=[]
    if hasattr(model[-1],"staged_predict_proba"):
        transformed=model[:-1].transform(v[FEATURES])
        for i,stage in enumerate(model[-1].staged_predict_proba(transformed),1):
            if i==1 or i%5==0 or i==model[-1].n_iter_:curve.append({"iteration":i,"validation_log_loss":float(log_loss(v.late,stage[:,1],labels=[0,1])),"validation_pr_auc":float(average_precision_score(v.late,stage[:,1]))})
    rng=np.random.default_rng(42)
    idx=rng.choice(len(h),min(2000,len(h)),replace=False)
    imp=permutation_importance(model,h[FEATURES].iloc[idx],h.late.iloc[idx],
        n_repeats=3,scoring="average_precision",random_state=42)
    importance=sorted([{"feature":f,"pr_auc_drop":float(s)} for f,s in zip(FEATURES,imp.importances_mean)],key=lambda x:-x["pr_auc_drop"])
    top=h[FEATURES].copy();top["actual_late"]=h.late;top["risk"]=p
    # No IDs, addresses, names, customer values, or raw record downloads.
    sample=top.sample(min(40,len(top)),random_state=42).sort_values("risk",ascending=False)
    samples=json.loads(sample.to_json(orient="records"))
    baseline=np.full(len(h),float(t.late.mean()))
    dates=[dict(name=n,rows=len(d),start=str(d.order_date.min().date()),end=str(d.order_date.max().date()),late_rate=float(d.late.mean())) for n,d in [("Train",t),("Validation",v),("Test",h)]]
    output={"source":SOURCE,"audit":audit,"splits":dates,"features":FEATURES,"models":results,
        "baseline":{"name":"Historical prevalence","test":metrics(h.late,baseline,.5)},
        "champion":champion["name"],"review_policy":"Select model by validation PR-AUC; choose F1-maximizing threshold subject to reviewing <=35% of validation orders. Test review rate may shift.","threshold":threshold,"importance":importance,
        "options":{c:sorted(t[c].unique().tolist()) for c in CAT},"defaults":{**{c:t[c].mode()[0] for c in CAT},**{c:float(t[c].median()) for c in NUM}},
        "samples":samples,"learning_curve":curve,"model_bytes":(ROOT/"model.joblib").stat().st_size,
        "runtime":{"platform":platform.platform(),"processor":platform.processor(),"python":platform.python_version(),
        "peak_training_process_rss_mb":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},
        "limitations":["Historical dataset from one source; not live logistics.","No customer identifiers, actual shipping time or post-order status in model features.","Model scores are not calibrated probabilities for new companies. Validate on local data before operational use.","Target: recorded shipping duration exceeds scheduled days; source risk flag not used as a feature or label."]}
    (ROOT/"report.json").write_text(json.dumps(output,indent=2)); print(json.dumps({"champion":output["champion"],"models":results},indent=2))
if __name__=="__main__":main()
