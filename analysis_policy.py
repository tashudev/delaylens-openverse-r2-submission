"""Held-out operations policy evaluation, independent of the serving model."""
import json, platform, subprocess
import joblib, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss
from train import ROOT, prep, split, FEATURES, benchmark
def main():
    r=json.loads((ROOT/"report.json").read_text())
    df,audit=prep(ROOT/"data_filtered.csv");t,v,h=split(df)
    model=joblib.load(ROOT/"model.joblib")
    assert [len(t),len(v),len(h)]==[s["rows"] for s in r["splits"]]
    p=model.predict_proba(h[FEATURES])[:,1]; y=h.late.to_numpy()
    mode_rates=t.groupby("mode").late.mean()
    base=h["mode"].map(mode_rates).fillna(t.late.mean()).to_numpy()
    # Holdout label only used to evaluate the preexisting ranking, never to select orders.
    policy=[]
    for cap in [5,10,15,20,25,30,35,40,50,60,75,90,100]:
        k=max(1,int(len(y)*cap/100))
        row={"capacity":cap,"orders":k}
        for name,rank in [("model",p),("shipping_mode_only",base)]:
            ids=np.argsort(-rank,kind="stable")[:k]; caught=int(y[ids].sum())
            row[name]={"precision":caught/k,"recall":caught/int(y.sum()),"late_caught":caught,"late_missed":int(y.sum())-caught}
        row["random_expected"]={"precision":float(y.mean()),"recall":k/len(y),"late_caught":float(y.mean()*k)}
        policy.append(row)
    hist=[]
    for i in range(10):
        idx=(p>=i/10)&((p<(i+1)/10) if i!=9 else (p<=1))
        if idx.sum():hist.append({"low":i/10,"high":(i+1)/10,"count":int(idx.sum()),"mean_score":float(p[idx].mean()),"observed_late":float(y[idx].mean())})
    pos=np.argsort(-p,kind="stable")[:max(1,int(len(y)*.2))]
    expected=np.argsort(-base,kind="stable")[:max(1,int(len(y)*.2))]
    r["operations"]={"capacity_curve":policy,"calibration":hist,
        "mode_only":{"pr_auc":float(average_precision_score(y,base)),"roc_auc":float(roc_auc_score(y,base)),"brier":float(brier_score_loss(y,base)),"training_rates":mode_rates.to_dict()},
        "data_integrity":{"valid_market_region":{k:sorted(set(g.region)) for k,g in t.groupby("market")},
             "eligible_orders":len(df),"each_order_once":bool(df.index.is_unique)},
        "test_late":int(y.sum()),"test_orders":len(y),"review_budget_note":"Rank scores and select exactly floor(capacity × batch size). More risk does not imply causality or guaranteed savings.",
        "local_benchmark":benchmark(model,h[FEATURES]),"local_platform":platform.platform()}
    # Use an ordinary sampled historical batch (not pre-ranked) to demonstrate capacity controls.
    demo=h[FEATURES].sample(80,random_state=2026).copy()
    demo["actual_late"]=h.loc[demo.index,"late"];demo["risk"]=model.predict_proba(demo[FEATURES])[:,1]
    r["samples"]=json.loads(demo.reset_index(drop=True).to_json(orient="records"))
    # Ensure single-form default is a genuinely observed region-market pair.
    valid=r["operations"]["data_integrity"]["valid_market_region"]
    r["defaults"]["region"]=t.loc[t.market==r["defaults"]["market"],"region"].mode()[0]
    (ROOT/"report.json").write_text(json.dumps(r,indent=2))
    print("Policy baseline PR-AUC",r["operations"]["mode_only"]["pr_auc"],"champion PR-AUC",next(m["test"]["pr_auc"] for m in r["models"] if m["name"]==r["champion"]))
    print("20% capacity",policy[3]); print("Local benchmark",r["operations"]["local_benchmark"])
if __name__=="__main__":main()
