"""Operational decision policy: validation-selected ranking and import drift diagnostics."""
import json, math, hashlib
import numpy as np, pandas as pd
from train import ROOT, CAT, NUM, FEATURES, prep, split
import joblib
def rank(p, tie):
    return np.lexsort((np.asarray(tie).astype(str),-np.asarray(p,dtype=float)))
def cumulative(y,p,tie):
    return np.r_[0,np.cumsum(np.asarray(y)[rank(p,tie)])]
def fit_policy():
    r=json.loads((ROOT/"report.json").read_text()); df,_=prep(ROOT/"data_filtered.csv")
    t,v,h=split(df); model=joblib.load(ROOT/"model.joblib")
    rates=t.groupby("mode").late.mean()
    scores={}; curves={}
    # Fixed domain rule learned only on train; model already trained.
    for name,d in [("validation",v),("test",h)]:
        p=model.predict_proba(d[FEATURES])[:,1]
        b=d["mode"].map(rates).fillna(t.late.mean()).to_numpy()
        tie=d.index.to_numpy()
        scores[name]={"model":cumulative(d.late,p,tie),"rule":cumulative(d.late,b,tie),"n":len(d),"late":int(d.late.sum())}
    # Select policy using only validation. Fixed practical margin avoids selecting a
    # complex model for a tiny retrospective advantage. Test never picks policy.
    policy=[]
    for pct in range(101):
        nv,nt=scores["validation"]["n"],scores["test"]["n"]
        kv,kt=math.floor(pct*nv/100),math.floor(pct*nt/100)
        vr=int(scores["validation"]["rule"][kv]);vm=int(scores["validation"]["model"][kv])
        margin=max(2,math.ceil(kv*.005))
        method="model" if vm-vr>=margin and kv else "rule"
        tm=int(scores["test"]["model"][kt]);tr=int(scores["test"]["rule"][kt])
        selected=tm if method=="model" else tr
        policy.append({"capacity_percent":pct,"method":method,"validation_model_late":vm,"validation_rule_late":vr,
            "validation_required_margin":margin,"test_reviewed":kt,"test_model_late":tm,"test_rule_late":tr,
            "test_adaptive_late":selected,"test_adaptive_precision":selected/kt if kt else 0,
            "test_adaptive_recall":selected/scores["test"]["late"]})
    reference={}
    for f in CAT:
        counts=t[f].astype(str).value_counts(normalize=True).sort_index().to_dict()
        reference[f]={"kind":"categorical","proportions":counts}
    for f in NUM:
        a=t[f].to_numpy(dtype=float)
        edges=np.unique(np.quantile(a,[.1,.2,.3,.4,.5,.6,.7,.8,.9]))
        # searchsorted bins include values beyond historical min/max; note actual OOD counts separately.
        z=np.searchsorted(edges,a,side="right"); prop=np.bincount(z,minlength=len(edges)+1)/len(a)
        reference[f]={"kind":"numeric","edges":edges.tolist(),"proportions":prop.tolist(),"min":float(a.min()),"max":float(a.max())}
    r["decision_engine"]={"policy":policy,"review_margin":.005,"reference_rows":len(t),"reference":reference,
        "method":"At each review budget, choose gradient boosting only if validation captures at least two additional late cases and at least 0.5 percentage points more of reviewed orders; otherwise use train-only shipping-mode rate. Test used as retrospective audit, never selection.",
        "audit_note":"This held-out period has been inspected during iterative development; an independent prospective dataset remains necessary.",
        "drift_note":"Jensen–Shannon divergence is bounded 0–1; heuristic watch threshold 0.10 and high threshold 0.25, not validated failure predictors. Small batches are noisy."}
    (ROOT/"report.json").write_text(json.dumps(r,indent=2));print("Validation-selected model budgets",sum(x["method"]=="model" for x in policy),"of 101")
    print("20% policy",policy[20]);print("35% policy",policy[35])
def jsd(a,b):
    a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);a=a/a.sum();b=b/b.sum();m=(a+b)/2
    def kl(x):
        ok=x>0;return float((x[ok]*np.log2(x[ok]/m[ok])).sum())
    return max(0.,min(1.,(kl(a)+kl(b))/2))
def drift(rows,reference):
    frame=pd.DataFrame(rows); out=[]
    for f,ref in reference.items():
        if ref["kind"]=="categorical":
            cur=frame[f].astype(str).value_counts(normalize=True).to_dict();old=ref["proportions"];keys=sorted(set(cur)|set(old))
            value=jsd([old.get(k,0) for k in keys],[cur.get(k,0) for k in keys])
            ood=sum(int(x) for x in ~frame[f].astype(str).isin(old))
        else:
            a=frame[f].to_numpy(dtype=float);z=np.searchsorted(ref["edges"],a,side="right");cur=np.bincount(z,minlength=len(ref["edges"])+1)/len(a)
            value=jsd(ref["proportions"],cur);ood=int(((a<ref["min"])|(a>ref["max"])).sum())
        out.append({"feature":f,"js_divergence":value,"outside_train_range":ood,"level":"high" if value>=.25 else "watch" if value>=.10 else "low"})
    return sorted(out,key=lambda x:-x["js_divergence"])
if __name__=="__main__":fit_policy()
