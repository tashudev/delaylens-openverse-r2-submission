import os
# Bound native numeric thread fan-out per serving process before sklearn imports.
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
from pathlib import Path
import json, csv, io, math
import joblib, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from runtime_guard import RequestGuard
from pydantic import BaseModel, Field, ConfigDict
from datetime import date
from train import FEATURES
ROOT=Path(__file__).parent
REPORT=json.loads((ROOT/"report.json").read_text())
MODEL=joblib.load(ROOT/"model.joblib")
app=FastAPI(title="DelayLens",version="0.1.0")
app.add_middleware(RequestGuard)
@app.exception_handler(RequestValidationError)
async def clean_validation_error(request,exc):
    # Avoid returning arbitrary supplied personal data or entire malformed CSV in API errors.
    return JSONResponse(status_code=422,content={"detail":[{"loc":list(e["loc"]),"msg":e["msg"],"type":e["type"]} for e in exc.errors()]})
class Shipment(BaseModel):
    model_config=ConfigDict(extra="forbid")
    mode:str
    market:str
    region:str
    scheduled_days:int=Field(ge=0,le=30)
    items:int=Field(ge=1,le=10000)
    basket_value:float=Field(ge=0,le=1000000,allow_inf_nan=False)
    weekday:int=Field(ge=0,le=6)
    month:int=Field(ge=1,le=12)
class Batch(BaseModel):
    shipments:list[Shipment]=Field(min_length=1,max_length=250)
def validate(r):
    for c in ["mode","market","region"]:
        if getattr(r,c) not in REPORT["options"][c]:
            raise HTTPException(422,detail=f"Unsupported {c} in historical training data")
    valid=REPORT.get("operations",{}).get("data_integrity",{}).get("valid_market_region",{})
    if valid and r.region not in valid.get(r.market,[]):
        raise HTTPException(422,detail="Market/region pair absent from training data")
    modes={"Same Day":0,"First Class":1,"Second Class":2,"Standard Class":4}
    if r.scheduled_days!=modes[r.mode]:
        raise HTTPException(422,detail="Shipping mode must match its observed scheduled duration")
def predict(rows):
    for r in rows:validate(r)
    df=pd.DataFrame([r.model_dump() for r in rows],columns=FEATURES)
    ps=MODEL.predict_proba(df)[:,1]
    return [{"risk":float(p),"flag":bool(p>=REPORT["threshold"]),"threshold":REPORT["threshold"]} for p in ps]
@app.get("/",response_class=HTMLResponse)
def home():return (ROOT/"index.html").read_text()
@app.get("/api/report")
def report():return REPORT
@app.get("/api/lab-experiment")
def lab_experiment():
    return {**json.loads((ROOT/"challenge_report.json").read_text()), "feature_challenger":json.loads((ROOT/"feature_challenge_report.json").read_text()),"robustness_audit":json.loads((ROOT/"sensitivity_report.json").read_text()),"engineering_check":json.loads((ROOT/"release_load_report.json").read_text())}
@app.get("/health")
def health():return {"status":"ok","model":REPORT["champion"],"source":"historical"}
@app.post("/api/predict")
def one(r:Shipment):
    started=time.perf_counter()
    response=predict([r])[0]
    elapsed_ms=(time.perf_counter()-started)*1000
    inputs=r.model_dump()
    reference=REPORT["decision_engine"]["reference"]
    flags=[]
    for field in FEATURES:
        ref=reference[field]
        value=inputs[field]
        outside=(str(value) not in ref["proportions"]) if ref["kind"]=="categorical" else (float(value)<ref["min"] or float(value)>ref["max"])
        if outside:flags.append({"feature":field,"value":value,"kind":ref["kind"]})
    return {**response,"model_name":REPORT["champion"],
        "mode_reference":REPORT["operations"]["mode_only"]["training_rates"][r.mode],
        "model_sha256":hashlib.sha256((ROOT/"model.joblib").read_bytes()).hexdigest(),
        "input_sha256":hashlib.sha256(json.dumps(inputs,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf-8")).hexdigest(),
        "reference_flags":flags,"inference_ms":elapsed_ms,"source_doi":"10.17632/8gx2fvg2k6.5"}

@app.post("/api/batch")
def batch(r:Batch):
    return {"predictions":predict(r.shipments)}

# CSV workbench: no customer details, files or results are persisted.
import re, time, hashlib
from decision_policy import drift
from pydantic import ValidationError
class QueueRequest(BaseModel):
    model_config=ConfigDict(extra="forbid")
    csv_text:str=Field(min_length=1,max_length=180000)
    capacity:int=Field(ge=0,le=250)
    strategy:str=Field(pattern="^(adaptive|risk|rule|value_weighted)$")
COLUMNS=["shipment_id"]+FEATURES
def safe_csv(csv_text):
    if "\x00" in csv_text:raise HTTPException(422,detail="CSV contains invalid control bytes.")
    try:
        reader=csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff"),newline=""),strict=True)
        if reader.fieldnames is None or len(reader.fieldnames)!=len(COLUMNS) or set(reader.fieldnames)!=set(COLUMNS):
            raise HTTPException(422,detail="CSV header must contain exactly: "+", ".join(COLUMNS))
        rows=[]; seen=set();errors=[]
        for i,row in enumerate(reader,start=2):
            if len(rows)+len(errors)>=250:raise HTTPException(422,detail="Maximum 250 shipments per import.")
            try:
                if None in row or any(v is None for v in row.values()):raise ValueError("Missing or extra CSV fields")
                sid=row.pop("shipment_id").strip()
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}",sid):raise ValueError("Invalid shipment ID")
                if sid in seen:raise ValueError("Duplicate shipment ID")
                shipment=Shipment.model_validate(row);validate(shipment)
                valid=REPORT.get("operations",{}).get("data_integrity",{}).get("valid_market_region",{})
                if valid and shipment.region not in valid.get(shipment.market,[]):raise ValueError("Market and region combination absent from training data")
                seen.add(sid);rows.append((sid,shipment))
            except (ValueError,ValidationError,HTTPException) as e:
                reason=e.detail if isinstance(e,HTTPException) else str(e).split("\n")[0]
                errors.append(f"Row {i}: {reason}")
        if errors:raise HTTPException(422,detail=errors[:20])
        if not rows:raise HTTPException(422,detail="CSV must contain at least one shipment.")
        return rows
    except csv.Error:raise HTTPException(422,detail="CSV could not be parsed.")
@app.get("/api/template")
def template():
    out=io.StringIO(newline="")
    writer=csv.DictWriter(out,fieldnames=COLUMNS); writer.writeheader()
    for i,s in enumerate(REPORT["samples"],1):
        writer.writerow({"shipment_id":f"DEMO-{i:03d}",**{k:s[k] for k in FEATURES}})
    return StreamingResponse(iter([out.getvalue()]),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=delaylens-historical-example.csv"})
@app.post("/api/queue")
def score_queue(req:QueueRequest):
    started=time.perf_counter()
    rows=safe_csv(req.csv_text); predicted=predict([s for _,s in rows])
    data=[{"shipment_id":sid,**s.model_dump(),**y} for (sid,s),y in zip(rows,predicted)]
    cap=min(req.capacity,len(data)); capacity_percent=round(100*cap/len(data))
    engine=REPORT["decision_engine"]
    policy=engine["policy"][capacity_percent]
    selected_method=policy["method"] if req.strategy=="adaptive" else ("model" if req.strategy=="risk" else req.strategy)
    rates=REPORT["operations"]["mode_only"]["training_rates"]
    for d in data:
        d["mode_reference"]=rates[d["mode"]]
        d["priority"]=d["mode_reference"] if selected_method=="rule" else d["risk"]*(d["basket_value"] if selected_method=="value_weighted" else 1)
        d["policy_method"]=selected_method
    data.sort(key=lambda d:(-d["priority"],d["shipment_id"]))
    for i,d in enumerate(data):d["selected"]=i<cap
    health=drift([s.model_dump() for _,s in rows],engine["reference"])
    elapsed_ms=(time.perf_counter()-started)*1000
    audit={"input_sha256":hashlib.sha256(req.csv_text.encode("utf-8")).hexdigest(),
           "model_sha256":hashlib.sha256((ROOT/"model.joblib").read_bytes()).hexdigest(),
           "dataset_doi":"10.17632/8gx2fvg2k6.5","requested_strategy":req.strategy,
           "selected_method":selected_method,"capacity_percent":capacity_percent,"capacity":cap,
           "row_count":len(rows),"policy_validation":{k:policy[k] for k in ["validation_model_late","validation_rule_late","validation_required_margin"]},
           "drift":health,"processing_ms":elapsed_ms,"small_batch":len(rows)<30,
           "limitations":engine["audit_note"]+" "+engine["drift_note"]}
    return {"orders":data,"capacity":cap,"total":len(data),"selected":cap,
        "high_risk_count":sum(d["flag"] for d in data),"strategy":req.strategy,
        "selected_method":selected_method,"data_health":health,"audit":audit,
        "estimated_risk_sum_selected":sum(d["risk"] for d in data[:cap]),
        "note":"Risk-weighted basket value is a prioritization heuristic, not estimated financial loss."}

from custom_training import router as custom_router
app.include_router(custom_router)
