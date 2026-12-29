import unittest,hashlib,csv,io,base64,joblib,math,pandas as pd
from fastapi.testclient import TestClient
from app import app, REPORT
from custom_training import parse_csv,custom_split,COLUMNS
class TestCustom(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c=TestClient(app);cls.csv=cls.c.get("/api/custom/example").text
        r=cls.c.post("/api/custom/train",json={"csv_text":cls.csv,"review_budget":35})
        assert r.status_code==200,r.text
        cls.d=r.json()
    def test_real_training(self):
        self.assertEqual(self.d["rows"],2400);self.assertEqual(len(self.d["models"]),2)
        self.assertGreater(self.d["model_bytes"],0);self.assertGreater(self.d["elapsed_seconds"],0)
        self.assertTrue(all(x["validation"]["review_rate"]<=.350001 for x in self.d["models"]))
        self.assertEqual(self.d["selected"],max(self.d["models"],key=lambda x:x["validation"]["pr_auc"])["name"])
    def test_chronological_and_maturity(self):
        t,v,h=custom_split(parse_csv(self.csv))
        self.assertLess(t.order_date.max(),v.order_date.min());self.assertLess(v.order_date.max(),h.order_date.min())
        self.assertTrue((t.order_date+__import__("pandas").to_timedelta(t.actual_days,unit="D")<v.order_date.min()).all())
        self.assertNotIn("actual_days",self.d["example"]);self.assertNotIn("late",self.d["example"])
    def test_portable_prediction_matches_artifact(self):
        from train import FEATURES
        d=self.d;p=d["portable_model"];m=joblib.load(io.BytesIO(base64.b64decode(d["artifact_b64"])))
        t,v,h=custom_split(parse_csv(self.csv));rows=h[FEATURES].iloc[:60]
        for actual,x in zip(m.predict_proba(rows)[:,1],rows.to_dict("records")):
            f=[]
            for c in p["categories"]:
                vals=[0.0]*c["width"]
                if x[c["name"]] in c["values"]:vals[c["slots"][c["values"].index(x[c["name"]])]]=1.0
                f.extend(vals)
            f.extend((x[k]-p["means"][i])/p["scales"][i] for i,k in enumerate(p["numeric_names"]))
            score=p["intercept"]
            if p["kind"]=="logistic":score+=sum(a*b for a,b in zip(f,p["coefficients"]))
            else:
                for tree in p["trees"]:
                    n=tree[0]
                    while not n["leaf"]:n=tree[n["left"] if f[n["feature"]]<=n["threshold"] else n["right"]]
                    score+=n["value"]
            self.assertAlmostEqual(actual,1/(1+math.exp(-score)),places=10)
    def test_artifact_exact(self):
        self.assertEqual(hashlib.sha256(base64.b64decode(self.d["artifact_b64"])).hexdigest(),self.d["model_sha256"])
    def test_no_session_routes(self):
        self.assertEqual(self.c.post("/api/custom/predict",json={}).status_code,404)
        self.assertEqual(self.c.get("/api/custom/artifact/not-a-session").status_code,404)
    def test_valid_custom_upload(self):
        changed=self.csv.replace("TRAIN-","CHECK-")
        self.assertNotEqual(changed,self.csv)
        for path in ["preflight","train"]:
            r=self.c.post("/api/custom/"+path,json={"csv_text":changed,"review_budget":35})
            self.assertEqual(r.status_code,200,r.text[:300])
            self.assertEqual(r.json()["input_sha256"],hashlib.sha256(changed.encode()).hexdigest())
    def test_grouped_categories_and_unknown_portable_parity(self):
        from train import FEATURES
        from custom_training import preprocess,portable
        from sklearn.pipeline import make_pipeline
        from sklearn.linear_model import LogisticRegression
        from sklearn.ensemble import HistGradientBoostingClassifier
        import numpy as np
        df=parse_csv(self.csv)
        df["region"]=[f"REGION-{i%80:02d}" for i in range(len(df))]
        t,v,h=custom_split(df); X=h[FEATURES].iloc[:80].copy()
        X.iloc[0,X.columns.get_loc("region")]="NEW-REGION"
        for clf in [LogisticRegression(max_iter=250,random_state=42),HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=15,early_stopping=False,random_state=42)]:
            m=make_pipeline(preprocess(),clf).fit(t[FEATURES],t.late);p=portable(m)
            self.assertEqual(len(p["categories"][2]["values"]),80)
            self.assertEqual(p["categories"][2]["width"],32)
            real=m.predict_proba(X)[:,1]
            for expected,x in zip(real,X.to_dict("records")):
                f=[]
                for c in p["categories"]:
                    vals=[0.0]*c["width"]
                    if x[c["name"]] in c["values"]:vals[c["slots"][c["values"].index(x[c["name"]])]]=1.0
                    f.extend(vals)
                f.extend((x[k]-p["means"][i])/p["scales"][i] for i,k in enumerate(p["numeric_names"]))
                score=p["intercept"]
                if p["kind"]=="logistic":score+=sum(a*b for a,b in zip(f,p["coefficients"]))
                else:
                    for tree in p["trees"]:
                        n=tree[0]
                        while not n["leaf"]:n=tree[n["left"] if f[n["feature"]]<=n["threshold"] else n["right"]]
                        score+=n["value"]
                self.assertAlmostEqual(expected,1/(1+math.exp(-score)),places=10)
    def test_invalid_header(self):
        self.assertEqual(self.c.post("/api/custom/train",json={"csv_text":"name,address\na,b","review_budget":35}).status_code,422)
    def test_insufficient_rows(self):
        self.assertEqual(self.c.post("/api/custom/train",json={"csv_text":"\n".join(self.csv.splitlines()[:12]),"review_budget":35}).status_code,422)
    def test_duplicate(self):
        rows=list(csv.DictReader(io.StringIO(self.csv)));rows[1]["shipment_id"]=rows[0]["shipment_id"]
        f=io.StringIO();w=csv.DictWriter(f,fieldnames=COLUMNS);w.writeheader();w.writerows(rows)
        self.assertEqual(self.c.post("/api/custom/train",json={"csv_text":f.getvalue(),"review_budget":35}).status_code,422)
    def test_unknown_session(self):
        r=self.c.post("/api/custom/predict",json={"session_id":"X"*24,"shipment":self.d["example"]});self.assertEqual(r.status_code,404)
    def test_default_model_unmodified(self):
        self.assertEqual(self.c.get("/health").json()["model"],REPORT["champion"])
        self.assertEqual(self.c.get("/api/report").json()["audit"]["eligible_orders"],65752)
if __name__=="__main__":unittest.main()
