import unittest,hashlib
from fastapi.testclient import TestClient
from app import app,REPORT
from decision_policy import jsd,drift
class TestAdaptive(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app);self.csv=self.client.get("/api/template").text
    def submit(self,cap,strategy="adaptive"):
        r=self.client.post("/api/queue",json={"csv_text":self.csv,"capacity":cap,"strategy":strategy})
        self.assertEqual(r.status_code,200,r.text);return r.json()
    def test_validation_policy_exact(self):
        for row in REPORT["decision_engine"]["policy"]:
            expect="model" if row["validation_model_late"]-row["validation_rule_late"]>=row["validation_required_margin"] and row["capacity_percent"] else "rule"
            self.assertEqual(row["method"],expect)
    def test_adaptive_uses_validation_method(self):
        r=self.submit(28);p=REPORT["decision_engine"]["policy"][35]
        self.assertEqual(r["selected_method"],p["method"]);self.assertEqual(r["selected"],28)
        self.assertTrue(all(x["policy_method"]==r["selected_method"] for x in r["orders"]))
        self.assertTrue(all(r["orders"][i]["priority"]>=r["orders"][i+1]["priority"] for i in range(79)))
    def test_exact_caught_reconciliation(self):
        for row in REPORT["decision_engine"]["policy"]:
            key="test_model_late" if row["method"]=="model" else "test_rule_late"
            self.assertEqual(row["test_adaptive_late"],row[key])
    def test_rule_override(self):
        r=self.submit(10,"rule");self.assertTrue(all(x["priority"]==x["mode_reference"] for x in r["orders"]))
    def test_audit_hash(self):
        a=self.submit(28)["audit"];self.assertEqual(a["input_sha256"],hashlib.sha256(self.csv.encode()).hexdigest())
        self.assertEqual(len(a["model_sha256"]),64);self.assertGreater(a["processing_ms"],0)
        self.assertNotIn("csv_text",a)
    def test_jsd_identical(self):self.assertAlmostEqual(jsd([.2,.8],[.2,.8]),0)
    def test_jsd_disjoint(self):self.assertAlmostEqual(jsd([1,0],[0,1]),1)
    def test_drift_scores_bounded(self):
        a=self.submit(28)["data_health"];self.assertEqual(len(a),8)
        self.assertTrue(all(0<=x["js_divergence"]<=1 for x in a))
    def test_ood_numeric(self):
        r=drift([{"items":10}],{"items":{"kind":"numeric","edges":[1,2],"proportions":[.1,.6,.3],"min":0,"max":3}})
        self.assertEqual(r[0]["outside_train_range"],1)
if __name__=="__main__":unittest.main()
