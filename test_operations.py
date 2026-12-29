import csv,io,unittest
from fastapi.testclient import TestClient
from app import app,REPORT,COLUMNS
class TestOperations(unittest.TestCase):
    def setUp(self):
        self.client=TestClient(app)
        self.source=self.client.get("/api/template").text
    def request(self,source=None,capacity=28,strategy="risk"):
        return self.client.post("/api/queue",json={"csv_text":source if source is not None else self.source,"capacity":capacity,"strategy":strategy})
    def rewrite(self,change):
        rows=list(csv.DictReader(io.StringIO(self.source)));change(rows)
        stream=io.StringIO();w=csv.DictWriter(stream,fieldnames=COLUMNS);w.writeheader();w.writerows(rows);return stream.getvalue()
    def test_historical_template_is_valid(self):
        res=self.request();self.assertEqual(res.status_code,200,res.text)
        a=res.json();self.assertEqual(a["total"],80);self.assertEqual(a["selected"],28)
        self.assertEqual(sum(d["selected"] for d in a["orders"]),28)
        self.assertTrue(all(a["orders"][i]["risk"]>=a["orders"][i+1]["risk"] for i in range(79)))
    def test_value_strategy(self):
        res=self.request(strategy="value_weighted");self.assertEqual(res.status_code,200,res.text)
        a=res.json()["orders"];self.assertTrue(all(a[i]["priority"]>=a[i+1]["priority"] for i in range(79)))
    def test_zero_and_over_capacity(self):
        self.assertEqual(self.request(capacity=0).json()["selected"],0)
        self.assertEqual(self.request(capacity=250).json()["selected"],80)
    def test_duplicate_id(self):
        s=self.rewrite(lambda rows:rows[1].update(shipment_id=rows[0]["shipment_id"]))
        self.assertEqual(self.request(s).status_code,422)
    def test_bad_id(self):
        s=self.rewrite(lambda rows:rows[0].update(shipment_id="=cmd()"))
        self.assertEqual(self.request(s).status_code,422)
    def test_impossible_pair(self):
        s=self.rewrite(lambda rows:rows[0].update(region="Neverland"))
        self.assertEqual(self.request(s).status_code,422)
    def test_extra_header_and_empty(self):
        self.assertEqual(self.request("shipment_id,secret\nAAA,123").status_code,422)
        self.assertEqual(self.request(",".join(COLUMNS)).status_code,422)
    def test_capacity_curve_sanity(self):
        p=REPORT["operations"]["capacity_curve"]
        self.assertEqual(p[-1]["model"]["late_caught"],REPORT["operations"]["test_late"])
        self.assertTrue(all(p[i]["model"]["recall"]<=p[i+1]["model"]["recall"] for i in range(len(p)-1)))
if __name__=="__main__":unittest.main()
