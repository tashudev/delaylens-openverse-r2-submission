import unittest,hashlib,json
from fastapi.testclient import TestClient
from app import app
class MissionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.c=TestClient(app);cls.csv=cls.c.get('/api/custom/example').text
 def test_preflight_valid(self):
  x=self.c.post('/api/custom/preflight',json={'csv_text':self.csv,'review_budget':35});self.assertEqual(x.status_code,200)
  r=x.json();self.assertEqual(r['rows'],2400);self.assertGreaterEqual(r['distinct_dates'],60);self.assertEqual(r['input_sha256'],hashlib.sha256(self.csv.encode()).hexdigest());self.assertEqual(sum(a['rows'] for a in r['splits'])+r['excluded_by_embargo'],2400)
 def test_preflight_invalid(self):
  for x in ('name,address\nfoo,bar','\n'.join(self.csv.splitlines()[:10])):
   self.assertEqual(self.c.post('/api/custom/preflight',json={'csv_text':x,'review_budget':35}).status_code,422)
 def test_equal_capacity_comparison(self):
  r=self.c.post('/api/custom/train',json={'csv_text':self.csv,'review_budget':35});self.assertEqual(r.status_code,200,r.text)
  d=r.json();c=d['review_comparison'];self.assertEqual(c['reviewed'],int(d['splits'][-1]['rows']*.35));self.assertEqual(c['model_caught']+c['model_missed'],c['total_late']);self.assertEqual(c['rule_caught']+c['rule_missed'],c['total_late']);self.assertIn(d['example_actual_late'],[0,1])
