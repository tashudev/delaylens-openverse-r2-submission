import unittest,json,hashlib
from fastapi.testclient import TestClient
from app import app,REPORT
from runtime_guard import RequestGuard
class ReleaseGuardTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.c=TestClient(app)
 def test_headers(self):
  r=self.c.get('/');self.assertEqual(r.status_code,200);self.assertEqual(r.headers['x-frame-options'],'DENY');self.assertEqual(r.headers['x-content-type-options'],'nosniff');self.assertIn("frame-ancestors 'none'",r.headers['content-security-policy']);self.assertEqual(self.c.get('/api/custom/example').headers['cache-control'],'no-store')
 def test_body_limit(self):
  r=self.c.post('/api/predict',content=b'x'*(RequestGuard.MAX_BODY+1),headers={'Content-Type':'application/json'});self.assertEqual(r.status_code,413)
 def test_chunked_body_limit(self):
  r=self.c.post('/api/predict',content=(b'x'*1000000 for _ in range(3)),headers={'Content-Type':'application/json'});self.assertEqual(r.status_code,413)
 def test_validation_does_not_echo_input(self):
  r=self.c.post('/api/predict',json={'private_marker':'DO_NOT_RETURN_RAW_VALUE'});self.assertEqual(r.status_code,422);self.assertNotIn('DO_NOT_RETURN_RAW_VALUE',r.text)
 def test_recovery_and_robustness(self):
  bad=self.c.post('/api/predict',json={'mode':'unsupported'});self.assertEqual(bad.status_code,422)
  sample={k:REPORT['samples'][0][k] for k in REPORT['features']};r=self.c.post('/api/predict',json=sample);self.assertEqual(r.status_code,200);self.assertAlmostEqual(r.json()['risk'],REPORT['samples'][0]['risk'],places=6)
  audit=self.c.get('/api/lab-experiment').json()['robustness_audit']['results'];self.assertEqual(audit['audit_all']['enriched_challenger']['late_caught_20']-audit['audit_all']['mode_hour_smoothed_rule']['late_caught_20'],69);self.assertEqual(audit['audit_excluding_cancelled_or_fraud']['enriched_challenger']['late_caught_20']-audit['audit_excluding_cancelled_or_fraud']['mode_hour_smoothed_rule']['late_caught_20'],62)
