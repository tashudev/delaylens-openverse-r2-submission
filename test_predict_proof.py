import unittest,hashlib,json
from fastapi.testclient import TestClient
from app import app,REPORT,Shipment,ROOT
class PredictProof(unittest.TestCase):
 def setUp(self):self.client=TestClient(app);self.inputs={k:REPORT['defaults'][k] for k in REPORT['features']}
 def test_proof_exact(self):
  r=self.client.post('/api/predict',json=self.inputs);self.assertEqual(r.status_code,200);d=r.json()
  self.assertEqual(d['model_sha256'],hashlib.sha256((ROOT/'model.joblib').read_bytes()).hexdigest())
  self.assertEqual(d['input_sha256'],hashlib.sha256(json.dumps(Shipment.model_validate(self.inputs).model_dump(),sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest())
  self.assertEqual(d['mode_reference'],REPORT['operations']['mode_only']['training_rates'][self.inputs['mode']]);self.assertGreaterEqual(d['inference_ms'],0)
 def test_reference_warning(self):
  r=self.client.post('/api/predict',json={**self.inputs,'items':100});self.assertEqual(r.status_code,200);self.assertIn('items',[x['feature'] for x in r.json()['reference_flags']])
 def test_mode_validity(self):
  x={**self.inputs,'mode':'First Class','scheduled_days':1}
  r=self.client.post('/api/predict',json=x);self.assertEqual(r.status_code,200)
  a=self.client.post('/api/batch',json={'shipments':[x]}).json()['predictions'][0]
  self.assertAlmostEqual(r.json()['risk'],a['risk']);self.assertTrue(r.json()['flag']==a['flag'])
  self.assertEqual(self.client.post('/api/predict',json={**x,'scheduled_days':4}).status_code,422)
 def test_no_future_outcome(self):
  r=self.client.post('/api/predict',json={**self.inputs,'actual_late':True});self.assertEqual(r.status_code,422)
if __name__=='__main__':unittest.main()
