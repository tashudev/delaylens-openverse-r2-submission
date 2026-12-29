import unittest
from fastapi.testclient import TestClient
from app import app, REPORT, MODEL
class TestDelayLens(unittest.TestCase):
    def setUp(self):self.client=TestClient(app)
    def shipment(self):return {k:REPORT['defaults'][k] for k in REPORT['features']}
    def test_health(self):self.assertEqual(self.client.get('/health').json()['status'],'ok')
    def test_home(self):self.assertIn('DelayLens',self.client.get('/').text)
    def test_order_prediction(self):
        d=self.client.post('/api/predict',json=self.shipment())
        self.assertEqual(d.status_code,200,d.text)
        self.assertGreaterEqual(d.json()['risk'],0);self.assertLessEqual(d.json()['risk'],1)
    def test_batch_single_consistency(self):
        a=self.client.post('/api/predict',json=self.shipment()).json()
        b=self.client.post('/api/batch',json={'shipments':[self.shipment()]*2}).json()['predictions']
        self.assertAlmostEqual(a['risk'],b[0]['risk'],places=9)
        self.assertEqual(b[0],b[1])
    def test_bad_mode(self):
        a=self.shipment();a['mode']='nonexistent'
        self.assertEqual(self.client.post('/api/predict',json=a).status_code,422)
    def test_leakage_rejected(self):
        a=self.shipment();a['actual_days']=10
        self.assertEqual(self.client.post('/api/predict',json=a).status_code,422)
    def test_schedule_mismatch(self):
        a=self.shipment();a['scheduled_days']=30
        self.assertEqual(self.client.post('/api/predict',json=a).status_code,422)
    def test_dates_and_features(self):
        a,b,c=REPORT['splits'];self.assertLess(a['end'],b['start']);self.assertLess(b['end'],c['start'])
        self.assertNotIn('actual_days',REPORT['features']);self.assertNotIn('late',REPORT['features'])
    def test_budget(self):
        self.assertTrue(all(m['validation']['review_rate']<=.350001 for m in REPORT['models']))
if __name__=='__main__':unittest.main()
