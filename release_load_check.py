"""Bounded local HTTP benchmark, never load test public service."""
import os,sys,time,json,subprocess,hashlib,concurrent.futures,statistics,platform
from pathlib import Path
import httpx,numpy as np
r=json.load(open('report.json')); sample={k:r['samples'][0][k] for k in r['features']}
env={**os.environ,'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2'}
server=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--host','127.0.0.1','--port','8788'],env=env,stdout=open("/tmp/release-load-server.log","w"),stderr=subprocess.STDOUT)
url='http://127.0.0.1:8788'
try:
 for _ in range(60):
  try:
   if httpx.get(url+'/health',timeout=.5,trust_env=False).status_code==200:break
  except Exception:time.sleep(.25)
 else:raise RuntimeError('Server startup failed')
 with httpx.Client(base_url=url,timeout=30,trust_env=False,limits=httpx.Limits(max_connections=12,max_keepalive_connections=12)) as c:
  template=c.get('/api/template').text; train=c.get('/api/custom/example').text
  assert c.post('/api/predict',json=sample).status_code==200
  stats=[]
  def bench(name,path,body,n,workers,expected):
   def run(i):
    start=time.perf_counter();response=c.post(path,json=body);elapsed=(time.perf_counter()-start)*1000
    ok=response.status_code==200
    if ok:
     data=response.json()
     if expected=='risk':assert abs(data['risk']-r['samples'][0]['risk'])<1e-6
     elif expected=='queue':assert data['selected']==28 and len(data['orders'])==80
    return elapsed,response.status_code
   start=time.perf_counter()
   with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex: vals=list(ex.map(run,range(n)))
   elapsed=time.perf_counter()-start; codes=[v[1] for v in vals];times=[v[0] for v in vals]
   assert codes==[200]*n,(name,codes)
   a={'workload':name,'concurrency':workers,'requests':n,'responses_200':codes.count(200),'p50_http_ms':round(float(np.median(times)),2),'p95_http_ms':round(float(np.quantile(times,.95)),2),'req_per_sec':round(n/elapsed,2)}
   stats.append(a);print(a,flush=True)
  for threads in (1,4,8):bench('single shipment','/api/predict',sample,32,threads,'risk')
  bench('80-shipment allocation','/api/queue',{'csv_text':template,'capacity':28,'strategy':'adaptive'},12,4,'queue')
  # Two simultaneous real training requests. One gets bounded 409, other returns actual model; fast fail protects runtime.
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
   f=[ex.submit(c.post,'/api/custom/train',json={'csv_text':train,'review_budget':35}) for _ in range(2)];out=[q.result() for q in f]
  codes=sorted(x.status_code for x in out);assert codes==[200,409],codes
  winner=next(x.json() for x in out if x.status_code==200)
  changed=c.post('/api/custom/predict',json={'session_id':winner['session_id'],'shipment':winner['example']});assert changed.is_success and changed.json()['model_sha256']==winner['model_sha256']
  recovered=c.post('/api/custom/train',json={'csv_text':train,'review_budget':35});assert recovered.status_code==200
  invalid=c.post('/api/predict',json={'private_value':'DO_NOT_ECHO'});assert invalid.status_code==422 and 'DO_NOT_ECHO' not in invalid.text
  huge=c.post('/api/predict',content=b'a'*2500001,headers={'Content-Type':'application/json'});assert huge.status_code==413
  retry=c.post('/api/predict',json=sample);assert retry.status_code==200
  invalid_session=c.post('/api/custom/predict',json={'session_id':'invalidsession000000000000','shipment':winner['example']});assert invalid_session.status_code==404
  report={'scope':'One local cloud process, localhost actual HTTP timings. Warmup then limited bounded requests. No public load test, not a production throughput guarantee. Model inference benchmark differs from HTTP latency.','runtime':platform.platform(),'thread_limits':2,'workloads':stats,'training_concurrency':{'simultaneous_http_statuses':codes,'other_inference_verified':True,'retry_status':recovered.status_code},'failure_recovery':{'invalid_input':invalid.status_code,'oversize':huge.status_code,'unknown_session':invalid_session.status_code,'valid_retry':retry.status_code},'model_sha256':hashlib.sha256(Path('model.joblib').read_bytes()).hexdigest()}
  Path('release_load_report.json').write_text(json.dumps(report,indent=2));print('All bounded local load/security recovery checks passed',flush=True)
finally:server.terminate();server.wait(timeout=10)
