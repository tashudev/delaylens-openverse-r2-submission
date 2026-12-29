import json,sys,subprocess,time,urllib.request,os,hashlib
from pathlib import Path
from playwright.sync_api import sync_playwright
server=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--host','127.0.0.1','--port','8768'],stdout=open('/tmp/dl-overview-server.log','w'),stderr=subprocess.STDOUT)
checks=0
try:
 for _ in range(70):
  try: urllib.request.urlopen('http://127.0.0.1:8768/health',timeout=1);break
  except Exception: time.sleep(.25)
 else: raise RuntimeError('server unavailable')
 report=json.load(open('report.json'));total=report['operations']['test_orders'];late=report['operations']['test_late']
 with sync_playwright() as p:
  b=p.chromium.launch(executable_path='/tmp/chromium',args=['--no-sandbox','--disable-dev-shm-usage'])
  for width,height,name in [(1440,1000,'Desktop'),(390,844,'Mobile'),(320,720,'SmallMobile')]:
   page=b.new_page(viewport={'width':width,'height':height},device_scale_factor=1,accept_downloads=True,color_scheme='light')
   errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.goto('http://127.0.0.1:8768/',wait_until='networkidle');page.wait_for_selector('#grid i');page.wait_for_selector('#ovAllocationGrid i');
   def ck(cond): 
    global checks
    assert cond;checks+=1
   ck(page.locator('#ovCaptured').inner_text()=='2,726');ck(page.locator('#ovReviewed').inner_text()=='2,859');ck(page.locator('#ovMissed').inner_text()=='5,531');ck(page.locator('#grid i').count()==100)
   page.screenshot(path=f'DelayLens-R3-Overview-{name}.png',full_page=True)
   if name=='Desktop':page.screenshot(path='DelayLens-R3-Overview-FirstImpression.png',full_page=False)
   for cap in [0,10,20,40,100]:
    page.locator('#capCurve').fill(str(cap));r=report['decision_engine']['policy'][cap];ck(page.locator('#ovAllocationGrid i.selected').count()==cap);ck(page.locator('#ovCaptured').inner_text()==f"{r['test_adaptive_late']:,}");ck(page.locator('#ovMissed').inner_text()==f"{late-r['test_adaptive_late']:,}");ck(page.locator('#ovReviewed').inner_text()==f"{r['test_reviewed']:,}");ck(page.locator('#capLabel').inner_text()==str(cap)+'%')
   page.locator('#capCurve').fill('20');ck(page.evaluate('document.documentElement.scrollWidth <= innerWidth+1'));ck(page.locator('#ovHistogram .ov-hist-row').count()==len(report['operations']['calibration']))
   with page.expect_download() as download:page.get_by_role('button',name='Export decision receipt').click()
   receipt=json.load(open(download.value.path()));ck(receipt['recorded_late_identified']==2726);ck(receipt['capacity_percent']==20);ck(receipt['model_artifact_sha256']==hashlib.sha256(Path('model.joblib').read_bytes()).hexdigest())
   with page.expect_response(lambda r:r.url.endswith('/api/queue') and r.request.method=='POST') as resp:page.get_by_role('button',name='Run shipment review').click()
   data=resp.value.json();ck(resp.value.ok);ck(data['total']==80);ck(data['selected']==16);ck(page.locator('#queueTable tbody tr').count()==80)
   ck(not errors);print(name,'passed',flush=True);page.close()
  b.close()
 print('Focused overview checks:',checks,flush=True)
finally:server.terminate();server.wait(timeout=10)
