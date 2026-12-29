import os,sys,subprocess,time,urllib.request,json,hashlib
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
server=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--host','127.0.0.1','--port','8772'],stdout=open('/tmp/dl-predict-server.log','w'),stderr=subprocess.STDOUT)
checks=0
try:
 for _ in range(80):
  try:urllib.request.urlopen('http://127.0.0.1:8772/health',timeout=1);break
  except Exception:time.sleep(.25)
 else:raise RuntimeError('server failed')
 with sync_playwright() as p:
  b=p.chromium.launch(executable_path='/tmp/chromium',args=['--no-sandbox','--disable-dev-shm-usage'])
  for width,height,tag in [(1440,1000,'Desktop'),(390,844,'Mobile'),(320,720,'SmallMobile')]:
   page=b.new_page(viewport={'width':width,'height':height},device_scale_factor=1,accept_downloads=True,color_scheme='light')
   errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   def ck(cond):
    global checks
    assert cond;checks+=1
   def run(name):
    with page.expect_response(lambda r:r.url.endswith('/api/predict') and r.request.method=='POST') as resp:page.get_by_role('button',name=name,exact=False).click()
    d=resp.value.json();ck(resp.value.ok);expect(page.locator('#pScoreState')).to_have_text('Result ready');ck(page.locator('#scoreValue').inner_text()==f"{d['risk']*100:.1f}%");return d
   page.goto('http://127.0.0.1:8772/',wait_until='networkidle');page.wait_for_selector('#grid i');page.get_by_role('tab',name='Predict').click()
   ck(page.locator('#pExport').is_disabled());ck(page.locator('#scoreValue').inner_text()=='—')
   a=run('Historical example');ck(a['model_sha256']==hashlib.sha256(Path('model.joblib').read_bytes()).hexdigest());ck(page.locator('#pBaseScore').inner_text()==f"{a['risk']*100:.1f}%")
   ck('Exact historical sample matched' in page.locator('#pHistoricOutcome').inner_text());ck(page.locator('#pRuleSignal').inner_text()==f"{a['mode_reference']*100:.1f}%")
   c=run('Change shipping mode');ck(c['input_sha256']!=a['input_sha256']);ck(page.locator('#pBaseScore').inner_text()==f"{a['risk']*100:.1f}%");ck(page.locator('#pCurrentScore').inner_text()==f"{c['risk']*100:.1f}%")
   delta=(c['risk']-a['risk'])*100;ck(page.locator('#pDelta').inner_text()==('+' if delta>0 else '')+f'{delta:.1f} pp')
   ck('Shipping mode:' in page.locator('#pChangedFields').inner_text());ck('Scheduled days:' in page.locator('#pChangedFields').inner_text())
   ck('unknown' in page.locator('#pHistoricOutcome').inner_text());ck('Aligned' in page.locator('#pDisagreement').inner_text() or 'disagree' in page.locator('#pDisagreement').inner_text())
   page.get_by_role('button',name='Review',exact=True).click();ck('Marked review' in page.locator('#pHumanStatus').inner_text())
   with page.expect_download() as ev:page.get_by_role('button',name='Download prediction passport').click()
   rec=json.load(open(ev.value.path()));ck(rec['reference']['risk']==a['risk']);ck(rec['current']['risk']==c['risk']);ck(rec['current']['input_sha256']==c['input_sha256']);ck(rec['human_action']['external_action']==False)
   page.evaluate('window.scrollTo(0,0)');page.screenshot(path=f'DelayLens-R3-Predict-{tag}.png',full_page=True)
   if tag=='Desktop':page.screenshot(path='DelayLens-R3-Predict-FirstImpression.png',full_page=False)
   d=run('Add one item');ck(d['input_sha256']!=c['input_sha256'])
   page.locator('#form input[name="items"]').fill('100');ck(page.locator('#scoreValue').inner_text()=='—');ck(page.locator('#pExport').is_disabled())
   e=run('Run prediction');ck('items' in [x['feature'] for x in e['reference_flags']]);ck('Outside training reference' in page.locator('#pDataHealth').inner_text())
   f=run('Restore reference inputs');ck(f['input_sha256']==a['input_sha256']);ck(page.locator('#pDelta').inner_text()=='0.0 pp')
   page.get_by_role('button',name='Run disagreement challenge').click()
   expect(page.locator('#pChangeStatus')).to_contain_text('Challenge: one historical sample')
   ck('Signals disagree' in page.locator('#pDisagreement').inner_text());ck('unknown' in page.locator('#pHistoricOutcome').inner_text());ck(page.locator('#pRuleSignal').inner_text()=='45.8%');ck(page.locator('#pMLSignal').inner_text()=='54.4%')
   ck('Total items:' in page.locator('#pChangedFields').inner_text())
   if tag=='Desktop':
    page.evaluate('window.scrollTo(0,0)');page.screenshot(path='DelayLens-R3-Predict-Disagreement.png',full_page=True)
   ck(page.locator('#pImportance .p-importance-row').count()==3);ck(page.evaluate('document.documentElement.scrollWidth <= innerWidth+1'));ck(not errors);page.close();print(tag,'passed',flush=True)
  b.close()
 print('Focused predict browser assertions:',checks,flush=True)
finally:server.terminate();server.wait(timeout=10)
