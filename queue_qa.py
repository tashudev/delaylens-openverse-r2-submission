import os,sys,subprocess,time,urllib.request,json,hashlib
from playwright.sync_api import sync_playwright, expect
server=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--host','127.0.0.1','--port','8770'],stdout=open('/tmp/dl-queue-server.log','w'),stderr=subprocess.STDOUT)
checks=0
try:
 for _ in range(80):
  try:urllib.request.urlopen('http://127.0.0.1:8770/health',timeout=1);break
  except Exception:time.sleep(.25)
 else:raise RuntimeError('server failed')
 with sync_playwright() as p:
  b=p.chromium.launch(executable_path='/tmp/chromium',args=['--no-sandbox','--disable-dev-shm-usage'])
  for width,height,tag in [(1440,1000,'Desktop'),(390,844,'Mobile'),(320,720,'SmallMobile')]:
   page=b.new_page(viewport={'width':width,'height':height},device_scale_factor=1,accept_downloads=True,color_scheme='light')
   errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   def ck(cond):
    global checks
    assert cond; checks+=1
   page.goto('http://127.0.0.1:8770/',wait_until='networkidle');page.wait_for_selector('#grid i')
   ck(page.locator('#ovCaptured').inner_text()=='2,726')
   page.get_by_role('tab',name='Review queue').click()
   page.get_by_role('button',name='Use 80 historical shipments').click();expect(page.locator('#fileStatus')).to_contain_text('ready to analyze')
   with page.expect_response(lambda r:r.url.endswith('/api/queue') and r.request.method=='POST') as resp:page.get_by_role('button',name='Score and allocate').click()
   data=resp.value.json();ck(resp.value.ok);page.wait_for_selector('#queueTable tbody tr');ck(len(data['orders'])==80);ck(data['capacity']==28);ck(page.locator('#qMainNumber').inner_text()=='28');ck(page.locator('#qWaiting').inner_text()=='52');ck(page.locator('#qPolicyChip').inner_text()=='Shipping-mode rule')
   # Preview and apply exact IDs via real API.
   base={x['shipment_id'] for x in data['orders'] if x['selected']}
   page.locator('#qAltStrategy').select_option('risk');page.locator('#qAltCap').fill('28')
   samecap={x['shipment_id'] for x in sorted(data['orders'],key=lambda x:(-x['risk'],x['shipment_id']))[:28]}
   ck(int(page.locator('#qAdded').inner_text())==len(samecap-base));ck(int(page.locator('#qRemoved').inner_text())==len(base-samecap))
   page.locator('#qAltCap').fill('10')
   expected=sorted(data['orders'],key=lambda x:(-x['risk'],x['shipment_id']))[:10];alt={x['shipment_id'] for x in expected}
   ck(int(page.locator('#qAdded').inner_text())==len(alt-base));ck(int(page.locator('#qRemoved').inner_text())==len(base-alt));ck(int(page.locator('#qRetained').inner_text())==len(alt&base));ck(page.locator('#qAltTotal').inner_text()=='10')
   ck(set(page.locator('#qAddedList button').all_text_contents())==alt-base);ck(set(page.locator('#qRemovedList button').all_text_contents())==base-alt)
   # Record a local review action and preserve it across allocation changes.
   target=data['orders'][0]['shipment_id'];page.locator('#queueTable').get_by_role('button',name='Inspect shipment '+target,exact=True).click()
   ck(target in page.locator('#qInspector h4').inner_text());ck('Model risk score' in page.locator('#qInspector').inner_text());ck('Why this allocation?' in page.locator('#qInspector').inner_text())
   page.locator('#qReviewNote').fill('Historical QA: verify dispatch commitment only.')
   page.get_by_role('button',name='Mark reviewed').click();ck(page.locator('#qReviewed').inner_text()=='1');ck('pending → reviewed' in page.locator('#qHistory').inner_text())
   page.get_by_role('button',name='Mark escalated').click();ck(page.locator('#qEscalated').inner_text()=='1');ck('reviewed → escalated' in page.locator('#qHistory').inner_text())
   # Screenshots of meaningful current and proposed work, without fake notes.
   page.locator('#qInspector').scroll_into_view_if_needed();page.evaluate('window.scrollTo(0,0)')
   page.screenshot(path=f'DelayLens-R3-ReviewQueue-{tag}.png',full_page=True)
   if tag=='Desktop':page.screenshot(path='DelayLens-R3-ReviewQueue-FirstImpression.png',full_page=False)
   with page.expect_response(lambda r:r.url.endswith('/api/queue') and r.request.method=='POST') as resp:page.get_by_role('button',name='Apply alternative').click()
   d=resp.value.json();expect(page.locator('#qReplayNote')).to_contain_text('matched the preview')
   ck(resp.value.ok);ck(d['capacity']==10);ck({x['shipment_id'] for x in d['orders'] if x['selected']}==alt);ck('escalated' in page.locator('#qInspector').inner_text());ck(page.locator('#qMainNumber').inner_text()=='10')
   with page.expect_download() as ev:page.get_by_role('button',name='Export human review receipt').click()
   v=json.load(open(ev.value.path()));ck(v['input_sha256']==d['audit']['input_sha256']);ck(len(v['human_review']['history'])==2);ck(v['human_review']['policy_replay_events'][0]['preview_matched']);ck(len(v['human_review']['statuses'])==80)
   # Data health actual backend and selected-filter behavior.
   ck(page.locator('#driftRows .feature-row').count()==8)
   page.locator('#queueFilter').select_option('selected');ck(page.locator('#queueTable tbody tr').count()==10)
   page.locator('#queueFilter').select_option('escalated');ck(page.locator('#queueTable tbody tr').count()==1)
   page.locator('#qAltCap').fill('0');ck(page.locator('#qAltTotal').inner_text()=='0');ck(page.locator('#qRemoved').inner_text()=='10')
   ck(page.locator('#driftRows .q-drift-detail').count()==8)
   ck(page.evaluate('document.documentElement.scrollWidth <= innerWidth+1'));ck(not errors);page.close();print(tag,'passed',flush=True)
  b.close()
 print('Focused queue assertions:',checks,flush=True)
finally:server.terminate();server.wait(timeout=10)
