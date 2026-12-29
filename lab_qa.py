import os,sys,subprocess,time,urllib.request,json
from playwright.sync_api import sync_playwright, expect
r=json.load(open('report.json')); exp=json.load(open('challenge_report.json'))
server=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--host','127.0.0.1','--port','8774'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
 for i in range(60):
  try:urllib.request.urlopen('http://127.0.0.1:8774/health',timeout=1);break
  except Exception:time.sleep(.25)
 with sync_playwright() as p:
  browser=p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/tmp/chromium'),args=['--disable-dev-shm-usage'])
  for w,h,name in [(1440,1000,'Desktop'),(390,844,'Mobile'),(320,740,'SmallMobile')]:
   page=browser.new_page(viewport={'width':w,'height':h},color_scheme='light',accept_downloads=True,device_scale_factor=1);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   page.goto('http://127.0.0.1:8774/#lab',wait_until='networkidle');page.wait_for_selector('#lExperiment table')
   assert page.locator('#lSliceRows tr').count()==len(exp['slices'])
   assert page.locator('#lResearchTop .l-rich-gain').inner_text()=='+91'
   assert '2,817' in page.locator('#lResearchTop').inner_text()
   assert 'crosses zero' in page.locator('#lResearchTop').inner_text()
   assert 'Stronger baseline & eligibility stress test' in page.locator('#lFeatureExp').inner_text()
   assert 'Engineering evidence' in page.locator('#lFeatureExp').inner_text()
   assert page.locator('#lRichSlices tbody tr').count()==21
   assert page.locator('#lCalRows tr').count()==len(r['operations']['calibration'])
   assert page.locator('#modelRows tr').count()==4
   for b in (0,1,20,22,35,75,100):
    page.locator('#lBudget').fill(str(b))
    data=r['decision_engine']['policy'][b]
    assert page.locator('#lBudgetValue').inner_text()==str(b)+'%'
    assert [int(x.replace(',','')) for x in page.locator('#lDuel .l-value').all_text_contents()]==[data['test_model_late'],data['test_rule_late'],data['test_adaptive_late']]
   page.locator('#lBudget').fill('20')
   for case in ['fn','fp','tp','tn','all']:
    page.locator('#lErrorType').select_option(case)
    if page.locator('#lReveal').is_enabled():
     with page.expect_response(lambda q:q.url.endswith('/api/predict') and q.request.method=='POST') as res:page.locator('#lReveal').click()
     assert res.value.ok
     expect(page.locator('#lOutcome')).to_contain_text('Recorded outcome')
     assert 'matches archived score' in page.locator('#lOutcome').inner_text()
   page.locator('#lErrorType').select_option('fn')
   page.locator('#lReveal').click();expect(page.locator('#lOutcome')).to_contain_text('Recorded outcome')
   with page.expect_download() as dl:page.locator('#lExport').click()
   z=json.load(open(dl.value.path())); assert z['selected_budget']==r['decision_engine']['policy'][20];assert z['actual_inference']['model_sha256'];assert z['sample']['actual_late']==1;assert z['challenger_experiment']['selected']==exp['selected'];assert z['challenger_experiment']['robustness_audit']['results']['audit_all']['rows']==14295;assert z['challenger_experiment']['engineering_check']['workloads'][0]['responses_200']==32
   assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1'),page.evaluate('document.documentElement.scrollWidth')
   assert not errors,errors
   page.evaluate('window.scrollTo(0,0)');page.wait_for_timeout(350);page.screenshot(path=f'DelayLens-R3-Lab-{name}.png',full_page=True,animations='disabled');page.screenshot(path=f'DelayLens-R3-Lab-{name}-First.png',animations='disabled')
   with page.expect_response(lambda q:q.url.endswith('/api/predict') and q.request.method=='POST') as res: page.locator('#lReproduce').click()
   assert res.value.ok
   page.wait_for_selector('#score.active')
   assert not errors,errors
   print(name,'capacity replay 7 budgets, actual score replay, all sample categories, evidence export, subgroup, calibration, cross-page Predict, no overflow or JS error',flush=True)
   page.close()
  browser.close()
finally:server.terminate();server.wait(timeout=10)
