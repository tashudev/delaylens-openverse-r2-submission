import os,sys,subprocess,time,urllib.request,json,hashlib,io,tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
fixture_dir=tempfile.TemporaryDirectory();file=str(Path(fixture_dir.name)/'Anonymous-Training-Upload.csv');Path(file).write_bytes(Path('training-example.csv').read_bytes().replace(b'TRAIN-',b'HISTORY-'))
server=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--host','127.0.0.1','--port','8776'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
 for i in range(60):
  try:urllib.request.urlopen('http://127.0.0.1:8776/health',timeout=1);break
  except Exception:time.sleep(.25)
 with sync_playwright() as p:
  browser=p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/tmp/chromium'),args=['--disable-dev-shm-usage'])
  for w,h,name in [(1440,1000,'Desktop'),(390,844,'Mobile'),(320,740,'SmallMobile')]:
   page=browser.new_page(viewport={'width':w,'height':h},color_scheme='light',accept_downloads=True,device_scale_factor=1);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   page.goto('http://127.0.0.1:8776/#training',wait_until='networkidle');page.wait_for_selector('#training.active')
   assert page.locator('#trainRun').is_disabled()
   page.screenshot(path=f'DelayLens-R3-Train-{name}-First.png',animations='disabled')
   # Real file chooser submits malformed data to preflight, then permits valid custom CSV.
   assert page.locator('#trainingFile').is_enabled()
   with page.expect_response(lambda x:x.url.endswith('/api/custom/preflight')) as invalid:
    page.locator('#trainingFile').set_input_files({'name':'bad.csv','mimeType':'text/csv','buffer':b'name,address\nfoo,bar'})
   assert invalid.value.status==422
   expect(page.locator('#trainStatus')).to_contain_text('blocked')
   assert page.locator('#trainRun').is_disabled()
   with page.expect_response(lambda x:x.url.endswith('/api/custom/preflight')) as pre:
    with page.expect_file_chooser() as chooser:page.locator('#trainingFile').click()
    chooser.value.set_files(file)
   assert pre.value.ok; pf=pre.value.json();expect(page.locator('#trainFileStatus')).to_contain_text('ready to train')
   assert '2,400' in page.locator('#tQuality').inner_text()
   assert pf['input_sha256']==hashlib.sha256(open(file,'rb').read()).hexdigest()
   with page.expect_response(lambda x:x.url.endswith('/api/custom/train')) as run:page.locator('#trainRun').click()
   assert run.value.ok,run.value.text();d=run.value.json();page.wait_for_selector('#trainingResults:not(.hide)')
   assert d['input_sha256']==pf['input_sha256'];assert page.locator('#tWinner').inner_text()==d['selected'];assert page.locator('#tRace .t-race-row').count()==3
   assert page.locator('#tCompare article').count()==3
   assert page.locator('#tPassport').is_disabled()
   page.locator('#customRun').click()
   expect(page.locator('#customValue')).to_contain_text('%')
   v=page.evaluate("tPrediction")
   assert page.locator('#customValue').inner_text()==f"{v['risk']*100:.1f}%";assert page.locator('#tReveal').is_enabled()
   page.locator('#tReveal').click();assert 'Recorded held-out outcome' in page.locator('#tActual').inner_text()
   with page.expect_download() as ev:page.locator('#tPassport').click()
   passport=json.load(open(ev.value.path()));assert passport['experiment']['model_sha256']==v['model_sha256']==d['model_sha256'];assert not {'session_id','portable_model','artifact_b64'} & passport['experiment'].keys();assert passport['quality_gate']['input_sha256']==d['input_sha256'];assert passport['revealed_outcome']==d['example_actual_late'];assert passport['robustness_audit']['excluded_audit_cancelled_fraud']==623;assert passport['engineering_check']['failure_recovery']['valid_retry']==200
   with page.expect_download() as ev:page.locator('#downloadCustomModel').click()
   assert hashlib.sha256(open(ev.value.path(),'rb').read()).hexdigest()==d['model_sha256']
   assert page.evaluate('document.documentElement.scrollWidth <= innerWidth+1'),page.evaluate('document.documentElement.scrollWidth')
   assert not errors,errors
   page.evaluate('window.scrollTo(0,0)');page.wait_for_timeout(350);page.screenshot(path=f'DelayLens-R3-Train-{name}-Complete.png',full_page=True,animations='disabled');page.locator('.t-result').screenshot(path=f'DelayLens-R3-Train-{name}-Result.png',animations='disabled')
   page.locator('#customForm input[name=items]').fill(str(d['example']['items']+1));assert page.locator('#customValue').inner_text()=='—';assert page.locator('#tPassport').is_disabled()
   page.locator('#customRun').click()
   expect(page.locator('#customValue')).to_contain_text('%')
   assert page.locator('#tReveal').is_disabled();assert 'Hypothetical' in page.locator('#tActual').inner_text()
   page.locator('#trainBudget').fill('40');assert not page.locator('#trainingResults').is_visible()
   assert page.locator('#trainRun').is_enabled()
   page.locator('#trainingFile').set_input_files({'name':'too-big.csv','mimeType':'text/csv','buffer':b'x'*1200001})
   expect(page.locator('#trainError')).to_contain_text('1.2 MB');assert page.locator('#trainRun').is_disabled();assert not page.locator('#trainingResults').is_visible()
   # The built-in sample remains a genuine alternative.
   page.locator('#trainingDemo').click();expect(page.locator('#trainFileStatus')).to_contain_text('ready to train');assert page.locator('#trainRun').is_enabled()
   assert not errors,errors
   print(name,'invalid/valid preflight, real train, equal-budget comparison, fresh score, label reveal, passport, exact artifact hash, stale-score/budget invalidation, no overflow',flush=True);page.close()
  browser.close()
finally:server.terminate();server.wait(timeout=10);fixture_dir.cleanup()
