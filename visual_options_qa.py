import sys,os,subprocess,time,urllib.request,json
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
server=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--host','127.0.0.1','--port','8782'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
root=Path('options')
try:
 for i in range(50):
  try:urllib.request.urlopen('http://127.0.0.1:8782/health',timeout=1);break
  except Exception:time.sleep(.25)
 with sync_playwright() as p:
  b=p.chromium.launch(executable_path='/tmp/chromium',args=['--disable-dev-shm-usage'])
  for name,css in [('C-FinalEditorial',None)]:
   page=b.new_page(viewport={'width':1440,'height':1000},color_scheme='light',accept_downloads=True,device_scale_factor=1);errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
   page.goto('http://127.0.0.1:8782/',wait_until='networkidle')
   if css:page.add_style_tag(content=css.read_text())
   def cap(section):
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth+1'),(name,section,page.evaluate('document.documentElement.scrollWidth'))
    page.evaluate('window.scrollTo(0,0)');page.wait_for_timeout(220)
    page.screenshot(path=str(root/f'{name}-{section}.png'),full_page=True,animations='disabled')
    page.screenshot(path=str(root/f'{name}-{section}-First.png'),animations='disabled')
   page.wait_for_selector('#grid i');cap('Overview')
   page.get_by_role('tab',name='Review queue').click();page.get_by_role('button',name='Use 80 historical shipments').click();expect(page.locator('#fileStatus')).to_contain_text('ready to analyze')
   with page.expect_response(lambda x:x.url.endswith('/api/queue') and x.request.method=='POST') as r:page.get_by_role('button',name='Score and allocate').click()
   assert r.value.ok;page.wait_for_selector('#queueTable tbody tr');cap('ReviewQueue')
   page.get_by_role('tab',name='Predict').click()
   with page.expect_response(lambda x:x.url.endswith('/api/predict') and x.request.method=='POST') as r:page.get_by_role('button',name='Run prediction').click()
   assert r.value.ok;expect(page.locator('#scoreValue')).to_contain_text('%');cap('Predict')
   page.get_by_role('tab',name='Model lab').click();page.wait_for_selector('#lExperiment table');page.locator('#lErrorType').select_option('fn');page.locator('#lReveal').click();expect(page.locator('#lOutcome')).to_contain_text('Recorded outcome');cap('ModelLab')
   page.get_by_role('tab',name='Train',exact=True).click();page.get_by_role('button',name='Use 2,400 historical orders').click();expect(page.locator('#trainFileStatus')).to_contain_text('ready to train')
   with page.expect_response(lambda x:x.url.endswith('/api/custom/train')) as r:page.locator('#trainRun').click()
   assert r.value.ok;page.wait_for_selector('#trainingResults:not(.hide)')
   with page.expect_response(lambda x:x.url.endswith('/api/custom/predict')) as r:page.locator('#customRun').click()
   assert r.value.ok;expect(page.locator('#customValue')).to_contain_text('%');page.locator('#tReveal').click();cap('Train')
   assert not errors,errors;print(name,'all five sections actual functional snapshots captured',flush=True)
   page.close()
  b.close()
finally:server.terminate();server.wait(timeout=10)
