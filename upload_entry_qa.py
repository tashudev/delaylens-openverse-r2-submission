import sys,subprocess,time,urllib.request,os,csv,json,tempfile
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
fixture_dir=tempfile.TemporaryDirectory();root=Path(fixture_dir.name)
report=json.loads(Path('report.json').read_text())
with (root/'Anonymous-Queue-Upload.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['shipment_id']+report['features']);w.writeheader()
 for i,row in enumerate(report['samples']):w.writerow(dict(shipment_id=f'CHECK-{i:03d}',**{k:row[k] for k in report['features']}))
server=subprocess.Popen([sys.executable,'-m','uvicorn','app:app','--host','127.0.0.1','--port','8791'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
 for i in range(60):
  try:urllib.request.urlopen('http://127.0.0.1:8791/health',timeout=1);break
  except Exception:time.sleep(.25)
 with sync_playwright() as p:
  b=p.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH','/tmp/chromium'),args=['--disable-dev-shm-usage'])
  for width,height in [(1440,1000),(390,844),(320,740)]:
   pg=b.new_page(viewport={'width':width,'height':height});errors=[];pg.on('pageerror',lambda e:errors.append(str(e)))
   pg.goto('http://127.0.0.1:8791/#queue',wait_until='networkidle')
   with pg.expect_file_chooser() as ch:pg.locator('#csvFile').click()
   ch.value.set_files(str(root/'Anonymous-Queue-Upload.csv'))
   expect(pg.locator('#fileStatus')).to_contain_text('ready to analyze')
   with pg.expect_response(lambda r:r.url.endswith('/api/queue')) as res:pg.locator('#analyze').click()
   assert res.value.ok;d=res.value.json();assert d['total']==80 and d['selected']==28 and all(r['shipment_id'].startswith('CHECK-') for r in d['orders'])
   assert pg.locator('#export').is_enabled()
   pg.locator('#csvFile').set_input_files({'name':'too-big.csv','mimeType':'text/csv','buffer':b'x'*180001})
   expect(pg.locator('#queueError')).to_contain_text('180 KB');assert pg.locator('#export').is_disabled();assert not pg.locator('#queueTable tbody tr').count()
   pg.locator('#csvFile').set_input_files({'name':'bad.csv','mimeType':'text/csv','buffer':b'not,a,schema\nfoo,bar,baz'})
   expect(pg.locator('#fileStatus')).to_contain_text('ready to analyze')
   with pg.expect_response(lambda r:r.url.endswith('/api/queue')) as bad:pg.locator('#analyze').click()
   assert bad.value.status==422;assert pg.locator('#export').is_disabled()
   pg.locator('#demo').click();expect(pg.locator('#fileStatus')).to_contain_text('ready to analyze')
   with pg.expect_response(lambda r:r.url.endswith('/api/queue')) as rec:pg.locator('#analyze').click()
   assert rec.value.ok and rec.value.json()['total']==80
   assert not errors;assert pg.evaluate('document.documentElement.scrollWidth<=innerWidth+1')
   print(width,'real queue file 80/28, oversized invalidation, bad header rejection, demo recovery, no overflow',flush=True)
   pg.close()
  b.close()
finally:server.terminate();server.wait(timeout=10);fixture_dir.cleanup()
