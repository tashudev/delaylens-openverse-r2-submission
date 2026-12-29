import os,sys,subprocess,time,urllib.request,json,csv,io
from playwright.sync_api import sync_playwright, expect
server=subprocess.Popen([sys.executable,"-m","uvicorn","app:app","--host","127.0.0.1","--port","8767"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for i in range(50):
        try:
            urllib.request.urlopen("http://127.0.0.1:8767/health",timeout=1);break
        except Exception:time.sleep(.25)
    else:raise RuntimeError("Server failed to start")
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=os.getenv("CHROMIUM_PATH") or None,args=["--disable-dev-shm-usage"])
        for w,h,name in [(1440,1000,"desktop"),(390,844,"mobile")]:
            page=browser.new_page(viewport={"width":w,"height":h},device_scale_factor=1,accept_downloads=True,color_scheme="light");errors=[]
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto("http://127.0.0.1:8767/",wait_until="networkidle")
            page.wait_for_selector("#grid i")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            page.screenshot(path=f"overview-{name}.png",full_page=True)
            page.get_by_role("tab",name="Review queue").click()
            page.get_by_role("button",name="Use 80 historical shipments").click()
            expect(page.locator('#fileStatus')).to_contain_text('ready to analyze')
            with page.expect_response(lambda r:r.url.endswith("/api/queue") and r.request.method=="POST") as resp:
                page.get_by_role("button",name="Score and allocate").click()
            data=resp.value.json();assert resp.value.ok,data;assert data["total"]==80 and data["selected"]==28 and data["strategy"]=="adaptive" and data["selected_method"] in ["rule","model"]
            page.wait_for_selector("#queueTable tbody tr");assert page.locator("#queueTable tbody tr").count()==80
            page.locator("#queueFilter").select_option("selected")
            assert page.locator("#queueTable tbody tr").count()==28
            with page.expect_download() as event:page.get_by_role("button",name="Export ranked CSV").click()
            downloaded=list(csv.DictReader(open(event.value.path())))
            assert len(downloaded)==80 and sum(r["selected"].lower()=="true" for r in downloaded)==28
            page.wait_for_selector("#healthPanel:not(.hide)")
            assert page.locator("#driftRows .feature-row").count()==8
            with page.expect_download() as audit_event:page.get_by_role("button",name="Export audit JSON").click()
            audit=json.load(open(audit_event.value.path()))
            assert audit["input_sha256"]==data["audit"]["input_sha256"] and audit["selected_method"]==data["selected_method"]
            page.screenshot(path=f"queue-{name}.png",full_page=True)
            page.get_by_role("tab",name="Predict").click()
            with page.expect_response(lambda r:r.url.endswith("/api/predict") and r.request.method=="POST") as resp:
                page.get_by_role("button",name="Run prediction").click()
            assert resp.value.ok,resp.value.text()
            expect(page.locator('#scoreValue')).to_contain_text('%')
            assert page.locator("#scoreValue").inner_text()==f"{resp.value.json()['risk']*100:.1f}%"
            page.screenshot(path=f"score-{name}.png",full_page=True)
            page.get_by_role("tab",name="Model lab").click();page.wait_for_selector("#modelRows tr");assert page.locator("#modelRows tr").count()==4
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            page.get_by_role("tab",name="Train",exact=True).click()
            page.get_by_role("button",name="Use 2,400 historical orders").click()
            expect(page.locator('#trainFileStatus')).to_contain_text('ready to train')
            with page.expect_response(lambda r:r.url.endswith("/api/custom/train") and r.request.method=="POST") as train_response:
                page.get_by_role("button",name="Train models").click()
            trained=train_response.value.json();assert train_response.value.ok,trained
            page.wait_for_selector("#trainingResults:not(.hide)")
            assert page.locator("#customModels tr").count()==3
            page.get_by_role("button",name="Predict with new model").click()
            expect(page.locator('#customValue')).to_contain_text('%')
            assert "Browser inference" in page.locator("#customDetail").inner_text()
            assert page.evaluate("tPrediction.model_sha256")==trained["model_sha256"]
            with page.expect_download() as model_event:page.get_by_role("button",name="Download trained model").click()
            import hashlib
            assert hashlib.sha256(open(model_event.value.path(),"rb").read()).hexdigest()==trained["model_sha256"]
            with page.expect_download() as report_event:page.get_by_role("button",name="Export training report").click()
            assert json.load(open(report_event.value.path()))["model_sha256"]==trained["model_sha256"]
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1")
            page.screenshot(path=f"training-{name}.png",full_page=True)
            assert not errors,errors
            print(name,"passed: 80 scored, 28 allocated, CSV exported, adaptive policy, drift, audit export, real prediction, model lab, custom train/predict/artifact",flush=True)
            page.close()
        browser.close()
finally:
    server.terminate();server.wait(timeout=10)
