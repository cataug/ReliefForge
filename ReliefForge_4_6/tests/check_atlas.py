"""Optional smoke test. Requires Playwright and a local chromium executable. No network."""
import shutil,sys
from pathlib import Path
from playwright.sync_api import sync_playwright
errors=[]
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path=shutil.which("chromium"),headless=True,args=["--no-sandbox"])
    page=browser.new_page(viewport={"width":1360,"height":920})
    page.on("pageerror",lambda e: errors.append(str(e)))
    page.route("https://**/*",lambda route: route.abort())
    page.goto(Path(sys.argv[1]).resolve().as_uri())
    assert page.locator("#id option").count()==284
    page.select_option("#filter","ACCEPT")
    assert page.locator("#grid tr[data-i]").count()==54
    page.locator("#grid tr[data-i]").nth(2).click()
    assert "Просмотр" in page.locator("#legend").text_content()
    page.click("#reset")
    if len(sys.argv)>2:
        page.screenshot(path=sys.argv[2])
    page.select_option("#view","raw")
    assert "Опора" in page.locator("#legend").text_content()
    page.select_option("#filter","")
    ok=page.evaluate("""()=>{
    let n=0; for(let k of Object.keys(d.items)){
       let [id,p]=k.split('|'); $('id').value=id;$('part').value=p;
       for(let mode of (d.items[k].target?['groove','raw']:['raw'])){
         $('view').value=mode; draw();
         if(/NaN|Infinity/.test($('plot').innerHTML)|| !$('plot').querySelector("path")) throw Error(k);
       }
       n++;
    } return n;}""")
    assert ok==852
    page.set_viewport_size({"width":390,"height":844})
    page.select_option("#part","full")
    page.select_option("#filter","human")
    assert page.locator("#id option").count()>0
    assert not errors,errors
    browser.close()
    print("Atlas PASS",ok,"parts incl. refusals. Chromium.")
