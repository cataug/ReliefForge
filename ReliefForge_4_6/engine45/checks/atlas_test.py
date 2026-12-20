"""Optional regression tests for the generated offline HTML. Requires Playwright and Chromium."""

import os, sys, json
from pathlib import Path
from playwright.sync_api import sync_playwright

atlas = Path(sys.argv[1]).resolve()
with sync_playwright() as pw:
    br = pw.chromium.launch(
        headless=True,
        executable_path=os.environ.get("CHROMIUM"),
        args=["--disable-gpu", "--disable-dev-shm-usage"],
    )
    p = br.new_page(viewport=dict(width=1220, height=1000))
    errors = []
    web = []
    p.on("pageerror", lambda e: errors.append(str(e)))
    p.on("request", lambda r: web.append(1) if r.url.startswith(("http://", "https://")) else None)
    p.goto(atlas.as_uri(), wait_until="load")
    p.set_default_timeout(12000)
    if errors:
        raise ValueError(errors)
    p.wait_for_selector("#jump option", state="attached")
    p.screenshot(path="sample45.png", full_page=True)
    p.select_option("#axes", value="GS")
    p.locator("#front circle[data-c]").first.dispatch_event("click")
    if not p.locator("#candidate").input_value():
        raise AssertionError("No click")
    p.select_option("#candidate", index=0)
    p.select_option("#axes", value="FS")
    p.click("#next")
    p.click("#prev")
    counts = []
    for i in range(9):
        p.select_option("#filter", index=i)
        counts.append(p.locator("#jump option").count())
    if counts != [284, 168, 39, 11, 18, 34, 116, 5, 4]:
        raise AssertionError(counts)
    p.select_option("#filter", index=0)
    tested = p.evaluate("""async () => {
  function checkChart(){
    let paths=Array.from($('curve').querySelectorAll('path'));
    if(paths.length!==2)throw Error('Missing graph');
    for(let path of paths){
      let b=path.getBBox();
      if(b.x<64.9||b.x+b.width>735.1||b.y<26.9||b.y+b.height>179.1)throw Error('Curve bounds');
    }
  }
  let n=0,labels=0,m=0,opts=new Set();
  for(let i=0;i<list.length;i++){
    index=i;draw();await $('img').decode();
    if(!$('img').naturalWidth||$('title').textContent!==list[i].id||
      $('chart').innerHTML.includes("NaN")||$('model').hidden===Boolean(list[i].curves)||
      $('stats').innerHTML.includes("undefined")||$('stats').innerHTML.includes("NaN")) throw Error('Invalid '+list[i].id);
    n+=1; labels+=list[i].manual.length;
    if(list[i].curves){
      m+=1;checkChart();
      if(list[i].candidates.length!==54 || $('front').innerHTML.includes("NaN")||$('fo').innerHTML.includes('undefined')) throw Error(list[i].id+' grid');
      for(let cmp of Object.keys(list[i].curves)){
        if(cmp==="moo"||opts.has(cmp))continue;
        selection=cmp; draw();checkChart();opts.add(cmp);
        if($('curve').innerHTML.includes("NaN")||$('coeff').innerHTML.includes("undefined")||$('compare').value!==cmp)throw Error(cmp);
      }
    }
  }
  index=0;
  let candidates=0;
  for(let q of list[0].candidates){
   selection=q.configuration;
   draw();
   if($('front').innerHTML.includes("NaN")||$('curve').innerHTML.includes('NaN')||$('candidate').value!==selection)throw Error('bad candidate');checkChart();
   candidates++;
  }
  selection='bern6_positive'; draw();
  return {n,m,labels,models:1+opts.size,candidates}
 }""")
    p.set_viewport_size(dict(width=390, height=900))
    p.select_option("#filter", index=1)
    p.screenshot(path="mobile45.png", full_page=True)
    width = p.evaluate("document.documentElement.scrollWidth")
    if (
        tested != dict(n=284, m=168, labels=42, models=44, candidates=54)
        or width > 390
        or errors
        or web
    ):
        raise AssertionError((width, errors, web, tested))
    print(
        json.dumps(
            dict(
                status="PASS",
                browser=br.version,
                groups=counts,
                errors=errors,
                network_requests=len(web),
                mobile_width=width,
                **tested,
            ),
            indent=2,
        )
    )
    br.close()
