// Optional offline Chrome test. Intercept every request, including DRES and all image URLs.
// node tests/web/competition.cjs [--baseline snapshot-directory] [--measure]
"use strict";
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const path = require("node:path");
const argv = process.argv.slice(2);
const baseline = argv.includes("--baseline");
const root = baseline ? argv[argv.indexOf("--baseline") + 1] : "app/web";
const base = "http://127.0.0.1:8181";
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const svg = '<svg xmlns="http://www.w3.org/2000/svg" width="384" height="216"><rect width="384" height="216" fill="#36695f"/><circle cx="178" cy="95" r="48" fill="#71aaa0"/></svg>';
const hits = Array.from({length: 50}, (_, i) => ({
  batch_id: i === 1 ? "vbs-mvk2" : "vbs-v3c",
  video_id: String(17410 + (i === 1 ? 0 : i)), source_frame_idx: 100 + i,
  timestamp_ms: (100 + i) * 1000, keyframe_ordinal: i+1, rank:i+1,
  conventional_rank:i+1, sources:["visual"],
}));
function summary(a) {
  const x = a.slice().sort((a,b) => a-b);
  const p = f => Math.round(10*x[Math.ceil(x.length*f)-1])/10;
  return {n:x.length,p50:p(.5),p95:p(.95),ms:a};
}
async function fixture(browser, width = 1440, height = 900, customize = null) {
  const page = await browser.newPage({offline:true,serviceWorkers:"block",viewport:{width,height}});
  page.setDefaultTimeout(6500);
  const errors = [], events = [], previews = [];
  const delays = {adjacent:10,evidence:225,search:0};
  const count = part => events.filter(p => p.endsWith("/"+part)).length;
  page.on("pageerror",e=>errors.push(e.message));
  await page.route("**/*", async route => {
    const request = route.request(), u = new URL(request.url()), p = u.pathname;
    const json = value => route.fulfill({json:value});
    events.push(p);
    if (u.origin !== base || p.endsWith("/submit")) {
      errors.push("Forbidden "+p);
      return route.abort();
    }
    if (customize && await customize({p, route, request, hits, delays})) return;
    if (p==="/") return route.fulfill({path:path.join(root,"index.html")});
    if (/^\/assets\/[\w.-]+$/.test(p)) return route.fulfill({path:path.join(root,path.basename(p))});
    if (p==="/v1/runtime/capabilities") return json({
      default_search_batches:["vbs-v3c","vbs-mvk2","vbs-lhe"],qa:{video_review:true},
      runtime_contract:{features:[]}
    });
    if (p==="/v1/dres/state") return json({connected:true,profile:"vbs2027",evaluation_id:"offline",
      evaluations:[{id:"offline",name:"Local"}],username:"tester",server_url:base});
    if (p==="/v1/dres/preview") {
      previews.push(request.postDataJSON());
      return json({body:previews.at(-1),summary:"Preview only"});
    }
    if (p==="/v1/search") {
      await sleep(delays.search);
      if (request.postDataJSON().query==="fail") return route.fulfill({status:503,json:{detail:"offline"}});
      return json({hits:request.postDataJSON().query==="empty"?[]:hits});
    }
    if (p==="/v1/trake/search") return json({results:[{...hits[0],stage_matches:[hits[0],hits[2]]}]});
    if (p==="/v1/qa/inject") return json({search_id:"test",candidates:[{candidate_id:"t"}]});
    if (/\/(image|detail-image)$/.test(p)) return route.fulfill({contentType:"image/svg+xml",body:svg});
    if (p.startsWith("/v1/frames/")) {
      const [, , ,batch_id,video_id,id,kind] = p.split("/");
      const frame = n => ({batch_id,video_id,source_frame_idx:n,keyframe_ordinal:n-99,timestamp_ms:n*1000});
      if (kind==="adjacent") {
        await sleep(delays.adjacent);
        return json({frames:Array.from({length:9},(_,j)=>frame(Number(id)+j-4))});
      }
      if (kind==="evidence") {
        await sleep(delays.evidence);
        if (delays.reject) {
          delays.reject=false;
          return route.fulfill({status:503,json:{detail:"retry"}});
        }
        return json({anchor:frame(+id),segments:[{kind:"asr",start_ms:id*1000,end_ms:(+id+1)*1000,text:"Speech "+id}]});
      }
    }
    return json({});
  });
  await page.goto(base);
  const search=async (query="diver")=>{
    await page.fill("#stage1",query);
    await page.press("#stage1","Control+Enter");
    await page.waitForSelector("#grid .card");
    await page.waitForSelector("#progress",{state:"hidden"});
  };
  const close=async()=>{
    assert.equal(count("submit"),0);
    assert.deepEqual(errors,[]);
    await page.close();
  };
  return {page,search,close,count,previews,delays,events};
}

async function measure(browser) {
  const {page, search, close, count, delays} = await fixture(browser);
  await search();
  const results = {};
  for (const lag of [225, 0]) {
    delays.evidence=lag;
    const samples=[];
    for (let i=0;i<21;i++) {
      const k=i+(lag===0?21:0);
      const ms=await page.evaluate(({k})=>new Promise((resolve,reject)=>{
        const box=document.querySelector("#inspector");
        const deadline=setTimeout(()=>reject(new Error("No neighbors")),4000);
        const watch=new MutationObserver(()=>{
          if (box.querySelector(".strip button.current")) {
            watch.disconnect();
            // Measure DOM availability and layout; no image decode or user reaction.
            box.querySelector(".strip").getBoundingClientRect();
            clearTimeout(deadline);
            resolve(Math.round((performance.now()-start)*10)/10);
          }
        });
        watch.observe(box,{childList:true,subtree:true});
        const start=performance.now();
        document.querySelectorAll("#grid .card")[k].click();
      }), {k});
      if(i) samples.push(ms);
      await page.waitForFunction(id=>document.querySelector("#inspector .extra")?.textContent.endsWith("Speech "+id),k+100);
    }
    results["evidence_"+lag]=summary(samples);
  }
  const first=count("evidence"), adjacent=count("adjacent");
  await page.evaluate(()=>{const card=document.querySelectorAll("#grid .card")[45]; card.click(); card.click(); card.click();});
  await page.waitForFunction(()=>document.querySelector("#inspector .extra")?.textContent.includes("Speech 145"));
  results.repeat={evidence:count("evidence")-first,adjacent:count("adjacent")-adjacent};
  const task=await fixture(browser);
  await task.search();
  const before=["inject","adjacent","evidence"].map(task.count);
  let actions=0;
  for(const k of [0,1,2]) {
    if (baseline) {
      await task.page.locator("#grid .card").nth(k).click();
      await task.page.locator("#inspector .actions button").first().click();
      actions+=2;
    } else {
      await task.page.locator("#grid .quick-pin").nth(k).click();
      actions++;
    }
  }
  await sleep(300);
  assert.equal(await task.page.textContent("#selection-count"),"3");
  results.shortlist={actions,requests:["inject","adjacent","evidence"].map((p,i)=>task.count(p)-before[i])};
  await task.close();
  await close();
  console.log(JSON.stringify({baseline,results}));
}

async function exercise(browser) {
  const {page, search, close, count, delays, previews} = await fixture(browser);
  assert(await page.isHidden("#practice"));
  assert(await page.isHidden("#selection-open"));
  assert(await page.isVisible("#dres-open"));
  const press = key=>page.keyboard.press(key);
  const active = ()=>page.evaluate(()=>document.activeElement.dataset.index ?? document.activeElement.id);
  const pinCount = ()=>page.textContent("#selection-count");
  const card = k=>page.locator("#grid .card").nth(k);
  const pin = k=>page.locator("#grid .quick-pin").nth(k);
  const waitText = (selector, part)=>page.waitForFunction(([s,p])=>document.querySelector(s)?.textContent.includes(p),[selector,part]);
  await search();
  assert.equal(await active(),"0");
  assert.equal(await page.locator('.result-tile .card[tabindex="0"]').count(),1);
  await press("ArrowLeft"); assert.equal(await active(),"0");
  const columns = await page.locator("#grid").evaluate(g=>getComputedStyle(g).gridTemplateColumns.split(" ").length);
  await press("ArrowDown"); assert.equal(await active(),String(columns));
  await press("ArrowUp"); await press("ArrowRight"); assert.equal(await active(),"1");
  await press("Space");
  assert.equal(await pinCount(),"1");
  assert.equal(await pin(1).getAttribute("aria-pressed"),"true");
  assert.equal(await pin(0).getAttribute("aria-pressed"),"false");
  assert.equal(count("inject"),0);
  await card(1).dispatchEvent("keydown",{key:" ",repeat:true});
  await card(1).dispatchEvent("keydown",{key:"d",isComposing:true});
  assert.equal(await pinCount(),"1"); assert.equal(previews.length,0);
  await press("d"); await page.waitForSelector("#submit-confirm:enabled");
  assert.equal(previews.length,1);
  assert.deepEqual(previews[0].frame,{batch_id:"vbs-mvk2",video_id:"17410",source_frame_idx:101,keyframe_ordinal:2});
  assert.equal(previews[0].task,"kis");
  await press("d"); await press("Control+Enter");
  assert.equal(previews.length,1);
  assert.equal(count("search"),1);
  await press("Escape");
  await press("3");
  assert.equal(await active(),"2");
  await waitText("#inspector h2","17412");
  await press("Space");
  assert.equal(await page.textContent("#inspector .kis-pin"),"Selected ✓");
  await pin(2).click();
  assert.equal(await page.textContent("#inspector .kis-pin"),"Select");
  await card(2).focus(); await press("z");
  await waitText("#viewer-caption","17412");
  await press("ArrowRight"); await waitText("#viewer-caption","17413");
  await page.click("#viewer-pin");
  assert.equal(await pin(3).getAttribute("aria-pressed"),"true");
  await press("ArrowLeft");
  assert.equal(await page.textContent("#viewer-pin"),"Select");
  await press("ArrowRight");
  assert.equal(await page.textContent("#viewer-pin"),"Selected ✓");
  await page.click("#viewer-pin");
  await press("d"); assert.equal(previews.length,1);
  await page.click("#viewer-open"); await waitText("#inspector h2","17413");
  assert.equal(await active(),"3");
  await press("v"); await page.waitForSelector("#video-review[open]");
  await press("Escape");
  await card(3).focus(); await press("/");
  assert.equal(await active(),"stage1");
  await page.keyboard.type("123 dvz /");
  assert.equal(await page.inputValue("#stage1"),"123 dvz /");
  assert.equal(previews.length,1);
  assert.equal(await pinCount(),"1");
  assert(await page.isHidden("#selection-open"), "bookmarking should keep the compact footer");
  await page.locator(".foot-buttons").evaluate(el => el.removeAttribute("data-dres-only"));
  await page.click("#selection-open"); await page.click('#selected-items button[aria-label="Remove"]');
  await press("Escape"); assert.equal(await pinCount(),"0");
  assert.equal(await pin(1).getAttribute("aria-pressed"),"false");
  await page.click("#frame-keys"); await page.waitForSelector("#keys-dialog[open]");
  await press("Escape");
  delays.search=240;
  await page.fill("#stage1","diver");
  await page.press("#stage1","Control+Enter");
  await page.keyboard.type(" refinements");
  await page.waitForSelector("#progress",{state:"hidden"});
  assert.equal(await active(),"stage1");
  assert.equal(await page.inputValue("#stage1"),"diver refinements");
  delays.search=0;
  await page.press("#stage1","Control+Enter");
  await page.waitForSelector("#progress",{state:"hidden"});
  await press("Enter"); await waitText("#inspector h2","17410");
  await waitText("#inspector .extra","Speech 100");
  delays.evidence=0; delays.adjacent=250;
  await card(10).click();
  await waitText("#inspector .extra","Speech 110");
  assert.equal(await page.locator("#inspector .strip button").count(),0);
  await card(11).click();
  await waitText("#inspector .extra","Speech 111");
  await page.waitForSelector("#inspector .strip button.current");
  assert.equal(await page.locator("#inspector .strip button.current").textContent(),"1:51");
  delays.adjacent=0; delays.evidence=300;
  await card(12).click(); await page.waitForSelector("#inspector .strip button.current");
  assert.equal(await page.textContent("#inspector .extra"),"");
  delays.evidence=0;
  await card(13).click(); await waitText("#inspector .extra","Speech 113");
  await sleep(350); assert.match(await page.textContent("#inspector .extra"),/Speech 113/);
  delays.reject=true;
  await card(14).click(); await page.waitForSelector("#inspector .strip button.current");
  await sleep(80);
  await card(14).click(); await waitText("#inspector .extra","Speech 114");
  await card(49).focus(); await press("ArrowRight"); assert.equal(await active(),"49");
  await page.fill("#stage1","fail"); await page.press("#stage1","Control+Enter");
  await page.waitForSelector("#progress",{state:"hidden"});
  assert.equal(await page.isVisible("#inspector"),false);
  assert.equal(await page.isVisible("#frame-keys"),false);
  await search();
  await page.click('[data-view="videos"]');
  assert.equal(await page.locator(".quick-pin").count(),0);
  assert.equal(await page.isVisible("#frame-keys"),false);
  await page.locator(".video-group .card").first().focus();
  await press("d"); assert.equal(previews.length,1);
  await page.fill("#stage1","a >> b"); await page.press("#stage1","Control+Enter");
  await page.waitForSelector("#grid .sequence");
  assert.equal(await page.locator(".quick-pin").count(),0);
  await page.selectOption("#dataset","lhe");
  assert.equal(await page.isVisible("#frame-keys"),false);
  assert.equal(await page.isVisible("#inspector"),false);
  await close();

  for(const width of [390,1024,1366,1920]){
    const view=await fixture(browser,width,width>1200?800:900);
    await view.search();
    const ok=await view.page.evaluate(()=>{
      const tile=document.querySelector(".result-tile");
      const [a,b]=[".thumb",".quick-pin"].map(s=>tile.querySelector(s).getBoundingClientRect());
      return b.left>=a.left && b.right<=a.right && b.bottom<=a.bottom &&
        a.width>140 && a.height>=78 && document.documentElement.scrollWidth<=innerWidth+1;
    });
    assert(ok,"Frame layout at "+width);
    await view.page.click("#frame-keys");
    assert(await view.page.locator("#keys-dialog").evaluate(n=>n.scrollWidth<=n.clientWidth));
    await view.close();
  }
  console.log("PASS shortcuts, independent loading, failures, stale responses, setup, four widths and no DRES submissions");
}

async function main() {
  const browser=await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--disable-sync","--disable-component-update","--no-first-run"]});
  try {
    if(argv.includes("--measure")) await measure(browser);
    if(!baseline && !argv.includes("--timings-only")) await exercise(browser);
  } finally {await browser.close();}
}
module.exports = {fixture, summary, sleep};
if (require.main === module) main().catch(e=>{console.error(e);process.exitCode=1;});
