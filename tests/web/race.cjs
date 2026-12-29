// Optional. All endpoints mocked in an offline browser, including DRES.
"use strict";
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const {fixture, summary, sleep} = require("./competition.cjs");
const press = (p,k) => p.keyboard.press(k);
const racing = p => p.evaluate(()=>document.body.classList.contains("racing"));
const waitForText = (p,selector,part) => p.waitForFunction(([s,t])=>document.querySelector(s)?.textContent.includes(t),[selector,part]);
const dir = process.env.T36_SNAPSHOTS;

async function service({p,route,request,hits,delays}) {
  if (p === "/v1/dres/state") {
    await route.fulfill({json:{connected:true,profile:"vbs2027",log_queries:true,log_results:true}});
    return true;
  }
  if (p!=="/v1/search" || request.postDataJSON().query==="fail") return false;
  const {query,refinement} = request.postDataJSON();
  const rows = query==="sea" || refinement==="back" ? hits.slice().reverse() : hits.slice();
  if (query==="red fox") {
    rows[1]={...hits[0],batch_id:"vbs-mvk2"};
    rows[2]={...hits[0],source_frame_idx:101,timestamp_ms:hits[0].timestamp_ms+1};
  }
  await sleep(delays.search);
  await route.fulfill({json:{hits:rows}, headers:query==="sea" ? {} :
    {"Server-Timing":"total;dur=60.45, qdrant;dur=22.34, graph_topic;dur=15, layout;dur=99999, untrusted;dur=98"}});
  return true;
}
async function geometry(p) {
  return p.evaluate(() => {
    const b=document.querySelector("#grid").getBoundingClientRect();
    const boxes=[...document.querySelectorAll(".result-tile .thumb")].map(n=>n.getBoundingClientRect());
    const visible=boxes.filter(r=>r.top>=b.top && r.bottom<=b.bottom && r.left>=b.left && r.right<=b.right);
    return {visible:visible.length,width:Math.floor(boxes[0].width),overflow:document.documentElement.scrollWidth>innerWidth+1};
  });
}
async function keyboard(browser) {
  const {page:p,search,close}=await fixture(browser);
  assert.equal(await p.locator("#race").count(),0);
  await press(p,"m");
  assert(await racing(p));
  assert.equal(await p.innerText("#toast"),"Race mode on");
  await press(p,"m");
  assert(!await racing(p));
  for (const id of ["#stage1","#stage2","#chat-input"]) {
    await p.press(id,"m");
    assert.equal(await p.inputValue(id),"m");
    assert(!await racing(p));
    await p.fill(id,"");
  }
  await p.evaluate(()=>{
    const editable=document.createElement("div");
    editable.contentEditable="true";
    document.body.append(editable);
    editable.focus();
    editable.dispatchEvent(new KeyboardEvent("keydown",{key:"m",bubbles:true}));
    editable.remove();
  });
  assert(!await racing(p));
  await search();
  await p.click("#frame-keys");
  assert.match(await p.innerText("#keys-dialog"),/Toggle Race mode/);
  await press(p,"m");
  assert(!await racing(p));
  await press(p,"Escape");
  const card=p.locator("#grid .card").first();
  await card.focus();
  for (const flag of ["repeat","isComposing","ctrlKey","metaKey","altKey","shiftKey"]) {
    await card.dispatchEvent("keydown",{key:"m",code:"KeyM",[flag]:true});
    assert(!await racing(p),flag);
  }
  await card.dispatchEvent("keydown",{key:"Unidentified",code:"KeyM"});
  assert(await racing(p));
  await press(p,"m");
  assert(!await racing(p));
  await close();
}
async function layout(browser) {
  for (const [w,h] of [[390,844],[1024,768],[1366,768],[1920,1080]]) {
    const {page:p,search,close}=await fixture(browser,w,h);
    await search();
    const normal=await geometry(p);
    await press(p,"m");
    assert(await racing(p));
    const race=await geometry(p);
    console.log(JSON.stringify({w,h,normal,race}));
    if (w>=1101) assert(race.visible>normal.visible);
    assert(!race.overflow && race.width>=150);
    if(dir && w===1366) await p.screenshot({path:dir+"/race.png"});
    await p.locator("#grid .card").first().click();
    await p.waitForSelector("#inspector .strip .current");
    assert(await p.isVisible("#detail-pane"));
    if(w>=1101) {
      await press(p,"Escape");
      assert(!await p.isVisible("#detail-pane"));
      await p.click("#show-details");
      assert(await p.isVisible("#chat-form"));
      await p.click("#close-details");
    }
    await press(p,"m");
    assert(!await racing(p));
    assert(await p.isVisible("#detail-pane"));
    await close();
  }
}
async function switching(browser) {
  const {page:p,count,search,close,delays}=await fixture(browser,1366,768,service);
  const rank1=()=>p.locator("#grid .card").first().getAttribute("data-key");
  const val=id=>p.locator("#"+id).inputValue();
  await search();
  await p.click("#latency");
  await waitForText(p,"#timing-list","decoded");
  const text=await p.textContent("#timing-list");
  assert(text.includes("Qdrant22.3") && text.includes("Topic graph15.0") && !text.includes("99999"));
  await press(p,"Escape");
  await p.locator("#grid .card").first().focus();
  await press(p,"b");
  assert(await p.locator("#stage2").evaluate(n=>n===document.activeElement));
  await p.fill("#stage2","back");
  await search();
  const second=await rank1();
  await p.click("#undo"); assert.notEqual(await rank1(),second);
  await p.click("#redo"); assert.equal(await rank1(),second);
  await p.click("#swap"); assert.equal(await val("stage2"),"");
  await p.click("#swap"); assert.equal(await val("stage2"),"back");
  assert.equal(count("search"),2);
  await p.click("#release");
  await p.click("#hold");
  await p.selectOption("#dataset","lhe");
  await p.fill("#stage2","");
  await search("sea");
  await p.click("#latency"); assert(!(await p.textContent("#timing-list")).includes("Qdrant"));
  await press(p,"Escape");
  await p.click("#swap");
  assert.equal(await val("dataset"),"all"); assert.equal(await val("stage1"),"diver");
  await p.click("#swap");
  assert.equal(await val("dataset"),"lhe"); assert.equal(await val("stage1"),"sea");
  assert.equal(count("search"),3);
  delays.search=300;
  await p.fill("#stage1","late");
  await p.press("#stage1","Control+Enter");
  await p.waitForSelector("#progress");
  await p.click("#swap");
  await sleep(380);
  assert.equal(await val("stage1"),"diver");
  assert.equal(await rank1(),second);
  delays.search=0;
  await p.fill("#stage1","fail");
  await p.click("#search-button");
  await p.waitForSelector("#empty");
  assert(!await p.isVisible("#latency"));
  await p.click("#swap"); assert.equal(await val("stage1"),"sea");
  await p.locator("#grid .card").first().focus();
  await press(p,"r");
  assert(await p.locator("#stage2").evaluate(n=>n===document.activeElement));
  await close();
}
async function intents(browser) {
  const {page:p,search,close,count,delays,events}=await fixture(browser);
  await search();
  const focus=i=>p.locator("#grid .card").nth(i).focus();
  await focus(2); await sleep(275);
  assert.equal(count("adjacent"),0);
  await press(p,"m");
  delays.evidence=25;
  await p.evaluate(()=>Object.defineProperty(navigator,"connection",{configurable:true,value:{saveData:true}}));
  await focus(1); await sleep(240);
  assert.equal(count("adjacent"),0);
  await p.evaluate(()=>{delete navigator.connection;});
  await p.evaluate(()=>{
    for(const n of document.querySelectorAll(".result-tile .card")) n.focus();
    document.querySelector("#stage2").focus();
  });
  await sleep(230);
  assert.equal(count("adjacent"),0);
  for(const i of [2,4,6,8]) {await focus(i);await sleep(370);}
  assert.equal(count("evidence"),3);
  assert.equal(count("adjacent"),3);
  await press(p,"m"); await press(p,"m");
  await focus(9); await sleep(250);
  assert.equal(count("adjacent"),3);
  assert.equal(count("inject"),0);
  assert.equal(count("detail-image"),0);
  assert(events.filter(s=>s.includes("/17412/") && s.endsWith("/image")).length<=3);
  await focus(2); await press(p,"Enter");
  await waitForText(p,"#inspector .extra","Speech 102");
  assert.equal(count("evidence"),3);
  await p.click("#close-details");
  await p.fill("#stage1","fresh");
  await p.click("#search-button");
  await p.waitForSelector("#progress",{state:"hidden"});
  delays.reject=true;
  await focus(11); await sleep(360);
  assert.equal(count("evidence"),4);
  await press(p,"Enter"); await waitForText(p,"#inspector .extra","Speech 111");
  assert.equal(count("evidence"),5);
  await focus(12); await p.selectOption("#dataset","mvk");
  await sleep(280);
  assert.equal(count("evidence"),5);
  await close();
}
async function practice(browser) {
  const {page:p,search,close,events,delays}=await fixture(browser,1366,768,service);
  await p.locator(".foot-buttons").evaluate(el => el.removeAttribute("data-dres-only"));
  await search();
  await press(p,"Space");
  await p.click("#practice");
  const file=tasks=>p.setInputFiles("#practice-file",{name:"deck.json",mimeType:"application/json",
    buffer:Buffer.from(JSON.stringify({version:1,tasks}))});
  const task={id:"q1",batch_id:"vbs-v3c",video_id:"17410",query:"red fox",start_ms:100000,end_ms:100000};
  for(const bad of [{...task,start_ms:120000},{...task,batch_id:"unknown"},task]) {
    await file([task,bad]); await p.waitForSelector("#practice-start:disabled");
    await p.waitForFunction(()=>document.getElementById("practice-status").textContent.length>0);
  }
  await file([task,{...task,id:"q2"},{...task,id:"q3"}]);
  await p.waitForSelector("#practice-start:enabled");
  await p.clock.install();
  const marker=events.length;
  await p.click("#practice-start");
  await p.waitForSelector("#grid .card");
  assert.equal(await p.inputValue("#stage1"),task.query);
  assert(!await p.isVisible("#recent-searches"));
  assert.equal(await p.locator("#recent-searches option").count(),2);
  assert(await p.isDisabled("#dres-open"));
  assert(await p.isDisabled("#selection-open"));
  assert(await p.isDisabled("#chat-input"));
  assert.equal(await p.locator("#grid .card.pinned").count(),0);
  await p.locator("#grid .card").nth(1).focus();
  await press(p,"m");
  assert(!await racing(p));
  await press(p,"d"); assert(!await p.isVisible("#submit-dialog"));
  await press(p,"Space"); await waitForText(p,"#round-feedback","missed");
  await press(p,"ArrowRight"); await press(p,"Space"); await waitForText(p,"#round-feedback","2 missed");
  await press(p,"ArrowLeft"); await press(p,"ArrowLeft"); await press(p,"Space");
  await waitForText(p,"#round-feedback","Correct");
  assert(!await p.isVisible("#toast"));
  if(dir) await p.screenshot({path:dir+"/practice.png"});
  await p.click("#round-next");
  await p.waitForSelector("#grid .card");
  await p.clock.fastForward(31000);
  await waitForText(p,"#round-feedback","Time up");
  await p.locator("#grid .quick-pin").first().click();
  await waitForText(p,"#round-feedback","Time up");
  delays.search=300;
  await p.click("#round-next");
  await p.waitForSelector("#progress");
  await p.click("#round-stop");
  await waitForText(p,"#practice-summary","1/3 correct");
  await sleep(350);
  assert(!await p.isVisible("#grid"));
  assert((await p.textContent("#practice-summary")).includes("3 picks"));
  assert.equal(await p.textContent("#selection-count"),"1");
  assert(await p.isEnabled("#dres-open"));
  assert(await p.isEnabled("#chat-input"));
  assert.equal(events.slice(marker).filter(s=>s.includes("/dres/")).length,0);
  await close();
}
async function comparison(browser) {
  const {page:p,close,events}=await fixture(browser,1366,768,service);
  await p.locator(".foot-buttons").evaluate(el => el.removeAttribute("data-dres-only"));
  const tasks=Array.from({length:5},(_,i)=>({id:"q"+i,query:"find "+i,batch_id:"vbs-v3c",
    video_id:i===2?"00000":"17410",start_ms:100000,end_ms:100000}));
  tasks[3].query="find "+ "some long text ".repeat(50).trim();
  const file=async rows=>{
    await p.setInputFiles("#practice-file",{name:"quiz.json",mimeType:"application/json",
      buffer:Buffer.from(JSON.stringify({version:1,tasks:rows}))});
    await p.waitForSelector("#practice-start:enabled");
  };
  await p.click("#practice");
  await p.selectOption("#practice-layout","normal");
  await file(tasks.slice(0,1));
  await p.click("#practice-start");
  await waitForText(p,"#practice-status","at least two");
  await file([tasks[0],{...tasks[1],query:" FIND   0 "}]);
  await p.click("#practice-start");
  await waitForText(p,"#practice-status","distinct");
  const marker=events.length;
  await file(tasks);
  await p.click("#practice-start");
  const modes=[false,false,true,true,false];
  for (const [i,race] of modes.entries()) {
    await waitForText(p,"#round-index",(i?"":"Warm-up ")+(i+1)+"/5");
    await p.waitForSelector("#grid .card");
    await p.waitForSelector("#progress",{state:"hidden"});
    assert.equal(await racing(p),race);
    assert.equal(await p.inputValue("#stage1"),tasks[i].query);
    assert.equal(await p.locator("#stage1").evaluate(el=>el.scrollTop),0);
    if(i===2) {
      await p.locator("#grid .quick-pin").first().click();
      await waitForText(p,"#round-feedback","missed");
    } else if(i!==3) {
      await p.locator("#grid .quick-pin").first().click();
      await waitForText(p,"#round-feedback","Correct");
    }
    await p.click("#round-next");
  }
  await waitForText(p,"#practice-summary","2 complete pairs");
  const rows=p.locator("#practice-summary tbody tr");
  assert.deepEqual(await rows.nth(0).locator("td").allTextContents().then(a=>a.slice(0,2)),["Normal","2/2"]);
  assert.deepEqual(await rows.nth(1).locator("td").allTextContents().then(a=>a.slice(0,4)),["Race","0/2","—","1"]);
  const download=p.waitForEvent("download");
  await p.click("#practice-save");
  const parts=[];
  for await(const part of await (await download).createReadStream()) parts.push(part);
  const report=JSON.parse(Buffer.concat(parts).toString("utf8"));
  assert.equal(report.layoutPlan,"normal");
  assert.deepEqual(report.results.map(r=>r.race),modes);
  assert.deepEqual(report.results.map(r=>r.pair),[0,1,1,2,2]);
  assert.deepEqual(report.results.map(r=>r.initial_target),[true,true,false,true,true]);
  assert.equal(report.results[3].first_pick_ms,null);
  assert(report.results.every(r=>Number.isInteger(r.first_layout_ms) && r.searches===1));
  assert(!/17410|find |batch_id|start_ms|video_id/.test(JSON.stringify(report)));
  await file(tasks.slice(0,4));
  await p.selectOption("#practice-layout","race");
  await p.click("#practice-start");
  await waitForText(p,"#round-index","Race 1/4");
  await p.click("#round-stop");
  await waitForText(p,"#practice-summary","0 complete pairs");
  assert.equal(await rows.count(),0);
  assert(!await racing(p));
  assert.equal(events.slice(marker).filter(s=>s.includes("/dres/")).length,0);
  await close();
}
async function bench(browser) {
  const {page:p,search,close,delays}=await fixture(browser);
  await search();
  delays.adjacent=145; delays.evidence=120;
  const samples={normal:[],race:[]};
  for(let i=0;i<12;i++) {
    for(const mode of (i%2 ? ["race","normal"]:["normal","race"])) {
      const k=i*2+(mode==="race"?1:0);
      if(await racing(p) !== (mode==="race")) await press(p,"m");
      assert.equal(await racing(p),mode==="race");
      const ms=await p.evaluate(async k=>{
        const card=document.querySelectorAll("#grid .card")[k];
        card.focus();
        await new Promise(r=>setTimeout(r,400));
        const inspector=document.querySelector("#inspector");
        return new Promise((resolve,reject)=>{
          const timer=setTimeout(()=>reject(Error("No adjacent frames")),3500);
          const watch=new MutationObserver(()=>{
            if (!inspector.querySelector(".strip .current")) return;
            watch.disconnect();
            inspector.querySelector(".strip").getBoundingClientRect();
            clearTimeout(timer);
            resolve(Math.round((performance.now()-start)*10)/10);
          });
          watch.observe(inspector,{childList:true,subtree:true});
          const start=performance.now();
          card.click();
        });
      },k);
      if(i) samples[mode].push(ms);
      if(mode==="race") await p.click("#close-details");
      // A separate search resets the three-frame budget in both conditions.
      await p.fill("#stage1","new search "+k);
      await p.click("#search-button");
      await p.waitForSelector("#progress",{state:"hidden"});
    }
  }
  console.log(JSON.stringify({normal:summary(samples.normal),race:summary(samples.race)}));
  await close();
}
async function main(){
  const browser=await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--disable-sync","--disable-component-update","--no-first-run"]});
  try {
    for(const test of [keyboard,layout,switching,intents,practice,comparison,bench]) {
      if(process.argv.length>2 && !process.argv.slice(2).includes(test.name)) continue;
      await test(browser);
      console.log("PASS "+test.name);
    }
  } finally {await browser.close();}
}
main().catch(error=>{console.error(error);process.exitCode=1;});
