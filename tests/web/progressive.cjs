// Offline Chrome. Control chunk boundaries and release the final ranking after a real click.
"use strict";
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {fixture} = require("./competition.cjs");
const request = "/v1/search/progressive";
async function check(browser,width) {
  const {page:p,events,close,count} = await fixture(browser,width,768,async ({p,route})=>{
    if (p!=="/v1/runtime/capabilities") return false;
    await route.fulfill({json:{default_search_batches:["vbs-v3c","vbs-mvk1","vbs-mvk2","vbs-lhe"],
      runtime_contract:{features:["browser.search_clues","browser.progressive_search","browser.query_language"]}}});
    return true;
  });
  await p.waitForSelector("#early-option");
  await p.evaluate(path=>{
    const original = window.fetch;
    const encoder = new TextEncoder();
    const frame = (n,batch="vbs-v3c") => ({video_id:"17757",batch_id:batch,source_frame_idx:n,
      timestamp_ms:n*40,keyframe_ordinal:n+1});
    window.calls=[];
    window.fetch=async (url,options)=>{
      if (url!==path) return original(url,options);
      window.calls.push(JSON.parse(options.body));
      let send;
      const stream = new ReadableStream({start(c) {
        send=record=>{
          const b=encoder.encode(JSON.stringify(record)+"\n");
          c.enqueue(b.slice(0,9));
          c.enqueue(b.slice(9));
        };
        options.signal.addEventListener("abort",()=>c.error(new DOMException("cancelled","AbortError")));
        window.nextPacket=()=>{
          send({type:"preview",batch_id:"vbs-mvk1",hits:[frame(2,"vbs-mvk1")]});
        };
        window.endStream=(action)=>{
          if (action==="error") send({type:"error",status:503,code:"search_failed"});
          else if (action!=="truncated") send({type:"final",timing:"qdrant;dur=120.74",
            result:{hits:[frame(2,"vbs-mvk1"),action==="outside"?frame(3):frame(2)]}});
          c.close();
        };
      }});
      send({type:"preview",batch_id:"vbs-v3c",hits:[frame(2),frame(7)]});
      return new Response(stream,{headers:{"Content-Type":"application/x-ndjson"}});
    };
  },request);
  const first=p.locator("#early-list .card").first();
  const search=async text=>{
    await p.fill("#stage1",text);
    await p.click("#search-button");
    await first.waitFor();
    assert.equal(await p.locator("#early-list .card").count(),2);
    assert(!await p.isVisible("#grid"));
    assert(!await p.isVisible("#inspector"));
    assert(await p.locator("#early-frames").evaluate(n=>n.scrollWidth<=n.clientWidth+1));
  };
  const finish=async kind=>{
    await p.evaluate(kind=>window.endStream(kind),kind);
    await p.waitForSelector("#progress",{state:"hidden"});
  };
  await search("boat");
  await first.click();
  await p.waitForSelector("#early-picked img");
  const choice=await p.getAttribute("#early-picked img","src");
  await p.evaluate(()=>window.nextPacket());
  assert.equal(await p.getAttribute("#early-picked img","src"),choice);
  assert(!await p.isVisible("#recent-searches"));
  // The task bar only reads /state and /task. Previews must never submit or log.
  assert(!events.some(x=>x.includes("/dres/") && !/\/(state|task)$/.test(x)));
  await finish("match");
  assert.match(await p.textContent("#early-status"),/match #2/);
  assert.equal(await p.getAttribute("#early-picked img","src"),choice);
  assert(await p.locator("#grid").evaluate(grid=>grid.inert));
  await p.click("#early-done");
  assert(!await p.isVisible("#early-frames"));
  assert.equal(await p.getAttribute("#inspector .photo img","src"),choice);
  assert.equal(await p.locator("#grid .card.selected").count(),1);
  assert.equal(await p.locator("#grid .card.selected").getAttribute("data-index"),"1");
  assert.equal(await p.locator("#recent-searches option").count(),3);
  await search("street");
  await first.click();
  await p.click("#early-back");
  assert(await first.isVisible());
  await first.click();
  await finish("outside");
  assert.match(await p.textContent("#early-status"),/outside final/);
  await p.click("#early-done");
  assert(!await p.isVisible("#inspector"));
  assert(!await p.locator("#grid").evaluate(grid=>grid.inert));
  await search("third");
  await finish("match");
  assert(!await p.isVisible("#early-frames"));
  assert.equal(await p.locator("#grid .card").count(),2);
  await search("delayed");
  await p.selectOption("#dataset","v3c");
  assert(!await p.isVisible("#early-frames"));
  assert(!await p.isVisible("#grid"));
  for (const name of ["error","truncated"]) {
    await search(name);
    await first.click();
    await finish(name);
    assert(await p.isVisible("#empty"));
    assert(!await p.isVisible("#early-frames"));
    assert(!await p.isVisible("#grid"));
    assert.match(await p.textContent("#empty"),/retry/);
  }
  assert.equal(count("search"),0);
  assert.equal(await p.evaluate(()=>window.calls.length),6);
  await p.uncheck("#early-enabled");
  await p.fill("#stage1","regular");
  await p.click("#search-button");
  await p.waitForSelector("#grid .card");
  assert.equal(count("search"),1);
  await p.check("#early-enabled");
  await p.fill("#stage1","before >> after");
  await p.click("#search-button");
  await p.waitForSelector("#grid .sequence");
  assert(events.includes("/v1/trake/search"));
  assert.equal(await p.evaluate(()=>window.calls.length),6);
  await close();
  console.log("PASS early frames, partial chunks, selection, errors and scope at "+width);
}
(async()=>{
  const browser=await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--disable-sync","--disable-component-update","--no-first-run"]});
  try {for(const w of [1366,390]) await check(browser,w);}
  finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
