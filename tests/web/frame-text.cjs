// Offline Chrome regression. Intercept all requests, including images, via the competition fixture.
"use strict";
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {fixture, sleep} = require("./competition.cjs");
const batches = ["vbs-v3c","vbs-mvk1","vbs-mvk2","vbs-lhe"];
const unsafe = "<img src=/should-never-be-requested> & text";
require("../../app/web/search-clues.js");
const parse = SearchClues.parse;
for (const query of ["don't turn", "men’s shoes", "the kids' toys", "a 6'2\" man", "a >> b"]) {
  assert.deepEqual(parse(query),{first:query,second:"",body:null});
}
assert.equal(parse(String.raw`a \"sign\" \[sale\]`).first, 'a "sign" [sale]');
assert.deepEqual(parse("chef “EXIT” 'don't go' ‘we’re here’", '"door" blue pan').body,
  {scene:"chef. blue pan",ocr:["EXIT","door"],asr:["don't go","we’re here"],caption:[]});
assert.deepEqual(parse("dark water [whale shark] [blue]").body,
  {scene:"dark water",ocr:[],asr:[],caption:["whale shark","blue"]});
assert.equal(parse('"NEWS", \'open mic\'').body.scene,"");
assert.deepEqual(parse("a man [dark suit]", '"NEWS" \'testing mode\'', {frameCaptions:true}).body,
  {scene:"a man",ocr:["NEWS"],asr:["testing mode"],caption:["dark suit"]});
assert.equal(SearchClues.unmark('woman “NEWS” \'don\'t go\''),"woman NEWS don't go");
for (const bad of ['"stop',"''","'open","[]","exit]","[cat] 'dog'",'a >> b "c"',
  '"a" "b" "c" "d" "e"',"[α]","["+"a".repeat(513)+"]"]) assert.throws(()=>parse(bad));

async function check(browser) {
  const sent = [], scenes = [];
  const {page:p, search, close, count, events} = await fixture(browser,1366,768,
    async ({p, request, route, hits}) => {
      if (p === "/v1/runtime/capabilities") {
        await route.fulfill({json:{default_search_batches:batches,
          runtime_contract:{features:["browser.search_clues","browser.vbs_decomposition","browser.query_language"]}}});
        return true;
      }
      if (p === "/v1/search") scenes.push(request.postDataJSON());
      if (p !== "/v1/search/clues") return false;
      const body = request.postDataJSON();
      sent.push(body);
      const {ocr, asr, caption, scene} = body;
      const source = [ocr.length && "ocr",asr.length && "asr",caption.length && "caption"].filter(Boolean).join("+");
      const query = [...ocr,...asr,...caption][0];
      if (query === "delayed") await sleep(400);
      const batch_id = caption.length ? "vbs-mvk1" : "vbs-v3c";
      if (query === "missing") {
        await route.fulfill({status:503,json:{detail:"frame_text_unavailable"}});
      } else {
        const frame = {...hits[0],batch_id,sources:source.split("+")};
        if (ocr.length || caption.length) frame.frame_text = unsafe;
        if (asr.length) frame.speech = {text:"Open mic night",start_ms:100000,end_ms:105000};
        await route.fulfill({json:{hits:query === "empty" ? [] : [frame],
          frame_text:{source, batch_id, scene:Boolean(scene), candidates:1, videos:5,frames:98,skipped:1}}});
      }
      return true;
    });
  await p.waitForSelector("#dataset-scope");
  const scope = value => p.selectOption("#dataset",value);
  const visible = selector => p.isVisible(selector);
  const note = () => p.textContent("#rank-note");
  await search("first");
  assert.equal(scenes.length,1);
  assert(!await visible("#coverage-toggle"));
  await p.fill("#stage1","");
  await p.keyboard.type('a woman "NEWS"');
  assert.equal(await p.inputValue("#stage1"),'a woman "NEWS"');
  for (const id of ["query-language","split-query","sequence-window"]) assert(!await visible("#"+id));
  await p.keyboard.press("Tab");
  assert(await p.isVisible("#stage2:focus"));
  await p.keyboard.type("'open mic");
  assert(!await visible("#source-hint"));
  await p.keyboard.type("'");
  assert.equal(await p.inputValue("#stage2"),"'open mic'");
  await p.press("#stage2","Control+Enter");
  await p.waitForSelector("#grid .frame-text");
  assert.deepEqual(sent.at(-1),{scene:"a woman",ocr:["NEWS"],asr:["open mic"],caption:[],top_k:50,batch_filters:[]});
  assert(!await visible("#rank-note"));
  await p.click("#coverage-toggle");
  assert(await visible("#rank-note"));
  assert.match(await note(),/OCR sample.*speech.*5 videos.*98 frames.*1 ranked by scene.*1 unverified/);
  assert.deepEqual(await p.locator("#grid .frame-text").allTextContents(),[unsafe,"Open mic night"]);
  await p.click("#grid .card");
  assert.deepEqual(await p.locator("#inspector .frame-text").allTextContents(),[unsafe,"Open mic night"]);
  assert(!events.includes("/should-never-be-requested"));
  await p.fill("#stage2","");
  for (const query of ['"bad','a >> b "test"',"[turtle] 'song'"]) {
    await p.fill("#stage1",query);
    await p.click("#search-button");
    assert(await visible("#source-hint"));
    assert((await p.innerText("#source-hint")).length);
    assert(!await visible("#empty"));
    assert(!await visible("#grid"));
  }
  assert.equal(sent.length,1);
  assert.equal(scenes.length,1);
  await search("'open mic'");
  assert.match(await note(),/indexed speech/);
  await scope("mvk");
  assert(await visible("#source-hint"));
  await p.click("#search-button");
  assert.equal(sent.length,2);
  await p.click("#unmark");
  assert.equal(await p.inputValue("#stage1"),"open mic");
  assert(!await visible("#source-hint"));
  assert(!await visible("#unmark"));
  assert.equal(sent.length,2);
  await search("[fish]");
  assert.deepEqual(sent.at(-1).batch_filters,["vbs-mvk1","vbs-mvk2"]);
  assert.match(await note(),/generated captions/);
  await scope("lhe");
  assert(await visible("#source-hint"));
  await search("another");
  assert(await visible("#split-query"));
  const requests = () => count("search")+count("clues");
  const before = requests();
  await p.selectOption("#recent-searches","1");
  assert.equal(await p.inputValue("#stage1"),"[fish]");
  assert.equal(await p.inputValue("#dataset"),"mvk");
  assert(await visible("#unmark"));
  assert(await visible("#saved-at"));
  assert(!await visible("#latency"));
  assert.match(await note(),/generated captions/);
  assert.equal(requests(),before);
  await p.click("#search-button");
  await p.waitForSelector("#saved-at",{state:"hidden"});
  assert.equal(requests(),before+1);
  await p.click("#grid .card");
  await p.getByText("Similar frames",{exact:true}).click();
  await p.waitForSelector("#progress",{state:"hidden"});
  assert(await visible("#query-language"));
  assert.equal(requests(),before+2);
  assert.equal(scenes.at(-1).refinement,"");
  assert.equal(scenes.at(-1).reference_frame.batch_id,"vbs-mvk1");
  for (const word of ["empty","missing"]) {
    await p.fill("#stage1","["+word+"]");
    await p.click("#search-button");
    await p.waitForSelector("#progress",{state:"hidden"});
    assert(await visible("#empty"));
    if (word==="empty") assert.match(await note(),/98 frames/);
    else assert.match(await p.textContent("#empty"),/missing or unreadable/);
  }
  await p.fill("#stage1","[delayed]");
  const pending = p.waitForRequest("**/v1/search/clues");
  await p.click("#search-button");
  await pending;
  await scope("lhe");
  await sleep(480);
  assert(!await visible("#rank-note"));
  assert(!await visible("#coverage-toggle"));
  assert(!await visible("#grid"));
  for (let i=0;i<9;i++) await search("test"+i);
  assert.equal(await p.locator("#recent-searches option").count(),10);
  await p.selectOption("#recent-searches","clear");
  assert(!await visible("#recent-searches"));
  await close();
  const old=await fixture(browser);
  await old.search('"NEWS"');
  assert.equal(old.count("search"),1);
  assert.equal(old.count("clues"),0);
  assert(!await old.page.isVisible("#unmark"));
  await old.close();
}
async function checkFrameCaptions(browser) {
  const sent = [];
  const generated = "A diver with a camera " + unsafe;
  const engines = {
    "vbs-mvk1":"ClipCap","vbs-mvk2":"SigLIP2 templates","vbs-lhe":"ViT-GPT2","vbs-v3c":"SigLIP2 templates v2",
  };
  const {page:p, search, close, events} = await fixture(browser,1366,768,
    async ({p, request, route, hits}) => {
      if (p === "/v1/runtime/capabilities") {
        await route.fulfill({json:{default_search_batches:batches,
          runtime_contract:{features:["browser.search_clues","browser.frame_captions"]}}});
        return true;
      }
      if (p !== "/v1/search/clues") return false;
      const body = request.postDataJSON();
      sent.push(body);
      const {ocr, asr, caption, scene, batch_filters} = body;
      if (caption[0] === "unavailable" || caption[0] === "wrong") {
        const missing = caption[0] === "unavailable";
        await route.fulfill({status:missing ? 503 : 422,
          json:{detail:missing ? "frame_caption_unavailable" : "frame_text_wrong_collection"}});
        return true;
      }
      const sources = [ocr.length && "ocr", asr.length && "asr", "caption"].filter(Boolean);
      const scope = ocr.length || asr.length ? ["vbs-v3c"] : batch_filters.length ? batch_filters : batches;
      const missing = scope.length === 4 ? ["vbs-lhe"] : [];
      const active = scope.filter(batch=>!missing.includes(batch));
      const coverage = active.map(batch_id=>({batch_id,kind:"caption",videos:3,frames:19,engine:engines[batch_id]}));
      if (ocr.length) coverage.unshift({batch_id:"vbs-v3c",kind:"ocr",videos:2,frames:14,engine:"RapidOCR"});
      const result = active.map((batch_id,i)=>({
        ...hits[i],batch_id,sources,caption_engine:engines[batch_id],caption_text:generated,
        frame_text:ocr.length ? "NEWS" : generated,
        speech:asr.length ? {text:"Testing mode",start_ms:100000,end_ms:105000} : null,
      }));
      await route.fulfill({json:{hits:result,frame_text:{
        source:sources.join("+"),coverage,missing,scene:Boolean(scene),
        candidates:active.length,skipped:0,bounded:Boolean(scene),
      }}});
      return true;
    });
  const scope = value => p.selectOption("#dataset",value);
  const texts = selector => p.locator(selector+" .frame-text").allTextContents();
  const note = () => p.textContent("#rank-note");
  const inspect = async i => p.locator("#grid .card").nth(i).click();
  await p.waitForSelector("#dataset-scope");
  await search("[camera]");
  assert.deepEqual(sent.at(-1).batch_filters,[]);
  const toggle = p.getByRole("button",{name:"Search coverage"});
  assert(!await p.isVisible("#rank-note"));
  await toggle.click();
  assert.equal(await toggle.getAttribute("aria-expanded"),"true");
  assert.match(await p.innerText("#rank-note"),/No captions indexed for LHE/);
  assert.match(await p.innerText("#rank-note"),/MVK2.*SigLIP2 templates/);
  assert.match(await note(),/MVK1.*ClipCap.*3 videos.*19 frames/);
  await toggle.click();
  assert.equal(await toggle.getAttribute("aria-expanded"),"false");
  assert(!await p.isVisible("#rank-note"));
  await inspect(1);
  assert.match(await p.innerText("#inspector"),/Generated caption.*ClipCap/);
  assert.deepEqual(await texts("#inspector"),[generated]);
  await scope("mvk");
  await search("[diver]");
  assert.deepEqual(sent.at(-1).batch_filters,["vbs-mvk1","vbs-mvk2"]);
  await inspect(1);
  assert.match(await p.innerText("#inspector"),/Template caption.*SigLIP2 templates/);
  assert.deepEqual(await texts("#grid"),[generated,generated]);
  for (const query of ["[camera] 'testing mode'",'[camera] "NEWS"']) {
    await p.fill("#stage1",query);
    await p.click("#search-button");
    assert(await p.isVisible("#source-hint"));
  }
  assert.equal(sent.length,2);
  await scope("lhe");
  await search("[camera]");
  assert.deepEqual(sent.at(-1).batch_filters,["vbs-lhe"]);
  assert.match(await note(),/LHE.*ViT-GPT2.*19 frames/);
  await inspect(0);
  assert.match(await p.innerText("#inspector"),/Generated caption.*ViT-GPT2/);
  assert.deepEqual(await texts("#inspector"),[generated]);
  await scope("v3c");
  await search('presenter "NEWS" \'testing mode\' [camera]');
  assert.deepEqual(sent.at(-1),{scene:"presenter",ocr:["NEWS"],asr:["testing mode"],
    caption:["camera"],top_k:50,batch_filters:["vbs-v3c"]});
  assert.match(await note(),/V3C.*OCR sample.*speech.*captions.*1 ranked by scene.*First 100/);
  assert.deepEqual(await texts("#grid"),["NEWS","Testing mode",generated]);
  await inspect(0);
  assert.deepEqual(await texts("#inspector"),["NEWS","Testing mode",generated]);
  assert.match(await p.innerText("#inspector"),/Template caption.*SigLIP2 templates v2/);
  assert(!events.includes("/should-never-be-requested"));
  await scope("all");
  for (const [query,expected] of [["[camera] 'testing mode'",["Testing mode",generated]],
                                  ['[camera] "NEWS"',["NEWS",generated]]]) {
    await search(query);
    assert.deepEqual(sent.at(-1).batch_filters,[]);
    assert(!await p.isVisible("#source-hint"));
    assert(!await p.isVisible("#rank-note"));
    assert.deepEqual(await texts("#grid"),expected);
  }
  for (const [phrase,expected] of [["unavailable",/caption index is unavailable/],["wrong",/different collection/]]) {
    await p.fill("#stage1","["+phrase+"]");
    await p.click("#search-button");
    await p.waitForSelector("#empty");
    await p.waitForSelector("#progress",{state:"hidden"});
    assert.match(await p.innerText("#empty"),expected);
  }
  assert(!events.includes("/v1/search"));
  await close();
}
async function compactSearch(browser,width) {
  const {page:p,close,search} = await fixture(browser,width,844,async ({p,route,hits}) => {
    if (p.endsWith("/video/frames")) {
      const frames=[{...hits[0],index:0,available:true,asr:"Speech at the anchor"}];
      await route.fulfill({json:{...hits[0],frames,offset:0,anchor_index:0,nearest_index:0,total:1,
        first_ms:100000,last_ms:100000,search_supported:true,transfer_enabled:false}});
      return true;
    }
    if (p!=="/v1/runtime/capabilities") return false;
    await route.fulfill({json:{default_search_batches:batches,qa:{video_review:true},
      runtime_contract:{features:["browser.search_clues","browser.frame_captions","browser.query_language"]}}});
    return true;
  });
  await p.waitForSelector("#dataset-scope");
  assert(!await p.isVisible("#empty"));
  await p.click("#assistant-toggle");
  assert(await p.isVisible("#chat .welcome"));
  assert.match(await p.innerText("#chat .welcome"),/ask a question about the selected frame/i);
  await p.fill("#stage1",`a presenter "Practice Exam" 'testing mode' [dark suit]`);
  assert(!await p.isVisible("#source-hint"));
  assert.equal(await p.locator("#clue-tools, [data-clue]").count(),0);
  const eraser=p.getByRole("button",{name:"Remove marks"});
  assert(await eraser.isVisible());
  const first=await p.locator("#stage1").boundingBox();
  const next=await p.locator('label[for="stage2"]').boundingBox();
  const gap=next.y-first.y-first.height;
  assert(gap>=0 && gap<=11);
  assert((await eraser.boundingBox()).y < first.y);
  assert(await p.locator("#search-form").evaluate(form=>form.scrollWidth<=form.clientWidth));
  await eraser.click();
  assert.equal(await p.inputValue("#stage1"),"a presenter Practice Exam testing mode dark suit");
  assert(!await eraser.isVisible());
  await search();
  await p.locator("#grid .card").first().click();
  await p.getByRole("button",{name:"Full video",exact:true}).click();
  await p.waitForSelector("#vr-body");
  assert(!await p.isVisible(".vr-notice"));
  assert.match(await p.innerText("#vr-asr"),/Speech at the anchor/);
  assert(await p.isVisible("#vr-transfer"));
  await p.fill("#vr-target","wrong");
  await p.press("#vr-target","Enter");
  assert(await p.isVisible("#vr-status"));
  assert.match(await p.innerText("#vr-status"),/Enter minutes/);
  await close();
}
(async () => {
  const browser=await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--disable-sync","--disable-component-update","--no-first-run"]});
  try {
    for (const width of [390,1024,1366]) await compactSearch(browser,width);
    await check(browser);
    await checkFrameCaptions(browser);
    console.log("PASS frame text, caption scopes and engines, combined clues, recents, stale responses and escaped labels");
  }
  finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
