// Offline Chrome test. The competition fixture serves local assets and intercepts every request.
"use strict";
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {fixture, sleep} = require("./competition.cjs");

const prompt = [
  "A cyclist in a bright blue raincoat rides down the narrow street past a row of old brick buildings.",
  "A yellow tram is waiting behind a white van near a large clock tower with a red roof.",
  "Two people carrying green umbrellas cross the road in front of a bakery with striped awnings.",
].join(" ");

// Supply the paste and the corresponding input without touching the system clipboard.
async function paste(page, text, replace = true) {
  await page.locator("#stage1").evaluate((field, {text, replace}) => {
    field.focus();
    if (replace) field.select();
    else field.setSelectionRange(field.value.length, field.value.length);
    const clipboardData = new DataTransfer();
    clipboardData.setData("text/plain", text);
    if (!field.dispatchEvent(new ClipboardEvent("paste", {clipboardData, bubbles:true, cancelable:true}))) return;
    field.setRangeText(text, field.selectionStart, field.selectionEnd, "end");
    field.dispatchEvent(new InputEvent("input", {inputType:"insertFromPaste", data:text, bubbles:true}));
  }, {text, replace});
}

async function exercise(browser) {
  const calls = [], logs = [], previews = [], contexts = [];
  let fail = 0, release, gate, busyPreview = false;
  const pause = () => { gate = new Promise(resolve => { release = resolve; }); };
  const {page, events, close} = await fixture(browser, 1366, 768, async ({p, request, route}) => {
    const respond = async (json, status = 200) => { await route.fulfill({status, json}); return true; };
    if (p === "/v1/runtime/capabilities") return respond({
      default_search_batches:["vbs-v3c","vbs-mvk1","vbs-mvk2","vbs-lhe"],
      runtime_contract:{features:["browser.query_language","browser.progressive_search","browser.search_clues"]},
    });
    if (p === "/v1/dres/state") return respond({connected:true, profile:"vbs2027", evaluation_id:"offline",
      evaluations:[{id:"offline",name:"Local"}], log_queries:true, log_results:true});
    if (p.startsWith("/v1/dres/log")) {
      logs.push({p, body:request.postDataJSON()});
      return respond({});
    }
    if (p === "/v1/search/clues") return respond({hits:[]});
    const progressive = p === "/v1/search/progressive";
    if (!progressive && p !== "/v1/search") return false;
    const i = calls.push(request.postDataJSON());
    contexts.push(request.headers()["x-evibind-context"]);
    await gate;
    if (i <= fail) return respond({detail:"Offline failure"}, 503);
    const hit = (id, rank) => ({batch_id:"vbs-v3c", video_id:String(id), source_frame_idx:100,
      timestamp_ms:4000, rank, conventional_rank:rank, sources:["visual"]});
    // Each list has its own winner. The only shared hit is ranked second in every list.
    const result = {hits:[hit(12000 + i, 1), hit(90000, 2)],
      evidence:{conventional_available:true, unavailable_channels:[]}};
    if (!progressive) return respond(result);
    if (busyPreview) result.evidence.graph_fallback_reason = "graph_busy";
    previews.push(request.postDataJSON().query);
    await route.fulfill({contentType:"application/x-ndjson", body:JSON.stringify({type:"final", result}) + "\n"});
    return true;
  });
  await page.waitForSelector("#dres-bar");
  await page.uncheck("#early-enabled");
  await page.selectOption("#dataset","v3c");
  await page.evaluate(() => {
    const original = window.fetch;
    window.searchSignals = [];
    window.fetch = (url, options) => {
      if (url === "/v1/search") window.searchSignals.push(options.signal);
      return original(url, options);
    };
  });
  const settled = () => page.waitForSelector("#progress", {state:"hidden"});
  const run = async text => {
    calls.length = 0;
    await page.fill("#stage1", text);
    await page.press("#stage1","Control+Enter");
    await settled();
  };
  const report = page.locator("#multi-report");
  const cards = page.locator("#grid .card");
  const toggle = page.locator("#multi-enabled");
  assert(await toggle.isChecked());
  // V3C starts the later hints even if neither of the first requests has finished.
  pause();
  await paste(page, prompt);
  await page.waitForFunction(() => window.searchSignals.length === 4);
  release();
  await settled();
  const concurrent = calls.length;
  assert.equal(concurrent, 4);
  assert.deepEqual(contexts, [undefined, "omit", "omit", "omit"]);
  assert.equal(new Set(calls.map(body => body.query)).size, concurrent);
  for (const body of calls) assert.deepEqual(body.batch_filters, ["vbs-v3c"]);
  assert.equal(await page.inputValue("#stage1"), prompt);
  assert.equal(await cards.count(), concurrent + 1);
  assert.match(await cards.first().getAttribute("aria-label"), /^Rank 1, vbs-v3c, 90000 /);
  assert.equal(await report.locator("li").count(), concurrent);
  assert.match(await report.locator("li").first().textContent(), /^2× · A cyclist/);
  assert.match(await report.locator("li").last().textContent(), /^0\.5× · A yellow tram.*Two people/);
  assert.match(await report.locator("summary").innerText(), /Combined \d+ queries/);
  assert.deepEqual(logs, [], "an automatic paste must stay local");
  await paste(page, prompt);
  await page.waitForFunction(() => document.querySelectorAll("#multi-report li").length === 4 &&
    Array.from(document.querySelectorAll("#multi-report li")).every(n => n.textContent.includes("Cached")));
  assert.equal(calls.length, concurrent, "same prompt in this tab reuses all four successful searches");
  await paste(page, prompt.replace("cyclist", "motorcyclist"));
  await page.waitForFunction(() => document.querySelector("#multi-report").textContent.includes("motorcyclist"));
  assert.equal(calls.length, concurrent + 2, "only the full description and the opening have changed");
  assert.deepEqual(logs, []);
  calls.length = 0;
  await page.selectOption("#recent-searches", "clear");
  await paste(page, prompt);
  await page.waitForFunction(() => !document.querySelector("#multi-report").textContent.includes("motorcyclist")
    && document.querySelector("#multi-report").textContent.includes("cyclist"));
  assert.equal(calls.length, concurrent, "clearing recent searches also clears the paste cache");

  await toggle.uncheck();
  await paste(page, prompt);
  await sleep(700);
  assert.equal(calls.length, concurrent, "opt-out must also disable automatic paste");
  await run(prompt);
  assert.deepEqual(calls.map(body => body.query), [prompt]);
  assert(await report.isHidden());
  await page.click("#undo");
  assert(await toggle.isChecked());
  assert(await report.isVisible());
  assert.equal(await cards.count(), concurrent + 1);
  assert.equal(calls.length, 1, "restoring a turn must use saved results");

  await page.selectOption("#query-language", "en");
  fail = 1;
  const logged = logs.length;
  await Promise.all([
    page.waitForResponse("**/v1/dres/log/query"),
    page.waitForResponse("**/v1/dres/log"),
    run(prompt),
  ]);
  assert.equal(calls.length, concurrent);
  assert(calls.every(body => body.query_language === "en"));
  const manual = logs.slice(logged);
  assert.deepEqual(manual.map(log => log.p).sort(), ["/v1/dres/log", "/v1/dres/log/query"]);
  const results = manual.find(log => log.p === "/v1/dres/log").body;
  assert.equal(results.query, prompt);
  assert.equal(results.frames.length, concurrent);
  assert.match(await report.locator("summary").innerText(), /1 failed/);
  assert.equal(await report.locator('li[data-failed="true"]').count(), 1);
  assert.equal(await cards.count(), concurrent);
  fail = Infinity;
  await run(prompt);
  assert(await page.isVisible("#empty"));
  assert(await page.isHidden("#grid"));
  assert.doesNotMatch(await page.innerText("#empty"), /No matches/i);
  fail = 0;

  await run("yellow tram");
  assert.equal(calls.length, 1);
  await page.fill("#stage2", "parked near a cafe");
  await run(prompt);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].refinement, "parked near a cafe");
  await page.fill("#stage2", "");
  await cards.first().click();
  await page.getByRole("button", {name:"Similar frames", exact:true}).click();
  await settled();
  assert.equal(calls.length, 2);
  assert.equal(calls[1].reference_frame.video_id, "12001");
  await page.selectOption("#query-language","vi");
  await run(prompt);
  assert.equal(calls.length, 1);
  await page.selectOption("#query-language","auto");
  await run(prompt + " >> The tram leaves.");
  assert.equal(calls.length, 0);
  assert(events.includes("/v1/trake/search"));
  await run(prompt + ' "Bakery"');
  assert.equal(calls.length, 0);
  assert(events.includes("/v1/search/clues"));

  await page.fill("#stage1","Extra detail. ");
  await paste(page, prompt, false);
  await sleep(700);
  assert.equal(calls.length, 0, "pasting into an existing description must not run it");
  await paste(page, prompt);
  await page.keyboard.type("x");
  await sleep(700);
  assert.equal(calls.length, 0, "typing after a paste must cancel the pending search");
  assert.deepEqual(previews, []);

  // Pressing the shortcut during the paste delay must start just one group of searches.
  await page.check("#early-enabled");
  await paste(page, prompt);
  await page.keyboard.press("Control+Enter");
  await settled();
  await sleep(700);
  assert.equal(calls.length, concurrent);
  assert.deepEqual(previews, [prompt], "only the full description should use progressive search");
  assert.equal(await cards.count(), concurrent + 1);
  assert.match(await cards.first().getAttribute("aria-label"), /^Rank 1, vbs-v3c, 90000 /);
  busyPreview = true;
  await run(prompt);
  assert.equal(calls.length, concurrent + 1);
  assert.equal(calls.at(-1).query, prompt);
  assert.equal(contexts.at(-1), undefined, "the full description keeps its timeline on retry");
  assert.deepEqual(previews, [prompt, prompt], "a retry must not append a second preview stream");
  busyPreview = false;
  await page.uncheck("#early-enabled");

  pause();
  await page.evaluate(() => { window.searchSignals = []; });
  await paste(page, prompt);
  await page.waitForFunction(() => window.searchSignals.length >= 2);
  await page.selectOption("#dataset","mvk");
  assert(await page.evaluate(() => window.searchSignals.every(signal => signal.aborted)));
  release();
  await settled();
  const sent = await page.evaluate(() => window.searchSignals.length);
  await sleep(120);
  assert.equal(await page.evaluate(() => window.searchSignals.length), sent, "do not start a queued branch after abort");
  assert(await page.isHidden("#grid"));
  assert(await report.isHidden());
  await close();
  console.log("PASS automatic paste, concurrent fusion, opt-out, undo, partial failures, exclusions and cancellation");
}

(async () => {
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--disable-sync","--disable-gpu","--no-first-run"]});
  try { await exercise(browser); } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
