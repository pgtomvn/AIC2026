// Optional offline Chrome test for the page layout and the live DRES task bar.
"use strict";
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const {fixture, sleep} = require("./competition.cjs");

const FEATURES = ["browser.search_clues","browser.query_language","browser.vbs_decomposition","browser.progressive_search"];
const capabilities = {default_search_batches:["vbs-v3c","vbs-mvk2","vbs-lhe"],qa:{video_review:true},
  runtime_contract:{features:FEATURES}};

async function page(browser, width, height, task) {
  return fixture(browser, width, height, async ({p, route}) => {
    if (p === "/v1/runtime/capabilities") { await route.fulfill({json:capabilities}); return true; }
    if (p === "/v1/dres/task" && task) { await route.fulfill(task()); return true; }
  });
}

async function layout(browser) {
  const {page:p, search, close} = await page(browser, 1366, 768);
  // The checkbox keeps its own size next to its label.
  const box = await p.locator("#early-enabled").boundingBox();
  const label = await p.locator("#early-option").boundingBox();
  assert(box.width < 24 && box.x - label.x < 4, "early-frames checkbox must sit beside its label");
  // Before the first search the results area says what to do.
  assert(await p.isVisible("#guide"));
  assert.match(await p.innerText("#guide"), /Ctrl/);
  assert(await p.isVisible("#inspector-empty"));
  assert(await p.isHidden("#chat"));
  await p.evaluate(() => { document.querySelector("#early-enabled").checked = false; });
  await search();
  assert(await p.isHidden("#guide"));
  await p.locator("#grid .card").first().click();
  await p.waitForSelector("#inspector .strip button");
  assert(await p.isHidden("#inspector-empty"));
  // Submit is the only primary action, and the first one.
  assert.deepEqual(await p.locator("#inspector .actions .primary").allInnerTexts(), ["Submit to DRES"]);
  assert.equal(await p.locator("#inspector .actions button").first().innerText(), "Submit to DRES");
  // Unchanged ranks add no information.
  assert.equal(await p.locator("#inspector .rank-detail").count(), 0);
  // Neighbouring frames are reachable without scrolling the page or the pane.
  const strip = await p.locator("#inspector .strip").first().boundingBox();
  const chat = await p.locator(".assistant").boundingBox();
  assert(strip.y + strip.height <= chat.y, "frame strip must be visible above the assistant");
  // The assistant opens on demand and stays as the user left it.
  await p.click("#assistant-toggle");
  assert(await p.isVisible("#chat"));
  await p.reload();
  await p.waitForSelector("#guide");
  assert(await p.isVisible("#chat"));
  await p.click("#assistant-toggle");
  assert(await p.isHidden("#chat"));
  await p.fill("#chat-input", "How do I search?");
  await p.press("#chat-input", "Enter");
  await p.waitForSelector("#chat .msg.user", {state:"visible"});
  await close();
}

async function savedLayout(browser) {
  for (const saved of ["null", "[]", '{"left":"wide","right":1e9}', '{"left":480,"right":900}']) {
    const {page:p, search, close} = await page(browser, 1366, 768);
    await p.evaluate(value => localStorage.setItem("evibind.layout", value), saved);
    await p.reload();
    await p.waitForSelector("#dres-open.connected");
    await p.evaluate(() => { document.querySelector("#early-enabled").checked = false; });
    await search();
    const center = await p.locator(".center").boundingBox();
    assert(center.width >= 360, `results column too narrow for ${saved}: ${center.width}`);
    await close();
  }
}

async function taskBar(browser) {
  let reply = {json:{task:{name:"kis-t-07"},state:{taskStatus:"RUNNING",timeLeft:95},time_left:95}};
  const {page:p, close, count} = await page(browser, 1366, 768, () => reply);
  await p.waitForSelector("#dres-bar:visible");
  await p.waitForFunction(() => document.querySelector("#dres-bar").textContent.includes("kis-t-07"));
  assert.match(await p.innerText("#dres-bar"), /1:3\d/);
  await sleep(2300);
  assert.match(await p.innerText("#dres-bar"), /1:3[0-3]/, "the clock counts down between polls");
  assert(count("task") <= 2, "no request per tick");
  reply = {status:502,json:{detail:"offline"}};
  await p.waitForFunction(() => /not responding/i.test(document.querySelector("#dres-bar").textContent), null, {timeout:9000});
  reply = {status:401,json:{detail:"expired"}};
  await p.waitForFunction(() => /reconnect/i.test(document.querySelector("#dres-bar").textContent), null, {timeout:9000});
  await p.click("#dres-bar");
  assert(await p.isVisible("#dres-login"));
  const polls = count("task");
  await sleep(5600);
  assert.equal(count("task"), polls, "an expired session is not polled");
  await close();
}

async function main() {
  const browser = await chromium.launch({headless:true,executablePath:process.env.CHROME_PATH ||
    "C:/Program Files/Google/Chrome/Application/chrome.exe"});
  try {
    const results = await Promise.allSettled([layout, savedLayout, taskBar].map(async run => {
      await run(browser);
      console.log("PASS", run.name);
    }));
    for (const r of results) if (r.status === "rejected") { console.error(r.reason); process.exitCode = 1; }
  } finally { await browser.close(); }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
