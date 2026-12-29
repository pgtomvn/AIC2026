// Offline Chrome regression. The fixture intercepts every URL, including images.
"use strict";
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {fixture} = require("./competition.cjs");

async function exercise(browser) {
  const requests = [];
  const frame = n => `/v1/frames/vbs-v3c/17410/${n}/image`;
  const detail = n => frame(n) + "?rendition=detail";
  const large = {contentType:"image/svg+xml",
    body:'<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720"/>'};
  let release;
  const pending = new Promise(resolve => { release = resolve; });
  const {page, search, close} = await fixture(browser, 1366, 768, async ({p, request, route, hits}) => {
    if (p === "/v1/search") {
      const frames = hits.slice(0, 15).map(h => ({...h, batch_id:"vbs-v3c", video_id:"17410", asr:"hello"}));
      await route.fulfill({json:{hits:frames}});
      return true;
    }
    if (new URL(request.url()).searchParams.get("rendition") !== "detail") return false;
    if (p === frame(110)) {
      await pending;
      await route.fulfill(large);
    }
    else if (p === frame(111)) await route.fulfill({status:429, json:{detail:"busy"}});
    else await route.fulfill(large);
    return true;
  });
  page.on("request", request => {
    const u = new URL(request.url());
    if (u.searchParams.get("rendition") === "detail") requests.push(u.pathname);
  });
  await search();
  // Advance browser timers exactly, independent of the host's CPU load.
  await page.clock.install({time:new Date("2026-01-01T00:00:00Z")});
  await page.clock.pauseAt(new Date("2026-01-01T00:00:10Z"));
  const key = k => page.keyboard.press(k);
  const src = () => page.getAttribute("#viewer-image","src");
  const status = text => page.waitForFunction(s => document.querySelector("#viewer-size").textContent.includes(s), text);
  await key("z");
  for (let i = 1; i <= 10; i++) {
    await page.clock.runFor(100);
    await key("ArrowRight");
  }
  await page.clock.runFor(299);
  assert.deepEqual(requests, [], "No large requests while moving through ten frames");
  assert.equal(await src(), frame(110));
  await status("Preview");
  const requested = page.waitForRequest(r => r.url().endsWith(detail(110)));
  await page.clock.runFor(1);
  await requested;
  assert.deepEqual(requests, [frame(110)]);
  assert.equal(await src(), frame(110), "Keep the preview visible while detail loads");

  await key("ArrowRight");
  await status("Preview");
  const returned = page.waitForResponse(r => r.url().endsWith(detail(110)));
  release();
  await returned;
  await page.clock.runFor(300);
  await status("Detail unavailable");
  assert.equal(await src(), frame(111), "A late detail and a 429 must leave the current preview visible");

  await key("ArrowRight");
  await page.clock.runFor(300);
  await status("1280");
  assert.equal(await src(), detail(112));
  await key("ArrowRight");
  await page.click("#viewer-detail");
  await page.clock.runFor(500);
  assert.equal(await src(), frame(113));
  await page.click("#viewer-detail");
  await key("Escape");
  await page.clock.runFor(500);
  assert.deepEqual(requests, [frame(110), frame(111), frame(112)], "Disable and close cancel pending upgrades");
  await close();
  console.log("PASS viewer previews, ten steps in 1 s, 300 ms detail delay, stale response, 429, toggle and close");
}

async function main() {
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--disable-sync","--disable-component-update","--no-first-run"]});
  try { await exercise(browser); } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode = 1; });
