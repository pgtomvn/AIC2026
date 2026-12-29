// Optional offline Chrome test. No DRES credentials, server or network required.
"use strict";
const assert = require("node:assert/strict");
const {chromium} = require("playwright");
const {fixture, sleep} = require("./competition.cjs");

async function submit(browser) {
  const {page, search, previews, close} = await fixture(browser, 1440, 900, async ({p, route, request}) => {
    if (p === "/v1/dres/preview" && request.postDataJSON().answer === "invalid") {
      await route.fulfill({status:422,json:{detail:"Invalid answer"}});
      return true;
    }
    if (p !== "/v1/qa/search/test/answer") return false;
    await route.fulfill({json:{answers:[{candidate_id:"t",answerable:true,answer:"blue"}]}});
    return true;
  });
  const submissions = [];
  // Override only this exact local route. The shared fixture blocks all other submits.
  await page.route("http://127.0.0.1:8181/v1/dres/submit", async route => {
    submissions.push({body:route.request().postDataJSON(), preview:previews.at(-1)});
    await sleep(600);
    await route.fulfill({json:{status:"unknown",summary:"Offline QA",description:"Reply lost"}});
  });
  await page.waitForSelector("#dres-open.connected");
  await search();
  await page.locator("#grid .card").first().click();
  await page.fill("#chat-input", "What color?");
  await page.press("#chat-input", "Enter");
  const open = page.locator("#inspector .answer-tag").getByRole("button", {name:"Submit", exact:true});
  await open.click();
  await page.waitForSelector("#submit-confirm:enabled");
  assert.equal(previews.at(-1).answer, "blue");
  // Native clicks do not auto-wait for a disabled button to become enabled.
  const locks = await page.evaluate(async () => {
    const answer = document.querySelector("#submit-answer");
    const confirm = document.querySelector("#submit-confirm");
    const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
    answer.value = "green";
    answer.dispatchEvent(new Event("input", {bubbles:true}));
    await wait(100);
    confirm.click();
    const first = confirm.disabled;
    await wait(300);
    confirm.click();
    return [first, confirm.disabled, answer.disabled, document.querySelector("#submit-evaluation").disabled];
  });
  assert.deepEqual(locks, [true,true,true,true]);
  await page.waitForFunction(() => document.querySelector("#submit-status").textContent.includes("Outcome unknown"));
  assert.equal(submissions.length, 1);
  assert.equal(submissions[0].body.answer, "green");
  assert.deepEqual(submissions[0].body, submissions[0].preview);
  assert.deepEqual(JSON.parse(await page.textContent("#submit-body")), submissions[0].body);
  assert(await page.isVisible("#submit-dialog"));
  assert(await page.isDisabled("#submit-confirm"));
  // A later edit/preview must not silently unlock a retry after an unknown verdict.
  await page.dispatchEvent("#submit-answer", "input");
  await sleep(350);
  assert(await page.isDisabled("#submit-confirm"));
  assert(await page.isDisabled("#submit-answer"));
  assert(await page.isDisabled("#submit-evaluation"));
  // Closing the ticket permits a new one, but a failed final preview must block it.
  await page.click("#submit-dialog .close");
  await open.click();
  await page.waitForSelector("#submit-confirm:enabled");
  assert(await page.isEnabled("#submit-answer"));
  await page.evaluate(() => {
    const answer = document.querySelector("#submit-answer");
    answer.value = "invalid";
    answer.dispatchEvent(new Event("input", {bubbles:true}));
    document.querySelector("#submit-confirm").click();
  });
  await page.waitForFunction(() => document.querySelector("#submit-summary").textContent === "Invalid answer");
  assert(await page.isDisabled("#submit-confirm"));
  assert(await page.isEnabled("#submit-answer"));
  assert.equal(submissions.length, 1);
  await close();
  console.log("PASS · one QA submission, matching preview and locked unknown verdict");
}

// The answer comes from the player. No model is asked at any point.
async function typed(browser, profile) {
  const {page, search, previews, events, close} = await fixture(browser, 1440, 900, async ({p, route}) => {
    if (p !== "/v1/dres/state" || profile === "vbs2027") return false;
    await route.fulfill({json:{connected:true, profile, evaluation_id:"offline", evaluations:[{id:"offline",name:"Local"}]}});
    return true;
  });
  const submissions = [];
  await page.route("http://127.0.0.1:8181/v1/dres/submit", async route => {
    submissions.push(route.request().postDataJSON());
    await route.fulfill({json:{status:"correct",verdict:"CORRECT",summary:"Offline QA"}});
  });
  const confirm = page.locator("#submit-confirm");
  const opened = async () => {
    await page.waitForSelector("#submit-dialog[open]");
    assert(await page.isVisible("#submit-answer"));
    assert.equal(await page.evaluate(() => document.activeElement.id), "submit-answer", "ready to type");
    assert.equal(await page.inputValue("#submit-answer"), "");
    await sleep(350);
    assert(await confirm.isDisabled(), "an empty answer cannot be sent");
    assert.match(await page.innerText("#submit-summary"), /type your answer/i);
    // VBS sends no video or time with an answer. The AIC text embeds both.
    assert.equal(await page.isVisible("#submit-text-only"), profile === "vbs2027");
  };
  await page.waitForSelector("#dres-open.connected");
  await search();
  const card = page.locator("#grid .card").first();
  await card.click();
  await page.locator("#inspector .actions").getByRole("button", {name:"Submit Q&A", exact:true}).click();
  await opened();
  assert.equal(previews.length, 0, "no preview is requested for an empty answer");
  await page.keyboard.type("ba chiếc thuyền");
  await page.waitForSelector("#submit-confirm:enabled");
  assert.deepEqual([previews.at(-1).task, previews.at(-1).answer, previews.at(-1).frame.video_id], ["qa", "ba chiếc thuyền", "17410"]);
  await page.fill("#submit-answer", "   ");
  await sleep(350);
  assert(await confirm.isDisabled());
  await page.fill("#submit-answer", "3 boats");
  await confirm.click();
  await page.waitForFunction(() => document.querySelector("#submit-status").textContent.includes("Correct"));
  assert.deepEqual([submissions.length, submissions[0].task, submissions[0].answer], [1, "qa", "3 boats"]);
  await page.waitForSelector("#submit-dialog", {state:"hidden"});
  // Q on a focused frame is the same dialog.
  await card.focus();
  await page.keyboard.press("q");
  await opened();
  await page.click("#submit-dialog .close");
  // The frame is the only way in: no second entry point beside the task bar.
  assert.equal(await page.locator("#dres-answer").count(), 0);
  assert(!events.some(p => /\/answer$|\/assistant\/route$/.test(p)), "no model call");
  await close();
  console.log(`PASS · typed answers from Details and by shortcut (${profile})`);
}

async function logging(browser) {
  let sent, started;
  const {page, close} = await fixture(browser, 1440, 900, async ({p, route, request, hits}) => {
    if (p === "/v1/dres/state") {
      await route.fulfill({json:{connected:true, log_queries:true, log_results:true}});
    } else if (p === "/v1/search") {
      sent = request.postDataJSON();
      started = Date.now();
      await sleep(300);
      await route.fulfill({json:{hits}});
    } else return false;
    return true;
  });
  await page.waitForSelector("#dres-open.connected");
  await page.fill("#stage1", "diver");
  await page.fill("#stage2", "green shirt");
  const pending = page.waitForRequest("**/v1/search");
  const logs = Promise.all([
    page.waitForRequest("**/v1/dres/log/query"), page.waitForRequest("**/v1/dres/log"),
  ]);
  const before = Date.now();
  await page.press("#stage1", "Control+Enter");
  await pending;
  await page.fill("#stage2", "next search");
  const [interaction, results] = (await logs).map(request => request.postDataJSON());
  assert.equal(sent.refinement, "green shirt");
  assert.deepEqual(results.events, interaction.events);
  assert.equal(interaction.events.find(event => event.category === "FILTER").value, sent.refinement);
  const timestamp = interaction.events[0].timestamp;
  assert(timestamp >= before && timestamp <= started);
  assert(interaction.events.every(event => event.timestamp === timestamp));
  await close();
  console.log("PASS · query and results log the same initial refinement and timestamp");
}

async function main() {
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--disable-sync","--disable-gpu","--no-first-run"]});
  try {
    await logging(browser);
    await submit(browser);
    await typed(browser, "vbs2027");
    await typed(browser, "aic2026");
  } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode=1; });
