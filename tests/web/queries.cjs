// Optional offline Chrome check. All application and image requests stay inside the fixture.
"use strict";
const {chromium} = require("playwright");
const assert = require("node:assert/strict");
const {fixture, sleep} = require("./competition.cjs");

async function exercise(browser) {
  const frames = [], sequences = [], splits = [];
  const {page, close} = await fixture(browser, 1366, 768, async ({p, route, request, hits}) => {
    const respond = async json => { await route.fulfill({json}); return true; };
    if (p === "/v1/runtime/capabilities") return respond({
      default_search_batches:["vbs-v3c","vbs-mvk2","vbs-lhe"],
      runtime_contract:{features:["browser.vbs_decomposition","browser.local_split",
        "browser.query_language","trake.max_span_ms","trake.vbs_occurrences"]},
    });
    if (p === "/v1/search/decompose") {
      const body = request.postDataJSON();
      splits.push(body);
      if (body.query === "slow") await sleep(240);
      if (body.query === "the blue bus") return respond({mode:"single",parts:[body.query]});
      if (body.query === "two details") return respond({mode:"unordered",parts:["blue bus","red door"]});
      return respond({mode:"ordered",parts:["ra phố","lên xe","ngồi xuống"],refinement:body.refinement});
    }
    if (p === "/v1/trake/search") {
      sequences.push(request.postDataJSON());
      return respond({results:[],query_processing:{prompt_count:4,translated_prompt_count:3,
        detected_language:"vi",translation_applied:true,english_text:"A journey"}});
    }
    if (p === "/v1/search") {
      const body = request.postDataJSON();
      frames.push(body);
      if (body.query === "yellow") {
        await route.fulfill({status:503,json:{detail:{code:"runtime_not_ready",reason_code:"collection_optimizing"}}});
        return true;
      }
      if (body.query === "index down" || body.query === "partial") {
        return respond({hits:body.query === "partial" ? hits : [],evidence:{unavailable_channels:["visual"]}});
      }
      if (body.query === "late") await sleep(240);
      return respond({hits,query_processing:body.query === "failure"
        ? {detected_language:"vi",failure_code:"translator_timeout",translation_applied:false}
        : {detected_language:"vi",translation_applied:true,translation_source:body.english_text_override ? "manual":"ct2",
          english_text:body.english_text_override || "Board a bus <img src=x>"}});
    }
  });
  const click = s => page.locator(s).click();
  const named = name => page.getByRole("button",{name,exact:true}).click();
  const settled = () => page.waitForSelector("#progress",{state:"hidden"});
  const split = async query => {
    await page.fill("#stage1", query);
    await click("#split-query");
    await page.waitForSelector("#split-part-1");
  };
  await page.selectOption("#dataset","v3c");
  await page.selectOption("#query-language","vi");
  await page.fill("#stage2","buổi sáng");
  const original = "ra phố rồi lên xe sau đó ngồi xuống";
  await split(original);
  assert.equal(splits[0].strategy,"local");
  assert.equal(frames.length + sequences.length,0);
  await page.fill("#split-part-1","lên xe buýt");
  await named("Search sequence");
  await settled();
  assert.deepEqual(sequences[0].stages.map(s=>s.description),["ra phố","lên xe buýt","ngồi xuống"]);
  assert.deepEqual(sequences[0].batch_filters,["vbs-v3c"]);
  assert.equal(sequences[0].query_language,"vi");
  assert.ok(sequences[0].global_description.endsWith("buổi sáng"));
  assert.match(await page.innerText("#query-translation"),/3\/4/);
  await named("Search clue 2 alone");
  await settled();
  assert.equal(frames[0].query,"lên xe buýt");
  assert.equal(frames[0].refinement,"");
  assert.equal(frames[0].query_language,"vi");
  await click("#query-translation summary");
  assert.equal(await page.inputValue("#query-translation textarea"),"Board a bus <img src=x>");
  assert.equal(await page.locator("#query-translation img").count(),0);
  await page.fill("#query-translation textarea","Gets on a bus");
  await named("Search with this English");
  await settled();
  assert.equal(frames[1].english_text_override,"Gets on a bus");
  await click("#search-button");
  await settled();
  assert.ok(!("english_text_override" in frames[2]));
  await named("Restore original query");
  assert.equal(await page.inputValue("#stage1"),original);
  assert.equal(await page.inputValue("#stage2"),"buổi sáng");
  assert.ok(await page.isHidden("#query-translation"));
  await page.fill("#stage2","");
  await page.selectOption("#query-language","auto");
  await split("two details");
  await named("Search one scene");
  await settled();
  assert.equal(frames.at(-1).query,"blue bus. red door");
  assert.ok(!("query_language" in frames.at(-1)));
  await split("the blue bus");
  assert.ok(await page.getByText("Search sequence",{exact:true}).isDisabled());
  await page.fill("#split-part-1","leaves");
  await named("Search sequence");
  await settled();
  await page.selectOption("#sequence-span","6000");
  await click("#split-query");
  await named("Search sequence");
  await settled();
  assert.equal(sequences.at(-1).max_span_ms,6000);
  await page.selectOption("#sequence-span","12000");
  await named("Search clue 1 alone");
  await settled();
  assert.match(await page.innerText("#query-translation"), /Unaccented VI/);
  await named("Search sequence");
  await settled();
  assert.equal(sequences.at(-1).max_span_ms,12000);
  assert.equal(splits.length,3);
  await page.fill("#stage1","broken >>");
  await click("#search-button");
  await page.fill("#stage1","slow");
  await click("#split-query");
  await page.fill("#stage1","late");
  await click("#search-button");
  await page.fill("#stage1","changed");
  await page.waitForSelector("#split-query:enabled");
  await settled();
  assert.ok(await page.isHidden("#split-preview"));
  assert.ok(await page.isHidden("#query-translation"));
  assert.equal(frames.length,6);
  await page.fill("#stage1","failure");
  await click("#search-button");
  await settled();
  assert.match(await page.innerText("#query-translation"),/Original only/);
  await page.selectOption("#dataset","lhe");
  assert.ok(await page.isHidden("#query-translation"));
  await page.fill("#stage1","index down");
  await click("#search-button");
  await settled();
  assert.ok(await page.isHidden("#grid"));
  assert.ok(await page.isVisible("#empty"));
  assert.match(await page.innerText("#empty"),/Search index unavailable \(visual\)/);
  await page.fill("#stage1","partial");
  await click("#search-button");
  await settled();
  assert.ok(await page.isVisible("#toast"));
  assert.match(await page.innerText("#toast"),/Some search channels failed \(visual\)/);
  assert.ok(await page.isVisible("#grid"));
  assert.ok(await page.isHidden("#empty"));
  await page.fill("#stage1","yellow");
  await click("#search-button");
  await settled();
  assert.match(await page.innerText("#empty"),/optimizing.*30 seconds/i);
  await close();
  console.log("PASS · local split, edits, ordered and single searches, scope, span, language, override, errors and stale requests");
}

async function main() {
  const browser = await chromium.launch({headless:true,
    executablePath:process.env.CHROME_PATH || "C:/Program Files/Google/Chrome/Application/chrome.exe",
    args:["--disable-background-networking","--disable-sync","--disable-gpu","--no-first-run"]});
  try { await exercise(browser); } finally { await browser.close(); }
}
main().catch(e => { console.error(e); process.exitCode=1; });
