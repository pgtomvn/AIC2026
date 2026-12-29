// Opt-in integration benchmark. Uses only the local search endpoint, never DRES.
// node scripts/benchmark_multi_query.cjs CASES.json RESULTS.jsonl [port] [limit] [--warm] [--baseline OLD.jsonl]
// node scripts/benchmark_multi_query.cjs --summary RESULTS.jsonl
// --speed --baseline MQ2.jsonl pairs the original and staggered schedules with identical RRF.
// --current --baseline MQ2.jsonl runs each prompt once without another method warming it.
"use strict";
const fs = require("node:fs");
const assert = require("node:assert/strict");
require("../app/web/search-clues.js");
const args = process.argv.slice(2);
const baselineIndex = args.indexOf("--baseline");
let baseline;
if (baselineIndex >= 0) {
  baseline = args.splice(baselineIndex, 2)[1];
  assert(baseline && !baseline.startsWith("--"), "Expected --baseline FILE.jsonl");
}
const warm = args.includes("--warm");
const speed = args.includes("--speed");
const current = args.includes("--current");
const positional = args.filter(arg => !["--warm", "--speed", "--current"].includes(arg));
assert(!(speed && current), "Choose either --speed or --current");
assert(!(warm && current), "--current measures one pass and cannot be combined with --warm");
assert(!(speed || current) || baseline, "The schedule comparison requires --baseline FILE.jsonl");
const [input, output, port = "8081", limit = "1000"] = positional;
const topK = 50;
const readRows = path => fs.readFileSync(path, "utf8").trim().split(/\r?\n/).map(JSON.parse);

function ranks(hits, task) {
  const match = h => h.video_id === task.video_id;
  const rank = fn => hits.findIndex(fn) + 1 || null;
  return {video:rank(match), moment:rank(h => match(h) &&
    h.timestamp_ms >= task.start_ms && h.timestamp_ms <= task.end_ms)};
}

function plan(task) {
  assert(task.id && task.query && typeof task.video_id === "string");
  assert(Number.isFinite(task.start_ms) && task.end_ms >= task.start_ms);
  assert(task.batch_filters.length && task.batch_filters.every(b => /^vbs-(v3c|mvk[12]|lhe)$/.test(b)));
  let parsed;
  try { parsed = SearchClues.parse(task.query, "", {frameCaptions:true}); }
  catch { return []; } // Malformed literal marks use a different UI path.
  if (parsed.body) return [];
  return MultiQuery.plan(parsed.first);
}

function sameDescription(raw, original) {
  const full = raw.trim().replace(/\s+/g, " ");
  const first = original.trim().replace(/\s+/g, " ");
  if (full === first) return true;
  // The historical planner dropped repeated sentences from its first query.
  const sentences = new Intl.Segmenter("en", {granularity:"sentence"});
  const unique = new Set(Array.from(sentences.segment(full), part => part.segment.trim()));
  return [...unique].join(" ") === first;
}

function selectTasks(tasks) {
  const cases = new Map();
  for (const task of tasks) {
    assert(!cases.has(task.id), "Duplicate case ID: " + task.id);
    cases.set(task.id, {task, queries:plan(task)});
  }
  if (!baseline) return [...cases.values()].filter(t => t.queries.length > 1);
  // Pair by the old cohort, independent of which descriptions still split today.
  for (const row of readRows(baseline)) {
    const entry = cases.get(row.id);
    assert(entry, "Baseline ID missing from cases: " + row.id);
    assert(!entry.legacy, "Duplicate baseline ID: " + row.id);
    assert(entry.queries.length, "Not a plain description: " + row.id);
    assert(Array.isArray(row.queries) && row.queries.length &&
      row.queries.every(q => typeof q === "string" && q.trim()), "Invalid baseline queries: " + row.id);
    assert(sameDescription(entry.task.query, row.queries[0]), "Baseline description mismatch: " + row.id);
    if (row.query != null) assert.equal(row.query, entry.task.query, "Case text mismatch: " + row.id);
    // Old JSONL records only carry the batch in each stored frame identity.
    const scope = row.batch_filters ?? [...new Set(row.modes.flatMap(mode =>
      row[mode].branches.flatMap(b => b.hits.map(hit => hit[0]))))];
    assert.deepEqual([...scope].sort(), [...entry.task.batch_filters].sort(), "Baseline scope mismatch: " + row.id);
    entry.legacy = row.queries;
    if (speed || current) assert.deepEqual(entry.queries, row.queries, "Speed test needs identical queries: " + row.id);
  }
  return [...cases.values()].filter(t => t.legacy);
}

function summarize(rows) {
  const groups = new Map([["overall", rows]]);
  for (const row of rows) {
    if (!row.split || row.split === "overall") continue;
    if (!groups.has(row.split)) groups.set(row.split, []);
    groups.get(row.split).push(row);
  }
  const stats = [];
  for (const [split, group] of groups) for (const mode of rows[0].modes) {
    const values = group.map(row => row[mode]);
    const sorted = values.map(r => r.ms).sort((a,b) => a-b);
    const p = f => sorted[Math.ceil(f * sorted.length)-1];
    const summary = {split, mode, n:values.length, p50_ms:p(0.5), p95_ms:p(0.95),
      under_1s:sorted.filter(ms => ms < 1000).length};
    for (const kind of ["moment","video"]) {
      for (const k of [1,5,10,50]) {
        summary[kind + "@" + k] = values.filter(r => r[kind] && r[kind] <= k).length;
      }
    }
    const branches = values.flatMap(r => r.branches);
    summary.channel_errors = branches.filter(b => b.unavailable_channels?.length).length;
    summary.graph_busy = branches.filter(b => b.graph_fallback_reason === "graph_busy").length;
    stats.push(summary);
  }
  console.table(stats);
}

function legacyFuse(lists) {
  // Freeze equal-weight RRF at k=10. A frame gets at most one vote per branch.
  const frames = new Map();
  for (const hits of lists) {
    const seen = new Set();
    hits.forEach((hit, i) => {
      const key = JSON.stringify([hit.batch_id, hit.video_id, hit.source_frame_idx]);
      if (seen.has(key)) return;
      seen.add(key);
      if (!frames.has(key)) frames.set(key, {hit, score:0});
      frames.get(key).score += 1 / (10 + i + 1);
    });
  }
  // Stable ties use the first appearance in query order, not completion order.
  return [...frames.values()].sort((a,b) => b.score - a.score).slice(0, topK).map(f => f.hit);
}

async function measure(task, queries, mode) {
  const start = performance.now();
  const replies = [];
  const attempts = [];
  const optimized = mode === "parallel" || mode === "serial";
  const overlap = optimized && task.batch_filters.length === 1 && task.batch_filters[0] === "vbs-v3c";
  const search = async (query, i) => {
    const sent = Math.round(performance.now() - start);
    const res = await fetch("http://127.0.0.1:" + port + "/v1/search", {
      method:"POST", headers:{"Content-Type":"application/json",
        ...(optimized && i ? {"X-EviBind-Context":"omit"} : {})}, signal:AbortSignal.timeout(90000),
      body:JSON.stringify({query, refinement:"", top_k:topK, batch_filters:task.batch_filters})
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const value = await res.json();
    attempts.push({i,sent,received:Math.round(performance.now()-start), timing:res.headers.get("server-timing"),
      fallback:value.evidence?.graph_fallback_reason});
    replies[i] = {hits:value.hits, evidence:value.evidence};
    return value;
  };
  let hits;
  if (mode === "single") ({hits} = await search(task.query, 0));
  else if (["parallel","legacy","previous"].includes(mode)) {
    const result = await MultiQuery.run(queries, search, topK, mode === "legacy" ? legacyFuse : MultiQuery.fuse, overlap);
    assert.deepEqual(result.multi_query.failed, [], "Partial search for " + task.id);
    hits = result.hits;
  } else {
    for (const [i,q] of queries.entries()) await search(q,i);
    hits = MultiQuery.fuse(replies.map(r => r.hits), topK, queries);
  }
  const ms = Math.floor((performance.now() - start) * 1000) / 1000;
  return {ms, ...ranks(hits,task), attempts, branches:replies.map(r => ({
    ...r.evidence, hits:r.hits.map(h => [h.batch_id,h.video_id,h.source_frame_idx,h.timestamp_ms])
  }))};
}

function orders() {
  if (current) return [["parallel"]];
  if (speed) return [["previous","parallel"], ["parallel","previous"]];
  if (!baseline && !warm) return [["single","parallel"], ["parallel","single"]];
  // Every six tasks cover every order. Each half-block balances first position.
  const a = "single", b = baseline ? "legacy" : "parallel", c = baseline ? "parallel" : "serial";
  return [[a,b,c], [b,c,a], [c,a,b], [a,c,b], [c,b,a], [b,a,c]];
}

async function main() {
  if (input === "--summary") {
    assert(output && positional.length === 2 && !baseline && !warm);
    summarize(readRows(output));
    return;
  }
  assert(input && output && positional.length <= 4 && /^\d{1,5}$/.test(port) && +port > 0 && +port <= 65535 &&
    Number.isSafeInteger(+limit) && +limit > 0);
  const tasks = selectTasks(JSON.parse(fs.readFileSync(input, "utf8")));
  assert(tasks.length);
  // Reproducible shuffle, then alternate which arm sees the original text first.
  let seed = 1229;
  for (let i=tasks.length-1; i>0; i--) {
    seed = (Math.imul(seed,1664525)+1013904223) >>> 0;
    const j = Math.floor(seed / 2**32 * (i+1));
    [tasks[i],tasks[j]] = [tasks[j],tasks[i]];
  }
  const cases = tasks.slice(0, +limit);
  console.log(cases.length, "eligible tasks selected");
  const schedule = orders();
  const fd = fs.openSync(output, "wx"), rows = [];
  try {
    for (const [i,{task,queries,legacy}] of cases.entries()) {
      const modes = schedule[i % schedule.length];
      if (warm) await measure(task, [...new Set([task.query, ...queries, ...(legacy || [])])], "serial");
      const row = {id:task.id, split:task.split, batch_filters:task.batch_filters, query:task.query,
        queries, legacy_queries:legacy, modes};
      for (const mode of modes) row[mode] = await measure(task, mode === "legacy" ? legacy : queries, mode);
      fs.writeSync(fd, JSON.stringify(row)+"\n");
      rows.push(row);
      console.log(i+1, task.id, ...modes.map(mode => mode + "=" + row[mode].ms + "ms"));
    }
  } finally { fs.closeSync(fd); }
  summarize(rows);
}
main().catch(e => { console.error(e); process.exitCode = 1; });
