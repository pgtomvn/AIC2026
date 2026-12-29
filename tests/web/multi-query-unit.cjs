// Offline, dependency free: node tests/web/multi-query-unit.cjs
"use strict";
const assert = require("node:assert/strict");
const test = require("node:test");
require("../../app/web/search-clues.js");
const {plan, fuse, run} = MultiQuery;

test("keep the opening, isolate visual details, and deduplicate cumulative hints", () => {
  const first = "A small boat floats on a lake.";
  const detail = "Two people wearing red and yellow walk behind it.";
  const prompt = first + " " + detail;
  assert.deepEqual(plan(prompt), [prompt, first, detail]);
  assert.deepEqual(plan(first + "\n" + prompt), [prompt, first, detail]);
  assert.deepEqual(plan(prompt.toLowerCase()), [prompt, first, detail].map(q => q.toLowerCase()));
  const longer = prompt + " Someone starts to wave. The camera moves slowly.";
  assert.deepEqual(plan(longer), [longer, first, detail, longer.slice(first.length + 1)]);
  const longTail = prompt + " " + "It is raining ".repeat(20) + "today.";
  assert.deepEqual(plan(longTail), [longTail, first, detail]);
});

test("a departing subject can reveal a different final view against the same backdrop", () => {
  const prompt = "A silhouette stands against a red background. " +
    "The dancer moves out of frame, leaving only a yellow chair.";
  assert.equal(plan(prompt).at(-1), "A yellow chair against a red background.");
});

test("only split substantial independent clauses and keep the full description", () => {
  const a = "The storm clouds above the lake grow darker as evening falls";
  const b = "the ferry approaches the harbor on the right of the image.";
  const text = a + " while " + b;
  assert.deepEqual(plan(text), [text, a, b]);
  for (const q of ["A dog. Another dog.", a, a + " >> " + b,
    "Một người phụ nữ cầm ô đi qua đường. Xe buýt chạy phía sau.",
    "Mot nguoi di qua duong. Hai nguoi dang mac ao do nhin nhau."]) {
    assert.deepEqual(plan(q), [q]);
  }
});

const hit = (video, index = 10, batch = "vbs-v3c") => Object.freeze({
  video_id:video, batch_id:batch, source_frame_idx:index, timestamp_ms:index * 40,
  keyframe_ordinal:index + 1, rank:99, conventional_rank:2, fused_score:123,
});
test("one vote per frame per query, with collection boundaries and stable ties", () => {
  const x = hit("x"), y = hit("y"), z = hit("z");
  const other = hit("x",10,"vbs-mvk1"), later = hit("x",11);
  const list = fuse([[x, y, x, other], [z, y, later]], 5);
  assert.deepEqual(list.map(h => h.video_id), ["y","x","x","z","x"]);
  assert.equal(list[2].batch_id, "vbs-mvk1");
  assert.equal(list[0].fused_score, 3/14);
  assert.equal(list[1].fused_score, 2/13);
  assert.equal(list[0].keyframe_ordinal, y.keyframe_ordinal);
  assert.deepEqual(list[0].query_ranks, {0:2,1:2});
  assert.equal(list[0].conventional_rank, undefined);
  assert.deepEqual(list.map(h => h.rank), [1,2,3,4,5]);
  assert.deepEqual(fuse([[x,y],[z,y]],1), [list[0]]);
});

test("late hints can promote a candidate without replacing the original 50", () => {
  const core = Array.from({length:50}, (_, i) => hit("clip" + i));
  const newHit = hit("unrelated");
  const list = fuse([core, [], [], [newHit, core[1]]], 50);
  assert.equal(list[0].video_id, core[1].video_id);
  assert.equal(list[0].fused_score, 2/14 + 0.5/14);
  assert.deepEqual(list[0].query_ranks, {0:2, 3:2});
  assert.deepEqual(new Set(list.map(h => h.video_id)), new Set(core.map(h => h.video_id)));
  assert.equal(fuse([[], [], [], [newHit]], 50)[0].video_id, newHit.video_id);
});

test("a close leading pair uses the shortlist score without disturbing the rest or exact ties", async () => {
  const [a,b,c,d] = ["a","b","c","d"].map(v => hit(v));
  const lists = [[a,b,c], [b,d,a], [c]];
  const r = await run(["full","opening","detail"], (_,i) => ({hits:lists[i]}), 50);
  assert.equal(r.multi_query.closePair, true);
  assert.deepEqual(r.hits.map(h => h.video_id), ["b","a","c","d"]);
  assert.equal(r.hits[0].rank, 1);
  assert.equal(r.hits[0].fused_score, 2/14 + 1/13);
  assert.equal(fuse(lists, 1)[0].video_id, "b");
  assert.equal(fuse([[a,b], [a,b], []], 2)[0].video_id, "a");
  assert.deepEqual(fuse([[], [a,b], [b,a]], 2).map(h => h.video_id), ["a","b"]);
});

test("the shortlist uses equal votes even when all three original branches disagree", () => {
  const lists = ["a","b","c"].map(q => Array.from({length:50}, (_, i) => hit(q + i)));
  const list = fuse(lists, 50);
  const expected = lists.flatMap((l, i) => l.slice(0, i < 2 ? 17 : 16));
  assert.deepEqual(new Set(list.map(h => h.video_id)), new Set(expected.map(h => h.video_id)));
  assert.equal(list[0].video_id, "a0");
  assert.ok(list.findIndex(h => h.video_id === "b0") < list.findIndex(h => h.video_id === "c0"));
});

test("two complementary sentences value the full search's top rank over low overlaps", async () => {
  const q = plan("A striped umbrella is lying beside the train. A man wearing red is standing outside.");
  const winner = hit("full"), match = hit("shared");
  const lists = [[winner, hit("p"), hit("q"), match],
    [hit("a"), hit("b"), hit("c"), match], [hit("d"), hit("e"), hit("f"), match]];
  const result = await run(q, (_, i) => ({hits: lists[i]}), 50);
  assert.deepEqual(result.hits, fuse(lists, 50, q));
  assert.equal(result.hits[0].video_id, "full");
  assert.equal(result.hits[0].fused_score, 2/2);
  assert.equal(result.hits[1].fused_score, 4/5);
  assert.deepEqual(result.multi_query.weights, [2,1,1]);
});

test("partial failure retains useful evidence without relabelling another query's graph", async () => {
  const value = await run(["full","start","end"], async (q, i) => {
    if (!i) throw Error("first query unavailable");
    return {hits:[hit(q)], graph:{nodes:[q]}, evidence:{unavailable_channels:["speech"]}};
  }, 50);
  assert.deepEqual(value.multi_query.failed,[0]);
  assert.equal(value.graph, undefined);
  assert.deepEqual(value.evidence.unavailable_channels, ["speech"]);
  assert.equal(value.hits[0].video_id, "start");
  await assert.rejects(run(["a","b"], () => ({}), 50), /Missing search results/);
});

test("queued searches stop on abort", async () => {
  const calls = [];
  await assert.rejects(run(["a","b","c"], async q => {
    calls.push(q);
    throw new DOMException("cancel", "AbortError");
  }, 50), {name:"AbortError"});
  assert.deepEqual(calls, ["a","b"]);
});

test("slow V3C requests overlap without changing weights or dropping busy graph lookups", async () => {
  const queries = ["full", "opening", "detail", "later"];
  const calls = [];
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  const result = await run(queries, async (q, i) => {
    const retry = calls.includes(i);
    calls.push(i);
    if (calls.length === 4) release();
    await gate;
    if (i === 2 && !retry) return {hits:[], evidence:{graph_fallback_reason:"graph_busy"}};
    return {hits:[hit(q)]};
  }, 50, fuse, true);
  assert.deepEqual(calls, [0,1,2,3,2]);
  assert.deepEqual(result.hits, fuse(queries.map(q => [hit(q)]), 50, queries));
  assert.deepEqual(result.multi_query.failed, []);
});

test("aborting V3C before the stagger ends cancels the second pair", async () => {
  const calls = [];
  await assert.rejects(run(["a","b","c","d"], async q => {
    calls.push(q);
    throw new DOMException("cancel", "AbortError");
  }, 50, fuse, true), {name:"AbortError"});
  assert.deepEqual(calls, ["a","b"]);
});
