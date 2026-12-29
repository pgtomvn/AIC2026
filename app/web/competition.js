/* Browser-only competition helpers. No timers or speculative reads until explicitly enabled. */
"use strict";
window.createCompetition = ({api, cached, framePath, imageUrl, current, startTask, leavePractice,
  batches, canStart, download, toast}) => {
  const $ = id => document.getElementById(id);
  const grid = $("grid");
  const racing = () => document.body.classList.contains("racing");
  const details = show => {
    document.body.classList.toggle("with-details", racing() && show);
    $("show-details").setAttribute("aria-expanded", String(show && racing()));
    $("show-details").textContent = show ? "Hide details" : "Details";
  };
  function setRace(on) {
    document.body.classList.toggle("racing", on);
    $("show-details").hidden = $("close-details").hidden = !on;
    details(false);
    cancelIntent();
  }
  document.addEventListener("keydown", e => {
    const modeKey = e.key === "m" || e.key === "M" ||
      ((!e.key || e.key === "Unidentified") && e.code === "KeyM");
    if (!modeKey || e.defaultPrevented || e.repeat || e.isComposing || e.keyCode === 229 ||
        e.ctrlKey || e.altKey || e.metaKey || e.shiftKey || active() ||
        e.target.closest?.("input,textarea,select,[contenteditable]") || document.querySelector("dialog[open]")) return;
    e.preventDefault();
    setRace(!racing());
    toast(racing() ? "Race mode on" : "Race mode off");
  });
  $("show-details").onclick = () => details(!document.body.classList.contains("with-details"));
  $("close-details").onclick = () => { details(false); $("show-details").focus(); };

  // Record only known durations. Each result set owns its original measurements.
  const names = {
    response: "Search to parsed response", layout: "Search to results layout", image: "Search to first image decoded",
    total: "Server total", kis: "Text search", prepare: "Query preparation", encode: "Text encoding", qdrant: "Qdrant",
    lexical: "Text index", sqlite: "Frame lookup", temporal: "Time alignment",
    verify: "Candidate verification", raw_refine: "Video refinement",
    fusion: "Rank fusion", diversify: "Diversification", graph_topic: "Topic graph",
    graph_wait: "Waiting for topic graph", graph_object: "Object graph",
    graph_context: "Graph context", merge: "Final merge"
  };
  let visible;
  function renderTiming() {
    const box = $("timing-list");
    box.replaceChildren();
    for (const [key, label] of Object.entries(names)) {
      const ms = visible?.[key];
      if (!Number.isFinite(ms)) continue;
      const name = document.createElement("dt"), value = document.createElement("dd");
      if (key === "total") name.className = value.className = "subtotal";
      name.textContent = label;
      value.textContent = ms.toFixed(1) + " ms";
      box.append(name, value);
    }
  }
  function showTiming(values) {
    visible = values;
    $("latency").hidden = !values;
    $("latency").textContent = values ? Math.round(values.layout ?? values.response) + " ms ↗" : "";
    if ($("latency-dialog").open) renderTiming();
  }
  $("latency").onclick = () => { renderTiming(); $("latency-dialog").showModal(); };
  function measure(start, header, hits) {
    const values = {response: performance.now() - start};
    for (const field of (header || "").split(",")) {
      const match = /^\s*([a-z_]+)\s*;\s*dur=([0-9.]+)\s*$/.exec(field);
      if (match && Object.hasOwn(names, match[1]) && !["response","layout","image"].includes(match[1])
          && Number.isFinite(+match[2])) values[match[1]] = +match[2];
    }
    const trial = active() && !round.done && round.searches === 1 ? round : null;
    if (trial) trial.inTop = hits.some(frame => matches(frame, tasks[trial.index]));
    showTiming(values);
    requestAnimationFrame(() => {
      if (visible !== values) return;
      const first = grid.hidden ? null : grid.querySelector(".card img");
      $("stage").getBoundingClientRect();
      values.layout = performance.now() - start;
      if (trial === round && trial && !trial.done) trial.layout = Math.round(performance.now() - trial.start);
      showTiming(values);
      if (first) first.decode().then(() => {
        if (visible !== values || !first.isConnected || grid.hidden) return;
        values.image = performance.now() - start;
        showTiming(values);
      }).catch(() => {}); // A failed image has no successful decode time.
    });
    return values;
  }

  // Warm at most three distinct intentions per result set. A real inspection can
  // share these reads, so never abort a promise that it may have adopted.
  let generation = 0, pending, timer, loading = false;
  const attempted = new Set();
  function cancelIntent() {
    clearTimeout(timer);
    pending = null;
  }
  function resetIntent() {
    cancelIntent();
    generation++;
    attempted.clear();
  }
  const allowed = () => racing() && !document.hidden && !navigator.connection?.saveData &&
    !["slow-2g","2g"].includes(navigator.connection?.effectiveType) && !document.querySelector("dialog[open]");
  function intend(event) {
    const card = event.target.closest(".result-tile .card");
    if (!card || card === pending || event.pointerType === "touch") return;
    cancelIntent();
    if (!allowed() || attempted.size >= 3) return;
    const index = Number(card.dataset.index), hit = current(index);
    const path = framePath(hit);
    if (!path || attempted.has(path)) return;
    pending = card;
    const epoch = generation;
    timer = setTimeout(async () => {
      if (!allowed() || loading || pending !== card || !card.isConnected || current(index) !== hit) return;
      loading = true;
      attempted.add(path);
      const route = hit.batch_id === "aic26-b2" ? "neighbors" : "adjacent";
      const opts = {priority:"low"};
      try {
        const neighbors = cached("adj:"+path, () => api(path + "/" + route + "?radius=4", opts));
        const evidence = cached("ev:"+path, () => api(path + "/evidence?limit=12", opts));
        const pictures = neighbors.then(frames => {
          if (epoch !== generation || !allowed() || pending !== card || current(index) !== hit) return;
          const list = frames.frames || frames.neighbors || [];
          const i = list.findIndex(f => hit.batch_id === "aic26-b2"
            ? f.keyframe_ordinal === hit.keyframe_ordinal : f.source_frame_idx === hit.source_frame_idx);
          if (i < 0) return;
          return Promise.allSettled([list[i-1], list[i+1]].filter(Boolean).map(row => {
            const url = imageUrl({...hit, ...row, batch_id:hit.batch_id, video_id:hit.video_id});
            if (!url) return;
            const img = new Image();
            img.fetchPriority = "low";
            img.src = url;
            return img.decode();
          }));
        });
        await Promise.allSettled([pictures, evidence]);
      } finally { loading = false; }
    }, 180);
  }
  for (const type of ["pointerover","focusin"]) grid.addEventListener(type, intend);
  for (const type of ["pointerout","focusout"]) grid.addEventListener(type, event => {
    if (pending?.contains(event.target) && !pending.contains(event.relatedTarget)) cancelIntent();
  });
  document.addEventListener("visibilitychange", cancelIntent);

  // Local KIS drill. A round stays isolated from DRES until explicitly left.
  let tasks = [], round = null, tick, results = [], fileVersion = 0;
  let layoutPlan = "single", originalRace = false;
  const active = () => round !== null;
  function matches(frame, task) {
    return frame.batch_id === task.batch_id && frame.video_id === task.video_id &&
      Number.isInteger(frame.timestamp_ms) && frame.timestamp_ms >= task.start_ms && frame.timestamp_ms <= task.end_ms;
  }
  const validText = (x,n) => typeof x === "string" && x.trim() && x.length <= n;
  function parseDeck(source) {
    const {version, tasks} = JSON.parse(source);
    if (version !== 1 || !Array.isArray(tasks) || !tasks.length || tasks.length > 200) throw Error("Expected 1–200 KIS tasks in format v1.");
    const ids = new Set();
    for (const t of tasks) {
      if (!t || !validText(t.id,100) || ids.has(t.id) || !validText(t.query,8192) || t.query.includes(">>") ||
          !validText(t.video_id,256) || !validText(t.batch_id,64) || !Number.isInteger(t.start_ms) ||
          !Number.isInteger(t.end_ms) || t.start_ms < 0 || t.end_ms < t.start_ms || t.end_ms > 86400000)
        throw Error("Invalid interval, identifier or KIS description.");
      if (!batches().includes(t.batch_id)) throw Error("This collection is unavailable: " + t.batch_id);
      ids.add(t.id);
    }
    return tasks;
  }
  $("practice").onclick = () => $("practice-dialog").showModal();
  $("practice-file").onchange = async event => {
    const file = event.target.files[0], token = ++fileVersion;
    tasks = [];
    $("practice-start").disabled = true;
    $("practice-status").textContent = "";
    if (!file) return;
    try {
      if (file.size > 1024 * 1024) throw Error("Choose a JSON file under 1 MiB.");
      const input = await file.text();
      if (token !== fileVersion) return;
      tasks = parseDeck(input);
      $("practice-status").textContent = tasks.length + " rounds ready.";
      $("practice-start").disabled = false;
    } catch (e) {
      if (token === fileVersion) $("practice-status").textContent = e instanceof SyntaxError || e instanceof TypeError
        ? "Invalid practice file." : e.message;
    }
  };
  function finish(outcome) {
    if (!round || round.done) return;
    clearInterval(tick);
    const r = round, target = tasks[r.index];
    r.done = true;
    const elapsed = Math.min(30000, Math.max(0, performance.now() - r.start));
    results.push({id:target.id, outcome, elapsed_ms:Math.round(elapsed), pair:r.pair,
      first_layout_ms:r.layout ?? null, initial_target:r.inTop ?? null, first_pick_ms:r.firstPick ?? null,
      attempts:r.attempts, searches:r.searches, actions:r.actions, race:r.race});
    const msg = outcome === "correct" ? "Correct · " + (elapsed/1000).toFixed(2) + " s"
      : outcome === "timeout" ? "Time up" : "Skipped";
    $("round-feedback").textContent = msg + " · " + target.video_id + " · " +
      (target.start_ms/1000).toFixed(2) + "–" + (target.end_ms/1000).toFixed(2) + " s";
    $("round-next").textContent = r.index+1 === tasks.length ? "Results" : "Next";
    $("toast").hidden = true;
    if ($("viewer").open) $("viewer").close();
  }
  function checkTime() {
    if (!round || round.done) return false;
    const remaining = Math.max(0, 30000 - (performance.now() - round.start));
    $("round-time").textContent = Math.ceil(remaining/1000) + " s";
    $("round-bar").value = remaining/1000;
    if (!remaining) finish("timeout");
    return remaining > 0;
  }
  function attempt(frame) {
    if (!checkTime()) { toast("Round over. Choose Next or end practice."); return; }
    const t = tasks[round.index];
    round.attempts++;
    round.firstPick ??= Math.round(performance.now() - round.start);
    if (matches(frame, t)) {
      finish("correct");
    } else {
      $("round-feedback").textContent = "Try another frame · " + round.attempts + " missed";
      if ($("viewer").open) $("viewer").close();
    }
  }
  function begin(index) {
    $("toast").hidden = true;
    // AB then BA. Counterbalance the same locked deck across two independent players.
    const position = index - tasks.length % 2;
    const pair = layoutPlan === "single" ? null : Math.floor(position/2) + 1;
    if (pair) setRace((position % 4 === 0 || position % 4 === 3) === (layoutPlan === "race"));
    round = {index, pair, attempts:0, actions:0, searches:0, start:performance.now(), done:false, race:racing()};
    const label = pair === 0 ? "Warm-up" : pair ? (racing() ? "Race" : "Normal") : "Practice";
    $("round-index").textContent = label + " " + (index+1) + "/" + tasks.length;
    $("round-next").textContent = "Skip";
    $("round-feedback").textContent = "Select to check · DRES off";
    checkTime();
    tick = setInterval(checkTime, 100);
    startTask(tasks[index].query);
  }
  function isolate(enabled) {
    $("round").hidden = !enabled;
    $("practice").hidden = enabled;
    for (const id of ["selection-open","dres-open"]) $(id).disabled = enabled;
    $("chat-form").inert = enabled;
    $("chat-input").disabled = enabled;
  }
  $("practice-start").onclick = () => {
    if (!canStart()) { $("practice-status").textContent = "Finish the current request first."; return; }
    if (!tasks.length) return;
    const plan = $("practice-layout").value;
    if (plan !== "single" && tasks.length < 2) {
      $("practice-status").textContent = "Choose at least two questions to compare layouts.";
      return;
    }
    if (plan !== "single" && new Set(tasks.map(t => t.query.trim().replace(/\s+/g," ").toLowerCase())).size !== tasks.length) {
      $("practice-status").textContent = "Use distinct questions to compare layouts.";
      return;
    }
    layoutPlan = plan;
    originalRace = racing();
    $("practice-dialog").close();
    results = [];
    $("practice-summary").replaceChildren();
    $("practice-save").hidden = true;
    isolate(true);
    begin(0);
  };
  function comparison(summary) {
    const pairs = Math.floor(results.filter(r => r.pair > 0).length / 2);
    const note = document.createElement("p");
    note.textContent = pairs + " complete pairs";
    note.title = "Excludes warm-up and incomplete pairs. Times cover correct rounds only.";
    summary.append(note);
    if (!pairs) return;
    const table = document.createElement("table");
    table.setAttribute("aria-label","Results by layout");
    const header = table.createTHead().insertRow();
    for (const name of ["Layout","Correct","Median","Misses","Actions"]) {
      const cell = document.createElement("th");
      cell.scope = "col";
      cell.textContent = name;
      header.append(cell);
    }
    const body = table.createTBody();
    for (const race of [false,true]) {
      const rows = results.filter(r => r.pair > 0 && r.pair <= pairs && r.race === race);
      const times = rows.filter(r => r.outcome === "correct").map(r => r.elapsed_ms).sort((a,b)=>a-b);
      const mid = Math.floor(times.length/2);
      const seconds = times.length ? ((times[mid]+times[Math.floor((times.length-1)/2)])/2000).toFixed(2)+" s" : "—";
      const row = body.insertRow();
      const total = key => rows.reduce((sum,r)=>sum+r[key],0);
      for (const value of [race ? "Race" : "Normal", times.length+"/"+pairs, seconds,
        total("attempts")-times.length, total("actions")]) row.insertCell().textContent = value;
    }
    summary.append(table);
  }
  function stop() {
    if (!active()) return;
    if (checkTime()) finish("skipped");
    round = null;
    leavePractice();
    setRace(originalRace);
    isolate(false);
    const summary = $("practice-summary");
    const correct = results.filter(r => r.outcome === "correct");
    const list = document.createElement("ol");
    for (const r of results) {
      const item = document.createElement("li");
      const prefix = r.pair === 0 ? "Warm-up" : r.race ? "Race" : "Normal";
      item.textContent = prefix + " · " + r.id + " · " + r.outcome + " · " + (r.elapsed_ms/1000).toFixed(2) +
        " s · " + r.attempts + " picks · " + r.searches + " searches · " + r.actions + " actions";
      list.append(item);
    }
    const title = document.createElement("h3");
    title.textContent = correct.length + "/" + results.length + " correct within 30 s";
    summary.replaceChildren(title);
    if (layoutPlan !== "single") {
      title.textContent = "Layout comparison";
      comparison(summary);
      const section = document.createElement("details"), label = document.createElement("summary");
      label.textContent = "All rounds (" + results.length + ")";
      section.append(label,list);
      summary.append(section);
    } else summary.append(list);
    $("practice-save").hidden = false;
    $("practice-dialog").showModal();
  }
  $("round-next").onclick = () => {
    if (!active()) return;
    if (checkTime()) finish("skipped");
    if (round.index+1 < tasks.length) begin(round.index+1);
    else stop();
  };
  $("round-stop").onclick = stop;
  $("practice-save").onclick = () => download(new Blob([JSON.stringify({version:1, layoutPlan, results},null,2)],
    {type:"application/json"}), "kis-practice-results.json");
  function countAction(e) {
    if (round && !round.done && !e.target.closest?.("#round") && checkTime()) round.actions++;
  }
  document.addEventListener("pointerdown", countAction, true);
  document.addEventListener("keydown", e => {
    if (e.repeat || e.isComposing || ["Shift","Control","Alt","Meta"].includes(e.key)) return;
    if (e.target.matches?.("input,textarea") && e.key.length === 1 && !e.ctrlKey && !e.metaKey) return;
    countAction(e);
  }, true);
  return {details, measure, showTiming, resetIntent, cancelIntent, active, attempt,
    searching() { if (checkTime()) round.searches++; }};
};
