// Video review lives outside the single-frame answer and DRES selection stores.
window.createVideoReview = ({api, el, button, image, clock, inspect, openViewer, ensureQA, forget}) => {
  const dialog = document.getElementById("video-review");
  const $ = (id) => document.getElementById("vr-" + id);
  const stamp = (ms) => clock(ms) + "." + String(ms % 1000).padStart(3, "0");
  const evidenceId = (i) => "E" + String(i + 1).padStart(2, "0");
  const note = (text) => { $("status").textContent = text; };
  const question = () => $("question").value.trim();
  const pageSize = 24;
  let s, job, playback;
  const ordered = () => [...s.pins.values()].sort((a, b) => a.index - b.index);
  const rows = () => s.tab === "time" ? s.page.frames : s.tab === "rank" ? s.ranked : ordered();
  const scope = () => ({candidate_id: s.candidate, snapshot_id: s.page.snapshot_id, question: question()});

  function clearResult() {
    $("result").hidden = true;
    $("result").replaceChildren();
  }

  function syncControls() {
    const busy = !!job;
    const sending = job?.kind === "answer";
    $("stop").hidden = !busy || sending;
    $("question").disabled = $("alternate").disabled = $("budget").disabled = sending;
    $("find").disabled = busy || !s.page?.search_supported || !question();
    $("preview").disabled = busy || s.pins.size < 2 || !question() || !s.anchor?.available;
    $("pin").disabled = busy || !s.current?.available || s.current.index === s.anchor.index
      || (s.pins.size >= 16 && !s.pins.has(s.current.index));
    $("restore").disabled = $("anchor").disabled = busy;
    $("browse").inert = busy;
  }

  function stop() {
    if (job) job.controller.abort();
    job = null;
    syncControls();
  }

  // Only the latest operation in the current dialog may change the view.
  async function run(kind, message, load, commit) {
    stop();
    const token = {kind, controller: new AbortController()};
    job = token;
    syncControls();
    note(message);
    try {
      const result = await load(token.controller.signal);
      if (job === token && dialog.open) commit(result);
    } catch (error) {
      if (job !== token || !dialog.open) return;
      if (error.status === 404) forget(s.frame);
      const messages = {
        qa_video_vectors_unavailable: "No local vectors. Browse the timeline instead.",
        qa_video_search_unavailable: "Unable to rank local frames. You can still browse.",
        qa_video_changed: "The video changed. Close and reopen to refresh.",
        video_preview_changed: "Preview changed or expired. Review the images again.",
        payload_too_large: "The images are too large. Remove some and try again.",
        qa_search_missing: "Session expired. Close and reopen to start again.",
      };
      note(messages[error.detail?.code] || error.message);
      if (kind === "answer") {
        $("transfer").textContent = error.status >= 400 && error.status < 429
          ? "Transfer refused. Review again." : "Delivery unconfirmed. No automatic retry.";
      }
    } finally {
      if (job === token) stop();
    }
  }

  function openDetails(frame) {
    dialog.close();
    inspect({...frame, kind: "frame"});
  }

  function showFrame(f) {
    s.current = f;
    const photo = f.available ? image(f) : null;
    if (photo) photo.loading = "eager";
    $("photo").replaceChildren(photo || "Image unavailable");
    $("photo").disabled = $("open").disabled = !f.available;
    $("caption").textContent = "#" + f.keyframe_ordinal + "  ·  " + stamp(f.timestamp_ms)
      + (f.source_frame_idx == null ? "" : "  ·  frame " + f.source_frame_idx);
    $("asr").textContent = "ASR  ·  " + (f.asr || (f.asr_unavailable ? "Transcript unavailable." : "No speech at this time."));
    $("asr").scrollTop = 0;
    $("seek").value = f.timestamp_ms;
    $("seek").setAttribute("aria-valuetext", stamp(f.timestamp_ms));
    $("target").value = stamp(f.timestamp_ms);
    $("back").disabled = f.index === 0;
    $("forward").disabled = $("play").disabled = f.index === s.page.total - 1;
    $("pin").textContent = f.index === s.anchor.index ? "Anchor" : s.pins.has(f.index) ? "Remove" : "+ Evidence";
    for (const node of dialog.querySelectorAll("[data-vr-index]")) {
      node.setAttribute("aria-current", String(Number(node.dataset.vrIndex) === f.index));
    }
    syncControls();
  }

  function tile(f, label) {
    const node = button("", "vr-tile", () => showFrame(f));
    node.dataset.vrIndex = f.index;
    node.title = "#" + f.keyframe_ordinal + " · " + stamp(f.timestamp_ms);
    node.append(f.available ? image(f) : el("span", "vr-missing", "Unavailable"), el("span", "", label));
    if (s.anchor.index === f.index) node.append(el("b", "", "Anchor"));
    else if (s.pins.has(f.index)) node.append(el("b", "", "✓"));
    return node;
  }

  function draw(tab, current, reset = true) {
    s.tab = tab;
    const frames = rows();
    for (const mode of ["rank", "time", "set"]) $(mode).setAttribute("aria-pressed", String(tab === mode));
    $("rank").disabled = !s.ranked.length;
    $("set").disabled = !s.pins.size;
    $("prev").disabled = tab !== "time" || s.page.offset === 0;
    $("next").disabled = tab !== "time" || s.page.next_offset == null;
    $("range").textContent = tab === "time"
      ? (s.page.offset + 1) + "–" + (s.page.offset + frames.length) + " of " + s.page.total
      : frames.length + (tab === "rank" ? " matches" : " selected");
    const sy = $("grid").scrollTop, sx = $("tray").scrollLeft;
    $("grid").replaceChildren(...frames.map((f, i) => tile(f,
      (tab === "rank" ? (i + 1) + ".  " : "") + "#" + f.keyframe_ordinal + " · " + clock(f.timestamp_ms))));
    $("count").textContent = "Evidence · " + s.pins.size + " / 16";
    $("tray").replaceChildren(...ordered().map((f, i) => tile(f, evidenceId(i) + " · " + clock(f.timestamp_ms))));
    $("tray").scrollLeft = sx;
    showFrame(current);
    if (!reset) $("grid").scrollTop = sy;
    else {
      $("grid").scrollTop = 0;
      reveal();
    }
  }

  function reveal(stepping = false) {
    const active = $("grid").querySelector('[aria-current="true"]');
    if (!active) return;
    const box = $("grid").getBoundingClientRect(), rect = active.getBoundingClientRect();
    if (rect.top < box.top || rect.bottom > box.bottom) {
      const smooth = stepping && !matchMedia("(prefers-reduced-motion: reduce)").matches;
      $("grid").scrollBy({
        top: rect.top - box.top - (box.height - rect.height) / 2,
        behavior: smooth ? "smooth" : "instant",
      });
    }
  }

  function page(params = {}, target) {
    const state = s;
    return run("page", "Reading local timeline…", async (signal) => {
      if (!state.session) Object.assign(state, await ensureQA(state.frame, state.frame.video_id));
      const get = () => {
        state.base = "/v1/qa/search/" + encodeURIComponent(state.session) + "/video";
        const query = new URLSearchParams({candidate_id: state.candidate, limit: pageSize, ...params});
        if (state.page) query.set("snapshot_id", state.page.snapshot_id);
        return api(state.base + "/frames?" + query, {signal});
      };
      try {
        return await get();
      } catch (error) {
        if (state.page || error.detail?.code !== "qa_search_missing" || signal.aborted) throw error;
        forget(state.frame);
        Object.assign(state, await ensureQA(state.frame, state.frame.video_id));
        return get();
      }
    }, (data) => {
      s.page = data;
      if (!s.anchor) {
        s.anchor = data.frames.find(f => f.index === data.anchor_index);
        s.proposal = s.anchor.available ? [s.anchor] : [];
        restore();
        $("scope").textContent = data.batch_id + " / " + data.video_id + "  ·  " + data.total
          + " keyframes  ·  anchor #" + s.anchor.keyframe_ordinal + " at " + stamp(s.anchor.timestamp_ms);
        $("seek").min = data.first_ms;
        $("seek").max = data.last_ms;
        $("transfer").textContent = data.transfer_enabled ? "0 images sent" : "Local only · Gemini transfer off";
        $("preview").hidden = !data.transfer_enabled;
        $("search").hidden = !data.search_supported && !data.transfer_enabled;
        $("rank").hidden = $("find").hidden = $("more").hidden = !data.search_supported;
        $("body").hidden = false;
        $("review").scrollTop = $("tray").scrollLeft = 0;
      }
      draw("time", data.frames.find(f => f.index === (target ?? data.nearest_index)) || data.frames[0]);
      note(params.at_ms != null ? "Nearest keyframe · " + (data.delta_ms > 0 ? "+" : "") + data.delta_ms + " ms"
        : data.search_supported ? ""
        : "Timeline only · no local search vectors for this video.");
    });
  }

  function restore() {
    s.pins = new Map(s.proposal.map(f => [f.index, f]));
  }

  // A millisecond step on the range input often resolves to the same saved image.
  // Navigate by timeline index, even for irregular gaps and equal timestamps.
  async function step(direction) {
    const target = s.current.index + direction;
    if (job || target < 0 || target >= s.page.total) return;
    const state = s, focus = document.activeElement;
    const frame = s.page.frames.find(f => f.index === target);
    if (!frame) {
      await page({offset: Math.floor(target / pageSize) * pageSize}, target);
    } else if (s.tab !== "time") {
      draw("time", frame);
    } else {
      showFrame(frame);
      reveal(true);
    }
    // Page loads make the browser pane inert. Keep keyboard navigation working
    // across that boundary, without stealing focus back from the question box.
    if (state === s && dialog.open && !job && document.activeElement === document.body) {
      (focus.isConnected && !focus.disabled ? focus : $("seek")).focus({preventScroll: true});
    }
  }

  function pause() {
    if (!playback) return;
    clearTimeout(playback);
    playback = null;
    // A delayed page must not change the photo or ASR after the user pauses.
    if (job?.kind === "page") {
      stop();
      note("Playback paused.");
    }
    $("play").textContent = "▶";
    $("play").setAttribute("aria-pressed", "false");
    $("play").title = "Play saved keyframes";
  }

  function play() {
    if (!dialog.open || document.hidden || job || $("play").disabled) return pause();
    $("play").textContent = "Ⅱ";
    $("play").setAttribute("aria-pressed", "true");
    $("play").title = "Pause keyframes";
    // Wait for the new page before scheduling the next tick. A failed page
    // request stops playback instead of automatically retrying indefinitely.
    const token = playback = setTimeout(async () => {
      if (!dialog.open || document.hidden || job) return pause();
      const before = s.current.index;
      await step(1);
      if (playback === token) {
        if (s.current.index === before + 1) play();
        else pause();
      }
    }, 900);
  }

  function editQuestion() {
    if (job?.kind === "answer") return;
    if (job && job.kind !== "page") stop();
    clearResult();
    if (s.ranked.length) {
      s.ranked = [];
      s.proposal = s.anchor.available ? [s.anchor] : [];
      draw(s.tab === "rank" ? "time" : s.tab, s.current);
      note("Keeping the current evidence until you run a new search.");
    }
    syncControls();
  }

  $("search").onsubmit = (event) => {
    event.preventDefault();
    if ($("find").disabled) return;
    clearResult();
    const body = {...scope(), alternate: $("alternate").value.trim(), budget: Number($("budget").value)};
    run("find", "Ranking this video locally…",
      signal => api(s.base + "/evidence", {method: "POST", body, signal}), data => {
        s.ranked = data.ranked;
        s.proposal = data.selected;
        restore();
        draw("rank", s.ranked[0] || s.anchor);
        note(data.inspected + " / " + data.total + " searched · " + (data.total - data.viewable)
          + " missing images · " + (data.viewable - data.inspected) + " without vectors · " + Math.round(data.elapsed_ms) + " ms");
      });
  };

  function resultBox(...parts) {
    $("result").replaceChildren(...parts);
    $("result").hidden = false;
    $("result").scrollIntoView({block: "nearest"});
  }

  function answer(data, frames) {
    const parts = [el("strong", "", "Gemini · " + data.status)];
    if (data.answer) parts.push(el("p", "", data.answer));
    for (const observation of data.observations) {
      const row = el("p", "", observation.claim + " ");
      for (const id of observation.evidence_ids) {
        const f = frames[data.sent_ids.indexOf(id)];
        row.append(button(id + " · " + stamp(f.timestamp_ms), "ghost", () => {
          showFrame(f);
          $("review").scrollTop = 0;
        }));
      }
      parts.push(row);
    }
    for (const missing of data.missing) parts.push(el("p", "", "Missing · " + missing));
    if (data.next_query) parts.push(el("p", "", "Suggested local search · " + data.next_query));
    $("transfer").textContent = data.sent_ids.length + " sent · " + Object.keys(data.citations).length + " cited";
    resultBox(...parts);
    note("No answer submitted.");
  }

  $("preview").onclick = () => {
    clearResult();
    const frames = ordered();
    const body = {...scope(), indices: frames.map(f => f.index)};
    run("preview", "Preparing local preview…",
      signal => api(s.base + "/preview", {method: "POST", body, signal}), data => {
        const confirm = button("Send " + frames.length + " images and question to Gemini", "primary", () => {
          if (job) return;
          clearResult();
          $("transfer").textContent = "Sending · closing cannot recall the request";
          const payload = {...body, consent_token: data.consent_token, allow_external_frame_transfer: true};
          run("answer", "Waiting for Gemini…",
            signal => api(s.base + "/answer", {method: "POST", body: payload, signal}), value => answer(value, frames));
        });
        const cancel = button("Cancel", "ghost", () => { clearResult(); note("Preview dismissed."); });
        resultBox(el("strong", "", data.model + " · " + data.payload_bytes.toLocaleString() + " bytes"),
          el("p", "", body.question),
          el("p", "", "All images in Evidence, their times and the anchor marker. No ASR. Valid for " + data.expires_in_seconds + " s."),
          confirm, cancel);
        note("Review the exact evidence set before sending.");
      });
  };

  $("question").oninput = $("alternate").oninput = $("budget").onchange = editQuestion;
  $("more").onclick = () => {
    $("extra").hidden = !$("extra").hidden;
    $("more").setAttribute("aria-expanded", String(!$("extra").hidden));
  };
  $("jump").onsubmit = (event) => {
    event.preventDefault();
    const match = /^(\d{1,5}):([0-5]\d)(?:\.(\d{1,3}))?$/.exec($("target").value.trim());
    if (!match) return note("Enter minutes and seconds, for example 5:14.250.");
    page({at_ms: (Number(match[1]) * 60 + Number(match[2])) * 1000 + Number((match[3] || "").padEnd(3, "0"))});
  };
  $("back").onclick = () => step(-1);
  $("forward").onclick = () => step(1);
  $("play").onclick = () => playback ? pause() : play();
  $("seek").oninput = () => {
    pause();
    $("target").value = stamp(Number($("seek").value));
    $("seek").setAttribute("aria-valuetext", $("target").value);
  };
  $("seek").onchange = () => page({at_ms: Number($("seek").value)});
  $("prev").onclick = () => page({offset: Math.max(0, s.page.offset - pageSize)});
  $("next").onclick = () => page({offset: s.page.next_offset});
  $("anchor").onclick = () => page({}, s.anchor.index);
  $("photo").onclick = () => {
    const available = rows().filter(f => f.available);
    if (!available.some(f => f.index === s.current.index)) available.unshift(s.current);
    openViewer(s.current, available, openDetails);
  };
  $("open").onclick = () => openDetails(s.current);
  $("stop").onclick = () => { stop(); note("Cancelled. No images sent by this action."); };
  $("restore").onclick = () => {
    clearResult();
    restore();
    draw(s.tab, s.current, false);
  };
  $("pin").onclick = () => {
    clearResult();
    if (!s.pins.delete(s.current.index)) s.pins.set(s.current.index, s.current);
    draw(s.tab, s.current, false);
  };
  for (const tab of ["time", "rank", "set"]) {
    $(tab).onclick = () => {
      if (tab === "time" && !s.page.frames.some(f => f.index === s.current.index)) {
        return page({offset: Math.floor(s.current.index / pageSize) * pageSize}, s.current.index);
      }
      draw(tab, s.current);
    };
  }
  dialog.addEventListener("click", e => { if (e.target !== $("play")) pause(); }, true);
  dialog.addEventListener("focusin", e => { if (e.target.matches("input, select, textarea")) pause(); });
  window.addEventListener("blur", pause);
  document.addEventListener("visibilitychange", pause);
  dialog.addEventListener("keydown", e => {
    const seeking = e.target === $("seek");
    if (!s.page || job || e.ctrlKey || e.metaKey || e.altKey || e.isComposing
      || (!seeking && e.target.matches("input, select, textarea, [contenteditable]"))) return;
    const shortcut = e.key === "<" || e.key === ">";
    if (!shortcut && !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    e.preventDefault();
    pause();
    const direction = e.key === "ArrowLeft" || e.key === "<" ? -1 : 1;
    if (shortcut || seeking || $("transport").contains(e.target) || s.tab === "time") return step(direction);
    const frames = rows(), i = frames.findIndex(f => f.index === s.current.index);
    const next = i < 0 ? frames[0] : frames[i + direction];
    if (next) {
      showFrame(next);
      reveal(true);
    }
  });
  dialog.addEventListener("close", () => {
    if (!dialog.open) { pause(); stop(); clearResult(); }
  });

  return (frame, ask) => {
    pause();
    s = {frame, pins: new Map(), ranked: []};
    $("scope").textContent = frame.video_id;
    $("body").hidden = $("extra").hidden = true;
    $("more").setAttribute("aria-expanded", "false");
    $("search").reset();
    $("search").hidden = $("more").hidden = $("find").hidden = false;
    clearResult();
    dialog.showModal();
    dialog.scrollTop = 0;
    if (ask) $("question").focus({preventScroll: true});
    page();
  };
};
