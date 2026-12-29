/* EviBind Browser: a buildless, same-origin client. No retrieval model runs here. */
"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const SVG_NS = "http://www.w3.org/2000/svg";
  const QA_SPEC = "aic-2026-visual-qa-general-text-provisional-v1";
  const FRAME_TOP_K = 50;
  const SEQUENCE_TOP_K = 20;
  const DRES_CONTESTANT = new URLSearchParams(window.location.search).get("contestant")?.trim() || "";

  const state = {
    mode: "kis",
    hits: [],            // frames from conventional or graph search
    graph: null,         // {nodes, edges, subgraph_size, query_graphs}
    graphKind: null,     // "topic" | "object" | null
    view: "grid",
    groupVideos: false,
    relations: new Set(["NEXT"]),
    selected: null,      // inspected item (topic node or frame)
    answers: new Map(),  // frameKey -> answer record
    pins: [],
    history: [],         // saved turns of the current search, restored by Undo without searching
    recent: [],          // short-lived references, never persisted across tabs
    frameInfo: null,
    turn: -1,
    capabilities: null,
    searchSeq: 0,
    inspectSeq: 0,
    request: null,
    viewBox: null,
    cache: new Map(),
  };

  // ---------- small helpers ----------
  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function svg(tag, attributes = {}, text) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, String(value));
    if (text !== undefined) node.textContent = String(text);
    return node;
  }
  function button(text, className, action, label) {
    const node = el("button", className, text);
    node.type = "button";
    if (label) node.setAttribute("aria-label", label);
    node.addEventListener("click", action);
    return node;
  }
  function clock(ms) {
    if (!Number.isFinite(ms)) return "";
    const seconds = Math.max(0, Math.floor(ms / 1000));
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
  }
  function seconds(ms) { return Number.isFinite(ms) ? (ms / 1000).toFixed(2) : "?"; }
  function now() { return new Date().toLocaleTimeString(); }
  function frameKey(frame) {
    return [frame.batch_id, frame.video_id, frame.source_frame_idx, frame.keyframe_ordinal ?? ""].join(":");
  }
  function identity(frame) {
    const value = {batch_id: frame.batch_id, video_id: frame.video_id, source_frame_idx: frame.source_frame_idx};
    if (frame.keyframe_ordinal != null) value.keyframe_ordinal = frame.keyframe_ordinal;
    return value;
  }
  function framePath(frame) {
    if (!frame?.batch_id || !frame.video_id) return null;
    const batch = encodeURIComponent(frame.batch_id), video = encodeURIComponent(frame.video_id);
    if (frame.batch_id === "aic26-b2") {
      return Number.isInteger(frame.keyframe_ordinal) && frame.keyframe_ordinal > 0
        ? `/v1/keyframes/${batch}/${video}/${frame.keyframe_ordinal}` : null;
    }
    return Number.isInteger(frame.source_frame_idx) && frame.source_frame_idx >= 0
      ? `/v1/frames/${batch}/${video}/${frame.source_frame_idx}` : null;
  }
  function imageUrl(frame) { const path = framePath(frame); return path ? `${path}/image` : ""; }
  function image(frame) {
    const node = el("img");
    node.alt = `${frame.video_id ?? ""} ${clock(frame.timestamp_ms ?? frame.start_ms)}`;
    node.loading = "lazy";
    node.decoding = "async";
    const url = imageUrl(frame);
    if (url) node.src = url;
    return node;
  }
  function frameOf(item) {
    // Topic nodes and frames share the canonical identity fields.
    return {
      batch_id: item.batch_id, video_id: item.video_id, source_frame_idx: item.source_frame_idx,
      keyframe_ordinal: item.keyframe_ordinal ?? undefined,
      timestamp_ms: item.timestamp_ms ?? item.start_ms,
    };
  }
  let toastTimer;
  function toast(message) {
    $("toast").textContent = message;
    $("toast").hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3500);
  }
  const FRIENDLY_ERRORS = {
    frame_text_unavailable: "This text index is missing or unreadable. Remove the phrase marks for a scene search.",
    frame_caption_unavailable: "The caption index is unavailable for this collection. Try another collection or remove the caption phrase.",
    frame_text_wrong_collection: "These phrases need a different collection. Choose All, or use V3C for OCR and speech.",
    speech_unavailable: "The V3C speech index is unavailable. Retry or remove the speech phrase.",
    clue_rank_unavailable: "Scene ranking is unavailable. Try just the marked phrases.",
    clues_disjoint: "Caption covers MVK1. Search V3C OCR and ASR separately from Caption.",
    qa_all_providers_failed: "Gemini could not answer. Please ask again.",
    gemini_timeout: "Gemini did not answer in time. Please ask again.",
    rate_limited: "The Gemini quota for today is used up. Enable billing for the API key or try again later.",
    server_unavailable: "Gemini is temporarily unavailable. Please ask again.",
    network_unreachable: "Gemini cannot be reached from this network.",
    auth_or_permission: "The Gemini API key was rejected.",
    runtime_warming: "The search engine is still starting. Try again in a moment.",
    query_model_busy: "The local model is working on another query. Try again shortly.",
    query_model_unavailable: "Local query splitting is unavailable. You can still search or use >> to order events.",
    query_not_splittable: "Use up to 1,200 characters in Vietnamese or English. For longer queries, separate events with >>.",
    manual_local_inference_busy: "Another request is still running. Try again in a moment.",
  };

  function errorText(error) {
    if (error?.name === "AbortError") return "Cancelled.";
    if (error instanceof TypeError) return "The local server is not reachable.";
    const code = error?.detail?.code || (typeof error?.detail === "string" ? error.detail : null);
    if (code === "runtime_not_ready") {
      const reason = error.detail.reason_code;
      if (reason === "collection_optimizing") return "Search index optimizing. Try again in 30 seconds.";
      if (reason === "service_unavailable") return "Search index unavailable. Try again in 30 seconds.";
      if (["collection_missing", "collection_not_green", "vector_dimension_mismatch", "collection_empty_for_batch"].includes(reason)) {
        return "Search index unavailable. Check the collection status and configuration.";
      }
    }
    if (code && FRIENDLY_ERRORS[code]) return FRIENDLY_ERRORS[code];
    const detail = error?.detail;
    if (detail && typeof detail === "object") return detail.message || detail.code || error.message;
    return error?.message || "Something went wrong.";
  }
  const early = window.createEarlyFrames({el, button, image, clock, frameKey, inspect});
  async function api(path, {method = "GET", body, signal, blob = false, priority, timing, streamScope, omitContext} = {}) {
    if (competition.active() && path.startsWith("/v1/dres/")) throw Error("DRES is off during practice.");
    const headers = body === undefined ? {} : {"Content-Type": "application/json"};
    if (omitContext) headers["X-EviBind-Context"] = "omit";
    if (DRES_CONTESTANT && path.startsWith("/v1/dres")) headers["X-DRES-Contestant"] = DRES_CONTESTANT;
    const response = await fetch(path, {
      method, signal, headers, priority,
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!response.ok) {
      const value = await response.json().catch(() => ({}));
      const detail = value.detail ?? value;
      const message = typeof detail === "string" ? detail : detail.message || detail.code || `HTTP ${response.status}`;
      const error = new Error(message);
      error.detail = detail;
      error.status = response.status;
      throw error;
    }
    if (timing) timing.header = response.headers.get("Server-Timing");
    if (streamScope) return early.read(response, signal, timing, streamScope);
    return blob ? response.blob() : response.json();
  }
  async function cached(key, loader) {
    if (state.cache.has(key)) return state.cache.get(key);
    // Store the in-flight read too. A slow response should not trigger a second
    // request when the operator revisits this frame or updates the selection.
    const request = loader();
    state.cache.set(key, request);
    if (state.cache.size > 120) state.cache.delete(state.cache.keys().next().value);
    try { return await request; }
    catch (error) {
      if (state.cache.get(key) === request) state.cache.delete(key);
      throw error;
    }
  }
  function queryId() { return `browser-${Date.now()}`; }
  const collections = {v3c: ["vbs-v3c"], mvk: ["vbs-mvk1", "vbs-mvk2"], lhe: ["vbs-lhe"]};
  const captionBatches = Object.values(collections).flat();
  const collectionName = batch => String(batch).replace(/^vbs-/, "").toUpperCase();
  function availableBatches(key) {
    const active = state.capabilities?.default_search_batches || [];
    return (collections[key] || []).filter((batch) => active.includes(batch));
  }
  function batches() {
    const key = $("dataset").value;
    if (key === "all") return [];
    const selected = availableBatches(key);
    if (!selected.length) throw new Error("This collection is not indexed.");
    return selected;
  }
  function setupCollections(scope) {
    const enabled = scope.length && scope.every((id) => id.startsWith("vbs-"));
    $("dataset-scope").hidden = !enabled;
    $("dataset").value = "all";
    if (!enabled) return;
    for (const option of $("dataset").options) {
      if (option.value === "all") continue;
      const ids = availableBatches(option.value);
      option.disabled = !ids.length;
      const label = ids.length === 1 && option.value === "mvk"
        ? ids[0].slice(4).toUpperCase() : option.value.toUpperCase();
      option.textContent = label + (!ids.length ? " · not indexed" : "");
    }
  }
  const scenePlaceholder = $("stage1").placeholder;
  const refinementPlaceholder = $("stage2").placeholder;
  let pasteTimer, pasteRequest;
  function syncQuery({editing = false} = {}) {
    clearTimeout(pasteTimer);
    const features = state.capabilities?.runtime_contract?.features || [];
    const vbs = !$("dataset-scope").hidden;
    const frameCaptions = features.includes("browser.frame_captions");
    const enabled = vbs && (frameCaptions || features.includes("browser.search_clues"));
    const scope = $("dataset").value === "all" ? state.capabilities?.default_search_batches || [] : batches();
    const captions = scope.filter(batch => frameCaptions ? captionBatches.includes(batch) : batch === "vbs-mvk1");
    const canUse = name => enabled && (name === "caption" ? captions.length > 0 : scope.includes("vbs-v3c"));
    const first = $("stage1").value, second = $("stage2").value;
    let parsed = {first, second, body: null};
    const hint = $("source-hint");
    if (enabled) {
      try {
        parsed = SearchClues.parse(first, second, {frameCaptions});
        const body = parsed.body;
        if (body) {
          const v3cOnly = body.ocr.length || body.asr.length;
          if (v3cOnly && !canUse("ocr")) throw Error("Choose V3C or All for OCR and speech.");
          if (body.caption.length && !canUse("caption")) throw Error("Choose MVK or All for generated captions on MVK1.");
        }
      } catch (error) {
        parsed.error = error.message;
      }
    }
    // Let users finish typing a phrase before showing validation errors.
    const error = editing ? "" : parsed.error || "";
    hint.hidden = !error;
    if (error !== hint.textContent) hint.textContent = error;
    $("unmark").hidden = !parsed.body;
    $("stage1").placeholder = canUse("ocr") ? 'e.g. a presenter "Practice Exam" \'testing mode\'' :
      canUse("caption") ? captions.includes("vbs-lhe") ? "e.g. [metal instrument] pink surface" : "e.g. divers over sand [digital camera]" :
      scenePlaceholder;
    const plain = !parsed.error && !parsed.body;
    $("stage2").placeholder = plain ? refinementPlaceholder : "Add a visual detail or another phrase";
    $("query-language").hidden = !plain || !features.includes("browser.query_language");
    $("split-query").hidden = !plain || !vbs || !features.includes("browser.vbs_decomposition");
    $("early-option").hidden = !plain || !vbs || competition.active() ||
      !features.includes("browser.progressive_search") || !window.ReadableStream || !window.TextDecoder ||
      !AbortSignal.prototype.throwIfAborted;
    $("multi-option").hidden = !plain || !vbs || competition.active() || !window.MultiQuery ||
      $("query-language").value === "vi" || !!second.trim() || first.includes(">>") || (!editing && !!state.reference);
    $("guide-clues").hidden = !canUse("ocr");
    syncSequenceWindow(plain);
    return parsed;
  }
  function changeScope() {
    state.reference = null;
    syncQuery();
    resetQueryTools();
    state.request?.abort();
    state.searchSeq++;
    state.request = null;
    busy(false);
    state.steps = null;
    clearResults("");
  }
  $("dataset").addEventListener("change", changeScope);
  let clueField = $("stage1");
  for (const id of ["stage1", "stage2"]) {
    $(id).addEventListener("focus", () => { clueField = $(id); });
    $(id).addEventListener("input", () => syncQuery({editing: true}));
  }
  // Cumulative hints often leave the opening and some details unchanged.
  // Keep only successful responses for this tab. Manual searches always refresh.
  const pasteCache = new Map();
  const pasteLifetime = 60_000;
  async function pastedBranch(key, load, signal, onReuse) {
    const now = performance.now();
    for (const [id, entry] of pasteCache) {
      if (now - entry.savedAt >= pasteLifetime) pasteCache.delete(id);
    }
    const prior = pasteCache.get(key);
    if (prior) {
      onReuse();
      return prior.value;
    }
    const value = await load();
    const evidence = value?.evidence;
    if (!signal.aborted && Array.isArray(value?.hits) && value.hits.length && evidence?.conventional_available &&
        !evidence.unavailable_channels?.length && !evidence.graph_fallback_reason) {
      pasteCache.set(key, {value, savedAt: performance.now()});
      if (pasteCache.size > 16) pasteCache.delete(pasteCache.keys().next().value);
    }
    return value;
  }
  // A paste into the middle of a description is an edit, not a new search.
  let wholePaste = false;
  $("stage1").addEventListener("paste", ({target}) => {
    wholePaste = !target.value.slice(0, target.selectionStart).trim() &&
      !target.value.slice(target.selectionEnd).trim();
  });
  function cancelPasteSearch() {
    clearTimeout(pasteTimer);
    if (pasteRequest && pasteRequest === state.request) {
      pasteRequest.abort();
      early.clear();
      if (!state.hits.length) clearResults("");
    }
  }
  $("search-form").addEventListener("input", cancelPasteSearch, true);
  $("stage1").addEventListener("input", event => {
    const replaced = wholePaste && event.inputType === "insertFromPaste";
    wholePaste = false;
    const query = event.target.value;
    if (!replaced || $("multi-option").hidden || !$("multi-enabled").checked ||
        MultiQuery.plan(query).length < 2) return;
    pasteTimer = setTimeout(() => {
      if ($("stage1").value === query && !document.querySelector("dialog[open]")) {
        searchFromForm(null, {autoPaste: true});
      }
    }, 100);
  });
  $("unmark").addEventListener("click", () => {
    if (!syncQuery().body) return;
    for (const field of [$("stage1"), $("stage2")]) field.value = SearchClues.unmark(field.value);
    resetQueryTools();
    syncQuery();
    $("stage1").focus();
  });
  // ---------- search ----------
  function syncSearchButton() {
    $("search-button").textContent = "Search";
  }
  function clearResults(message) {
    early.clear();
    state.frameInfo = null;
    $("saved-at").hidden = true;
    showMultiReport(null);
    clearTranslation();
    competition.resetIntent();
    competition.showTiming(null);
    competition.details(false);
    state.hits = []; state.sequences = null; state.graph = null; state.graphKind = null; state.selected = null;
    render(message);
    renderInspector();
    renderRefine();
  }
  function busy(active) {
    if (active) competition.cancelIntent();
    $("progress").hidden = !active;
    $("search-button").disabled = active;
    if (active) $("search-button").textContent = "Searching…";
    else syncSearchButton();
  }

  function sequenceSteps(text) {
    const steps = text.split(">>").map((step) => step.trim());
    return steps.length >= 2 && steps.length <= 20 && steps.every(Boolean) ? steps : null;
  }

  function syncSequenceWindow(plain) {
    const supported = state.capabilities?.runtime_contract?.features?.includes("trake.max_span_ms");
    const visible = plain && supported && sequenceSteps($("stage1").value);
    $("sequence-window").hidden = !visible;
    if (!visible) $("sequence-span").value = "";
  }

  const splitPreview = $("split-preview");
  let splitVersion = 0;
  function clearSplit() {
    splitVersion++;
    splitPreview.hidden = true;
    splitPreview.replaceChildren();
    $("split-query").setAttribute("aria-expanded", "false");
  }
  function clearTranslation() {
    const panel = $("query-translation");
    panel.hidden = true;
    panel.open = false;
    panel.replaceChildren();
  }
  function showMultiReport(report) {
    const panel = $("multi-report");
    panel.replaceChildren();
    panel.open = false;
    panel.hidden = !report;
    if (!report) return;
    const {queries, failed, autoPaste, weights, reused = []} = report;
    panel.dataset.warning = String(!!failed.length);
    const count = queries.length;
    const summary = failed.length ? `Combined ${count - failed.length}/${count} queries · ${failed.length} failed`
      : `Combined ${count} queries`;
    const list = el("ol");
    for (const [index, query] of queries.entries()) {
      const failure = failed.includes(index);
      const label = failure ? "Failed · " : weights?.[index] ? weights[index] + "× · " : "";
      const item = el("li", "", label + (reused.includes(index) ? "Cached · " : "") + query);
      item.dataset.failed = String(failure);
      list.append(item);
    }
    const method = weights
      ? "Weighted RRF reranks the shortlist. The full description has double weight."
      : "Ranked by reciprocal rank fusion (RRF).";
    panel.append(el("summary", "", summary), el("p", "", method), list);
    if (report.closePair) panel.append(el("p", "", "Top two within 1%. The higher shortlist score broke the tie."));
    if (reused.length) panel.append(el("p", "", "Reused recent results from this tab. Press Search to refresh."));
    if (autoPaste) panel.append(el("p", "", "Automatic searches skip DRES logging."));
  }
  function showTranslation(info, steps, reference) {
    clearTranslation();
    if (!info || $("query-language").hidden) return;
    const manual = info.translation_source === "manual";
    if (!manual && !info.failure_code && !info.translated_prompt_count && info.detected_language !== "vi") return;
    const panel = $("query-translation");
    const translated = info.translation_applied || manual;
    const unaccented = translated && !manual && info.detected_language === "vi"
      && !/[đĐ\p{M}]/u.test(($("stage1").value + $("stage2").value).normalize("NFD"));
    const label = unaccented ? "Unaccented VI · Check English" : steps && info.prompt_count
      ? `Translated ${info.translated_prompt_count || 0}/${info.prompt_count} prompts`
      : manual ? "Your English version" : translated ? "VI → EN · Review translation" : "Original only · No translation";
    panel.dataset.warning = String(unaccented || !translated || !!info.failure_code);
    panel.append(el("summary", "", label));
    if (info.failure_code) panel.append(el("p", "", `Translation unavailable (${info.failure_code}).`));
    if (steps || reference) {
      if (translated) panel.append(el("p", "", info.english_text));
    } else {
      const edit = el("textarea");
      edit.value = translated ? info.english_text || "" : "";
      edit.maxLength = 4096;
      edit.rows = 3;
      edit.placeholder = "Write the full scene in English";
      edit.setAttribute("aria-label", "English description");
      const use = button("Search with this English", "ghost small", () => {
        if (edit.value.trim()) searchFromForm(null, {english: edit.value.trim()});
      });
      const validate = () => { use.disabled = !edit.value.trim(); };
      edit.addEventListener("input", validate);
      validate();
      use.title = "Use this translation once and keep the original query";
      panel.append(edit, use);
    }
    panel.hidden = false;
  }

  function splitEditor(result, original, span) {
    const first = $("stage1"), second = $("stage2");
    const ordered = result.mode === "ordered";
    const single = result.mode === "single";
    const parts = single ? [result.parts[0], ""] : result.parts;
    const context = result.refinement || "";
    const actions = el("div", "split-options");
    const inputs = [];
    let selectedSpan = span;
    function run(query, detail, sequence) {
      if (!$("sequence-window").hidden) selectedSpan = $("sequence-span").value;
      first.value = query;
      second.value = detail;
      syncQuery();
      if (sequence) $("sequence-span").value = selectedSpan;
      searchFromForm(null, {allowMulti: false});
    }
    const values = () => inputs.map(input => input.value.trim());
    const sequence = button("Search sequence", ordered ? "primary small" : "ghost small", () => {
      run(values().join(" >> "), context, true);
    });
    const together = button("Search one scene", !ordered ? "primary small" : "ghost small", () => {
      run(values().join(". "), context, false);
    });
    const valid = text => !!text && !text.includes(">>");
    function validate() {
      const texts = values();
      sequence.disabled = !texts.every(valid) || texts.join(" >> ").length > first.maxLength;
      together.disabled = !texts.every(valid) || texts.join(". ").length > first.maxLength;
    }
    splitPreview.append(el("strong", "", single ? "One scene detected" : ordered ? "Events in order" : "Two clues in one scene"));
    for (const [index, text] of parts.entries()) {
      const input = el("textarea");
      input.rows = 2;
      input.maxLength = first.maxLength;
      input.value = text;
      input.placeholder = "Add another clue";
      input.id = "split-part-" + index;
      const label = el("label", "", "Clue " + (index + 1));
      label.htmlFor = input.id;
      const row = el("div", "split-options");
      const alone = button("Search alone", "link", () => run(input.value.trim(), "", false),
        "Search clue " + (index + 1) + " alone");
      const refresh = () => { alone.disabled = !valid(input.value.trim()); validate(); };
      row.append(label, alone);
      inputs.push(input);
      input.addEventListener("input", refresh);
      refresh();
      splitPreview.append(row, input);
    }
    if (context) splitPreview.append(el("p", "", "Shared context · " + context));
    const restore = button("Restore original query", "link", () => {
      [first.value, second.value] = original;
      syncQuery();
      $("sequence-span").value = span;
      clearTranslation();
      clearSplit();
      first.focus();
    });
    actions.append(ordered ? together : sequence, button("Dismiss", "link", clearSplit));
    splitPreview.append(ordered ? sequence : together, actions, restore);
  }

  async function suggestSplit() {
    cancelPasteSearch();
    const first = $("stage1"), second = $("stage2"), trigger = $("split-query");
    const original = [first.value, second.value];
    if (!original[0].trim()) { first.focus(); return; }
    clearSplit();
    const version = splitVersion;
    const current = () => version === splitVersion && first.value === original[0] && second.value === original[1];
    trigger.disabled = true;
    trigger.textContent = "Reading clues…";
    try {
      const steps = sequenceSteps(first.value);
      let result;
      if (first.value.includes(">>")) {
        if (!steps) throw Error("Use 2–20 non-empty steps separated by >>.");
        result = {mode: "ordered", parts: steps, refinement: original[1]};
      } else {
        if (original.some(text => text.length > 1200)) throw Error(FRIENDLY_ERRORS.query_not_splittable);
        const local = state.capabilities?.runtime_contract?.features?.includes("browser.local_split");
        result = await api("/v1/search/decompose", {method: "POST", body: {
          query: original[0], refinement: original[1], ...(local ? {strategy: "local"} : {}),
        }});
      }
      if (current()) splitEditor(result, original, $("sequence-span").value);
    } catch (error) {
      if (current()) splitPreview.replaceChildren(el("p", "", errorText(error)), button("Dismiss", "link", clearSplit));
    } finally {
      if (current()) {
        splitPreview.hidden = false;
        trigger.setAttribute("aria-expanded", "true");
      }
      trigger.disabled = false;
      trigger.textContent = "Split query locally";
    }
  }
  $("split-query").addEventListener("click", suggestSplit);
  function resetQueryTools() { clearSplit(); clearTranslation(); }
  for (const id of ["stage1", "stage2"]) $(id).addEventListener("input", resetQueryTools);
  $("query-language").addEventListener("change", () => { clearTranslation(); syncQuery(); });

  async function search({english = "", allowMulti = false, autoPaste = false} = {}) {
    const query = $("stage1").value.trim();
    if (!query) { $("stage1").focus(); return 0; }
    const parsed = syncQuery();
    if (parsed.error) {
      state.request?.abort();
      state.searchSeq++;
      state.request = null;
      busy(false);
      clearResults("");
      clueField.focus();
      return 0;
    }
    const clues = parsed.body;
    const steps = clues ? null : sequenceSteps(parsed.first);
    if (query.includes(">>") && !steps) {
      toast("Use 2–20 non-empty steps separated by >>.");
      $("stage1").focus();
      return 0;
    }
    clearTranslation();
    const language = $("query-language").value;
    const languageHint = language === "auto" ? {} : {query_language: language};
    const span = Number($("sequence-span").value);
    const refinement = $("stage2").value;
    const multiEnabled = allowMulti && !english && !$("multi-option").hidden ? $("multi-enabled").checked : null;
    const queries = multiEnabled ? MultiQuery.plan(parsed.first) : [];
    if (autoPaste && queries.length < 2) return 0;
    if (!autoPaste) pasteCache.clear();
    // Both DRES logs must describe this request, even if the user starts editing the next one.
    const events = searchLogEvents(query, (clues ? refinement : parsed.second).trim(),
      steps || clues ? null : state.reference);
    const timing = {start: performance.now()};
    competition.searching();
    const seq = ++state.searchSeq;
    state.request?.abort();
    early.clear();
    const controller = new AbortController();
    state.request = controller;
    if (autoPaste) pasteRequest = controller;
    busy(true);
    try {
      let value;
      if (clues) {
        value = await api("/v1/search/clues", {method: "POST", signal: controller.signal, timing,
          body: {...clues, batch_filters: batches(), top_k: FRAME_TOP_K}});
      } else if (steps) {
        // "a >> b >> c": the events happen in this order within one video (TRAKE alignment).
        const context = parsed.second.trim();
        const scope = state.capabilities?.default_search_batches || [];
        const review = span && scope.length && scope.every((batch) => batch.startsWith("vbs-"))
          && state.capabilities?.runtime_contract?.features?.includes("trake.vbs_occurrences");
        value = await api("/v1/trake/search", {method: "POST", signal: controller.signal, timing, body: {
          ...languageHint, query_id: queryId(), global_description: [steps.join(", "), context].filter(Boolean).join(". "),
          stages: steps.map((description, index) => ({stage_index: index + 1, description})),
          ...(span ? {max_span_ms: span} : {}),
          ...(review ? {occurrences_per_video: 3} : {}),
          batch_filters: batches(), top_k: SEQUENCE_TOP_K}});
      } else {
        const body = {query: parsed.first.trim(), refinement: parsed.second.trim(), top_k: FRAME_TOP_K, batch_filters: batches(), ...languageHint};
        if (state.reference) body.reference_frame = identity(state.reference);
        else if (english) body.english_text_override = english;
        const preview = !$("early-option").hidden && $("early-enabled").checked &&
          !state.reference && !competition.active() && !english && language !== "vi";
        const streamScope = preview ? (body.batch_filters.length ? body.batch_filters : state.capabilities.default_search_batches) : null;
        if (preview) clearResults("Searching indexed frames…");
        // Only the full description owns the preview stream and server timings.
        let previewSent = false;
        const requestOne = (text, index) => {
          // A busy topic lookup can be retried, but previews belong to a single stream.
          const stream = preview && index === 0 && !previewSent;
          if (stream) previewSent = true;
          return api(stream ? "/v1/search/progressive" : "/v1/search", {
            method: "POST", signal: controller.signal, body: {...body, query: text},
            ...(index === 0 ? {timing, streamScope: stream ? streamScope : null} : {omitContext:true}),
          });
        };
        const scope = body.batch_filters.length ? body.batch_filters : state.capabilities?.default_search_batches;
        const reused = [];
        const searchOne = !autoPaste ? requestOne : (text, index) => pastedBranch(
          JSON.stringify([scope, body.batch_filters, language, body.top_k, index === 0, text]),
          () => requestOne(text, index), controller.signal, () => reused.push(index)
        );
        const overlap = scope?.length === 1 && scope[0] === "vbs-v3c";
        value = queries.length > 1 ? await MultiQuery.run(queries, searchOne, FRAME_TOP_K, MultiQuery.fuse, overlap)
          : await searchOne(body.query, 0);
        if (reused.length) value.multi_query.reused = reused;
      }
      if (seq !== state.searchSeq || controller.signal.aborted) return 0;
      competition.resetIntent();
      competition.details(false);
      const durations = competition.measure(timing.start, timing.header, steps ? [] : value.hits || []);
      if (state.history[0]?.query !== query) { state.history = []; state.turn = -1; }
      state.frameInfo = value.frame_text || null;
      $("saved-at").hidden = true;
      state.sequences = steps ? value.results || [] : null;
      state.steps = steps;
      state.hits = steps ? state.sequences.flatMap((row) => (row.stage_matches || []).map((m) => ({...m, batch_id: row.batch_id, video_id: row.video_id}))) : value.hits || [];
      state.graph = steps ? null : value.graph || null;
      state.graphKind = state.graph?.nodes?.length ? "topic" : null;
      state.view = !steps && state.groupVideos ? "videos" : "grid";
      state.graphFocus = undefined;
      state.selected = null;
      state.viewBox = null;
      const report = value.multi_query ? {...value.multi_query, autoPaste} : null;
      showMultiReport(report);
      saveTurn(query, span, refinement, durations, language, value.query_processing, multiEnabled, report);
      if (!clues && $("stage1").value.trim() === query && $("stage2").value === refinement && $("query-language").value === language) {
        showTranslation(value.query_processing, steps, state.reference);
      }
      // A failed index must never read as "no match" (e.g. the VBS vector store is down).
      const failed = steps ? [] : value.evidence?.unavailable_channels || [];
      if (failed.length && !state.hits.length) {
        render(`Search index unavailable (${failed.join(", ")}). This empty result is not reliable — check the services and search again.`);
      } else if (report?.failed.length && !state.hits.length) {
        render("Some queries failed. Retry before ruling out a match.");
      } else {
        render();
        if (failed.length) toast(`Some search channels failed (${failed.join(", ")}). Results may be incomplete.`);
      }
      $("grid").scrollTop = 0;
      renderInspector();
      early.finish(state.hits);
      if (!autoPaste) {
        logSearchInteraction(events);
        logResults(query, events);
      }
      return steps ? state.sequences.length : state.hits.length;
    } catch (error) {
      if (seq === state.searchSeq && error.name !== "AbortError") {
        clearResults(errorText(error));
      }
      throw error;
    } finally {
      if (pasteRequest === controller) pasteRequest = null;
      if (seq === state.searchSeq) { busy(false); state.request = null; }
    }
  }

  // ---------- search turns ----------
  const MAX_TURNS = 20;
  let kept = null;
  function renderRecent() {
    const menu = $("recent-searches");
    menu.hidden = !state.recent.length || competition.active();
    menu.replaceChildren(new Option("Recent searches · this tab", ""));
    state.recent.forEach((turn, i) => {
      const ref = turn.reference && `similar to ${turn.reference.video_id} ${clock(turn.reference.timestamp_ms)}`;
      const name = [turn.savedAt, turn.method, turn.dataset, ref, turn.query, turn.refinement].filter(Boolean).join(" · ");
      menu.add(new Option(name.slice(0, 130), String(i)));
    });
    menu.add(new Option("Clear recent list", "clear"));
  }
  $("recent-searches").addEventListener("change", () => {
    const value = $("recent-searches").value;
    $("recent-searches").value = "";
    if (competition.active() || !value) return;
    if (value === "clear") {
      state.recent = [];
      pasteCache.clear();
      renderRecent();
    } else if (state.recent[value]) {
      state.history = [state.recent[value]];
      restoreTurn(0);
    }
  });
  function saveTurn(query, span, refinement, durations, language, processing, multiEnabled, report) {
    state.history = state.history.slice(0, state.turn + 1);
    state.history.push({query, span, dataset: $("dataset").value, refinement, durations, language, processing,
      method: report ? "RRF" : state.frameInfo?.source || "scene", frameInfo: state.frameInfo, multiEnabled, report,
      savedAt: new Date().toLocaleTimeString(),
      reference: state.reference || null, hits: state.hits, sequences: state.sequences, steps: state.steps,
      graph: state.graph, graphKind: state.graphKind});
    if (state.history.length > MAX_TURNS + 1) state.history.splice(1, 1);  // keep the first results
    state.turn = state.history.length - 1;
    if (!competition.active() && state.hits.length) {
      state.recent.unshift(state.history[state.turn]);
      state.recent.length = Math.min(state.recent.length, 8);
      renderRecent();
    }
    renderRefine();
  }
  function restoreTurn(index) {
    const turn = state.history[index];
    if (!turn) return;
    early.clear();
    competition.resetIntent();
    competition.details(false);
    competition.showTiming(null);
    $("saved-at").hidden = false;
    $("saved-at").textContent = `Saved at ${turn.savedAt} · Search to refresh`;
    clearSplit();
    state.request?.abort();
    state.searchSeq++;
    state.request = null;
    busy(false);
    $("dataset").value = turn.dataset;
    state.frameInfo = turn.frameInfo;
    state.turn = index;
    Object.assign(state, {hits: turn.hits, sequences: turn.sequences, steps: turn.steps, graph: turn.graph,
      graphKind: turn.graphKind, reference: turn.reference, selected: null,
      view: !turn.sequences && state.groupVideos ? "videos" : "grid", graphFocus: undefined, viewBox: null});
    $("stage1").value = turn.query;
    $("sequence-span").value = turn.span || "";
    $("stage2").value = turn.refinement;
    $("query-language").value = turn.language;
    if (turn.multiEnabled != null) $("multi-enabled").checked = turn.multiEnabled;
    syncQuery();
    showMultiReport(turn.report);
    showTranslation(turn.processing, turn.steps, turn.reference);
    render();
    $("grid").scrollTop = turn.scrollTop || 0;
    renderInspector();
    renderRefine();
  }
  function renderRefine() {
    // Undo restores a saved turn instantly, e.g. after a refinement that made results worse.
    $("refine").hidden = state.history.length < 2;
    $("turn-label").textContent = state.history.length > 1 ? `turn ${state.turn + 1} of ${state.history.length}` : "";
    $("undo").disabled = state.turn < 1;
    $("redo").disabled = state.turn >= state.history.length - 1;
    $("first-turn").disabled = state.turn < 1;
    const turn = state.history[state.turn];
    const saved = kept?.history[kept.index];
    $("compare").hidden = !saved && !state.hits.length;
    $("hold").hidden = !!saved;
    $("swap").hidden = $("release").hidden = !saved;
    if (saved) {
      const same = turn === saved && state.hits === turn.hits;
      const label = [saved.dataset, saved.query, saved.refinement].filter(Boolean).join(" · ");
      $("swap").disabled = same;
      $("swap").textContent = (same ? "Kept · " : "⇄ ") + label;
      $("swap").title = (same ? "Kept for comparison" : "Switch results (B)") + " · " + label;
    }
  }
  function compareTurns() {
    const turn = state.history[state.turn];
    const previous = kept;
    if (turn && turn.hits === state.hits) {
      if (previous?.history[previous.index] === turn) return;
      turn.scrollTop = $("grid").scrollTop;
      turn.focus = Number($("grid").querySelector('.result-tile .card[tabindex="0"]')?.dataset.index || 0);
      // History is bounded and turn data is reused. Keep a separate branch across edits.
      kept = {history:state.history.slice(), index:state.turn};
    }
    if (previous) {
      state.history = previous.history.slice();
      restoreTurn(previous.index);
    } else {
      renderRefine();
      const field = $("stage2").hidden ? $("stage1") : $("stage2");
      field.focus();
      field.select();
    }
  }

  // ---------- center rendering ----------
  function render(message) {
    const topic = Boolean(state.graphKind === "topic" && state.graph?.nodes?.length);
    const showGraph = topic && state.view === "graph";
    $("view-toggle").hidden = Boolean(state.sequences) || (!topic && !state.hits.length);
    $("graph-view").hidden = !topic;
    const contextMap = state.graph?.context_only;
    const mapName = contextMap ? "Video map" : "Speech map";
    $("graph-view").textContent = mapName;
    $("graph-view").title = contextMap ? "Browse chapters around top results" : "Explore linked transcript excerpts by video";
    $("graph").setAttribute("aria-label", mapName + " by video and time");
    $("legend").querySelector(".match").parentElement.hidden = Boolean(contextMap);
    document.querySelectorAll("[data-view]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.view === state.view)));
    const links = new Set((state.graph?.edges || []).map((e) => e.relation));
    $("relations").hidden = !showGraph || !links.size;
    for (const control of $("relations").querySelectorAll("input")) {
      control.parentElement.hidden = !links.has(control.value);
    }
    $("legend").hidden = !showGraph;
    renderQueryGraph();
    const sequences = state.sequences;
    const span = sequences && state.history[state.turn]?.span;
    $("view-title").textContent = showGraph ? mapName : sequences ? "Sequences" : "Results";
    const matches = sequences ? sequences.length : state.hits.length;
    $("view-meta").textContent = !matches || showGraph ? ""
      : sequences ? `${matches} videos where ${state.steps.length} steps happen in order${span ? ` within ${span / 1000} s` : ""}`
      : `${matches} ${matches === 1 ? "result" : "results"}`;
    $("empty").textContent = message ?? (state.frameInfo ? "No exact text match."
      : span ? "No matching sequence." : state.searchSeq ? "No matches." : "");
    $("empty").hidden = matches > 0 || !$("empty").textContent;
    $("guide").hidden = matches > 0 || Boolean($("empty").textContent);
    $("graph").toggleAttribute("hidden", Boolean(!showGraph || !matches));
    $("grid").hidden = showGraph || !matches;
    $("frame-keys").hidden = !matches || state.view !== "grid" || Boolean(sequences);
    renderRankNote(showGraph);
    if (showGraph && matches) renderGraph();
    else if (matches) renderGrid();
  }

  function supported(hit) {
    return hit.sources?.includes("topic") || hit.sources?.includes("object");
  }

  function rankChange(hit) {
    if (hit.conventional_rank === null) return `Graph only · #${hit.rank}`;
    if (!Number.isInteger(hit.conventional_rank)) return `#${hit.rank}`;
    return hit.conventional_rank === hit.rank ? `#${hit.rank} unchanged` : `#${hit.conventional_rank} → #${hit.rank}`;
  }

  function showResult(hit) {
    state.view = state.groupVideos ? "videos" : "grid";
    inspect({...hit, kind: "frame"});
    render();
    $("grid").querySelector(".card.selected")?.scrollIntoView({block: "nearest"});
  }

  function renderTextNote(note, info) {
    const coverage = Array.isArray(info.coverage) ? info.coverage : [];
    const missing = (info.missing || []).map(collectionName);
    const sources = info.source.split("+");
    const hasCaption = sources.includes("caption");
    const single = coverage.length === 1 ? coverage[0] : null;
    const batches = [...new Set(coverage.map(row => collectionName(row.batch_id)))];
    const legacyCaption = hasCaption && !coverage.length && !missing.length;
    const scope = legacyCaption ? "MVK1" : hasCaption ? batches.join(", ") : "V3C";
    const labels = {
      ocr: "OCR sample",
      asr: info.source === "asr" ? "indexed speech" : "speech at frame time",
      caption: legacyCaption ? "generated captions" : "captions",
    };
    const channels = sources.map(name => labels[name] || name).join(" + ");
    note.append(el("strong", "", [scope, channels].filter(Boolean).join(" · ")));
    const totals = single || (!coverage.length && info.frames != null ? info : null);
    const counts = row => `${row.videos} video${row.videos === 1 ? "" : "s"} · ${row.frames} frame${row.frames === 1 ? "" : "s"}`;
    const summary = [
      single?.engine,
      totals && `${counts(totals)} indexed`,
      missing.length && `No captions indexed for ${missing.join(", ")}`,
      info.scene && `${info.candidates} ranked by scene`,
      info.bounded && "First 100 text matches checked",
      info.skipped && `${info.skipped} unverified matches skipped`,
    ].filter(Boolean);
    if (summary.length) note.append(el("span", "", summary.join(" · ")));
    if (coverage.length > 1) {
      // OCR and caption indexes may cover the very same frames.
      const rows = coverage.map(row => [
        collectionName(row.batch_id), row.kind === "ocr" ? "OCR" : "Caption", row.engine,
        counts(row),
      ].join(" · "));
      for (const row of rows) note.append(el("div", "coverage-row", row));
    }
  }

  const coverageToggle = $("coverage-toggle");
  coverageToggle.addEventListener("click", () => {
    const note = $("rank-note");
    note.hidden = !note.hidden;
    coverageToggle.setAttribute("aria-expanded", String(!note.hidden));
  });

  function renderRankNote(showGraph) {
    const note = $("rank-note");
    note.replaceChildren();
    coverageToggle.hidden = !state.frameInfo;
    coverageToggle.setAttribute("aria-expanded", "false");
    if (state.frameInfo) {
      note.hidden = true;
      renderTextNote(note, state.frameInfo);
      return;
    }
    const hits = state.sequences ? [] : state.hits.filter(supported);
    note.hidden = Boolean(state.sequences) || !state.hits.length || (!hits.length && !showGraph);
    if (note.hidden) return;
    if (showGraph) {
      const node = state.selected?.kind === "topic" ? state.selected : supportingTopic(state.selected || {});
      if (!node) {
        note.hidden = true;
        return;
      }
      const match = hits.find((h) => supportingTopic(h)?.id === node.id);
      note.append(el("strong", "", `${node.video_id} · ${clock(node.start_ms)}–${clock(node.end_ms)}`));
      if (match) {
        note.append(button(`View frame · ${rankChange(match)}`, "link", () => showResult(match)));
      } else note.append(el("span", "", "Context only"));
      note.append(el("div", "excerpt", node.evidence_source ? chapterText(node) : node.transcript || node.text));
      return;
    }
    const lifted = hits.filter((h) => h.conventional_rank > h.rank);
    const added = hits.filter((h) => h.conventional_rank === null);
    const example = lifted[0] || added[0] || hits[0];
    const counts = [`${hits.length} ${hits.length === 1 ? "frame" : "frames"}`];
    if (lifted.length) counts.push(`${lifted.length} moved up`);
    if (added.length) counts.push(`${added.length} added`);
    note.append(el("strong", "", "Graph evidence"), el("span", "", counts.join(" · ")),
      button(`Inspect ${example.conventional_rank === null ? `#${example.rank}` : rankChange(example)}`, "link", () => showResult(example)));
  }

  function supportingTopic(hit) {
    const id = hit.graph_evidence?.topic_id;
    if (!Number.isInteger(id) || !hit.sources?.includes("topic")) return null;
    return state.graph?.nodes?.find((n) => n.id === `${hit.batch_id}:t${id}` && n.video_id === hit.video_id);
  }

  function rankDetail(box, item, boxes) {
    if (state.sequences) return;
    const panel = el("div", "rank-detail");
    if (item.kind === "topic") {
      const hits = state.hits.filter((h) => supportingTopic(h)?.id === item.id);
      if (hits.length) {
        panel.append(el("strong", "", `Speech evidence for ${hits.length} ${hits.length === 1 ? "frame" : "frames"}`),
          button(`View frame · ${rankChange(hits[0])}`, "link", () => showResult(hits[0])));
      } else {
        const match = state.graph?.context_only && state.hits.find((hit) => videoKey(hit) === videoKey(item)
          && hit.timestamp_ms >= item.start_ms && hit.timestamp_ms < item.end_ms);
        if (match) panel.append(button(`View result #${match.rank}`, "link", () => showResult(match)));
        panel.append(el("span", "", "Context only"));
      }
    } else if (Number.isInteger(item.rank) && item.sources) {
      // An unchanged rank without graph or object evidence says nothing new.
      if (item.conventional_rank === item.rank && !item.sources.includes("topic") && !boxes?.nodes?.length) return;
      panel.append(el("strong", "", `Frame rank · ${rankChange(item)}`));
      if (item.query_ranks) {
        const ranks = Object.entries(item.query_ranks).map(([i, rank]) => `Query ${Number(i) + 1} #${rank}`);
        panel.append(el("div", "", ranks.join(" · ")));
      }
      if (item.sources.includes("topic")) {
        const ev = item.graph_evidence || {};
        panel.append(el("div", "", `Nearby speech · ${clock(ev.start_ms)}–${clock(ev.end_ms)}`));
        const node = supportingTopic(item);
        if (node) panel.append(button("Open on speech map", "link", () => {
          inspect({...node, kind: "topic"});
          if (state.view !== "graph") {
            state.view = "graph";
            state.graphFocus = undefined;
            render();
          }
        }));
      }
      if (boxes?.nodes?.length) {
        const names = new Map(boxes.nodes.map((n) => [n.id, n.label || n.class]));
        const found = boxes.nodes.filter((n) => n.matched).map((n) => n.label || n.class);
        panel.append(el("div", "", `Predicted objects · ${found.join(", ") || "No match"}`));
        for (const edge of boxes.edges || []) {
          const relation = [names.get(edge.subject), edge.predicate.replaceAll("_", " "), names.get(edge.object)].join(" ");
          const matched = edge.verified && edge.satisfied;
          panel.append(el("div", matched ? "" : "caution",
            `${matched ? "Boxes match" : edge.verified ? "No box match" : "Unverified"} · ${relation}`));
        }
        if (boxes.unverified?.length) panel.append(el("div", "caution", `Check visually · ${boxes.unverified.join(", ")}`));
      }
    } else return;
    box.append(panel);
  }

  function renderQueryGraph() {
    const graphs = Object.values(state.graph?.query_graphs || {});
    const query = graphs.find((g) => g?.nodes?.length);
    $("query-graph").hidden = !query;
    const target = $("query-graph-items");
    target.replaceChildren();
    if (!query) return;
    const names = new Map(query.nodes.map((n) => [n.id, n.label]));
    for (const node of query.nodes) {
      const text = `${node.count ? node.count + " × " : ""}${node.attributes?.length ? node.attributes.join(" ") + " " : ""}${node.label}`;
      target.append(el("span", "chip", text));
    }
    for (const edge of query.edges || []) {
      target.append(el("span", "chip edge", `${names.get(edge.subject)} ${edge.predicate.replaceAll("_", " ")} ${names.get(edge.object)}`));
    }
  }

  function renderGrid() {
    $("grid").classList.toggle("sequences", Boolean(state.sequences));
    if (state.sequences) {
      $("grid").replaceChildren(...state.sequences.map((row, index) => sequenceRow(row, index)));
      return;
    }
    if (state.view === "videos") {
      // Preserve the first hit's rank and keep equal item names in separate batches distinct.
      const groups = new Map();
      state.hits.forEach((hit, index) => {
        const key = JSON.stringify([hit.batch_id, hit.video_id]);
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push({hit, rank: index + 1});
      });
      $("view-meta").textContent = `${groups.size} ${groups.size === 1 ? "video" : "videos"} · ${state.hits.length} ${state.hits.length === 1 ? "frame" : "frames"}`;
      $("grid").replaceChildren(...Array.from(groups.values(), videoGroup));
      return;
    }
    const active = state.selected?.kind === "frame"
      ? state.hits.findIndex(hit => frameKey(hit) === frameKey(state.selected)) : -1;
    $("grid").replaceChildren(...state.hits.map((hit, index) => {
      const tile = el("div", "result-tile");
      const card = frameCard(hit, `#${index + 1}`);
      card.tabIndex = index === Math.max(0, active) ? 0 : -1;
      card.dataset.index = String(index);
      card.setAttribute("aria-label", `Rank ${index+1}, ${hit.batch_id}, ${card.getAttribute("aria-label")}`);
      card.setAttribute("aria-keyshortcuts", "Space Z D /");
      const pin = button("", "quick-pin", () => {
        selectFrame({...hit, kind: "frame"});
        card.focus({preventScroll:true});
      },
        `Select frame at rank ${index+1}, ${hit.video_id}`);
      pin.title = "Select or remove · Space";
      pin.tabIndex = -1; // The focused result offers the same operation with Space.
      pin.setAttribute("aria-pressed", String(isPinned(hit)));
      const mark = svg("svg", {width: 15, height: 18, viewBox: "0 0 16 20", "aria-hidden": "true"});
      mark.append(svg("path", {d: "M2 2h12v16l-6-4-6 4Z", fill: "none", stroke: "currentColor",
        "stroke-width": 1.8, "stroke-linejoin": "round"}));
      pin.append(mark);
      tile.append(card, pin);
      return tile;
    }));
  }

  function focusRank(index) {
    const grid = $("grid");
    if (grid.hidden || state.view !== "grid" || state.sequences) return;
    const card = grid.children[index]?.querySelector(".card");
    if (!card) return;
    card.focus({preventScroll: true});
    card.scrollIntoView({block: "nearest", inline: "nearest"});
    return card;
  }

  function frameKeys(event) {
    const card = event.target.closest(".result-tile .card");
    if (!card || event.defaultPrevented || event.isComposing || event.keyCode === 229 ||
        event.ctrlKey || event.metaKey || event.altKey || event.shiftKey ||
        document.querySelector("dialog[open]")) return;
    const key = event.key.toLowerCase();
    const index = Number(card.dataset.index);
    const hit = state.hits[index];
    if (!hit || frameKey(hit) !== card.dataset.key || state.sequences || state.view !== "grid") return;
    const arrow = ["arrowleft", "arrowright", "arrowup", "arrowdown"].includes(key);
    if (!arrow && !/^[1-9]$/.test(key) && ![" ", "z", "v", "d", "q", "/", "r", "b", "escape", "enter"].includes(key)) return;
    // Enter uses the button's native click. Never repeat actions while holding a key.
    if (key === "enter" && !event.repeat && !state.request) return;
    event.preventDefault();
    if (state.request || (event.repeat && !arrow)) return;
    if (arrow) {
      const columns = getComputedStyle($("grid")).gridTemplateColumns.split(" ").length;
      const delta = {arrowleft:-1, arrowright:1, arrowup:-columns, arrowdown:columns}[key];
      focusRank(index + delta);
    } else if (/^[1-9]$/.test(key)) {
      focusRank(Number(key) - 1)?.click();
    } else if (key === " ") {
      selectFrame({...hit, kind:"frame"});
    } else if (key === "z") {
      const ranked = state.hits.map(h => ({...h, kind:"frame"}));
      openViewer(ranked[index], ranked, frame => {
        focusRank(ranked.indexOf(frame));
        inspect(frame);
      }, true);
    } else if (key === "v" && state.capabilities?.qa?.video_review && framePath(hit)) {
      reviewVideo?.(frameOf(hit), false);
    } else if (key === "d") {
      openSubmit(frameOf(hit), "kis");
    } else if (key === "q") {
      openSubmit(frameOf(hit), "qa");
    } else if (key === "/" || key === "r") {
      const input = $(key === "/" || $("stage2").hidden ? "stage1" : "stage2");
      input.focus();
      input.select();
    } else if (key === "b") {
      compareTurns();
      if (!card.isConnected) focusRank(state.history[state.turn]?.focus ?? 0);
    } else if (key === "escape") {
      competition.details(false);
    }
  }

  function videoGroup(matches) {
    const first = matches[0].hit;
    const group = el("section", "video-group");
    group.setAttribute("aria-label", `${first.batch_id} · ${first.video_id}`);
    const preview = el("div");
    group.append(preview);
    let position = state.selected?.kind === "frame"
      ? Math.max(0, matches.findIndex(({hit}) => frameKey(hit) === frameKey(state.selected))) : 0;
    const status = el("span", "hint");
    status.setAttribute("aria-live", "polite");
    const prev = button("←", "ghost small", () => show(position - 1), `Previous match in ${first.video_id}`);
    const next = button("→", "ghost small", () => show(position + 1), `Next match in ${first.video_id}`);
    function show(index) {
      position = index;
      const {hit, rank} = matches[index];
      preview.replaceChildren(frameCard(hit, `#${rank}`));
      status.textContent = `Match ${index + 1} of ${matches.length}`;
      prev.disabled = index === 0;
      next.disabled = index === matches.length - 1;
    }
    show(position);
    if (matches.length > 1) {
      const pager = el("div", "video-pager");
      pager.append(prev, status, next);
      group.append(pager);
    }
    return group;
  }

  function sequenceRow(row, index) {
    const box = el("section", "sequence");
    const head = el("div", "sequence-head");
    const withVideo = (matches) => matches.map((m) => ({...m, batch_id: row.batch_id, video_id: row.video_id}));
    const frames = withVideo(row.stage_matches || []);
    head.append(el("strong", "", `#${index + 1} ${row.video_id}`),
      el("span", "hint", frames.length ? `${clock(frames[0].timestamp_ms)} → ${clock(frames[frames.length - 1].timestamp_ms)}` : ""));
    if (dres.state?.trake_enabled !== false) {
      head.append(button("Submit sequence", "ghost small", () => openSubmit(frames, "trake")));
    }
    box.append(head, sequenceTrack(frames));
    const other = row.alternative_matches || [];
    if (other.length) {
      const more = el("details", "other-moments");
      more.append(el("summary", "", other.length === 1 ? "1 other moment" : `${other.length} other moments`));
      more.addEventListener("toggle", () => {
        if (!more.open || more.childElementCount > 1) return;
        other.forEach((group, i) => {
          const matches = withVideo(group);
          const range = `${clock(matches[0].timestamp_ms)} → ${clock(matches[matches.length - 1].timestamp_ms)}`;
          more.append(el("div", "hint", `Moment ${i + 2} · ${range}`), sequenceTrack(matches));
        });
      });
      box.append(more);
    }
    return box;
  }

  function sequenceTrack(frames) {
    const track = el("div", "sequence-track");
    frames.forEach((frame, i) => {
      if (i) track.append(el("span", "arrow", "→"));
      const step = el("div", "step");
      step.append(el("div", "step-label", `${i + 1}. ${state.steps?.[i] ?? ""}`), frameCard(frame, ""));
      track.append(step);
    });
    return track;
  }

  function appendFrameText(parent, frame, tags = null) {
    function add(tag, label, text) {
      if (!text) return;
      if (tags) {
        const badge = el("span", "tag", tag);
        badge.title = label;
        tags.append(badge);
      } else parent.append(el("div", "meta", label));
      parent.append(el("div", "frame-text", text));
    }
    const hasOCR = frame.sources?.includes("ocr");
    if (hasOCR) add("OCR", "OCR · on-screen text", frame.frame_text);
    if (frame.speech) {
      const cue = frame.speech;
      add("ASR", `ASR · ${seconds(cue.start_ms)}–${seconds(cue.end_ms)} s`, cue.text);
    }
    const caption = frame.caption_text || (!hasOCR && frame.frame_text);
    if (caption) {
      const engine = frame.caption_engine || (frame.batch_id === "vbs-mvk1" ? "ClipCap" : "");
      const template = engine === "SigLIP2 templates" || engine === "SigLIP2 templates v2";
      const label = template ? "Template caption" : "Generated caption";
      add(template ? "Template" : "Caption", [label, engine].filter(Boolean).join(" · "), caption);
    }
  }

  function frameCard(frame, label) {
    const card = button("", "card", () => inspect({...frame, kind: "frame"}), `${frame.video_id} ${clock(frame.timestamp_ms)}`);
    card.dataset.key = frameKey(frame);
    const thumb = el("div", "thumb");
    thumb.append(image(frame));
    const boxes = frame.object_evidence || (frame.graph_evidence?.nodes ? frame.graph_evidence : null);
    if (boxes?.nodes?.length) drawBoxes(thumb, boxes.nodes, boxes.box_format);
    const tags = el("div", "tags");
    if (frame.sources?.includes("topic")) tags.append(el("span", "tag", "speech"));
    if (frame.sources?.includes("object")) tags.append(el("span", "tag", "objects"));
    if (supported(frame) && frame.conventional_rank > frame.rank) {
      tags.append(el("span", "tag", `↑${frame.conventional_rank - frame.rank}`));
    }
    const caption = el("div", "caption");
    caption.append(el("span", "", `${frame.video_id} · ${clock(frame.timestamp_ms)}`), el("span", "", label));
    card.append(thumb, caption);
    appendFrameText(card, frame, tags);
    if (tags.childElementCount) thumb.append(tags);
    card.classList.toggle("selected", state.selected?.kind === "frame" && frameKey(state.selected) === card.dataset.key);
    card.classList.toggle("pinned", isPinned(frame));
    return card;
  }

  function drawBoxes(container, nodes, format) {
    const layer = svg("svg", {viewBox: "0 0 100 100", preserveAspectRatio: "none", class: "boxes", "aria-hidden": "true"});
    let drawn = 0;
    for (const node of nodes) {
      const box = node.box || node.bbox;
      if (!node.matched && node.matched !== undefined) continue;
      if (!Array.isArray(box) || box.length !== 4 || box.some((v) => !Number.isFinite(v))) continue;
      const [x1, y1, x2, y2] = format === "ymin,xmin,ymax,xmax" ? [box[1], box[0], box[3], box[2]] : box;
      if (x2 <= x1 || y2 <= y1) continue;
      layer.append(svg("rect", {x: x1 * 100, y: y1 * 100, width: (x2 - x1) * 100, height: (y2 - y1) * 100}),
        svg("text", {x: x1 * 100 + 1, y: Math.max(4, y1 * 100 - 1)}, node.label || node.class || ""));
      drawn++;
    }
    if (drawn) {
      container.querySelector("img").style.objectFit = "fill";
      container.append(layer);
    }
  }

  // ---------- relationship graph: one timeline row per video ----------
  // Each row is a video's matched transcript parts in time order, rows follow the result
  // ranking, and the selected video is pinned and zoomed. Other links are drawn as arcs.
  const NODE_W = 168, NODE_H = 94, GAP_X = 44, ROW_H = 150, LABEL_W = 132, MAX_ROWS = 8;

  function videoKey(item) { return item ? `${item.batch_id}:${item.video_id}` : null; }

  function graphRows() {
    const rows = new Map();
    for (const node of state.graph.nodes) {
      if (node.kind === "entity") continue;
      const key = videoKey(node);
      if (!rows.has(key)) rows.set(key, []);
      rows.get(key).push(node);
    }
    const order = state.hits.map(videoKey);
    const rank = (key) => { const i = order.indexOf(key); return i < 0 ? order.length : i; };
    const sorted = [...rows.entries()].sort((a, b) => rank(a[0]) - rank(b[0]));
    const shown = sorted.slice(0, MAX_ROWS);
    const focus = videoKey(state.selected);
    if (focus && !shown.some(([key]) => key === focus)) {
      const extra = sorted.find(([key]) => key === focus);
      if (extra) shown.push(extra);
    }
    return shown.map(([key, nodes], index) => ({
      key, rank: rank(key) < order.length ? rank(key) + 1 : null, y: index * ROW_H,
      nodes: nodes.sort((a, b) => a.start_ms - b.start_ms),
    }));
  }

  function selectedNodeId(rows) {
    const item = state.selected;
    if (!item) return null;
    if (item.kind === "topic") return item.id;
    const matched = supportingTopic(item);
    if (matched) return matched.id;
    // A frame selected in the grid highlights the transcript part that contains it.
    const row = rows.find((r) => r.key === videoKey(item));
    const inside = row?.nodes.find((n) => n.start_ms <= item.timestamp_ms && item.timestamp_ms <= n.end_ms);
    return inside ? inside.id : null;
  }

  function renderGraph() {
    const canvas = $("graph");
    canvas.replaceChildren();
    const rows = graphRows();
    const positions = new Map();
    let width = LABEL_W;
    for (const row of rows) {
      row.nodes.forEach((node, index) => positions.set(node.id, {x: LABEL_W + index * (NODE_W + GAP_X), y: row.y}));
      width = Math.max(width, LABEL_W + row.nodes.length * (NODE_W + GAP_X));
    }
    const focus = videoKey(state.selected);
    const selectedId = selectedNodeId(rows);

    const defs = svg("defs");
    const marker = svg("marker", {id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse"});
    marker.append(svg("path", {d: "M0 0L10 5L0 10z", fill: "#7d8a83"}));
    defs.append(marker);
    const world = svg("g");
    canvas.append(defs, world);

    for (const row of rows) {
      const band = svg("g", {class: `row${row.key === focus ? " focused" : ""}`});
      band.append(svg("rect", {class: "row-bg", x: -12, y: row.y - 14, width: width + 24, height: NODE_H + 46, rx: 10}));
      const label = svg("g", {class: "row-label", tabindex: 0, role: "button", "aria-label": `Focus ${row.nodes[0].video_id}`});
      label.append(svg("text", {x: 4, y: row.y + 30, class: "row-rank"}, row.rank ? `Frame #${row.rank}` : "Context"),
        svg("text", {x: 4, y: row.y + 52, class: "row-video"}, row.nodes[0].video_id));
      label.addEventListener("click", () => focusRow(row.key));
      label.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") { event.preventDefault(); focusRow(row.key); }
      });
      band.append(label);
      world.append(band);
    }

    const byId = new Map(state.graph.nodes.map((n) => [n.id, n]));
    const edges = (state.graph.edges || []).filter((e) => state.relations.has(e.relation) && positions.has(e.source) && positions.has(e.target));
    const linked = new Set();
    for (const edge of edges) {
      const a = positions.get(edge.source), b = positions.get(edge.target);
      if (edge.relation === "NEXT") {
        linked.add(`${edge.source}>${edge.target}`);
        const forward = a.x <= b.x;
        const [left, right] = forward ? [a, b] : [b, a];
        world.append(svg("line", {x1: left.x + NODE_W + 3, y1: left.y + NODE_H / 2, x2: right.x - 3, y2: right.y + NODE_H / 2,
          class: "edge NEXT", "marker-end": "url(#arrow)"}));
        continue;
      }
      const ax = a.x + NODE_W / 2, ay = a.y + NODE_H, bx = b.x + NODE_W / 2, by = b.y + NODE_H;
      const lift = a.y === b.y ? 38 : 0;
      const path = svg("path", {d: `M${ax} ${ay} C${ax} ${ay + 40 + lift}, ${bx} ${by + 40 + lift}, ${bx} ${by}`,
        class: `edge arc ${edge.relation}`});
      path.append(svg("title", {}, edge.entity ? `${edge.relation} · ${edge.entity}` : edge.relation));
      world.append(path);
    }
    // A gap marker where two shown parts of one video are not consecutive.
    if (state.relations.has("NEXT")) {
      for (const row of rows) {
        row.nodes.forEach((node, i) => {
          const next = row.nodes[i + 1];
          if (!next || linked.has(`${node.id}>${next.id}`) || linked.has(`${next.id}>${node.id}`)) return;
          const p = positions.get(node.id);
          world.append(svg("text", {x: p.x + NODE_W + GAP_X / 2, y: p.y + NODE_H / 2 + 4, class: "gap", "text-anchor": "middle"}, "···"));
        });
      }
    }

    const entities = new Map();
    if (state.relations.has("MENTIONS")) {
      for (const edge of state.graph.edges || []) {
        if (edge.relation !== "MENTIONS") continue;
        const entity = byId.get(edge.target);
        if (!entity) continue;
        if (!entities.has(edge.source)) entities.set(edge.source, []);
        entities.get(edge.source).push(entity.label);
      }
    }
    for (const row of rows) {
      for (const node of row.nodes) world.append(topicNode(node, positions.get(node.id), node.id === selectedId, entities.get(node.id)));
    }
    state.graphLayout = {rows, positions, width};
    applyGraphView(canvas);
  }

  function topicNode(node, p, selected, entityNames) {
    const group = svg("g", {class: `node ${node.role || "related"}${selected ? " selected" : ""}`,
      transform: `translate(${p.x} ${p.y})`, tabindex: 0, role: "button",
      "aria-label": `${node.video_id} part ${node.ordinal + 1}, ${clock(node.start_ms)}`});
    const clipId = `clip-${node.id.replace(/[^A-Za-z0-9_-]/g, "_")}`;
    const clip = svg("clipPath", {id: clipId});
    clip.append(svg("rect", {width: NODE_W, height: NODE_H, rx: 7}));
    group.append(clip, svg("rect", {class: "frame", width: NODE_W, height: NODE_H, rx: 7}));
    const url = imageUrl(frameOf(node));
    if (url) group.append(svg("image", {href: url, width: NODE_W, height: NODE_H, preserveAspectRatio: "xMidYMid slice", "clip-path": `url(#${clipId})`}));
    group.append(svg("rect", {class: "frame border", width: NODE_W, height: NODE_H, rx: 7}));
    group.append(svg("text", {class: "caption", x: NODE_W / 2, y: NODE_H + 16, "text-anchor": "middle"},
      `${clock(node.start_ms)}–${clock(node.end_ms)}`));
    if (entityNames?.length) {
      group.append(svg("text", {class: "entities", x: NODE_W / 2, y: NODE_H + 30, "text-anchor": "middle"},
        entityNames.slice(0, 2).join(" · ")));
    }
    group.append(svg("title", {}, node.text || node.transcript || ""));
    const open = () => { inspect({...node, kind: "topic"}); };
    group.addEventListener("click", open);
    group.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); open(); } });
    return group;
  }

  function canvasAspect(canvas) {
    const rect = canvas.getBoundingClientRect();
    return rect.width && rect.height ? rect.width / rect.height : 1.6;
  }

  function fitAll(canvas) {
    const layout = state.graphLayout;
    if (!layout?.rows.length) return;
    const aspect = canvasAspect(canvas);
    const height = layout.rows.length * ROW_H + 40;
    let w = Math.max(layout.width + 60, height * aspect, 900), h = w / aspect;
    if (h < height) { h = height; w = h * aspect; }
    state.viewBox = {x: -30, y: -30, w, h};
  }

  function fitRow(canvas, key) {
    const layout = state.graphLayout;
    const row = layout?.rows.find((r) => r.key === key);
    if (!row) return fitAll(canvas);
    const aspect = canvasAspect(canvas);
    // Show the whole focused row, video name included, unless it is longer than about five
    // parts; then centre on the selected part. Never zoom in past ~2.4 rows of height.
    const rowWidth = LABEL_W + row.nodes.length * (NODE_W + GAP_X) + 40;
    const minW = ROW_H * 2.4 * aspect, maxW = Math.max(minW, LABEL_W + 5 * (NODE_W + GAP_X) + 40);
    const w = Math.min(Math.max(rowWidth, minW), maxW), h = w / aspect;
    const selectedId = selectedNodeId(layout.rows);
    const target = layout.positions.get(selectedId) || layout.positions.get(row.nodes[0].id);
    const x = rowWidth <= w ? -20 : Math.max(-20, target.x + NODE_W / 2 - w / 2);
    state.viewBox = {x, y: row.y + NODE_H / 2 - h / 2, w, h};
  }

  function applyGraphView(canvas) {
    const focus = videoKey(state.selected);
    if (!state.viewBox || state.graphFocus !== focus) {
      state.graphFocus = focus;
      if (focus && state.graphLayout.rows.some((r) => r.key === focus)) fitRow(canvas, focus);
      else fitAll(canvas);
    }
    const v = state.viewBox;
    canvas.setAttribute("viewBox", `${v.x} ${v.y} ${v.w} ${v.h}`);
  }

  function focusRow(key) {
    const row = state.graphLayout?.rows.find((r) => r.key === key);
    if (!row) return;
    state.graphFocus = key;
    if (videoKey(state.selected) !== key) {
      const best = row.nodes.find((n) => n.role === "match") || row.nodes[0];
      inspect({...best, kind: "topic"});
      return;
    }
    fitRow($("graph"), key);
    $("graph").setAttribute("viewBox", `${state.viewBox.x} ${state.viewBox.y} ${state.viewBox.w} ${state.viewBox.h}`);
  }

  function enablePanZoom(canvas) {
    let drag = null;
    canvas.addEventListener("wheel", (event) => {
      if (!state.viewBox) return;
      event.preventDefault();
      const rect = canvas.getBoundingClientRect(), v = state.viewBox;
      const factor = event.deltaY > 0 ? 1.12 : 1 / 1.12;
      const px = v.x + ((event.clientX - rect.left) / rect.width) * v.w;
      const py = v.y + ((event.clientY - rect.top) / rect.height) * v.h;
      const w = Math.min(Math.max(v.w * factor, 300), 30000), h = (w * v.h) / v.w;
      state.viewBox = {x: px - ((px - v.x) * w) / v.w, y: py - ((py - v.y) * h) / v.h, w, h};
      canvas.setAttribute("viewBox", `${state.viewBox.x} ${state.viewBox.y} ${w} ${h}`);
    }, {passive: false});
    canvas.addEventListener("pointerdown", (event) => {
      if (event.target.closest(".node, .row-label") || !state.viewBox) return;
      drag = {x: event.clientX, y: event.clientY, start: {...state.viewBox}};
      canvas.setPointerCapture(event.pointerId);
      canvas.classList.add("panning");
    });
    canvas.addEventListener("pointermove", (event) => {
      if (!drag) return;
      const rect = canvas.getBoundingClientRect();
      const v = drag.start;
      state.viewBox = {...v, x: v.x - ((event.clientX - drag.x) / rect.width) * v.w, y: v.y - ((event.clientY - drag.y) / rect.height) * v.h};
      canvas.setAttribute("viewBox", `${state.viewBox.x} ${state.viewBox.y} ${v.w} ${v.h}`);
    });
    const stop = () => { drag = null; canvas.classList.remove("panning"); };
    canvas.addEventListener("pointerup", stop);
    canvas.addEventListener("pointercancel", stop);
    canvas.addEventListener("dblclick", (event) => {
      if (event.target.closest(".node")) return;
      fitAll(canvas);
      canvas.setAttribute("viewBox", `${state.viewBox.x} ${state.viewBox.y} ${state.viewBox.w} ${state.viewBox.h}`);
    });
  }

  // ---------- inspector ----------
  function topicIdOf(node) {
    const match = /:t(\d+)$/.exec(node.id || "");
    return match ? Number(match[1]) : null;
  }

  function inspect(item, fromStrip = null) {
    competition.details(true);
    competition.cancelIntent();
    state.selected = item;
    const frame = frameOf(item);
    logQueryEvents([{category: "BROWSING", type: "inspect", value: `${item.video_id}:${frame.timestamp_ms ?? ""}`}]);
    ensureQA(frame, $("stage1").value.trim() || item.video_id).catch(() => {});
    highlightSelection();
    renderInspector(fromStrip);
    if (!fromStrip && document.body.classList.contains("with-details")) {
      $("grid").querySelector(".card.selected")?.scrollIntoView({block:"nearest"});
    }
  }

  // Fills the strips of a freshly rendered inspector; every re-render calls it again (cached).
  async function loadInspectorContext(item, seq) {
    const strip = $("inspector").querySelector(".strip");
    const extra = $("inspector").querySelector(".extra");
    if (!strip) return;
    try {
      if (item.kind === "topic" && topicIdOf(item) !== null) {
        const value = await cached(`chain:${item.id}`, () => api(`/v1/graph/topic/${encodeURIComponent(item.batch_id)}/${topicIdOf(item)}/chain?radius=3`));
        if (seq !== state.inspectSeq) return;
        strip.replaceChildren(...value.topics.map((topic) => stripItem({...topic, kind: "topic"}, topic.id === item.id, `${seconds(topic.start_ms)}s`)));
        const nearby = $("inspector").querySelector(".nearby");
        const path = framePath(frameOf(item));
        if (nearby && path) {
          const frames = await cached(`adj:${path}`, () => api(`${path}/${item.batch_id === "aic26-b2" ? "neighbors" : "adjacent"}?radius=4`));
          if (seq !== state.inspectSeq) return;
          const list = frames.frames || frames.neighbors || [];
          nearby.replaceChildren(...list.map((neighbor) => {
            const frame = {...identity(frameOf(item)), ...neighbor, kind: "frame"};
            return stripItem(frame, frame.source_frame_idx === item.source_frame_idx, clock(frame.timestamp_ms));
          }));
        }
      } else {
        const path = framePath(item);
        if (!path) return;
        const neighbors = item.batch_id === "aic26-b2" ? "neighbors" : "adjacent";
        // Render each response as it arrives, even if the other endpoint fails.
        const showNeighbors = (frames) => {
          if (seq !== state.inspectSeq) return;
          const list = frames.frames || frames.neighbors || [];
          const left = strip.scrollLeft;
          strip.replaceChildren(...list.map((neighbor) => {
            const frame = {...identity(item), ...neighbor, kind: "frame"};
            return stripItem(frame, frameKey(frame) === frameKey(item), clock(frame.timestamp_ms));
          }));
          strip.scrollLeft = left;
        };
        const showEvidence = (evidence) => {
          if (seq !== state.inspectSeq || !extra) return;
          const lines = (evidence.segments || []).slice(0, 4).map((s) => `${String(s.kind).toUpperCase()} ${clock(s.start_ms)} · ${s.text}`);
          extra.textContent = lines.join("\n");
        };
        await Promise.allSettled([
          cached(`adj:${path}`, () => api(`${path}/${neighbors}?radius=4`)).then(showNeighbors),
          cached(`ev:${path}`, () => api(`${path}/evidence?limit=12`)).then(showEvidence),
        ]);
      }
    } catch { /* The inspector stays usable without the temporal strip. */ }
    finally {
      if (seq === state.inspectSeq && extra?.style.minHeight) {
        // A shorter (or empty) transcript would clamp scrollTop when the
        // operator was near the bottom. Reserve only the visible gap.
        const box = $("inspector");
        const top = extra.getBoundingClientRect().top - box.getBoundingClientRect().top;
        const padding = parseFloat(getComputedStyle(box).paddingBottom);
        extra.style.minHeight = Math.max(0, Math.ceil(box.clientHeight - top - padding + box.clientTop)) + "px";
      }
    }
  }

  function stripItem(item, current, label) {
    const node = button("", current ? "current" : "", () => {
      inspect(item, item.kind === "frame" ? node.parentElement : null);
    }, label);
    node._frame = {...frameOf(item), kind: "frame"};
    node.append(image(frameOf(item)), el("span", "", label));
    return node;
  }

  function highlightSelection() {
    // Redrawing pins and zooms the graph onto the selected video.
    if (state.view === "graph" && state.graphKind === "topic" && state.graph?.nodes?.length) {
      renderRankNote(true);
      renderGraph();
    }
    $("grid").querySelectorAll(".card").forEach((card) => card.classList.toggle("selected",
      state.selected?.kind === "frame" && card.dataset.key === frameKey(state.selected)));
  }

  function renderChatContext() {
    const target = $("chat-context");
    const item = state.selected;
    target.hidden = !item;
    target.replaceChildren();
    if (!item) return;
    const frame = frameOf(item);
    target.append(image(frame), el("span", "", `Asking about ${item.video_id} · ${clock(frame.timestamp_ms ?? item.start_ms)}`),
      button("×", "clear", () => { state.selected = null; highlightSelection(); renderInspector(); }, "Stop asking about this frame"));
  }

  function renderInspector(fromStrip = null) {
    const seq = ++state.inspectSeq;
    renderChatContext();
    const box = $("inspector");
    const item = state.selected;
    // Keep the strip and reserve the previous transcript height during the
    // async reload. A temporarily empty inspector would clamp scrollTop to 0.
    const keep = fromStrip && box.contains(fromStrip);
    const previous = keep && box.querySelector(".video-overview");
    const sameOverview = previous && previous.dataset.key === videoKey(item);
    const stripY = keep ? fromStrip.getBoundingClientRect().top : 0;
    const left = keep ? fromStrip.scrollLeft : 0;
    const extraHeight = keep ? box.querySelector(".extra")?.getBoundingClientRect().height || 0 : 0;
    const pageY = window.scrollY;
    box.hidden = !item;
    $("inspector-empty").hidden = Boolean(item);
    box.replaceChildren();
    if (!item) return;
    const topic = item.kind === "topic";
    const frame = frameOf(item);
    box.append(el("h2", "", topic ? `${item.video_id} · part ${item.ordinal + 1}` : item.video_id));
    const shots = item.shot_start != null ? ` · shots ${item.shot_start}–${item.shot_end}` : "";
    box.append(el("div", "meta", topic ? `${seconds(item.start_ms)}–${seconds(item.end_ms)} s${shots}`
      : `${clock(item.timestamp_ms)} · frame ${item.source_frame_idx ?? "?"}`));
    const photo = el("div", "photo zoomable");
    photo.title = "Click to enlarge";
    photo.append(image(frame));
    photo.addEventListener("click", () => openViewer(frame));
    const boxes = item.object_evidence || (item.graph_evidence?.nodes ? item.graph_evidence : null);
    if (boxes?.nodes?.length) drawBoxes(photo, boxes.nodes, boxes.box_format);
    box.append(photo);
    appendFrameText(box, item);

    const answer = state.answers.get(frameKey(frame));
    const actions = el("div", "actions");
    const select = button("", "kis-pin", () => selectFrame(item));
    updatePinButton(select, isPinned(frame));
    if (!competition.active()) {
      actions.append(button("Submit to DRES", "primary", () => openSubmit(frame, "kis")),
        button("Submit Q&A", "", () => openSubmit(frame, "qa", state.answers.get(frameKey(frame))?.answer)));
    }
    if (!competition.active() && dres.state?.profile === "vbs2027") {
      actions.append(button("Submit AVS", "", () => openSubmit(frame, "avs")));
    }
    actions.append(select);
    actions.append(button("Similar frames", "", () => {
      const parsed = syncQuery();
      if (parsed.body || parsed.error) {
        $("stage1").value = parsed.body?.scene || frame.video_id;
        $("stage2").value = "";
        resetQueryTools();
        syncQuery();
      }
      state.reference = frame;
      search().catch(() => {});
    }));
    const canBrowse = reviewVideo && state.capabilities?.qa?.video_review && framePath(frame);
    if (canBrowse) actions.append(button("Full video", "", () => reviewVideo(frame, false)));
    box.append(actions);

    if (answer) {
      const row = el("div", "answer-tag");
      row.append(document.createTextNode(`Answer: ${answer.answer} `));
      row.append(button(isPinned(frame, "qa") ? "Selected ✓" : "Select", "link", () => { togglePin(item, "qa"); renderInspector(); }),
        button("Submit", "link", () => openSubmit(frame, "qa", answer.answer)));
      box.append(row);
    }

    rankDetail(box, item, boxes);
    const text = topic ? item.transcript || item.text : item.graph_evidence?.transcript || item.graph_evidence?.text || "";
    const source = topic ? item.evidence_source : item.graph_evidence?.source;
    if (text) box.append(el("div", "section-label", chapterSources[source] || "What is said"), el("div", "text", text));
    const strip = keep ? fromStrip : el("div", "strip");
    box.append(el("div", "section-label", topic ? "Previous and next parts" : "Before and after"), strip);
    if (topic) box.append(el("div", "section-label", "Nearby frames"), el("div", "strip nearby"));
    if (canBrowse && state.capabilities.runtime_contract?.features?.includes("qa.video_overview")) {
      const summary = sameOverview ? previous : el("div", "video-overview");
      summary.dataset.key = videoKey(frame);
      box.append(summary);
      if (!sameOverview) loadOverview(summary, frame);
    }
    if (!topic) box.append(el("div", "text extra hint"));
    if (keep) {
      strip.classList.remove("nearby");
      for (const b of strip.querySelectorAll("button")) {
        b.classList.toggle("current", frameKey(b._frame) === frameKey(frame));
      }
      strip.scrollLeft = left;
      box.querySelector(".extra").style.minHeight = `${extraHeight}px`;
      // Ranked hits can have a taller header than adjacent frames. Preserve
      // the location of the thumbnails under the pointer even in that case.
      if (window.scrollY !== pageY) window.scrollTo(window.scrollX, pageY);
      box.scrollTop += strip.getBoundingClientRect().top - stripY;
    } else {
      box.scrollTop = 0;
    }
    loadInspectorContext(item, seq);
  }

  const chapterSources = {asr: "ASR", clipcap: "ClipCap · automatic caption", metadata: "Video metadata", visual: "Representative frame"};
  function chapterText(item) {
    const source = chapterSources[item.evidence_source] || "Chapter";
    return item.text ? source + " · " + item.text : source;
  }

  // Each untrusted ASR cue stays plain text. No question or media is sent to a model.
  const overviewCache = new Map();
  async function loadOverview(box, frame) {
    const key = videoKey(frame);
    box.hidden = true;
    try {
      if (!overviewCache.has(key)) {
        const request = ensureQA(frame, $("stage1").value.trim() || frame.video_id).then(
          ({session, candidate}) => api("/v1/qa/search/" + encodeURIComponent(session)
            + "/video/overview?" + new URLSearchParams({candidate_id: candidate})));
        overviewCache.set(key, request);
        if (overviewCache.size > 24) overviewCache.delete(overviewCache.keys().next().value);
        request.catch(() => { if (overviewCache.get(key) === request) overviewCache.delete(key); });
      }
      const data = await overviewCache.get(key);
      if (!box.isConnected || videoKey(state.selected) !== key || videoKey(data) !== key) return;
      const samples = data.samples.filter((sample) => videoKey(sample) === key && framePath(sample));
      const chapters = (data.summary?.chapters || []).filter((item) => videoKey(item) === key && framePath(item));
      if (!samples.length && !data.highlights.length && !chapters.length) return;
      box.append(el("strong", "", `Video overview · ${data.total} keyframes`));
      if (data.summary?.title) box.append(el("p", "", data.summary.title));
      if (data.summary?.description) box.append(el("p", "", data.summary.description));
      if (samples.length) {
        const previews = el("div", "strip overview-frames");
        for (const sample of samples) {
          const node = button("", "", () => inspect({...sample, kind: "frame"}), "Open " + clock(sample.timestamp_ms));
          node.append(image(sample), el("span", "", clock(sample.timestamp_ms)));
          previews.append(node);
        }
        box.append(previews);
      }
      if (chapters.length) {
        const list = el("details", "chapter-list");
        list.append(el("summary", "", `Browse ${chapters.length} ${chapters.length === 1 ? "chapter" : "chapters"}`));
        for (const item of chapters) {
          const row = el("p");
          const time = clock(item.timestamp_ms);
          row.append(button(time, "link", () => inspect({...item, kind: "frame"}), "Open representative frame at " + time),
            document.createTextNode("  " + chapterText(item)));
          list.append(row);
        }
        box.append(list);
      }
      for (const cue of data.highlights) {
        box.append(el("p", "", `ASR · ${clock(cue.start_ms)}  ${cue.text}`));
      }
      box.hidden = false;
    } catch { /* Optional overview never blocks frame navigation. */ }
  }

  // ---------- large image viewer ----------
  const viewer = {frames: [], index: 0, onOpen: inspect, speechSeq: 0, detail: true, scale: "fit"};
  const stage = $("viewer-stage");
  function scaleViewer(mode) {
    viewer.scale = mode;
    for (const key of ["fit", "native", "zoom"]) {
      $("viewer-" + key).setAttribute("aria-pressed", String(mode === key));
    }
    const img = $("viewer-image");
    img.style.width = img.style.height = "";
    if (mode !== "fit" && img.naturalWidth && stage.clientWidth) {
      const ratio = mode === "native" ? 1 : 2 * Math.min(
        stage.clientWidth / img.naturalWidth, stage.clientHeight / img.naturalHeight);
      img.style.width = img.naturalWidth * ratio + "px";
      img.style.height = img.naturalHeight * ratio + "px";
    }
    stage.scrollLeft = (stage.scrollWidth - stage.clientWidth) / 2;
    stage.scrollTop = (stage.scrollHeight - stage.clientHeight) / 2;
    stage.toggleAttribute("data-pan", stage.scrollWidth > stage.clientWidth || stage.scrollHeight > stage.clientHeight);
  }

  function loadViewerImage(frame) {
    clearTimeout(viewer.detailTimer);
    // Only this preview may be upgraded, even if the user returns to the same frame.
    const preview = el("img");
    preview.id = "viewer-image";
    preview.alt = `${frame.video_id} · ${clock(frame.timestamp_ms)}`;
    preview.draggable = false;
    stage.replaceChildren(preview);
    const label = $("viewer-size"), url = imageUrl(frame);
    label.textContent = url ? "Loading image…" : "Image unavailable";
    $("viewer-detail").setAttribute("aria-pressed", String(viewer.detail));
    if (!url) return;
    const current = () => $("viewer").open && stage.contains(preview);
    let previewLabel = "Preview";
    function showSize(img, kind) {
      label.textContent = `${kind} · ${img.naturalWidth} × ${img.naturalHeight}`;
    }
    preview.onload = () => {
      if (!current()) return;
      showSize(preview, previewLabel);
      scaleViewer(viewer.scale);
    };
    preview.onerror = () => {
      if (current()) label.textContent = "Image unavailable";
    };
    preview.src = url;
    if (!viewer.detail) return;
    viewer.detailTimer = setTimeout(() => {
      if (!current()) return;
      const detail = el("img");
      detail.onload = () => {
        if (!current()) return;
        detail.id = preview.id;
        detail.alt = preview.alt;
        detail.draggable = false;
        preview.replaceWith(detail);
        showSize(detail, "Detail");
        scaleViewer(viewer.scale);
      };
      detail.onerror = () => {
        if (!current()) return;
        previewLabel = "Detail unavailable · Preview";
        if (preview.naturalWidth) showSize(preview, previewLabel);
      };
      detail.src = url + "?rendition=detail";
    }, 300);
  }
  function viewerFrames(current) {
    const strips = [...$("inspector").querySelectorAll(".strip")];
    const nearby = strips.find((strip) => strip.classList.contains("nearby")) || strips[0];
    const list = [...(nearby?.querySelectorAll("button") || [])].map((b) => b._frame).filter(Boolean);
    return list.some((f) => frameKey(f) === frameKey(current)) ? list : [current, ...list];
  }
  function openViewer(frame, frames = viewerFrames(frame), onOpen = inspect, ranked = false) {
    viewer.frames = frames;
    viewer.onOpen = onOpen;
    $("viewer-pin").hidden = !ranked;
    viewer.index = Math.max(0, viewer.frames.findIndex((f) => frameKey(f) === frameKey(frame)));
    showViewerFrame();
    $("viewer").showModal();
  }
  function showViewerFrame() {
    const frame = viewer.frames[viewer.index];
    if (!frame) return;
    loadViewerImage(frame);
    const ranked = !$("viewer-pin").hidden;
    if (ranked) updatePinButton($("viewer-pin"), isPinned(frame));
    const prefix = ranked ? `${frame.batch_id} · ` : "";
    $("viewer-caption").textContent = `${prefix}${frame.video_id} · ${clock(frame.timestamp_ms)} · frame ${frame.source_frame_idx ?? "?"}   (${viewer.index + 1}/${viewer.frames.length})`;
    $("viewer-prev").disabled = viewer.index === 0;
    $("viewer-next").disabled = viewer.index >= viewer.frames.length - 1;
    showViewerSpeech(frame, ++viewer.speechSeq);
  }
  async function showViewerSpeech(frame, seq) {
    const label = $("viewer-asr-label"), text = $("viewer-asr");
    label.textContent = "ASR";
    text.scrollTop = 0;
    if (typeof frame.asr === "string" && frame.asr.trim()) {
      text.textContent = frame.asr;
      return;
    }
    text.textContent = "Loading transcript…";
    try {
      const path = framePath(frame);
      if (!path) throw new Error("Missing frame");
      // The shorter Details excerpt can end before the current timestamp.
      const data = await cached(`speech:${path}`, () => api(`${path}/evidence?limit=200`));
      if (seq !== viewer.speechSeq) return;
      const t = data.anchor?.timestamp_ms ?? frame.timestamp_ms;
      const segments = (data.segments || []).filter((s) => s.kind === "asr" && s.text?.trim()
        && Number.isFinite(s.start_ms) && Number.isFinite(s.end_ms) && s.start_ms <= s.end_ms);
      const active = segments.filter((s) => s.start_ms <= t && t < s.end_ms);
      if (active.length) {
        text.textContent = active.map((s) => s.text).join(" ");
      } else if (segments.length && Number.isFinite(t)) {
        const distance = (s) => Math.max(s.start_ms - t, t - s.end_ms, 0);
        const nearest = segments.reduce((a, b) => distance(a) <= distance(b) ? a : b);
        label.textContent = "Nearby ASR";
        text.textContent = `${clock(nearest.start_ms)}–${clock(nearest.end_ms)} · ${nearest.text}`;
      } else {
        text.textContent = "No transcript near this frame.";
      }
    } catch {
      if (seq === viewer.speechSeq) text.textContent = "Transcript unavailable.";
    }
  }
  function stepViewer(delta) {
    viewer.index = Math.min(Math.max(viewer.index + delta, 0), viewer.frames.length - 1);
    showViewerFrame();
  }

  // ---------- selection and export ----------
  function pinKey(item, task) { return `${task}:${frameKey(frameOf(item))}`; }
  function isPinned(item, task = "kis") {
    return !competition.active() && state.pins.some((p) => p.key === pinKey(item, task));
  }
  function togglePin(item, task) {
    if (competition.active()) return;
    const key = pinKey(item, task);
    const index = state.pins.findIndex((p) => p.key === key);
    if (index >= 0) state.pins.splice(index, 1);
    else {
      let row = {...frameOf(item), ...(item.kind === "frame" ? item : {})};
      if (task === "qa") {
        const answer = state.answers.get(frameKey(frameOf(item)));
        if (!answer) { toast("Ask a question about this frame first."); return; }
        row = {...row, answer: answer.answer};
      }
      delete row.kind;
      state.pins.push({key, task, item: row});
    }
    $("selection-count").textContent = String(state.pins.length);
  }
  function updatePinButton(control, pinned) {
    control.classList.toggle("on", pinned);
    control.setAttribute("aria-pressed", String(pinned));
    control.textContent = pinned ? "Selected ✓" : "Select";
  }
  function selectFrame(item) {
    if (competition.active()) {
      competition.attempt(frameOf(item));
      return;
    }
    togglePin(item, "kis");
    highlightPins();
  }
  function highlightPins() {
    const pinned = new Set(state.pins.filter(p => p.task === "kis").map(p => frameKey(p.item)));
    $("grid").querySelectorAll(".card").forEach((card) => {
      const on = pinned.has(card.dataset.key);
      card.classList.toggle("pinned", on);
      const pin = card.nextElementSibling;
      if (pin?.classList.contains("quick-pin")) pin.setAttribute("aria-pressed", String(on));
    });
    const control = $("inspector").querySelector(".kis-pin");
    if (control && state.selected) updatePinButton(control, isPinned(state.selected));
  }
  function renderSelection() {
    const task = $("export-task").value;
    const list = $("selected-items");
    list.replaceChildren();
    const pins = state.pins.filter((p) => p.task === task);
    if (!pins.length) list.append(el("li", "hint", "Nothing selected for this task."));
    pins.forEach((pin, rank) => {
      const frame = pin.item;
      const row = el("li");
      const move = (delta) => {
        const other = pins[rank + delta];
        if (!other) return;
        const a = state.pins.indexOf(pin), b = state.pins.indexOf(other);
        [state.pins[a], state.pins[b]] = [state.pins[b], state.pins[a]];
        renderSelection();
      };
      const up = button("↑", "", () => move(-1), "Move up"); up.disabled = rank === 0;
      const down = button("↓", "", () => move(1), "Move down"); down.disabled = rank === pins.length - 1;
      row.append(el("span", "", String(rank + 1)), image(frame),
        el("span", "grow", `${pin.item.video_id} · ${clock(frame.timestamp_ms)}${pin.item.answer ? ` · ${pin.item.answer}` : ""}`),
        up, down, button("×", "", () => {
          state.pins.splice(state.pins.indexOf(pin), 1);
          $("selection-count").textContent = String(state.pins.length);
          renderSelection();
          highlightPins();
        }, "Remove"));
      list.append(row);
    });
    $("export-status").textContent = "";
  }
  function download(blob, name) {
    const url = URL.createObjectURL(blob), link = el("a");
    link.href = url; link.download = name;
    document.body.append(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  function base64Blob(encoded) { return new Blob([Uint8Array.from(atob(encoded), (c) => c.charCodeAt(0))], {type: "text/csv;charset=utf-8"}); }
  async function blobBase64(blob) {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let text = "";
    for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode(...bytes.subarray(i, i + 8192));
    return btoa(text);
  }
  async function prepareExport() {
    const task = $("export-task").value;
    const chosen = state.pins.filter((p) => p.task === task);
    if (!chosen.length) throw new Error("Nothing selected for this task yet.");
    const rows = chosen.map((p, index) => ({...p.item, rank: index + 1}));
    const batchIds = [...new Set(rows.map((row) => row.batch_id))];
    const id = $("export-query-id").value.trim() || "01";
    if (!/^[A-Za-z0-9_-]{1,32}$/.test(id)) throw new Error("Query id: 1-32 letters, digits, - or _.");
    const filename = `query-${id}-${task}.csv`;
    let blob;
    if ((state.capabilities?.default_search_batches || []).length > 1) {
      const result = await api("/v1/submissions/preview", {method: "POST", body: {task, rows, answer_spec_id: QA_SPEC}});
      blob = base64Blob(result.csv_base64);
    } else if (batchIds.length === 1 && batchIds[0] === "aic26-b2") {
      const result = await api("/v1/b02/submissions/preview", {method: "POST", body: {task, rows, answer_spec_id: QA_SPEC}});
      blob = base64Blob(result.csv_base64);
    } else {
      if (batchIds.length !== 1) throw new Error("Select results from one dataset.");
      const body = {filename, batch_id: batchIds[0], query_id: id, answer_spec_id: QA_SPEC};
      if (task === "qa") body.predictions = rows;
      else body.hits = rows;
      blob = await api(task === "kis" ? "/v1/submissions/export" : `/v1/${task}/submissions/export`, {method: "POST", body, blob: true});
    }
    return {blob, filename, task, id, batchIds, rows};
  }
  async function exportSelection(stage) {
    const status = $("export-status");
    status.textContent = "Checking…";
    $("export-csv").disabled = $("stage-selection").disabled = true;
    try {
      const value = await prepareExport();
      if (stage) {
        if (value.batchIds.length !== 1) throw new Error("Staging needs results from one dataset.");
        const snapshot = await api("/v1/submissions/staging");
        const entry = {task: value.task, query_id: value.id, csv_base64: await blobBase64(value.blob)};
        state.staging = await api("/v1/submissions/staging/entries", {method: "POST", body: {expected_revision: snapshot.revision, batch_id: value.batchIds[0], entry}});
        renderStaging();
        $("staging-details").open = true;
        status.textContent = "Saved on the server.";
      } else {
        download(value.blob, value.filename);
        status.textContent = "Downloaded.";
      }
    } catch (error) {
      status.textContent = errorText(error);
    } finally {
      $("export-csv").disabled = $("stage-selection").disabled = false;
    }
  }
  async function loadStaging() {
    try { state.staging = await api("/v1/submissions/staging"); renderStaging(); }
    catch (error) { $("staging-entries").textContent = errorText(error); }
  }
  function renderStaging() {
    const target = $("staging-entries");
    target.replaceChildren();
    const entries = Object.values(state.staging?.entries || {});
    if (!entries.length) target.append(el("p", "hint", "No staged files."));
    for (const entry of entries) {
      const row = el("div", "staging-row");
      row.append(el("span", "", `${entry.filename} · ${entry.row_count ?? ""} rows`));
      if (entry.csv_base64) row.append(button("CSV", "", () => download(base64Blob(entry.csv_base64), entry.filename)));
      row.append(button("ZIP", "", async () => {
        try {
          const bundle = await api("/v1/submissions/bundles", {method: "POST", body: {mode: "current", batch_id: entry.batch_id, entry_filenames: [entry.filename], staging_revision: state.staging.revision}});
          if (!String(bundle.download_url).startsWith("/v1/submissions/bundles/")) throw new Error("Invalid download link.");
          download(await api(bundle.download_url, {blob: true}), bundle.filename || "submission.zip");
        } catch (error) { $("export-status").textContent = errorText(error); }
      }));
      target.append(row);
    }
  }

  // ---------- assistant ----------
  function chatMessage(role, content, {answer = false} = {}) {
    const wrap = el("div", `msg ${role}`);
    const bubble = el("div", `bubble${answer ? " answer" : ""}`);
    if (content instanceof Node) bubble.append(content); else bubble.textContent = content;
    wrap.append(bubble, el("time", "", now()));
    $("chat").append(wrap);
    $("chat").scrollTop = $("chat").scrollHeight;
    return wrap;
  }
  function entityLabels() {
    return (state.graph?.nodes || []).filter((n) => n.kind === "entity").map((n) => n.label).slice(0, 24);
  }

  const pendingSessions = new Map();
  async function ensureQA(frame, description) {
    const key = frameKey(frame);
    const known = state.answers.get(`session:${key}`);
    if (known) return known;
    if (pendingSessions.has(key)) return pendingSessions.get(key);
    const request = injectFrame(frame, description);
    pendingSessions.set(key, request);
    try { return await request; } finally { pendingSessions.delete(key); }
  }
  async function injectFrame(frame, description) {
    const value = await api("/v1/qa/inject", {method: "POST", body: {...identity(frame), query_id: queryId(), event_description: description, source: "kis_bridge"}});
    const candidate = (value.candidates || [])[0];
    if (!candidate) throw new Error("This frame cannot be opened for question answering.");
    const record = {session: value.search_id, candidate: candidate.candidate_id};
    state.answers.set(`session:${frameKey(frame)}`, record);
    return record;
  }

  // Answers come only from the verified Visual Q&A workflow on one concrete frame.
  async function answerOn(target, question) {
    const description = $("stage1").value.trim() || question;
    const looking = el("div", "typing", "Looking at the frame…");
    $("chat").append(looking);
    $("chat").scrollTop = $("chat").scrollHeight;
    try {
      return await answerWithSession(target, question, description);
    } finally {
      looking.remove();
    }
  }

  async function answerWithSession(target, question, description) {
    const {session, candidate} = await ensureQA(target, description);
    // Gemini answers the selected frame in seconds; the user chose it as the Q&A model.
    const value = await api(`/v1/qa/search/${encodeURIComponent(session)}/answer`, {method: "POST", body: {
      candidate_id: candidate, question, answer_spec_id: QA_SPEC, answer_engine: "vlm",
      reasoning_policy: "gemini_then_local", allow_external_frame_transfer: true}});
    const result = (value.answers || []).find((a) => a.candidate_id === candidate);
    if (!result?.answerable || !result.answer) {
      return chatMessage("bot", "I can't tell from this frame. Try a nearby frame from “Before and after”.");
    }
    state.answers.set(frameKey(target), {answer: result.answer});
    const reply = chatMessage("bot", result.answer, {answer: true});
    const used = button("", "used-frame", () => inspect({...target, kind: "frame"}), `Frame ${target.video_id}`);
    used.append(image(target));
    reply.insertBefore(used, reply.lastChild);
    if (state.selected) renderInspector();
    return reply;
  }

  async function answerQuestion(route, message) {
    let target = state.selected ? frameOf(state.selected) : state.hits[0] ? frameOf(state.hits[0]) : null;
    if (!target) {
      resetQueryTools();
      $("stage2").value = "";
      state.reference = null;
      $("stage1").value = route.query || message;
      await search();
      target = state.hits[0] ? frameOf(state.hits[0]) : null;
    }
    if (!target) return chatMessage("bot", "I could not find a frame for this question.");
    return answerOn(target, route.question || message);
  }

  async function sendChat(event) {
    event.preventDefault();
    if (competition.active()) return;
    const input = $("chat-input");
    const message = input.value.trim();
    if (!message) return;
    input.value = "";
    chatMessage("user", message);
    const typing = el("div", "typing", "…");
    $("chat").append(typing);
    const send = $("chat-form").querySelector("button");
    send.disabled = true;
    try {
      if (state.selected) {
        // A selected frame owns the conversation: every message is a question about it.
        typing.remove();
        await answerOn(frameOf(state.selected), message);
        return;
      }
      const route = await api("/v1/assistant/route", {method: "POST", body: {
        message, context_query: $("stage1").value.trim(), context_entities: entityLabels(),
        has_frame: Boolean(state.selected || state.hits.length)}});
      typing.remove();
      if (route.intent === "search_assistance") {
        const content = el("div");
        content.append(document.createTextNode(route.message));
        if (route.suggestions?.length) {
          const chips = el("div", "suggestions");
          for (const text of route.suggestions) chips.append(button(text, "", () => {
            resetQueryTools(); $("stage2").value = text; $("stage2").focus();
            syncQuery();
          }));
          content.append(chips);
        }
        chatMessage("bot", content);
      } else if (route.intent === "question_answering") {
        await answerQuestion(route, message);
      } else {
        resetQueryTools();
        state.reference = null;
        $("stage1").value = route.query || message;
        $("stage2").value = "";
        const count = await search();
        chatMessage("bot", count ? `Found ${count} ${count === 1 ? "match" : "matches"}.` : "No matches.");
      }
    } catch (error) {
      typing.remove();
      if (error.name !== "AbortError") chatMessage("bot", errorText(error));
    } finally {
      send.disabled = false;
    }
  }

  // ---------- DRES submission ----------
  // `submitting` holds the in-flight ticket; one answer is sent at a time and never resent by the UI.
  const dres = {state: null, pending: null, previewSeq: 0, submitting: null, closeTimer: null};
  const VERDICTS = {
    CORRECT: "Correct ✓",
    WRONG: "Wrong ✗",
    INDETERMINATE: "Pending judgement · do not resubmit",
    UNDECIDABLE: "Submitted · undecidable",
  };

  function formatTimeLeft(raw) {
    if (!Number.isFinite(raw) || raw < 0) return "";
    const ms = raw > 3600 ? raw : raw * 1000;
    return ` · ${clock(ms)} left`;
  }

  function fillEvaluations(select) {
    const s = dres.state || {};
    const options = (s.evaluations || []).map((evaluation) => {
      const status = evaluation.status && evaluation.status !== "ACTIVE" ? ` (${evaluation.status.toLowerCase()})` : "";
      const option = el("option", "", `${evaluation.name}${status}`);
      option.value = evaluation.id;
      return option;
    });
    if (!options.length) {
      const none = el("option", "", "No evaluations available");
      none.value = "";
      options.push(none);
    }
    select.replaceChildren(...options);
    select.value = s.evaluation_id || select.options[0]?.value || "";
  }
  // ---------- live task bar ----------
  const TASK_POLL_MS = 5000;
  const live = {timer: null, busy: false, expired: false, deadline: null, seq: 0};
  function showTask(text, tone = "") {
    $("dres-bar-task").textContent = text;
    $("dres-bar").dataset.tone = tone;
  }
  function tickTask() {
    $("dres-bar-time").textContent = live.deadline === null ? "" : clock(Math.max(0, live.deadline - Date.now()));
  }
  async function pollTask() {
    // Practice keeps DRES off, and a hidden tab does not need a clock.
    if (live.busy || !dres.state?.connected || competition.active() ||
        $("practice-dialog").open || document.hidden) return;
    live.busy = true;
    const seq = live.seq;
    try {
      const value = await api("/v1/dres/task");
      if (seq !== live.seq) return;
      const status = value.state?.taskStatus;
      const running = status === "RUNNING";
      const left = value.time_left ?? value.state?.timeLeft;
      live.deadline = running && Number.isFinite(left) && left >= 0 ? Date.now() + (left > 3600 ? left : left * 1000) : null;
      const name = value.task?.name;
      const note = status && status !== "unknown" ? status.toLowerCase().replaceAll("_", " ") : "";
      showTask([dres.state.evaluation_name, name || (note ? "" : "No task running"), running ? "" : note].filter(Boolean).join(" · "),
        running ? "running" : "");
    } catch (error) {
      if (seq !== live.seq) return;
      live.deadline = null;
      if (error?.status === 401) {
        live.expired = true;
        dres.state.connected = false;
        renderDres();
      } else showTask("DRES is not responding", "warning");
    } finally {
      live.busy = false;
      tickTask();
    }
  }
  function syncTaskBar() {
    const connected = Boolean(dres.state?.connected);
    if (connected) live.expired = false;
    $("dres-bar").hidden = competition.active() || (!connected && !live.expired);
    if (!connected) {
      live.seq++;
      live.deadline = null;
      clearInterval(live.timer);
      live.timer = null;
      if (live.expired) showTask("DRES session expired. Click to reconnect", "warning");
      tickTask();
    } else if (!live.timer) {
      showTask("Reading the DRES task…");
      let ticks = 0;
      live.timer = setInterval(() => {
        $("dres-bar").hidden = competition.active();
        tickTask();
        if (++ticks * 1000 >= TASK_POLL_MS) { ticks = 0; pollTask(); }
      }, 1000);
      pollTask();
    }
  }
  function openDres() {
    $("dres-status").textContent = "";
    renderDres();
    if (dres.state?.connected) loadDresTask();
    $("dres-dialog").showModal();
  }

  function renderDres() {
    const s = dres.state || {};
    syncTaskBar();
    $("dres-open").classList.toggle("connected", Boolean(s.connected));
    $("dres-open").textContent = s.connected ? "DRES ✓" : "DRES";
    $("dres-login").hidden = Boolean(s.connected);
    $("dres-session").hidden = !s.connected;
    if (!s.connected) {
      if (!$("dres-server").value) $("dres-server").value = s.server_url || "";
      return;
    }
    const profileTag = s.profile === "vbs2027" ? " (VBS 2027)" : "";
    $("dres-who").textContent = `Connected to ${s.server_url} as ${s.username}${profileTag}.`;
    fillEvaluations($("dres-evaluation"));
  }
  async function loadDresTask() {
    $("dres-task").textContent = "";
    try {
      const value = await api("/v1/dres/task");
      const taskStatus = value.state?.taskStatus;
      const remaining = formatTimeLeft(value.time_left ?? value.state?.timeLeft);
      if (value.task) {
        const statusNote = taskStatus ? ` (${taskStatus.toLowerCase()}${remaining})` : remaining;
        $("dres-task").textContent = `Current task: ${value.task.name}${statusNote}`;
      } else if (taskStatus && taskStatus !== "NO_TASK") {
        $("dres-task").textContent = `Task state: ${taskStatus.toLowerCase()}${remaining}`;
      } else {
        $("dres-task").textContent = "No task is running right now.";
      }
    } catch { /* The task name is a convenience only. */ }
  }
  async function dresCall(path, body, status = $("dres-status")) {
    status.textContent = "";
    try {
      dres.state = await api(path, {method: "POST", body});
      renderDres();
      if (dres.state.connected) loadDresTask();
      return true;
    } catch (error) {
      status.textContent = errorText(error);
      return false;
    }
  }
  async function selectEvaluation(id) {
    if (id && dres.state?.connected && id !== dres.state.evaluation_id) await dresCall("/v1/dres/evaluation", {evaluation_id: id});
  }

  async function openSubmit(target, task, answer = "") {
    if (competition.active()) { toast("DRES is off. Select a frame to check it locally."); return; }
    const frames = Array.isArray(target) ? target : [target];
    const frame = frames[0];
    if (!dres.state?.connected) {
      $("dres-status").textContent = "Connect to DRES first, then submit again.";
      renderDres();
      $("dres-dialog").showModal();
      return;
    }
    if (dres.submitting) { toast("A DRES submission is still in progress. Wait for its verdict."); return; }
    clearTimeout(dres.closeTimer);
    clearTimeout(answerTimer);
    dres.pending = {frame, frames, task};
    const preview = $("submit-preview");
    preview.replaceChildren(...frames.slice(0, 4).map((f) => image(f)), el("div", "", frame.video_id));
    fillEvaluations($("submit-evaluation"));
    $("submit-answer-field").hidden = task !== "qa";
    $("submit-text-only").hidden = dres.state.profile !== "vbs2027";
    $("submit-answer").value = answer;
    $("submit-answer").disabled = $("submit-evaluation").disabled = false;
    $("submit-status").textContent = "";
    $("submit-confirm").disabled = true;
    $("submit-dialog").showModal();
    if (task === "qa") $("submit-answer").select();
    await refreshPreview();
  }
  function submitRequest() {
    const {frame, frames, task} = dres.pending;
    const body = {task, evaluation_id: $("submit-evaluation").value || null};
    if (task === "trake" || (task === "avs" && frames.length > 1)) body.frames = frames.map(identity);
    else body.frame = identity(frame);
    if (task === "qa") body.answer = $("submit-answer").value;
    return body;
  }
  async function refreshPreview() {
    if (!dres.pending || dres.submitting || dres.pending.lockSubmit) return;
    if (dres.pending.task === "qa" && !$("submit-answer").value.trim()) {
      dres.previewSeq++;
      dres.pending.preview = null;
      $("submit-summary").textContent = "Type your answer above to submit it.";
      $("submit-body").textContent = "";
      $("submit-confirm").disabled = true;
      return;
    }
    await previewRequest(dres.pending, submitRequest());
  }
  async function previewRequest(ticket, body) {
    const seq = ++dres.previewSeq;
    try {
      const value = await api("/v1/dres/preview", {method: "POST", body});
      if (seq !== dres.previewSeq) return false;
      ticket.preview = JSON.stringify(body);
      $("submit-summary").textContent = value.summary;
      const preview = value.bodies?.length > 1 ? value.bodies : value.body;
      $("submit-body").textContent = JSON.stringify(preview, null, 2);
      $("submit-confirm").disabled = Boolean(dres.submitting) || !body.evaluation_id;
      return true;
    } catch (error) {
      if (seq !== dres.previewSeq) return false;
      ticket.preview = null;
      $("submit-summary").textContent = errorText(error);
      $("submit-body").textContent = "";
      $("submit-confirm").disabled = true;
      return false;
    }
  }
  function describeDresOutcome(result) {
    if (result.is_error && result.status === "error") {
      const unconfirmed = (result.submissions || []).filter(item => item.is_error)
        .map(item => item.body?.answerSets?.[0]?.answers?.[0]?.mediaItemName).filter(Boolean);
      const reason = result.description || "Check DRES before retrying.";
      const label = unconfirmed.length ? `Unconfirmed · ${unconfirmed.join(", ")}. ${reason}` : reason;
      return {label, tone: "wrong", closeDialog: true};
    }
    if (result.status === "unknown") {
      // DRES may already have scored it; keep the dialog open and never re-enable a blind resend.
      return {label: `Outcome unknown · ${result.description || "check DRES before resending."}`, tone: "wrong", closeDialog: false, lockSubmit: true};
    }
    if (result.status === "pending") {
      return {label: VERDICTS.INDETERMINATE, tone: "", closeDialog: true};
    }
    if (result.status === "filtered") {
      const detail = result.description ? `: ${result.description}` : "";
      return {label: `Filtered (no penalty)${detail}`, tone: "", closeDialog: true};
    }
    if (result.status === "no_running_task") {
      return {label: `No running task: ${result.description || "wait for the task to start"}`, tone: "wrong", closeDialog: false};
    }
    if (result.status === "correct" || result.verdict === "CORRECT") {
      return {label: VERDICTS.CORRECT, tone: "correct", closeDialog: true};
    }
    if (result.status === "wrong" || result.verdict === "WRONG") {
      return {label: VERDICTS.WRONG, tone: "wrong", closeDialog: true};
    }
    if (result.accepted) {
      return {label: VERDICTS[result.verdict] || "Submitted", tone: "", closeDialog: true};
    }
    return {label: `Rejected: ${result.description || "no reason given"}`, tone: "wrong", closeDialog: true};
  }
  async function confirmSubmit() {
    if (competition.active()) return;
    if (!dres.pending || dres.submitting || dres.pending.lockSubmit) return;
    const confirm = $("submit-confirm");
    const ticket = dres.pending;
    // Freeze the form before any await, including a final preview for a debounced edit.
    const body = submitRequest();
    clearTimeout(answerTimer);
    dres.previewSeq++;
    dres.submitting = ticket;
    const locked = [$("submit-answer"), $("submit-evaluation")];
    locked.forEach((field) => { field.disabled = true; });
    confirm.disabled = true;
    $("submit-status").textContent = "Submitting…";
    try {
      if (ticket.preview !== JSON.stringify(body)) {
        const ok = await previewRequest(ticket, body);
        if (!ok || !$("submit-dialog").open) {
          $("submit-status").textContent = "";
          return;
        }
      }
      await selectEvaluation(body.evaluation_id || "");
      const result = await api("/v1/dres/submit", {method: "POST", body});
      const outcome = describeDresOutcome(result);
      chatMessage("bot", `DRES · ${result.summary}\n${outcome.label}`);
      if (dres.pending !== ticket) return;
      if (result.submissions?.length > 1) $("submit-summary").textContent = result.summary;
      const status = $("submit-status");
      status.replaceChildren(el("span", `verdict${outcome.tone ? ` ${outcome.tone}` : ""}`, outcome.label));
      if (outcome.closeDialog) {
        dres.pending = null;
        dres.closeTimer = setTimeout(() => $("submit-dialog").close(), 1600);
      } else {
        ticket.lockSubmit = Boolean(outcome.lockSubmit);
        confirm.disabled = ticket.lockSubmit;
      }
    } catch (error) {
      if (dres.pending !== ticket) return;
      if (error?.status === 401 && dres.state) {
        dres.state.connected = false;
        renderDres();
        $("submit-status").textContent = "Session expired · reconnect to DRES and submit again.";
      } else {
        $("submit-status").textContent = errorText(error);
      }
      confirm.disabled = false;
    } finally {
      dres.submitting = null;
      locked.forEach((field) => { field.disabled = Boolean(ticket.lockSubmit); });
    }
  }
  function searchLogEvents(query, refinement, reference) {
    const timestamp = Date.now();
    const events = [{timestamp, category: "TEXT", type: "query", value: query.slice(0, 1000)}];
    if (refinement) events.push({timestamp, category: "FILTER", type: "refinement", value: refinement.slice(0, 1000)});
    if (reference) events.push({timestamp, category: "IMAGE", type: "similar_frame", value: `${reference.video_id}:${reference.source_frame_idx ?? ""}`});
    return events;
  }
  function logQueryEvents(events) {
    if (competition.active()) return;
    if (!dres.state?.connected || !dres.state.log_queries || !events.length) return;
    api("/v1/dres/log/query", {method: "POST", body: {events}}).catch(() => {});
  }
  function logSearchInteraction(events) {
    logQueryEvents(events);
  }
  function logResults(query, events) {
    if (competition.active()) return;
    if (!dres.state?.connected || !dres.state.log_results || !state.hits.length) return;
    api("/v1/dres/log", {
      method: "POST",
      body: {
        query,
        events,
        frames: state.hits.slice(0, 100).map((hit) => identity(frameOf(hit))),
      },
    }).catch(() => {});
  }

  // ---------- resizable panels ----------
  const LAYOUT_KEY = "evibind.layout";
  const MIN_RESULTS_W = 380;
  function loadLayout() {
    // Storage can hold anything, so keep only usable sizes.
    let saved = null;
    try { saved = JSON.parse(localStorage.getItem(LAYOUT_KEY)); } catch { /* use the defaults */ }
    const layout = {};
    for (const name of ["left", "right", "inspector"]) {
      if (Number.isFinite(saved?.[name]) && saved[name] > 0) layout[name] = saved[name];
    }
    return layout;
  }
  function saveLayout(layout) {
    try { localStorage.setItem(LAYOUT_KEY, JSON.stringify(layout)); } catch { /* sizes last for this page */ }
  }
  function applyLayout(layout) {
    const app = document.querySelector(".app");
    // A width saved on a larger screen must leave room for the results.
    const left = Math.min(Math.max(layout.left || 250, 200), 480);
    const room = Math.max(280, window.innerWidth - left - 48 - MIN_RESULTS_W);
    if (layout.left) app.style.setProperty("--left-w", `${left}px`);
    if (layout.right) app.style.setProperty("--right-w", `${Math.min(Math.max(layout.right, 280), room)}px`);
    if (layout.inspector) document.querySelector(".right").style.setProperty("--inspector-h", `${layout.inspector}px`);
  }
  function enableGutters() {
    const app = document.querySelector(".app");
    const layout = loadLayout();
    applyLayout(layout);
    window.addEventListener("resize", () => applyLayout(layout));
    for (const gutter of document.querySelectorAll("[data-gutter]")) {
      gutter.addEventListener("pointerdown", (event) => {
        event.preventDefault();
        gutter.setPointerCapture(event.pointerId);
        gutter.classList.add("dragging");
        const bounds = app.getBoundingClientRect();
        const panel = document.querySelector(".right").getBoundingClientRect();
        const move = (e) => {
          if (gutter.dataset.gutter === "left") layout.left = Math.round(Math.min(Math.max(e.clientX - bounds.left - 12, 200), 480));
          else if (gutter.dataset.gutter === "right") layout.right = Math.round(Math.min(Math.max(bounds.right - e.clientX - 12, 280), Math.max(320, bounds.width * 0.6)));
          else layout.inspector = Math.round(Math.min(Math.max(e.clientY - panel.top - 40, 160), panel.height - 180));
          applyLayout(layout);
        };
        const up = () => {
          gutter.classList.remove("dragging");
          gutter.removeEventListener("pointermove", move);
          gutter.removeEventListener("pointerup", up);
          saveLayout(layout);
          if (state.view === "graph" && state.graph?.nodes?.length) { state.graphFocus = undefined; renderGraph(); }
        };
        gutter.addEventListener("pointermove", move);
        gutter.addEventListener("pointerup", up);
      });
      gutter.addEventListener("dblclick", () => {
        delete layout[gutter.dataset.gutter === "inspector" ? "inspector" : gutter.dataset.gutter];
        app.style.removeProperty(`--${gutter.dataset.gutter}-w`);
        if (gutter.dataset.gutter === "inspector") document.querySelector(".right").style.removeProperty("--inspector-h");
        saveLayout(layout);
      });
    }
  }

  // ---------- wiring ----------
  function resetPractice(query = "") {
    kept = null;
    state.recent = [];
    pasteCache.clear();
    renderRecent();
    state.history = [];
    state.turn = -1;
    state.groupVideos = false;
    state.view = "grid";
    $("query-language").value = "auto";
    $("dataset").value = "all";
    $("dataset").dispatchEvent(new Event("change"));
    $("stage1").value = query;
    $("stage2").value = "";
    syncQuery();
    $("stage1").focus();
    if (query) {
      $("stage1").setSelectionRange(0,0);
      $("stage1").scrollTop = 0;
      searchFromForm($("stage1"));
    }
  }
  const competition = window.createCompetition({
    api, cached, framePath, imageUrl, download, toast,
    current: index => !state.request && state.view === "grid" && !state.sequences ? state.hits[index] : null,
    batches: () => state.capabilities?.default_search_batches || [],
    canStart: () => !state.request && !$("chat-form").querySelector("button").disabled,
    startTask: resetPractice, leavePractice: resetPractice,
  });
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => {
    state.view = b.dataset.view;
    if (state.view !== "graph") state.groupVideos = state.view === "videos";
    state.graphFocus = undefined;
    render();
  }));
  $("frame-keys").addEventListener("click", () => {
    $("keys-video").hidden = !(reviewVideo && state.capabilities?.qa?.video_review);
    $("keys-dialog").showModal();
  });
  $("grid").addEventListener("keydown", frameKeys);
  $("grid").addEventListener("focusin", event => {
    const card = event.target.closest(".result-tile .card");
    if (!card || card.tabIndex === 0) return;
    const previous = $("grid").querySelector('.result-tile .card[tabindex="0"]');
    if (previous) previous.tabIndex = -1;
    card.tabIndex = 0;
  });
  async function searchFromForm(origin = null, {english = "", allowMulti = true, autoPaste = false} = {}) {
    const first = $("stage1").value, second = $("stage2").value;
    state.reference = null;
    const count = await search({english, allowMulti, autoPaste}).catch(() => 0);
    if (count && origin && document.activeElement === origin &&
        first === $("stage1").value && second === $("stage2").value &&
        !document.querySelector("dialog[open]")) focusRank(0);
  }
  $("search-form").addEventListener("submit", (event) => {
    event.preventDefault();
    searchFromForm();
  });
  $("undo").addEventListener("click", () => restoreTurn(state.turn - 1));
  $("redo").addEventListener("click", () => restoreTurn(state.turn + 1));
  $("hold").addEventListener("click", compareTurns);
  $("swap").addEventListener("click", compareTurns);
  $("release").addEventListener("click", () => { kept = null; renderRefine(); });
  $("first-turn").addEventListener("click", () => restoreTurn(0));
  $("relations").querySelectorAll("input").forEach((box) => box.addEventListener("change", () => {
    if (box.checked) state.relations.add(box.value); else state.relations.delete(box.value);
    state.viewBox = null;
    render();
  }));
  const ASSISTANT_KEY = "evibind.assistant";
  function showAssistant(open) {
    $("chat").hidden = !open;
    $("assistant-toggle").setAttribute("aria-expanded", String(open));
    $("detail-pane").classList.toggle("chat-open", open);
  }
  try { showAssistant(localStorage.getItem(ASSISTANT_KEY) === "open"); } catch { showAssistant(false); }
  $("assistant-toggle").addEventListener("click", () => {
    const open = $("chat").hidden;
    showAssistant(open);
    try { localStorage.setItem(ASSISTANT_KEY, open ? "open" : "closed"); } catch { /* lasts for this page */ }
  });
  $("chat-form").addEventListener("submit", (event) => { showAssistant(true); sendChat(event); });
  $("selection-open").addEventListener("click", () => { renderSelection(); loadStaging(); $("selection-dialog").showModal(); });
  const reviewVideo = window.createVideoReview?.({
    api, el, button, image, clock, inspect, openViewer, ensureQA,
    forget: (frame) => state.answers.delete(`session:${frameKey(frame)}`),
  });
  document.querySelectorAll("[data-close]").forEach((b) => b.addEventListener("click", () => b.closest("dialog").close()));
  $("dres-open").addEventListener("click", openDres);
  $("dres-bar").addEventListener("click", openDres);
  $("dres-login").addEventListener("submit", async (event) => {
    event.preventDefault();
    const ok = await dresCall("/v1/dres/login", {server_url: $("dres-server").value.trim(), username: $("dres-user").value.trim(),
      password: $("dres-password").value, session_id: $("dres-token").value.trim()});
    $("dres-password").value = "";
    $("dres-token").value = "";
    if (ok) $("dres-status").textContent = "Connected.";
  });
  $("dres-evaluation").addEventListener("change", () => selectEvaluation($("dres-evaluation").value));
  $("dres-refresh").addEventListener("click", () => dresCall("/v1/dres/refresh"));
  $("dres-logout").addEventListener("click", () => dresCall("/v1/dres/logout"));
  $("submit-evaluation").addEventListener("change", refreshPreview);
  let answerTimer;
  $("submit-answer").addEventListener("input", () => { clearTimeout(answerTimer); answerTimer = setTimeout(refreshPreview, 250); });
  $("submit-confirm").addEventListener("click", confirmSubmit);
  $("export-task").addEventListener("change", renderSelection);
  $("export-csv").addEventListener("click", () => exportSelection(false));
  $("stage-selection").addEventListener("click", () => exportSelection(true));
  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && !event.isComposing &&
        event.keyCode !== 229 && !event.defaultPrevented && !document.querySelector("dialog[open]")) {
      const inQuery = event.target === $("stage1") || event.target === $("stage2");
      if (!inQuery && event.target.closest("input,textarea,select,[contenteditable]")) return;
      event.preventDefault();
      if (event.repeat) return;
      if (inQuery && $("search-form").reportValidity()) searchFromForm(event.target);
      else if (!inQuery) $("search-form").requestSubmit();
    }
  });
  enablePanZoom($("graph"));
  enableGutters();
  $("viewer-detail").addEventListener("click", () => {
    viewer.detail = !viewer.detail;
    loadViewerImage(viewer.frames[viewer.index]);
  });
  for (const mode of ["fit", "native", "zoom"]) {
    $("viewer-" + mode).addEventListener("click", () => scaleViewer(mode));
  }
  window.addEventListener("resize", () => { if ($("viewer").open) scaleViewer(viewer.scale); });
  let drag;
  stage.addEventListener("pointerdown", e => {
    if (e.pointerType !== "mouse" || e.button !== 0 || !stage.hasAttribute("data-pan")) return;
    drag = {x: e.clientX + stage.scrollLeft, y: e.clientY + stage.scrollTop};
    stage.setPointerCapture(e.pointerId);
  });
  stage.addEventListener("pointermove", e => {
    if (!drag || !stage.hasPointerCapture(e.pointerId)) return;
    stage.scrollTo(drag.x - e.clientX, drag.y - e.clientY);
  });
  stage.addEventListener("lostpointercapture", () => { drag = null; });
  $("viewer-prev").addEventListener("click", () => stepViewer(-1));
  $("viewer-pin").addEventListener("click", () => {
    const frame = viewer.frames[viewer.index];
    if (!frame || $("viewer-pin").hidden) return;
    selectFrame(frame);
    updatePinButton($("viewer-pin"), isPinned(frame));
  });
  $("viewer-next").addEventListener("click", () => stepViewer(1));
  $("viewer-open").addEventListener("click", () => {
    const f = viewer.frames[viewer.index];
    $("viewer").close();
    if (f) viewer.onOpen(f);
  });
  $("viewer").addEventListener("close", () => {
    if (!$("viewer").open) {
      clearTimeout(viewer.detailTimer);
      viewer.speechSeq++;
      stage.replaceChildren();
      viewer.scale = "fit";
      viewer.frames = [];
      viewer.onOpen = inspect;
    }
  });
  $("viewer").addEventListener("keydown", (event) => {
    if (event.key === "ArrowLeft") { event.preventDefault(); stepViewer(-1); }
    if (event.key === "ArrowRight") { event.preventDefault(); stepViewer(1); }
  });
  $("viewer").addEventListener("click", (event) => { if (event.target === $("viewer")) $("viewer").close(); });

  // Capabilities decide the CSV export route (single or combined datasets).
  api("/v1/runtime/capabilities").then((value) => {
    state.capabilities = value;
    const scope = value.default_search_batches || [];
    setupCollections(scope);
    syncQuery();
  }).catch(() => {});
  // Start loading the local VLM now so the first question does not wait for it.
  api("/v1/assistant/prewarm", {method: "POST"}).catch(() => {});
  api("/v1/dres/state").then((value) => { dres.state = value; renderDres(); }).catch(() => {});
  syncSearchButton();
  render();
})();
