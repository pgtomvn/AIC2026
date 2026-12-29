// Literal phrases only. Keep the user's spelling in the editor and history.
(() => {
  "use strict";
  const marks = {
    '"': ["ocr", '"'], "“": ["ocr", "”"],
    "'": ["asr", "'"], "‘": ["asr", "’"],
    "[": ["caption", "]"],
  };
  const labels = {ocr: "OCR", asr: "ASR", caption: "Caption"};
  const word = ch => Boolean(ch && /[\p{L}\p{N}]/u.test(ch));
  const escape = ch => ch && "\\\"'[]‘’“”".includes(ch);
  function scan(input, filters, unmark = false) {
    let scene = "", value = "", source, close;
    for (let i = 0; i < input.length; i++) {
      let c = input[i];
      if (c === "\\" && escape(input[i+1])) {
        c = (unmark ? "\\" : "") + input[++i];
      } else if (source) {
        const apostrophe = source === "asr" && word(input[i-1]) && word(input[i+1]);
        if (c === close && !apostrophe) {
          if (unmark) scene += value;
          value = value.trim();
          if (!/[a-z0-9]/i.test(value) || /[^\x00-\x7f]/.test(value.replace(/[^\p{L}\p{N}]/gu, ""))) {
            throw Error("Enter English words or numbers inside the " + labels[source] + " marks.");
          }
          filters[source].push(value);
          source = null;
          if (!unmark) scene += " ";
          continue;
        }
      } else if (marks[c] && !(c === "'" && word(input[i-1])) &&
                 !(c === '"' && /[0-9]/.test(input[i-1] || "") && !word(input[i+1]))) {
        [source, close] = marks[c];
        value = "";
        continue;
      } else if (c === "]" || c === "”") {
        throw Error("Unexpected closing " + c + ". Add its opening mark or escape it with a backslash.");
      }
      if (source) value += c;
      else scene += c;
    }
    if (source) throw Error("Close the " + labels[source] + " phrase with " + close);
    return scene.trim();
  }

  function parse(query, refinement = "", {frameCaptions = false} = {}) {
    const filters = {ocr: [], asr: [], caption: []};
    const first = scan(query, filters), second = scan(refinement, filters);
    const names = Object.keys(filters).filter(k => filters[k].length);
    if (!names.length) return {first, second, body: null};
    if (!frameCaptions && filters.caption.length && names.length > 1) {
      throw Error("This server supports captions on MVK1 only. Search V3C OCR and speech separately.");
    }
    if (query.includes(">>") || refinement.includes(">>")) {
      throw Error("Use one scene with text clues. Remove >> or remove the phrase marks.");
    }
    for (const name of names) {
      const joined = filters[name].join(" ");
      const words = new Set(joined.toLowerCase().match(/[a-z0-9]+/g));
      if (filters[name].length > 4 || joined.length > 512 || words.size > 12) {
        throw Error(labels[name] + " accepts up to 4 phrases, 12 distinct words and 512 characters.");
      }
    }
    const scene = [first, second].filter(s => /[\p{L}\p{N}]/u.test(s)).join(". ").replace(/\s+/g, " ");
    return {first, second, body: {scene, ...filters}};
  }

  const unmark = text => scan(text, {ocr: [], asr: [], caption: []}, true);
  globalThis.SearchClues = {parse, unmark};
})();

// Plain VBS descriptions. A typed clue, reference or ordered search follows its own route.
(() => {
  "use strict";
  const words = s => s.match(/[\p{L}\p{N}]+/gu) || [];
  const key = s => words(s).join(" ").toLowerCase();
  const spatial = /\b(?:background|foreground|left|right|corner|behind|above|below|beside|across|next to|upper|lower|bottom|top|center|centre)\b/i;
  const visual = /\b(?:red|blue|yellow|green|white|black|gray|grey|brown|orange|purple|pink|silver|gold|striped|patterned|bright|dark|wears?|wearing|logo|letters?|sign|text|\d+)\b/gi;

  // A final frame can have a different subject. Pair what remains with the
  // stated backdrop instead of searching the departed subject three times.
  function closingView(opening, last) {
    const backdrop = opening.match(/\bagainst\s+[^.!?]{1,90}\b(?:background|backdrop)\b/i);
    const remaining = last.match(/,\s+leaving\s+(?:only\s+)?([^,.!?]{3,90})[.!?]?$/i);
    if (!backdrop || !remaining || !/\b(?:out of|away|disappears?|exits?|vanishes?)\b/i.test(last)) return "";
    const subject = remaining[1];
    return subject[0].toUpperCase() + subject.slice(1) + " " + backdrop[0] + ".";
  }

  // Keep a contextual view, the opening scene and one distinctive detail.
  // Select from the supplied text only. Nothing here depends on the target collection.
  function plan(text) {
    const full = text.trim();
    if (!full || full.includes(">>") || !Intl.Segmenter ||
        /[đĐ\p{M}]/u.test(full.normalize("NFD")) || words(full).length < 12 ||
        /\b(?:mot nguoi|mot chiec|nguoi dan|phia sau|tren duong|dang mac)\b/i.test(full)) return [full];
    const seen = new Set();
    const parts = [];
    const sentences = new Intl.Segmenter("en", {granularity: "sentence"});
    for (const {segment} of sentences.segment(full)) {
      // Lowercase pasted prose may be returned as a single sentence by Intl.
      for (const piece of segment.split(/(?<=[a-z]{3}[.!?])\s+(?=[a-z])/)) {
        const phrase = piece.trim().replace(/\s+/g, " ");
        const id = key(phrase);
        if (id && !seen.has(id)) parts.push(phrase);
        seen.add(id);
      }
    }
    const context = parts.join(" ");
    if (parts.length === 1 && words(context).length >= 20) {
      // Some single-sentence prompts contain two self-contained descriptions.
      const clauses = parts[0].split(/[,;]\s+|\s+(?:while|whereas|and then)\s+/i);
      let left = 0;
      const cut = clauses.findIndex((clause, i) => {
        if (i && left >= 6) return true;
        left += words(clause).length;
        return false;
      });
      if (cut > 0 && words(clauses.slice(cut).join(" ")).length >= 6) {
        parts.splice(0, 1, clauses.slice(0, cut).join(", "), clauses.slice(cut).join(", "));
      }
    }
    if (parts.length < 2) return [full];
    const queries = [context];
    const opening = parts.shift();
    if (words(opening).length >= 4) queries.push(opening);
    let best = "", score = -1;
    for (let i = 0; i < parts.length; i++) {
      let detail = parts[i];
      if (i && spatial.test(detail) && words(parts[i-1] + " " + detail).length <= 38) {
        detail = parts[i-1] + " " + detail;
      }
      const size = words(detail).length;
      if (size < 4) continue;
      const value = Math.min(size, 15) / 15 + Number(spatial.test(detail)) +
        Math.min(5, new Set(detail.toLowerCase().match(visual)).size);
      if (value > score) { best = detail; score = value; }
    }
    const closing = closingView(opening, parts.at(-1));
    if (closing || best) queries.push(closing || best);
    // Later hints often need each other (e.g. "she" and a detail in the next
    // sentence). Keep this optional fourth view for reranking only. A closing
    // view already describes a subject change and should stay separate.
    const unique = queries.filter((q, i) => queries.findIndex(p => key(p) === key(q)) === i);
    if (!closing && unique.length === 3 && parts.length > 1) {
      const hints = parts.join(" ");
      const size = words(hints).length;
      if (size >= 8 && size <= 50 && !unique.some(q => key(q) === key(hints))) unique.push(hints);
    }
    return unique;
  }

  const weights = [2, 1, 1, 0.5];
  function fuse(lists, limit, queries = []) {
    // In a two-sentence description the split contributes no extra context.
    // Prefer the very top ranks over agreement far down both partial lists.
    const pair = queries.length === 3 && queries[0] === queries[1] + " " + queries[2] &&
      !queries.slice(1).some(q => /[.!?]\s/.test(q));
    const k = pair ? 1 : 12;
    // Keep the original 50 candidates. Extra hints may change their order,
    // or fill vacant slots if a branch failed, but cannot evict one of them.
    const frames = new Map();
    lists.forEach((hits, queryIndex) => {
      hits.forEach((hit, i) => {
        const id = JSON.stringify([hit.batch_id, hit.video_id, hit.source_frame_idx]);
        if (!frames.has(id)) frames.set(id, {hit, order: frames.size, pool: 0, score: 0, ranks: {}});
        const frame = frames.get(id);
        if (frame.ranks[queryIndex]) return;
        frame.ranks[queryIndex] = i + 1;
        if (queryIndex < 3) frame.pool += 1 / (10 + i + 1);
        frame.score += (weights[queryIndex] ?? 1) / (k + i + 1);
      });
    });
    const shortlist = [...frames.values()].sort((a, b) => b.pool - a.pool).slice(0, 50)
      .sort((a, b) => b.score - a.score || a.order - b.order);
    // Only resolve a close pair at the top. Compare against a fixed cutoff
    // outside the sort so the comparator stays transitive. Exact ties stay stable.
    const [first, second, third] = shortlist;
    if (second && first.score > second.score && second.score > first.score * 0.99 &&
        (!third || third.score <= first.score * 0.99) && second.pool > first.pool) {
      [shortlist[0], shortlist[1]] = [second, first];
    }
    return shortlist.slice(0, limit).map(({hit, score, ranks}, i) => {
      const merged = {...hit, rank: i + 1, fused_score: score, query_ranks: ranks};
      delete merged.conventional_rank; // A rank change here is not necessarily a graph boost.
      return merged;
    });
  }

  async function run(queries, search, limit, rank = fuse, overlap = false) {
    // V3C releases its two topic slots early, while the longer vector lookups
    // are still running. Stagger the next pair to avoid a burst on that graph.
    const results = new Array(queries.length).fill(null);
    let next = 0, stopped = false, firstError;
    async function fetchBranch(i) {
      try {
        const value = await search(queries[i], i);
        if (!Array.isArray(value?.hits)) throw new Error("Missing search results.");
        results[i] = value;
      } catch (error) {
        if (error?.name === "AbortError") {
          stopped = true;
          throw error;
        }
        firstError ??= error;
      }
    }
    async function worker() {
      while (!stopped && next < queries.length) await fetchBranch(next++);
    }
    const first = Promise.all([worker(), worker()]);
    if (overlap && queries.length > 2) {
      let timer;
      try {
        await Promise.race([first, new Promise(resolve => { timer = setTimeout(resolve, 65); })]);
      } finally { clearTimeout(timer); }
      await Promise.all([first, worker(), worker()]);
      // A loaded or older server may have rejected a topic lookup. Retry
      // once after the other requests finish, retaining the old hits on error.
      for (const [i, value] of results.entries()) {
        if (value?.evidence?.graph_fallback_reason === "graph_busy") await fetchBranch(i);
      }
    } else await first;
    const failed = [], unavailable = new Set();
    const lists = results.map((result, i) => {
      if (!result) failed.push(i);
      for (const name of result?.evidence?.unavailable_channels || []) unavailable.add(name);
      return result?.hits || [];
    });
    if (failed.length === queries.length) throw firstError;
    const base = results[0] || {};
    const hits = rank(lists, limit, queries);
    const closePair = hits.length > 1 && hits[0].fused_score < hits[1].fused_score;
    return {...base, hits,
      evidence: {...base.evidence, unavailable_channels: [...unavailable]},
      multi_query: {queries, failed, weights: weights.slice(0, queries.length), closePair}};
  }
  globalThis.MultiQuery = {plan, fuse, run};
})();
