/* Early matches are read-only. Only the final response enters the result grid. */
"use strict";
window.createEarlyFrames = ({el, button, image, clock, frameKey, inspect}) => {
  const $ = id => document.getElementById(id);
  const panel = $("early-frames"), list = $("early-list"), picked = $("early-picked");
  const back = $("early-back"), done = $("early-done"), status = $("early-status");
  let choice = null, timer = null;
  const title = "Early frames · ranking in progress";
  function clear() {
    clearTimeout(timer);
    timer = null;
    choice = null;
    panel.hidden = back.hidden = done.hidden = picked.hidden = true;
    list.hidden = false;
    list.replaceChildren();
    picked.replaceChildren();
    done.onclick = null;
    back.onclick = null;
    $("grid").inert = false;
  }

  function append(batch, frames) {
    const label = batch.slice(4).toUpperCase();
    const row = el("div","early-row");
    for (const frame of frames) {
      const name = frame.video_id + " · " + clock(frame.timestamp_ms);
      const card = button("", "card", () => {
        if (!row.isConnected || !done.hidden) return;
        choice = frame;
        list.hidden = true;
        picked.hidden = back.hidden = false;
        picked.replaceChildren(image(frame), el("span","",label+" · "+name+" · frame "+frame.source_frame_idx));
        back.focus({preventScroll:true});
        back.onclick = () => {
          choice = null;
          picked.hidden = back.hidden = true;
          list.hidden = false;
          card.focus({preventScroll:true});
        };
      }, "Preview "+name);
      const thumb = el("div","thumb");
      thumb.append(image(frame));
      card.append(thumb, el("div","caption",name));
      row.append(card);
    }
    list.append(el("h2","",label+" · visual matches"),row);
    if (timer === null) {
      // Avoid flashing a second layout for a fast search.
      timer = setTimeout(() => {
        panel.hidden = false;
        status.textContent = title;
      }, 100);
    }
  }

  function finish(hits) {
    if (!choice) { clear(); return; }
    // Keep the exact preview in place until the user explicitly leaves.
    const index = hits.findIndex(h => frameKey(h) === frameKey(choice) && h.timestamp_ms === choice.timestamp_ms);
    $("grid").inert = true;
    back.hidden = true;
    back.onclick = null;
    done.hidden = false;
    status.textContent = index < 0 ? "Preview only · outside final results" : "Results ready · match #"+(index+1);
    done.textContent = index < 0 ? "View results" : "Open in details";
    done.onclick = () => {
      clear();
      if (index >= 0) inspect({...hits[index],kind:"frame"});
      else $("stage1").focus();
    };
    if (panel.contains(document.activeElement) || document.activeElement === document.body) done.focus({preventScroll:true});
  }

  async function read(response, signal, timing, scope) {
    if (!response.body) throw Error("Search stream unavailable. Turn off early frames to retry.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8", {fatal:true});
    const seen = new Set();
    let buffer = "";
    try {
      while (true) {
        const chunk = await reader.read();
        signal.throwIfAborted();
        if (chunk.done) throw Error("Search ended before the ranking was ready. Please retry.");
        buffer += decoder.decode(chunk.value,{stream:true});
        let end;
        while ((end = buffer.indexOf("\n")) !== -1) {
          const record = JSON.parse(buffer.slice(0,end));
          buffer = buffer.slice(end+1);
          if (record.type === "error") {
            const error = new Error("Search could not finish. Please retry.");
            error.detail = record.code;
            error.status = record.status;
            throw error;
          }
          if (record.type === "final" && Array.isArray(record.result?.hits)) {
            timing.header = record.timing;
            return record.result;
          }
          if (record.type !== "preview" || !scope.includes(record.batch_id) || seen.has(record.batch_id)
            || !Array.isArray(record.hits) || !record.hits.length || record.hits.length > 6
            || !record.hits.every(h => h.batch_id === record.batch_id && /^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$/.test(h.video_id)
              && [h.timestamp_ms,h.source_frame_idx,h.keyframe_ordinal].every(x => Number.isSafeInteger(x) && x >= 0)
              && h.keyframe_ordinal > 0)) throw Error("Invalid search preview.");
          seen.add(record.batch_id);
          append(record.batch_id,record.hits);
        }
      }
    } finally {
      reader.cancel().catch(()=>{});
      reader.releaseLock();
    }
  }

  return {read, finish, clear};
};
