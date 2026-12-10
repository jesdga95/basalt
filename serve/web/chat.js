"use strict";
/* The chat drawer: a test bench for the loaded model, one conversation streamed from POST v1/chat/completions.
   It opens from the right under the top bar, over the page. Messages, the two settings and the open state live in
   sessionStorage so a reload keeps them. Model text is escaped before any markup is built; the renderer knows paragraphs,
   lists, inline code and fenced code, nothing else. */

const CHAT_ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const chatEsc = s => String(s ?? "").replace(/[&<>"']/g, c => CHAT_ESC[c]);

/* ---- the renderer: text in, escaped markup out ---- */
const CHAT_COPY = `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M10.5 5.5V4.5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v4a2 2 0 0 0 2 2h1"/><rect x="5.5" y="5.5" width="8" height="8" rx="2"/></svg>`;
// inline: code spans and links are lifted out first so nothing inside them is formatted, then bold and italic, all on escaped text
const chatFmt = e => e.replace(/\*\*(?=\S)(.+?)(?<=\S)\*\*/g, "<strong>$1</strong>")
  .replace(/(?<![*\w])\*(?=[^\s*])([^*\n]+?)(?<=[^\s*])\*(?![*\w])/g, "<em>$1</em>")
  .replace(/(?<![\w_])_(?=[^\s_])([^_\n]+?)(?<=[^\s_])_(?![\w_])/g, "<em>$1</em>");
function chatInline(s) {
  const keep = [], hold = h => `\u0000${keep.push(h) - 1}\u0000`;
  let e = chatEsc(s).replace(/`([^`\n]+)`/g, (_, c) => hold(`<code>${c}</code>`));
  e = e.replace(/\[([^\]\n]+)\]\((https?:\/\/[^\s()<>]+)\)/g, (_, t, u) => hold(`<a href="${u}" target="_blank" rel="noopener noreferrer">${chatFmt(t)}</a>`));
  return chatFmt(e).replace(/\u0000(\d+)\u0000/g, (_, i) => keep[+i]);
}
function chatRender(src, copyLabel = "Copy code") {
  const lines = String(src ?? "").replace(/\r\n?/g, "\n").split("\n"), out = [];
  let para = [], list = null, fence = null;
  const flushPara = () => { if (para.length) out.push(`<p>${para.map(chatInline).join("<br>")}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag}>${list.items.map(i => `<li>${chatInline(i)}</li>`).join("")}</${list.tag}>`); list = null; };
  const code = f => `<div class="cc"><div class="cch"><span>${chatEsc(f.lang)}</span><button type="button" data-copy aria-label="${chatEsc(copyLabel)}" title="${chatEsc(copyLabel)}">${CHAT_COPY}</button></div><pre><code>${chatEsc(f.lines.join("\n"))}</code></pre></div>`;
  for (const line of lines) {
    if (fence) {
      if (/^\s*```\s*$/.test(line)) { out.push(code(fence)); fence = null; } else fence.lines.push(line);
      continue;
    }
    const open = /^\s*```\s*([\w+#.-]*)/.exec(line);
    if (open) { flushPara(); flushList(); fence = { lang: open[1], lines: [] }; continue; }
    const hd = /^\s{0,3}#{1,3}\s+(.*?)\s*#*\s*$/.exec(line);
    if (hd) { flushPara(); flushList(); out.push(`<p class="hd"><strong>${chatInline(hd[1])}</strong></p>`); continue; }
    const li = /^\s*(?:([-*])|(\d+)[.)])\s+(.*)$/.exec(line);
    if (li) {
      flushPara();
      const tag = li[1] ? "ul" : "ol";
      if (list && list.tag !== tag) flushList();
      (list = list || { tag, items: [] }).items.push(li[3]);
      continue;
    }
    if (!line.trim()) { flushPara(); flushList(); continue; }
    flushList(); para.push(line);
  }
  if (fence) out.push(code(fence));          // a fence still streaming
  flushPara(); flushList();
  return out.join("");
}
// a reply's thinking and its answer: the stream's reasoning_content, else a leading <think> block in the text
function chatSplit(m) {
  let think = m.reasoning || "", body = m.content || "", closed = true;
  const open = /^\s*<think>/.exec(body);
  if (open && !think) {
    const end = body.indexOf("</think>");
    closed = end >= 0;
    think = body.slice(open[0].length, closed ? end : body.length).trim();
    body = closed ? body.slice(end + 8).replace(/^\s+/, "") : "";
  } else if (think) closed = !!body;
  return { think, body, closed };
}
// the SSE reader: feed text, get each data payload; "[DONE]" is reported as null
function chatFrames(onData) {
  let buf = "";
  return chunk => {
    buf += chunk;
    let i;
    while ((i = buf.search(/\r?\n\r?\n/)) >= 0) {
      const frame = buf.slice(0, i); buf = buf.slice(i).replace(/^\r?\n\r?\n/, "");
      const data = frame.split(/\r?\n/).filter(l => l.startsWith("data:")).map(l => l.slice(5).replace(/^ /, "")).join("\n");
      if (data) onData(data === "[DONE]" ? null : JSON.parse(data));
    }
  };
}
if (typeof module !== "undefined") module.exports = { chatEsc, chatRender, chatSplit, chatFrames };

const BTChat = typeof document === "undefined" ? null : (function () {
  const t = (k, p) => BTI18N.t(k, p);
  const KEY = "basalt.chat";
  const get = k => { try { return sessionStorage.getItem(k); } catch (_) { return null; } };
  const put = (k, v) => { try { sessionStorage.setItem(k, v); } catch (_) { /* private mode */ } };
  let S = { msgs: [], think: true, open: false, draft: "" };
  try { Object.assign(S, JSON.parse(get(KEY) || "{}")); } catch (_) { /* a damaged copy starts fresh */ }
  if (!Array.isArray(S.msgs)) S.msgs = [];
  const save = () => put(KEY, JSON.stringify(S));
  let root, log, ta, ctl = null, streaming = false;

  const num = (v, d) => BTI18N.num(v, d);
  function statLine(s) {
    if (!s) return "";
    const p = [];
    if (s.tokens != null) p.push(t("chat.statTokens", { n: num(s.tokens, 0) }));
    if (s.rate != null) p.push(t("chat.statRate", { n: num(s.rate, 1) }));
    if (s.ttft != null) p.push(t("chat.statTtft", { n: num(Math.round(s.ttft), 0) }));
    return p.join(" · ");
  }
  function msgHtml(m, i) {
    if (m.role === "user") return `<div class="cm u"><div class="bb">${chatRender(m.content, t("chat.copyCode"))}</div></div>`;
    const sp = chatSplit(m), last = i === S.msgs.length - 1, live = streaming && last;
    let h = "";
    if (sp.think) {
      h += `<button type="button" class="th" data-th="${i}" aria-expanded="${!!m.open}"><span>${chatEsc(t("chat.thinking"))}</span></button>`
        + (m.open ? `<div class="tb">${chatRender(sp.think, t("chat.copyCode"))}</div>` : "");
    }
    if (sp.body) h += chatRender(sp.body, t("chat.copyCode"));
    if (m.error) h += `<p class="er">${chatEsc(m.error)}</p>`;
    else if (m.stopped && !live) h += `<p class="mu">${chatEsc(t("chat.stopped"))}</p>`;
    const st = live ? "" : statLine(m.stats);
    return `<div class="cm a">${h ? `<div class="bb">${h}</div>` : ""}${st ? `<div class="st">${chatEsc(st)}</div>` : ""}</div>`;
  }
  let frame = 0;
  function draw(follow = true) {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const near = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
      log.innerHTML = S.msgs.length ? S.msgs.map(msgHtml).join("") : `<p class="nil">${chatEsc(t("chat.empty"))}</p>`;
      if (follow && near) log.scrollTop = log.scrollHeight;
    });
  }
  function chrome() {
    const th = root.querySelector("[data-think]"), tl = t(S.think ? "chat.thinkOn" : "chat.thinkOff");
    th.title = tl; th.setAttribute("aria-label", tl);
    th.setAttribute("aria-pressed", String(S.think));
    root.querySelector("[data-send]").textContent = t(streaming ? "chat.stop" : "chat.send");
    root.querySelector("[data-send]").classList.toggle("q", streaming);
    const model = BTBar.model();
    root.querySelector(".mdl").textContent = model || t("chat.noModel");
  }

  async function send() {
    if (streaming) { ctl?.abort(); return; }
    const model = BTBar.model(), text = ta.value.trim();
    if (!text) return;
    if (!model) return;
    S.msgs.push({ role: "user", content: text });
    const m = { role: "assistant", content: "", reasoning: "", stats: null };
    S.msgs.push(m);
    ta.value = ""; S.draft = ""; resize();
    streaming = true; ctl = new AbortController();
    chrome(); draw();
    const body = { model, stream: true, stream_options: { include_usage: true },
      messages: S.msgs.slice(0, -1).map(x => ({ role: x.role, content: x.content })),
      chat_template_kwargs: { enable_thinking: !!S.think } };
    if (!S.think) body.reasoning_effort = "none";
    const key = get("basalt.key") || "";
    const t0 = performance.now();
    let first = 0, chunks = 0, usage = null, timings = null, end = 0;
    try {
      const r = await fetch("v1/chat/completions", { method: "POST", signal: ctl.signal,
        headers: { "Content-Type": "application/json", ...(key ? { Authorization: `Bearer ${key}` } : {}) }, body: JSON.stringify(body) });
      if (!r.ok || !r.body) {
        const msg = await r.json().then(j => (j.error || {}).message, () => null);
        throw new Error(msg || `HTTP ${r.status}`);
      }
      const reader = r.body.getReader(), dec = new TextDecoder();
      const feed = chatFrames(d => {
        if (!d) return;
        if (d.usage) usage = d.usage;
        if (d.timings) timings = d.timings;
        const dl = d.choices && d.choices[0] && d.choices[0].delta;
        if (!dl) return;
        const rc = dl.reasoning_content || dl.reasoning || "";
        if (!rc && !dl.content) return;
        if (!first) first = performance.now();
        end = performance.now(); chunks++;
        if (rc) m.reasoning += rc;
        if (dl.content) m.content += dl.content;
        draw();
      });
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        feed(dec.decode(value, { stream: true }));
      }
    } catch (e) {
      if (e.name === "AbortError") m.stopped = true; else m.error = t("chat.failed", { error: e.message });
    }
    const n = usage && usage.completion_tokens != null ? usage.completion_tokens : chunks;
    const s = {};
    if (n) s.tokens = n;
    if (timings && timings.predicted_per_second > 0) s.rate = timings.predicted_per_second;
    else if (first && end > first && n > 1) s.rate = (n - 1) / ((end - first) / 1000);
    if (timings && timings.prompt_ms >= 0) s.ttft = timings.prompt_ms; else if (first) s.ttft = first - t0;
    m.stats = Object.keys(s).length ? s : null;
    streaming = false; ctl = null;
    save(); chrome(); draw();
  }

  function resize() { ta.style.height = "auto"; ta.style.height = `${Math.min(ta.scrollHeight, 160)}px`; ta.style.overflowY = ta.scrollHeight > 160 ? "auto" : "hidden"; }
  function setOpen(v) {
    S.open = !!v; root.classList.toggle("open", S.open); root.inert = !S.open; save();
    if (typeof BTBar !== "undefined") BTBar.refresh();
    if (S.open) { chrome(); draw(); setTimeout(() => ta.focus(), 0); }
  }
  function newChat() { ctl?.abort(); S.msgs = []; S.draft = ""; ta.value = ""; resize(); save(); chrome(); draw(); ta.focus(); }

  function build() {
    root = document.createElement("aside");
    root.id = "chat"; root.inert = true; root.setAttribute("aria-label", t("chat.title"));
    root.innerHTML = `<div class="chd"><span class="mdl"></span><span class="grow"></span>`
      + `<button type="button" class="x nw" data-new aria-label="${chatEsc(t("chat.newChat"))}" title="${chatEsc(t("chat.newChat"))}"><svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3v10M3 8h10"/></svg></button>`
      + `<button type="button" class="x" data-close aria-label="${chatEsc(t("chat.close"))}" title="${chatEsc(t("chat.close"))}"><svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg></button>`
      + `</div><div class="clog" role="log" aria-live="off"></div>`
      + `<div class="cin"><div class="cbox"><button type="button" class="bt" data-think aria-pressed="true"><svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5a3 3 0 1 0-6 .1 4 4 0 0 0-2.5 5.8 4 4 0 0 0 .5 6.6A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 6 .1 4 4 0 0 1 2.5 5.8 4 4 0 0 1-.5 6.6A4 4 0 1 1 12 18Z"/><path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/></svg></button><textarea rows="1" aria-label="${chatEsc(t("chat.message"))}" placeholder="${chatEsc(t("chat.placeholder"))}"></textarea></div><button type="button" class="btn sm" data-send></button></div>`;
    document.body.append(root);
    log = root.querySelector(".clog"); ta = root.querySelector("textarea");
    ta.value = S.draft || "";
    ta.addEventListener("input", () => { S.draft = ta.value; save(); resize(); });
    ta.addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!streaming) send(); }
    });
    root.addEventListener("click", e => {
      const b = e.target.closest("button");
      if (!b) return;
      if (b.hasAttribute("data-send")) send();
      else if (b.hasAttribute("data-close")) setOpen(false);
      else if (b.hasAttribute("data-new")) newChat();
      else if (b.hasAttribute("data-think")) { S.think = !S.think; save(); chrome(); }
      else if (b.dataset.th != null) { const m = S.msgs[+b.dataset.th]; if (m) { m.open = !m.open; save(); draw(false); } }
      else if (b.hasAttribute("data-copy")) {
        const txt = b.closest(".cc").querySelector("code").textContent;
        BTBar.copy(txt).then(ok => { if (!ok) return; b.classList.add("ok"); setTimeout(() => b.classList.remove("ok"), 1200); });
      }
    });
    document.addEventListener("keydown", e => {
      if (e.key !== "Escape" || !S.open) return;
      setOpen(false);
    });
    resize();
    if (S.open) { root.getBoundingClientRect(); setOpen(true); }
  }
  // an interrupted stream in a stored copy is a stopped reply
  S.msgs.forEach(m => { if (m.role === "assistant" && !m.stats && !m.error && !m.stopped && !m.content && !m.reasoning) m.stopped = true; });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build); else build();
  return { toggle: () => setOpen(!S.open), isOpen: () => !!S.open, state: () => S };
})();
