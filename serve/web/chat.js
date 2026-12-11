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
/* ---- Salty: a short system prompt and three read-only tools the model calls. live_state is built here from the console's
   state object (the snapshot below plus the model's config entry from /api/salty/config); search_docs and read_doc ask
   /api/docs/search and /api/docs/read. With Salty off a request carries no system message and no tools. ---- */
const chatOk = v => typeof v === "number" && Number.isFinite(v);
const chatPos = v => chatOk(v) && v > 0;
const chatTxt = v => typeof v === "string" && v.trim() !== "" && v !== "undefined" && v !== "null" ? v.trim() : "";
// the figures of the console's state object (and the saved Bench result) that the snapshot may name; a field that is not there is left out
function chatSnapshotInput(M, benchRaw, time) {
  const v = { time: chatTxt(time) };
  if (!M || typeof M !== "object") return v;
  const eng = M.engine || {}, live = M.live || {}, best = M.best || {}, hw = M.hardware || {}, st = M.hardware_static || {};
  const reqs = Array.isArray(M.requests) ? M.requests : [], r = reqs[0];
  v.version = chatTxt(String(eng.version ?? "")); v.commit = eng.commit === "unknown" ? "" : chatTxt(String(eng.commit ?? ""));
  v.model = chatTxt(eng.model); v.quant = chatTxt(eng.quant);
  const names = (st.gpus || []).map(g => chatTxt(g && g.name).replace(/^NVIDIA\s+/i, "").replace(/^GeForce\s+/i, ""));
  v.gpus = (hw.gpus || []).map((g, i) => ({ name: names[i] || "", usedMib: chatOk(g.mem_used) ? g.mem_used / 1048576 : null, totalMib: chatOk(g.mem_total) ? g.mem_total / 1048576 : null }));
  if (!v.gpus.length) v.gpus = names.filter(Boolean).map(name => ({ name }));
  v.cards = typeof eng.cards === "string" && eng.cards ? eng.cards.split(";").length : null;
  v.ctx = chatPos(eng.max_context) ? eng.max_context : null;
  const sl = live.slots || {};
  v.slotsTotal = chatPos(sl.total) ? sl.total : null;
  v.slotsBusy = Array.isArray(M.slots) ? M.slots.filter(x => x && x.is_processing).length : chatOk(sl.active) ? sl.active : null;
  const real = x => x && x.prompt_ms > 0 && (x.prompt_tokens || 0) - (x.reused || 0) >= 512;
  const rate = x => ((x.prompt_tokens || 0) - (x.reused || 0)) / (x.prompt_ms / 1000);
  v.decode = chatPos(live.tok_s) ? live.tok_s : r && chatPos(r.decode_tok_s) ? r.decode_tok_s : null;
  v.decodeBest = best.decode && chatPos(best.decode.tok_s) ? best.decode.tok_s : null;
  const rp = reqs.find(real);
  v.prefill = chatPos(live.prefill_tok_s_mean) && live.state === "reading" ? live.prefill_tok_s_mean : rp ? rate(rp) : null;
  const top = reqs.filter(real).sort((a, b) => rate(b) - rate(a))[0];
  v.prefillBest = best.prefill && chatPos(best.prefill.tok_s) ? best.prefill.tok_s : top ? rate(top) : null;
  if (r && chatPos(r.prompt_tokens)) v.lastPrompt = { tokens: r.prompt_tokens, cachedPct: chatOk(r.reused) ? Math.round(r.reused / r.prompt_tokens * 100) : null };
  // expert tiers of the last request, as the console's legend reckons them
  const resident = !eng.spill && chatPos(eng.expert_slots) && chatPos(eng.expert_total) && eng.expert_slots >= eng.expert_total;
  const peer = r && chatOk(r.pcie_share) ? r.pcie_share : null, hit = resident ? 1 : r && chatOk(r.hit_rate) ? r.hit_rate : null;
  if (hit != null && !(M.experts_map && M.experts_map.kind === "weights")) {
    const ssd = eng.spill && r && chatOk(r.ssd_share) ? r.ssd_share : 0;
    v.tiers = { vram: hit * (1 - (peer || 0)) * 100, peer: peer == null ? null : peer * 100, cpu: Math.max(0, (1 - hit) * (1 - (peer || 0)) - ssd) * 100, ssd: eng.spill ? ssd * 100 : null };
  }
  if (benchRaw) {
    try {
      const b = typeof benchRaw === "string" ? JSON.parse(benchRaw) : benchRaw;
      if (b && typeof b === "object" && b.rows && typeof b.rows === "object") v.bench = b;
    } catch (_) { /* a damaged copy is left out */ }
  }
  return v;
}
function chatSnapshot(v) {
  v = v || {};
  const n = (x, d = 0) => x.toFixed(d), gib = mib => `${(mib / 1024).toFixed(1)}`;
  const L = [`Live server state${chatTxt(v.time) ? ` (as of ${chatTxt(v.time)})` : ""}`];
  const ver = [chatTxt(v.version) && (/^v/.test(v.version) ? v.version : `v${v.version}`), chatTxt(v.commit) && `commit ${v.commit}`].filter(Boolean).join(", ");
  if (ver) L.push(`Basalt: ${ver}`);
  const mdl = chatTxt(v.model) && `${v.model}${chatTxt(v.quant) ? ` (${v.quant})` : ""}`;
  if (mdl) L.push(`Loaded model: ${mdl}`);
  const gp = (Array.isArray(v.gpus) ? v.gpus : []).map(g => {
    const nm = chatTxt(g && g.name) || "GPU";
    return chatPos(g && g.totalMib) && chatOk(g.usedMib) ? `${nm} (${gib(g.usedMib)} of ${gib(g.totalMib)} GiB VRAM used)` : chatTxt(g && g.name) ? nm : "";
  }).filter(Boolean);
  if (gp.length) L.push(`GPUs (${gp.length}): ${gp.join("; ")}`);
  const peer = v.tiers && chatPos(v.tiers.peer);
  if (gp.length > 1) L.push(peer ? "More than one card: a peer card served expert lookups in the last request" : chatPos(v.cards) ? `More than one card visible, ${v.cards} in use by the engine` : "");
  const ctx = [chatPos(v.ctx) && `context ${v.ctx} tokens`, chatPos(v.slotsTotal) && `${v.slotsTotal} slot${v.slotsTotal === 1 ? "" : "s"}${chatOk(v.slotsBusy) ? ` (${v.slotsBusy} busy)` : ""}`].filter(Boolean);
  if (ctx.length) L.push(`Context and slots: ${ctx.join(", ")}`);
  const rates = (lab, now, best, d) => {
    const p = [chatPos(now) && `recent ${n(now, d)} tok/s`, chatPos(best) && `best ${n(best, d)} tok/s`].filter(Boolean);
    if (p.length) L.push(`${lab}: ${p.join(", ")}`);
  };
  rates("Decode", v.decode, v.decodeBest, 1);
  rates("Prefill", v.prefill, v.prefillBest, 0);
  const lp = v.lastPrompt;
  if (lp && chatPos(lp.tokens)) L.push(`Last prompt: ${lp.tokens} tokens${chatOk(lp.cachedPct) ? `, ${lp.cachedPct}% cached` : ""}`);
  const t = v.tiers;
  if (t) {
    const p = [chatOk(t.vram) && `VRAM ${n(t.vram)}%`, chatOk(t.peer) && `peer card ${n(t.peer)}%`, chatOk(t.cpu) && `CPU/RAM ${n(t.cpu)}%`, chatPos(t.ssd) && `SSD ${n(t.ssd)}%`].filter(Boolean);
    if (p.length) L.push(`Expert lookups of the last request: ${p.join(", ")}`);
  }
  const b = v.bench && v.bench.rows;
  if (b && typeof b === "object") {
    const nm = { conv: "conv", struct: "struct", prose: "prose", prefill: "prefill" };
    const p = Object.keys(nm).filter(k => b[k] && chatPos(b[k].tps)).map(k => `${nm[k]} ${n(b[k].tps, k === "prefill" ? 0 : 1)} tok/s`);
    if (p.length) L.push(`Last Bench (thinking off${chatTxt(v.bench.model) ? `, ${v.bench.model}` : ""}): ${p.join(", ")}`);
  }
  return L.filter(Boolean).join("\n");
}
const SALTY_PROMPT = [
  "You are Salty, the assistant built into Basalt's web console. Basalt is an LLM inference server.",
  "Use your tools. Call live_state before answering anything about this server, its model or its speed. Call search_docs and read_doc before explaining a feature or suggesting configuration, and do not answer those from memory.",
  "Suggest config changes as a JSON snippet of the model entry, using only keys you saw in the docs or in the live config.",
  "If the tools do not show it, say you do not know.",
  "You get at most 6 rounds of tool calls per question. Plan them: call several tools in one round when you can. When the budget runs out you will be told, and then you answer from what you have.",
  "Keep answers short."].join("\n\n");
const SALTY_TOOLS = [
  { type: "function", function: { name: "live_state", description: "The live state of this server: version, loaded model and quant, GPUs and VRAM, context, slots, recent and best decode and prefill speed, the last prompt and its cache hit, expert tier shares, the model's config entry and the last Benchmark.", parameters: { type: "object", properties: {} } } },
  { type: "function", function: { name: "search_docs", description: "Search Basalt's documentation. Returns the top sections as path#heading with a short snippet.", parameters: { type: "object", properties: { query: { type: "string", description: "Words to search for" } }, required: ["query"] } } },
  { type: "function", function: { name: "read_doc", description: "Read one documentation page, or only the section under a heading.", parameters: { type: "object", properties: { path: { type: "string", description: "Page path relative to docs/, for example configuration/gpus.md" }, section: { type: "string", description: "Heading text of one section" } }, required: ["path"] } } }];
const SALTY_MAX_ROUNDS = 6;
// sent as the last message of the request after the final tool round, which offers no tools: the model answers from what it has
const SALTY_LAST_ROUND = "Tool budget used up. Answer the question now from the tool results above, without calling any tools. If something is still unknown, say so.";
// what the request offers: nothing with Salty off
const chatTools = on => on ? SALTY_TOOLS : undefined;
// the conversation as sent. Off: user and assistant text only, so no tool call or result is ever orphaned. On: the one system
// message, then every turn in OpenAI format; a call without all its results (a stopped round) is sent as plain text.
function chatMessages(msgs, on) {
  const out = on ? [{ role: "system", content: SALTY_PROMPT }] : [];
  for (let i = 0; i < msgs.length; i++) {
    const m = msgs[i];
    if (m.role === "user") out.push({ role: "user", content: m.content });
    else if (m.role === "assistant") {
      const calls = Array.isArray(m.tool_calls) ? m.tool_calls : [];
      const got = new Set(); for (let j = i + 1; j < msgs.length && msgs[j].role === "tool"; j++) got.add(msgs[j].tool_call_id);
      if (on && calls.length && calls.every(c => got.has(c.id)))
        out.push({ role: "assistant", content: m.content || "", tool_calls: calls.map(c => ({ id: c.id, type: "function", function: { name: c.function.name, arguments: c.function.arguments } })) });
      else if (calls.length && !m.content) continue;
      else out.push({ role: "assistant", content: m.content || "" });
    } else if (m.role === "tool" && on) {
      const prev = out[out.length - 1], mine = msgs.slice(0, i).reverse().find(x => x.role === "assistant");
      if (mine && mine.tool_calls && mine.tool_calls.some(c => c.id === m.tool_call_id) && prev && (prev.tool_calls || prev.role === "tool"))
        out.push({ role: "tool", tool_call_id: m.tool_call_id, content: m.content });
    }
  }
  return out;
}
// streamed tool_calls arrive in pieces, keyed by index: the id and name once, the arguments in fragments
function chatToolDeltas(acc, parts) {
  for (const p of parts || []) {
    const i = Number.isInteger(p.index) ? p.index : 0, e = acc[i] || (acc[i] = { id: "", type: "function", function: { name: "", arguments: "" } }), fn = p.function || {};
    if (p.id) e.id = p.id;
    if (fn.name && !e.function.name) e.function.name = fn.name;
    if (fn.arguments) e.function.arguments += fn.arguments;
  }
  return acc;
}
const chatCalls = acc => acc.filter(Boolean).map((c, i) => ({ ...c, id: c.id || `call_${i}` }));
// the tool loop: one streamed response per round; while it ends in tool_calls, run them and ask again, at most `max` rounds
async function chatRun({ msgs, on, stream, exec, max = SALTY_MAX_ROUNDS, capText, failText, change }) {
  for (let round = 0; ; round++) {
    const m = { role: "assistant", content: "", reasoning: "", stats: null };
    msgs.push(m);
    let res;
    const last = on && round >= max, sent = chatMessages(msgs.slice(0, -1), on);
    if (last) sent.push({ role: "system", content: SALTY_LAST_ROUND });
    try { res = await stream(m, sent, last); }
    catch (e) {
      if (e && e.name === "AbortError") m.stopped = true; else m.error = failText ? failText(e) : String(e && e.message || e);
      return "stopped";
    }
    const calls = on && res && res.finish === "tool_calls" ? res.calls || [] : [];
    if (!calls.length) return "done";
    if (last) { m.error = capText; return "capped"; }        // offered no tools and still called one
    m.tool_calls = calls;
    for (let i = 0; i < calls.length; i++) {
      let content;
      try { content = await exec(calls[i]); }
      catch (e) {
        if (!e || e.name !== "AbortError") content = `Error: ${e && e.message || e}`;
        else { for (const c of calls.slice(i)) msgs.push({ role: "tool", tool_call_id: c.id, content: "Stopped." }); m.stopped = true; return "stopped"; }
      }
      msgs.push({ role: "tool", tool_call_id: calls[i].id, content: String(content ?? "") });
      if (change) change();
    }
  }
}
// the tool results, as text for the model
function chatLiveState(snapshot, cfg) {
  const c = cfg && cfg.entry ? `Config entry of the loaded model:\n${JSON.stringify(cfg.entry, null, 2)}` : `Config entry: not available (${chatTxt(cfg && cfg.error) || "unknown"})`;
  return `${snapshot}\n\n${c}`;
}
const chatSearchText = r => (r && r.results && r.results.length) ? r.results.map(x => `${x.path}#${x.heading}\n${x.snippet}`).join("\n\n") : "No matching documentation sections.";
const chatToolArgs = c => { try { const a = JSON.parse(c.function.arguments || "{}"); return a && typeof a === "object" ? a : {}; } catch (_) { return null; } };
const chatClip = (s, n) => { s = String(s ?? ""); return s.length > n ? `${s.slice(0, n)}...` : s; };
const chatTokens = text => Math.ceil(String(text || "").length / 4);
if (typeof module !== "undefined") module.exports = { chatEsc, chatRender, chatSplit, chatFrames, chatSnapshotInput, chatSnapshot, chatMessages, chatTokens, chatTools, chatToolDeltas, chatCalls, chatRun,
  chatLiveState, chatSearchText, chatToolArgs, chatClip, SALTY_PROMPT, SALTY_TOOLS, SALTY_MAX_ROUNDS, SALTY_LAST_ROUND };

const BTChat = typeof document === "undefined" ? null : (function () {
  const t = (k, p) => BTI18N.t(k, p);
  const KEY = "basalt.chat";
  const get = k => { try { return sessionStorage.getItem(k); } catch (_) { return null; } };
  const put = (k, v) => { try { sessionStorage.setItem(k, v); } catch (_) { /* private mode */ } };
  let S = { msgs: [], think: true, ctx: false, open: false, draft: "" };
  try { Object.assign(S, JSON.parse(get(KEY) || "{}")); } catch (_) { /* a damaged copy starts fresh */ }
  if (!Array.isArray(S.msgs)) S.msgs = [];
  S.ctx = S.ctx === true;
  S.open = false;                                 // a load or refresh never opens the drawer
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
  const TOOL_VIEW = 2000;
  // tool calls drawn like an agent harness: an icon per tool, the verb, its argument, a short outcome; a thread line joins a run
  const TICON = {
    think: '<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5a3 3 0 1 0-6 .1 4 4 0 0 0-2.5 5.8 4 4 0 0 0 .5 6.6A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 6 .1 4 4 0 0 1 2.5 5.8 4 4 0 0 1-.5 6.6A4 4 0 1 1 12 18Z"/><path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/></svg>',
    live_state: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M2 8h2.5l1.5-4 3 8 1.5-4H14"/></svg>',
    search_docs: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><circle cx="7" cy="7" r="4.25"/><path d="M10.2 10.2L13.5 13.5"/></svg>',
    read_doc: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 2h5.5L12 4.5V14H4z"/><path d="M9.5 2v2.5H12M6 8h4M6 10.5h4"/></svg>',
    other: '<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M5.5 4L2 8l3.5 4M10.5 4L14 8l-3.5 4"/></svg>'
  };
  function toolParts(c) {
    const a = chatToolArgs(c) || {}, n = c.function.name;
    if (n === "live_state") return { verb: t("chat.tvState"), arg: "" };
    if (n === "search_docs") return { verb: t("chat.tvSearch"), arg: String(a.query ?? "") };
    if (n === "read_doc") return { verb: t("chat.tvRead"), arg: `docs/${a.path ?? ""}` + (a.section ? ` · ${a.section}` : "") };
    return { verb: n, arg: "" };
  }
  function toolOutcome(c, res) {
    if (!res) return { cls: "run", text: t("chat.tsRunning") };
    const x = String(res.content || "");
    if (/^(Error|Stopped)/.test(x)) return { cls: "bad", text: t(/^Stopped/.test(x) ? "chat.stopped" : "chat.tsError") };
    return null;
  }
  function toolHtml(c, i, res, ri) {
    const open = res && res.open, p = toolParts(c), o = toolOutcome(c, res);
    return `<div class="tc${open ? " open" : ""}"><button type="button" class="tch" data-tl="${ri}" aria-expanded="${!!open}"${res ? "" : " disabled"}>`
      + `<span class="ti">${TICON[c.function.name] || TICON.other}</span><span class="tv">${chatEsc(p.verb)}</span>`
      + (p.arg ? `<span class="ta">${chatEsc(p.arg)}</span>` : "") + (o ? `<span class="to ${o.cls}">${chatEsc(o.text)}</span>` : "") + `</button>`
      + (open ? `<pre class="tr">${chatEsc(chatClip(res.content, TOOL_VIEW))}</pre>` : "") + `</div>`;
  }
  // a turn is the run of assistant and tool messages between two user messages, drawn as one assistant bubble
  function msgHtml(g) {
    const first = S.msgs[g[0]];
    if (first.role === "user") return `<div class="cm u"><div class="bb">${chatRender(first.content, t("chat.copyCode"))}</div></div>`;
    const lastIdx = g[g.length - 1], live = streaming && lastIdx === S.msgs.length - 1;
    let h = "", st = "", tail = null, thr = "";
    const flush = () => { if (thr) { h += `<div class="tth">${thr}</div>`; thr = ""; } };
    for (const i of g) {
      const m = S.msgs[i];
      if (m.role !== "assistant") continue;
      tail = m;
      const sp = chatSplit(m);
      // thinking and tool calls share one thread style; body text between them closes the thread
      if (sp.think) {
        const thinking = live && i === lastIdx && !sp.body && !(m.tool_calls || []).length;
        thr += `<div class="tc${m.open ? " open" : ""}"><button type="button" class="tch" data-th="${i}" aria-expanded="${!!m.open}">`
          + `<span class="ti">${TICON.think}</span><span class="tv">${chatEsc(t("chat.thinking"))}</span>`
          + (thinking ? `<span class="to run">${chatEsc(t("chat.tsRunning"))}</span>` : "") + `</button>`
          + (m.open ? `<div class="tb">${chatRender(sp.think, t("chat.copyCode"))}</div>` : "") + `</div>`;
      }
      if (sp.body) { flush(); h += chatRender(sp.body, t("chat.copyCode")); }
      for (const c of m.tool_calls || []) {
        const ri = S.msgs.findIndex((x, j) => j > i && x.role === "tool" && x.tool_call_id === c.id);
        thr += toolHtml(c, i, ri >= 0 ? S.msgs[ri] : null, ri);
      }
      if (m.error || (m.stopped && !live)) flush();
      if (m.error) h += `<p class="er">${chatEsc(m.error)}</p>`;
      else if (m.stopped && !live) h += `<p class="mu">${chatEsc(t("chat.stopped"))}</p>`;
    }
    flush();
    if (!live && tail) st = statLine(tail.stats);
    return `<div class="cm a">${h ? `<div class="bb">${h}</div>` : ""}${st ? `<div class="st">${chatEsc(st)}</div>` : ""}</div>`;
  }
  function turns() {
    const out = [];
    S.msgs.forEach((m, i) => { if (m.role === "user" || !out.length || S.msgs[out[out.length - 1][0]].role === "user") out.push([i]); else out[out.length - 1].push(i); });
    return out;
  }
  let frame = 0;
  function draw(follow = true) {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
      const near = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
      log.innerHTML = S.msgs.length ? turns().map(msgHtml).join("") : `<p class="nil">${chatEsc(t("chat.empty"))}</p>`;
      if (follow && near) log.scrollTop = log.scrollHeight;
      usage();
    });
  }
  const key = () => get("basalt.key") || "";
  const auth = () => key() ? { Authorization: `Bearer ${key()}` } : {};
  // Salty needs the docs the server ships: without them its toggle is off and says why
  let docsErr = "";
  function probeDocs() {
    fetch("api/docs/search?q=basalt", { headers: auth() }).then(async r => {
      docsErr = r.status === 503 ? await r.json().then(j => (j.error || {}).message || "docs not found", () => "docs not found") : "";
      if (root) chrome();
    }, () => {});
  }
  const on = () => S.ctx && !docsErr;
  async function getJson(url, signal) {
    const r = await fetch(url, { headers: auth(), signal });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error((j.error || {}).message || `HTTP ${r.status}`), { http: true });
    return j;
  }
  // run one tool call: live_state here, the docs tools against the server; a failure is the result the model reads
  async function runTool(c, signal) {
    const a = chatToolArgs(c);
    try {
      if (a === null) return "Error: the arguments were not valid JSON";
      if (c.function.name === "live_state") {
        const cfg = await getJson("api/salty/config", signal).then(j => ({ entry: j.entry }), e => { if (e.name === "AbortError") throw e; return { error: e.message }; });
        return chatLiveState(snapshot(), cfg);
      }
      if (c.function.name === "search_docs") return chatSearchText(await getJson(`api/docs/search?q=${encodeURIComponent(String(a.query ?? ""))}`, signal));
      if (c.function.name === "read_doc") return (await getJson(`api/docs/read?path=${encodeURIComponent(String(a.path ?? ""))}${a.section ? `&section=${encodeURIComponent(String(a.section))}` : ""}`, signal)).content;
      return `Error: unknown tool ${c.function.name}`;
    } catch (e) {
      if (e.name === "AbortError") throw e;
      return `Error: ${e.message}`;
    }
  }
  const saltyTokens = chatTokens(SALTY_PROMPT) + chatTokens(JSON.stringify(SALTY_TOOLS));
  const kfmt = n => n >= 1e6 ? `${+(n / 1e6).toFixed(n % 1e6 ? 1 : 0)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}K` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}K` : String(n);
  function usage() {
    const el = root && root.querySelector(".cu"); if (!el) return;
    const max = chatSnapshotInput(BTBar.snapshot(), null, "").ctx;
    let used = S.msgs.reduce((a, m) => a + chatTokens(m.content) + (m.tool_calls || []).reduce((n, c) => n + chatTokens(c.function.arguments), 0), 0) + chatTokens(S.draft || "");
    if (on()) used += saltyTokens;
    el.textContent = max ? `~${kfmt(used)} / ${kfmt(max)}` : used ? `~${kfmt(used)}` : "";
  }
  const clock = () => { const d = new Date(), p = x => String(x).padStart(2, "0"); return `${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`; };
  const snapshot = () => chatSnapshot(chatSnapshotInput(BTBar.snapshot(), get("basalt.bench"), clock()));
  function chrome() {
    const th = root.querySelector("[data-think]"), tl = t(S.think ? "chat.thinkOn" : "chat.thinkOff");
    th.title = tl; th.setAttribute("aria-label", tl);
    th.setAttribute("aria-pressed", String(S.think));
    root.querySelector("[data-send]").textContent = t(streaming ? "chat.stop" : "chat.send");
    root.querySelector("[data-send]").classList.toggle("q", streaming);
    const cx = root.querySelector("[data-ctx]"), cl = docsErr ? t("chat.ctxNoDocs", { reason: docsErr }) : t(S.ctx ? "chat.ctxOn" : "chat.ctxOff");
    cx.title = cl; cx.setAttribute("aria-label", cl); cx.setAttribute("aria-pressed", String(on())); cx.disabled = !!docsErr;
    const line = root.querySelector(".cx");
    line.hidden = !on();
    line.textContent = on() ? t("chat.ctxLine", { n: `~${saltyTokens >= 1000 ? `${(saltyTokens / 1000).toFixed(1)}k` : saltyTokens}` }) : "";
    const model = BTBar.model();
    root.querySelector(".mdl").textContent = model || t("chat.noModel");
    usage();
  }

  // one streamed response into `m`: text, reasoning and tool_calls by index; resolves to how it ended
  async function streamOnce(m, messages, signal, tools) {
    const body = { model: BTBar.model(), stream: true, stream_options: { include_usage: true }, messages,
      chat_template_kwargs: { enable_thinking: !!S.think } };
    if (tools) body.tools = tools;
    if (!S.think) body.reasoning_effort = "none";
    const t0 = performance.now(), acc = [];
    let first = 0, chunks = 0, usage = null, timings = null, end = 0, finish = null;
    try {
      const r = await fetch("v1/chat/completions", { method: "POST", signal,
        headers: { "Content-Type": "application/json", ...auth() }, body: JSON.stringify(body) });
      if (!r.ok || !r.body) {
        const msg = await r.json().then(j => (j.error || {}).message, () => null);
        throw new Error(msg || `HTTP ${r.status}`);
      }
      const reader = r.body.getReader(), dec = new TextDecoder();
      const feed = chatFrames(d => {
        if (!d) return;
        if (d.usage) usage = d.usage;
        if (d.timings) timings = d.timings;
        const ch = d.choices && d.choices[0];
        if (ch && ch.finish_reason) finish = ch.finish_reason;
        const dl = ch && ch.delta;
        if (!dl) return;
        if (dl.tool_calls) chatToolDeltas(acc, dl.tool_calls);
        const rc = dl.reasoning_content || dl.reasoning || "";
        if (!rc && !dl.content && !dl.tool_calls) return;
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
    } finally {
      const n = usage && usage.completion_tokens != null ? usage.completion_tokens : chunks;
      const s = {};
      if (n) s.tokens = n;
      if (timings && timings.predicted_per_second > 0) s.rate = timings.predicted_per_second;
      else if (first && end > first && n > 1) s.rate = (n - 1) / ((end - first) / 1000);
      if (timings && timings.prompt_ms >= 0) s.ttft = timings.prompt_ms; else if (first) s.ttft = first - t0;
      m.stats = Object.keys(s).length ? s : null;
    }
    return { finish, calls: chatCalls(acc) };
  }

  async function send() {
    if (streaming) { ctl?.abort(); return; }
    const model = BTBar.model(), text = ta.value.trim();
    if (!text) return;
    if (!model) return;
    S.msgs.push({ role: "user", content: text });
    ta.value = ""; S.draft = ""; resize();
    streaming = true; ctl = new AbortController();
    const signal = ctl.signal, salty = on();
    chrome(); draw();
    await chatRun({ msgs: S.msgs, on: salty, max: SALTY_MAX_ROUNDS,
      stream: (m, messages, last) => { draw(); return streamOnce(m, messages, signal, last ? undefined : chatTools(salty)); },
      exec: c => runTool(c, signal), change: () => draw(),
      capText: t("chat.toolsCap"), failText: e => t("chat.failed", { error: e.message }) });
    streaming = false; ctl = null;
    save(); chrome(); draw();
  }

  function resize() { ta.style.height = "auto"; ta.style.height = `${Math.min(ta.scrollHeight, 160)}px`; ta.style.overflowY = ta.scrollHeight > 160 ? "auto" : "hidden"; }
  function setOpen(v) {
    S.open = !!v; root.classList.toggle("open", S.open); root.inert = !S.open; save();
    if (typeof BTBar !== "undefined") BTBar.refresh();
    if (S.open) { probeDocs(); chrome(); draw(); setTimeout(() => ta.focus(), 0); }
  }
  function newChat() { ctl?.abort(); S.msgs = []; S.draft = ""; ta.value = ""; resize(); save(); chrome(); draw(); ta.focus(); }

  function build() {
    root = document.createElement("aside");
    root.id = "chat"; root.inert = true; root.setAttribute("aria-label", t("chat.title"));
    root.innerHTML = `<div class="chd"><span class="mw"><span class="mdl"></span><span class="cx" hidden></span></span><span class="grow"></span>`
      + `<button type="button" class="x nw" data-new aria-label="${chatEsc(t("chat.newChat"))}" title="${chatEsc(t("chat.newChat"))}"><svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 3v10M3 8h10"/></svg></button>`
      + `<button type="button" class="x" data-close aria-label="${chatEsc(t("chat.close"))}" title="${chatEsc(t("chat.close"))}"><svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg></button>`
      + `</div><div class="clog" role="log" aria-live="off"></div>`
      + `<div class="cin"><div class="cbox"><textarea rows="1" aria-label="${chatEsc(t("chat.message"))}" placeholder="${chatEsc(t("chat.placeholder"))}"></textarea></div><button type="button" class="btn sm" data-send></button></div><div class="copt"><button type="button" class="tg" data-think aria-pressed="true"><svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5a3 3 0 1 0-6 .1 4 4 0 0 0-2.5 5.8 4 4 0 0 0 .5 6.6A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 6 .1 4 4 0 0 1 2.5 5.8 4 4 0 0 1-.5 6.6A4 4 0 1 1 12 18Z"/><path d="M15 13a4.5 4.5 0 0 1-3-4 4.5 4.5 0 0 1-3 4"/></svg><span>${chatEsc(t("chat.thinking"))}</span></button><button type="button" class="tg" data-ctx aria-pressed="false"><svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M19.48 9.21L22.11 10.72L22.11 13.76L19.48 15.27L16.85 13.76L16.85 10.72Z M15.74 15.69L18.37 17.20L18.37 20.24L15.74 21.75L13.12 20.24L13.12 17.20Z M8.26 15.69L10.88 17.20L10.88 20.24L8.26 21.75L5.63 20.24L5.63 17.20Z M4.52 9.21L7.15 10.72L7.15 13.76L4.52 15.27L1.89 13.76L1.89 10.72Z M8.26 2.73L10.88 4.24L10.88 7.28L8.26 8.79L5.63 7.28L5.63 4.24Z M15.74 2.73L18.37 4.24L18.37 7.28L15.74 8.79L13.12 7.28L13.12 4.24Z" stroke-linejoin="round"/><path d="M12.00 9.21L14.62 10.72L14.62 13.76L12.00 15.27L9.38 13.76L9.38 10.72Z" fill="currentColor" stroke-linejoin="round"/></svg><span>Salty</span></button><span class="grow"></span><span class="cu" title="${chatEsc(t("chat.ctxUse"))}"></span></div>`;
    document.body.append(root);
    log = root.querySelector(".clog"); ta = root.querySelector("textarea");
    ta.value = S.draft || "";
    ta.addEventListener("input", () => { S.draft = ta.value; save(); resize(); usage(); });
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
      else if (b.hasAttribute("data-ctx")) { if (!docsErr) { S.ctx = !S.ctx; save(); chrome(); } }
      else if (b.dataset.tl != null) { const m = S.msgs[+b.dataset.tl]; if (m) { m.open = !m.open; save(); draw(false); } }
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
    probeDocs();
  }
  // an interrupted stream in a stored copy is a stopped reply
  S.msgs.forEach(m => { if (m.role === "assistant" && !m.stats && !m.error && !m.stopped && !m.content && !m.reasoning) m.stopped = true; });
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", build); else build();
  return { toggle: () => setOpen(!S.open), isOpen: () => !!S.open, state: () => S };
})();
