"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const { createLogParser } = require("../web/logs.js");

const received = [], parse = createLogParser(x => received.push(x));
const frame = 'event: logs\ndata: {"lines":[{"msg":"Привет <script>"}],"next":1}\n\n';
const bytes = new TextEncoder().encode(frame), decoder = new TextDecoder();
for (const byte of bytes) parse(decoder.decode(new Uint8Array([byte]), { stream: true }));
parse(': heartbeat\n\nevent: logs\ndata: {"lines":[],"next":2}\n\n');
assert.equal(received.length, 2);
assert.equal(received[0].lines[0].msg, "Привет <script>");
assert.equal(received[1].next, 2);
assert.throws(() => createLogParser(() => {})("x".repeat(8 * 1024 * 1024 + 1)), /Oversized/);

// Verify app.js append() tolerates empty frames and tracks "err" lines without throwing.
function makeEl(tag = "div") {
  const classes = new Set();
  return {
    tagName: tag.toUpperCase(), children: [], dataset: {}, style: {}, textContent: "", innerHTML: "", title: "", hidden: false,
    scrollTop: 0, scrollHeight: 0, clientHeight: 0,
    get className() { return [...classes].join(" "); },
    set className(v) { classes.clear(); String(v || "").split(/\s+/).filter(Boolean).forEach(c => classes.add(c)); },
    classList: {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      contains: c => classes.has(c),
      toggle: (c, f) => { const on = f === undefined ? !classes.has(c) : !!f; on ? classes.add(c) : classes.delete(c); return on; },
    },
    get childElementCount() { return this.children.length; },
    get firstChild() { return this.children[0] || null; },
    append(...xs) { xs.forEach(x => { x.parentElement = this; this.children.push(x); }); },
    replaceChildren(...xs) { this.children = []; this.append(...xs); },
    remove() { if (this.parentElement) this.parentElement.children = this.parentElement.children.filter(x => x !== this); },
    querySelector(sel) {
      for (const c of this.children) {
        if (sel.startsWith(".") && c.classList.contains(sel.slice(1))) return c;
        const hit = c.querySelector(sel);
        if (hit) return hit;
      }
      return null;
    },
    querySelectorAll() { return []; },
    closest(sel) { if (sel.startsWith(".") && classes.has(sel.slice(1))) return this; return this.parentElement ? this.parentElement.closest(sel) : null; },
    addEventListener() {}, setAttribute() {}, removeAttribute() {}, hasAttribute: () => false,
  };
}
const els = new Map();
const getEl = sel => { if (!els.has(sel)) els.set(sel, makeEl()); return els.get(sel); };
const ctx = {
  document: { querySelector: getEl, addEventListener() {}, createElement: makeEl, hidden: false },
  sessionStorage: { getItem: () => null, setItem() {} }, location: { hash: "", host: "localhost" },
  fetch: () => new Promise(() => {}), ResizeObserver: class { observe() {} }, matchMedia: () => ({ matches: true }),
  requestAnimationFrame() {}, setTimeout() { return 1; }, clearTimeout() {}, performance: { now: () => 0 },
  devicePixelRatio: 1, window: { addEventListener() {} }, console,
  AbortController: class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } },
  TextDecoder, createLogParser,
};
// topbar.js, lock.js and the console's three files (which it needs: the stream, the best-read rule, the bar) run as one script. The console's
// files are wrapped (their code sits between the wrapper line and the final return); the test runs that code at the top level to reach its functions.
const unwrap = src => src.replace(/^(?:\(globalThis\.BTViews|const BTConsole\w+ = )[^\n]*\n/m, "").replace(/\nreturn \{[^\n]*\n\}\)\(\);\s*$/, "\n").replace(/^const \{[^\n]*\} = BTConsole\w+;\n/gm, "");
const page = () => ["topbar.js", "lock.js", "console-kit.js", "console-panes.js", "app.js"].map(f => { const src = fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8"); return /^(?:console-|app)/.test(f) ? unwrap(src) : src; }).join("\n");
// app.js resolves UI strings through BTI18N; give the vm the English dictionary.
{
  const enCtx = { window: {} };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../web/i18n-en.js"), "utf8"), enCtx);
  const en = enCtx.window.BASALT_LOCALES.en;
  ctx.BTI18N = {
    t: (key, params) => {
      let s = en.strings[key] || key;
      if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => params[k] != null ? params[k] : m);
      return s;
    },
    stateLabel: s => en.states[s] || ((s || "idle").charAt(0).toUpperCase() + (s || "idle").slice(1)),
    num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
    date: (ts, opts) => new Date(ts).toLocaleDateString("en-US", opts),
    tag: "en-US", lang: "en", onChange() {}, apply() {},
  };
}
vm.runInNewContext(page() + `
  clearLog("No log lines yet.");
  append([]);
  append(null);
  globalThis.emptyState = { logCount, warnCount, placeholder: $("#log").children.map(c => c.textContent) };
  append([
    { id: 1, t: 1, src: "srv", lvl: "info", msg: "started" },
    { id: 2, t: 2, src: "eng", lvl: "warn", msg: "fallback" },
    { id: 3, t: 3, src: "eng", lvl: "err", msg: "oom" },
  ]);
  append([]);
  globalThis.loadedState = {
    logCount, warnCount, classes: $("#log").children.map(c => c.className),
    tickerLvl: $("#ticker").dataset.lvl,
  };`, ctx);
assert.deepEqual(JSON.parse(JSON.stringify(ctx.emptyState)), { logCount: 0, warnCount: 0, placeholder: ["No log lines yet."] });
assert.deepEqual(JSON.parse(JSON.stringify(ctx.loadedState)), { logCount: 3, warnCount: 2, classes: ["", "warn", "err"], tickerLvl: "err" });

// Verify app.js tolerates restricted sessionStorage (private mode / sandboxed iframe).
const restrictedCtx = {
  ...ctx,
  sessionStorage: {
    getItem() { throw new Error("SecurityError"); },
    setItem() { throw new Error("SecurityError"); },
  },
};
vm.runInNewContext(page() + `
  setTab("logs");
  globalThis.restrictedTab = tab;`, restrictedCtx);
assert.equal(restrictedCtx.restrictedTab, "logs");

// A dictionary string with markup characters shows escaped wherever it goes into html.
{
  const hostile = { ...ctx, makeEl, BTI18N: { ...ctx.BTI18N, t: key => `<img src=x onerror=${key}>&"`, stateLabel: () => "<b>state</b>" } };
  vm.runInNewContext(page() + `
    drawTotals({ requests: 1, prompt: 2, output: 3, reused: 0, prompt_ms: 0, decode_ms: 0, since: 1 });
    globalThis.hostileTotals = $("#totals").innerHTML;
    globalThis.hostileSession = sessionList({ requests: 1, prompt: 2, output: 3, reused: 0, written: 3, prompt_ms: 1, decode_ms: 1, since: 1 });
    globalThis.hostileQueue = queuePane({ queued: 0, queue: [] });
    $("#tabs").children.push(makeEl());
    $("#tabs").lastElementChild = $("#tabs").children[0];
    drawTabs({ queued: 1 }, [], [], 1, []);
    globalThis.hostileTabs = $("#tabs").innerHTML;`, hostile);
  for (const [name, out] of [["totals", hostile.hostileTotals], ["session", hostile.hostileSession], ["queue", hostile.hostileQueue], ["tabs", hostile.hostileTabs]]) {
    assert.ok(out && !out.includes("<img"), `${name}: dictionary markup reached html unescaped: ${out}`);
    assert.ok(out.includes("&lt;img src=x onerror="), `${name}: dictionary text missing from html`);
  }
}

// The page loads the console's files one script after another, wrapped as they are: the import lines of console-panes.js and app.js
// must find what console-kit.js and console-panes.js return. Each tab is opened and drawn with a snapshot that runs every pane builder.
{
  const GiB = 1024 ** 3;
  const slot = (id, busy) => ({ id, n_ctx: 8192, ctx_used: 1200, is_processing: busy, state: busy ? "generation" : "idle", api: "openai", tok_s: busy ? 40 : 0,
    generated: busy ? 10 : 0, prompt_tokens: 900, reused: 600, ttft_s: .2, draft_len: 2.5, drafts_offered: 154, drafts_accepted: 108, max_tokens: 512 });
  const req = { id: "r_0001", slot: 0, t: 5, time: 5, api: "openai", path: "/v1/chat/completions", prompt_tokens: 900, reused: 600, output_tokens: 120, written: 120,
    decode_tok_s: 95.5, prompt_ms: 300, read_tokens: 300, duration_s: 1.6, ttft_s: .3, draft_len: 2.5, finish: "stop" };
  const series = Array.from({ length: 60 }, (_, i) => i % 7 * 10);
  const snapshot = {
    live: { state: "generating", queued: 1, tok_s: 40, elapsed_s: 2, queue: [{ id: "q1", api: "openai", prompt_tokens: 50, waited_s: 1 }], slots: { total: 2, active: 1 } },
    engine: { model: "Test", version: "1.0", commit: "abc1234", expert_slots: 8, expert_total: 16, gpu_weight_bytes: 4 * GiB, host_weight_bytes: 2 * GiB },
    models: [{ name: "Test", status: { value: "loaded" }, parked_mib: null }],
    slots: [slot(0, true), slot(1, false)], requests: [req], best: { decode: { id: "r_0001", tok_s: 95.5, output_tokens: 120, time: 5 } },
    history: { tok_s: series, prefill_tok_s_mean: series, slot_tok_s: [series, series], gpus: [{ index: 0, util: series, power: series, temp: series, mem: series }] },
    conversation: { parked: 1, bytes: GiB, evictions: 0 },
    totals: { requests: 3, prompt: 2700, written: 360, reused: 1800, prompt_ms: 900, decode_ms: 3800, since: 1 },
    hardware: { cpu: 25, cpu_ccd: [40, 10], ram_used: 30 * GiB, ram_total: 64 * GiB, ram_parts: { experts: 10 * GiB, other: 20 * GiB, page_cache: 8 * GiB }, disk_hist: series, disk_read_mb: 12,
      gpus: [{ index: 0, util: 60, power: 200, power_limit: 450, temp: 55, mem_used: 4 * GiB, mem_total: 24 * GiB, pcie_gen: 5, pcie_width: 16 }] },
    hardware_static: { cpu_name: "Test CPU", driver: "570", cuda: "12.8", gpus: [{ index: 0, name: "NVIDIA Test GPU" }] },
  };
  for (const tabName of ["req", "stats", "slots", "hw", "logs"]) {
    const pageCtx = vm.createContext({ ...ctx, location: { hash: "#tab=" + tabName, host: "localhost" } });
    for (const f of ["topbar.js", "lock.js", "console-kit.js", "console-panes.js", "app.js"]) vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8"), pageCtx, { filename: f });
    vm.runInContext(`BTViews.console.start(); BTViews.console.state(${JSON.stringify(snapshot)});`, pageCtx);
    const pane = { req: "#p-req", stats: "#p-stats", slots: "#p-slots", hw: "#p-hw" }[tabName];
    if (pane) assert.ok(getEl(pane).innerHTML.length > 100, `${tabName}: the pane was not drawn`);
  }
}

console.log("Log SSE parser and web log handler: passed");
