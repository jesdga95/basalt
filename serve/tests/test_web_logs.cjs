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
// CRLF checkouts (Windows) keep a \r before every \n; the wrapper lines below are \n-anchored, so unwrap normalizes first.
const unwrap = src => src.replace(/\r\n/g, "\n").replace(/^(?:\(globalThis\.BTViews|const BTConsole\w+ = )[^\n]*\n/m, "").replace(/\nreturn \{[^\n]*\n\}\)\(\);\s*$/, "\n").replace(/^const \{[^\n]*\} = BTConsole\w+;\n/gm, "");
const page = () => ["topbar.js", "lock.js", "console-kit.js", "console-panes.js", "console-experts.js", "app.js"].map(f => { const src = fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8"); return /^(?:console-|app)/.test(f) ? unwrap(src) : src; }).join("\n");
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
// A state frame from the old server still names its loaded model while a restart is in flight.
{
  const posts = [];
  let click;
  const top = { innerHTML: "", addEventListener(type, fn) { if (type === "click") click = fn; } };
  const ui = { ...ctx, BTLock: { key: () => "" }, fetch(path, opts) {
    posts.push([path, opts.method, JSON.parse(opts.body)]);
    return new Promise(() => {});
  } };
  const bar = vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../web/topbar.js"), "utf8") + "\nBTBar", ui);
  const press = () => click({ target: { closest: () => ({ dataset: { act: "restartsrv" }, getAttribute: () => null }) } });
  const state = { engine: { model: "a" }, models: [{ id: "a", status: { value: "loaded" } }] };
  bar.init(top, "console");
  bar.update(state);
  assert.doesNotMatch(top.innerHTML, /data-act="restartsrv"/);
  bar.update({ ...state, config_restart: true });
  assert.match(top.innerHTML, /data-act="restartsrv"/);
  press();
  bar.update({ ...state, config_restart: true });
  press();
  assert.deepEqual(posts, [["v1/restart", "POST", { model: "a" }]]);
  assert.ok(top.innerHTML.includes(ui.BTI18N.t("ui.restarting")));
  bar.update(null);
  bar.update({ ...state, config_restart: true });
  press();
  assert.equal(posts.length, 1, "a reconnect to the old server does not release the restart button");
  bar.update(state);
  assert.equal(bar.state().pending, null);
  assert.doesNotMatch(top.innerHTML, /data-act="restartsrv"/);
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

// The page loads the console's files one script after another, wrapped as they are: the view's imports
// must find what the earlier scripts return. Each tab is opened and drawn with a snapshot that runs every pane builder.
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
    let finishDraw;  // Flush the console's 120 ms redraw window between snapshots.
    const pageCtx = vm.createContext({ ...ctx, setTimeout(fn, ms) { if (ms === 120) finishDraw = fn; return 1; }, location: { hash: "#tab=" + tabName, host: "localhost" } });
    for (const f of ["topbar.js", "lock.js", "console-kit.js", "console-panes.js", "console-experts.js", "app.js"]) vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8"), pageCtx, { filename: f });
    vm.runInContext(`BTViews.console.start(); BTViews.console.state(${JSON.stringify(snapshot)});`, pageCtx);
    const pane = { req: "#p-req", stats: "#p-stats", slots: "#p-slots", hw: "#p-hw" }[tabName];
    if (pane) assert.ok(getEl(pane).innerHTML.length > 100, `${tabName}: the pane was not drawn`);
    if (tabName === "slots") {
      assert.doesNotMatch(getEl(pane).innerHTML, /class="reps"/);
      // The same offloaded share on two cards: a peer card's own experts, then, on independent replicas, a bus copy.
      const moe = { ...snapshot, engine: { expert_slots: 8, expert_total: 16 }, hardware: { gpus: [{ index: 0 }, { index: 1 }] },
        requests: [{ ...req, hit_rate: .9, pcie_share: .019 }],
        slots: [{ ...slot(0, true), hit: { vram: .883, peer: .019, bus: 0, cpu: .098 } }, slot(1, false)] };
      pageCtx.BTViews.console.state(moe);
      finishDraw();
      assert.match(getEl("#exp-leg").innerHTML, /Peer card <b>1\.9%/);
      assert.match(getEl(pane).innerHTML, /Peer card<\/dt><dd>1\.9%/);
      assert.match(getEl(pane).innerHTML, />PCIe<\/dt><dd>0\.0%/);
      pageCtx.BTViews.console.state({ ...moe, slots: [{ ...slot(0, true), hit: { vram: .883, peer: 0, bus: .019, cpu: .098 } }, slot(1, false)],
        replicas: [
          { gpu: 0, state: "generating", tok_s: 41.2, slots: { total: 2, active: 1, queue_depth: 0 } },
          { gpu: 1, state: "idle", tok_s: null, slots: { total: 2, active: 0, queue_depth: 0 } },
        ] });
      assert.match(getEl("#exp-leg").innerHTML, /Over PCIe <b>1\.9%/);
      assert.doesNotMatch(getEl(pane).innerHTML, /Peer card/);
      assert.match(getEl(pane).innerHTML, /PCIe<\/dt><dd>1\.9%/);
      assert.match(getEl(pane).innerHTML, /<div class="slp"><div class="reps">/);
      assert.match(getEl(pane).innerHTML, /<span class="gp">GPU 0<\/span><span class="st hot">Generating<\/span><span class="sb">2 slots · 1 busy<\/span><span class="rt">41\.2 tok\/s<\/span>/);
      assert.match(getEl(pane).innerHTML, /<span class="gp">GPU 1<\/span><span class="st">Idle<\/span><span class="sb">2 slots · idle<\/span><span class="rt">-<\/span>/);
    }
  }
}

// Hidden tabs skip Console redraws and drop Experts map CSS transitions so background updates do not pile up unfinished transitions,
// then snap to the latest state and re-enable easing when visible again.
{
  const listeners = new Map();
  const visEls = new Map();
  const mapMutations = { cls: 0, op: 0 };
  const cancelledAnims = [];
  let rafId = 0, rafQueue = [], cancelledRafs = [];
  let finishDraw;
  const canvasStub = {
    width: 0, height: 0, isConnected: true,
    getContext: () => ({ setTransform() {}, clearRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {}, fill() {}, stroke() {} }),
  };
  function makePolygon() {
    let cls = null, fillOpacity = "";
    return {
      getAttribute: k => k === "class" ? cls : null,
      setAttribute(k, v) { if (k === "class") { cls = v; mapMutations.cls++; } },
      style: {
        get fillOpacity() { return fillOpacity; },
        set fillOpacity(v) { fillOpacity = v; mapMutations.op++; },
      },
    };
  }
  const makeVisEl = sel => {
    const el = makeEl();
    if (sel === "#tabs") el.lastElementChild = makeEl();
    if (sel === "#exp-map") {
      el.clientWidth = 480;
      el.clientHeight = 200;
      el.polygons = [];
      el.lastElementChild = canvasStub;
      el.fakeAnims = [];
      let rawHtml = "";
      Object.defineProperty(el, "innerHTML", {
        get: () => rawHtml,
        set(v) {
          rawHtml = v;
          const count = (v.match(/<polygon\b/g) || []).length;
          el.polygons = Array.from({ length: count }, makePolygon);
        },
      });
      el.querySelectorAll = q => q === "polygon" ? el.polygons : [];
      el.getAnimations = opts => {
        assert.equal(opts && opts.subtree, true);
        return el.fakeAnims;
      };
    }
    return el;
  };
  const getVisEl = sel => { if (!visEls.has(sel)) visEls.set(sel, makeVisEl(sel)); return visEls.get(sel); };
  const doc = {
    querySelector: getVisEl,
    createElement: makeEl,
    hidden: false,
    addEventListener(ev, fn) { if (!listeners.has(ev)) listeners.set(ev, new Set()); listeners.get(ev).add(fn); },
    removeEventListener(ev, fn) { listeners.get(ev)?.delete(fn); },
  };
  const fire = ev => { for (const fn of [...(listeners.get(ev) || [])]) fn(); };
  const flushRafs = (rounds = 1) => {
    for (let r = 0; r < rounds; r++) {
      const batch = rafQueue;
      rafQueue = [];
      for (const item of batch) if (!item.cancelled) item.fn(100 * (r + 1));
    }
  };
  const visCtx = vm.createContext({
    ...ctx,
    document: doc,
    matchMedia: () => ({ matches: false }),
    requestAnimationFrame: fn => { const item = { id: ++rafId, fn, cancelled: false }; rafQueue.push(item); return item.id; },
    setTimeout(fn, ms) { if (ms === 120) finishDraw = fn; return 1; },   // the console's 120 ms redraw window
    cancelAnimationFrame: id => { cancelledRafs.push(id); for (const item of rafQueue) if (item.id === id) item.cancelled = true; },
  });
  for (const f of ["topbar.js", "lock.js", "console-kit.js", "console-panes.js", "console-experts.js", "app.js"])
    vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8"), visCtx, { filename: f });

  const makeSnap = (id, tiers, recent, routed) => ({
    live: { state: "generating", queued: 0, tok_s: 80, elapsed_s: 1, queue: [], slots: { total: 1, active: 1 } },
    engine: { model: "MoE", version: "0.7.3", commit: "abc", expert_slots: 4, expert_total: 8 },
    models: [{ id: "MoE", status: { value: "loaded" }, parked_mib: null }],
    slots: [{ id: 0, n_ctx: 8192, ctx_used: 100, is_processing: true, state: "generation", api: "openai", tok_s: 80, generated: 10, prompt_tokens: 50, reused: 0, max_tokens: 256 }],
    requests: [{ id, slot: 0, t: 5, time: 5, api: "openai", path: "/v1/chat/completions", prompt_tokens: 50, reused: 0, output_tokens: 10, decode_tok_s: 80, prompt_ms: 50, duration_s: 0.5, finish: "stop" }],
    best: {}, history: { tok_s: [80], prefill_tok_s_mean: [0], slot_tok_s: [[80]], gpus: [] },
    conversation: { parked: 0, bytes: 0, evictions: 0 },
    totals: { requests: 1, prompt: 50, written: 10, reused: 0, prompt_ms: 50, decode_ms: 100, since: 1 },
    hardware: { cpu: 10, ram_used: 1024, ram_total: 4096, gpus: [] },
    hardware_static: { cpu_name: "CPU", gpus: [] },
    experts_map: { total: 64, tier: tiers, recent, routed },
  });

  const expMap = getVisEl("#exp-map");
  visCtx.BTViews.console.start();
  visCtx.BTViews.console.state(makeSnap("r_1", [0, 2, 0, 2], [10, 50, 20, 40], [5, 10, 2, 8]));
  assert.equal(expMap.polygons.length, 4);
  assert.deepEqual(expMap.polygons.map(p => p.getAttribute("class")), ["t0", "t2", "t0", "t2"]);
  assert.equal(expMap.classList.contains("eased"), false, "initial build paints before enabling transitions");
  flushRafs(1);
  assert.equal(expMap.classList.contains("eased"), false, "transitions wait for two frames");
  flushRafs(1);
  assert.equal(expMap.classList.contains("eased"), true, "transitions enable once visible map settles");

  // Hiding the tab drops .eased, cancels in-flight map animations and pauses the canvas rAF loop.
  expMap.fakeAnims = [{ cancel: () => cancelledAnims.push("a1") }, { cancel: () => cancelledAnims.push("a2") }];
  const reqBeforeHide = getVisEl("#p-req").innerHTML;
  doc.hidden = true;
  fire("visibilitychange");
  assert.equal(expMap.classList.contains("eased"), false, "hiding removes .eased");
  assert.deepEqual(cancelledAnims, ["a1", "a2"], "hiding cancels in-flight Experts map animations");
  assert.ok(cancelledRafs.length > 0, "hiding cancels the activity canvas animation frame");

  // State updates arriving while hidden do not mutate map polygons, re-enable .eased, or redraw panes.
  const clsBefore = mapMutations.cls, opBefore = mapMutations.op, rafsBefore = rafId;
  visCtx.BTViews.console.state(makeSnap("r_2", [2, 0, 2, 0], [90, 5, 80, 10], [1, 20, 4, 15]));
  visCtx.BTViews.console.state(makeSnap("r_3", [2, 2, 0, 0], [100, 120, 5, 10], [30, 25, 0, 0]));
  flushRafs(3);
  assert.equal(mapMutations.cls, clsBefore, "hidden updates do not mutate polygon classes");
  assert.equal(mapMutations.op, opBefore, "hidden updates do not mutate polygon opacities");
  assert.equal(expMap.classList.contains("eased"), false, "hidden tab stays un-eased");
  assert.equal(rafId, rafsBefore, "hidden updates do not schedule new animation frames");
  assert.equal(getVisEl("#p-req").innerHTML, reqBeforeHide, "hidden updates do not churn panes");

  // Returning to the tab snaps immediately to the latest snapshot without transitions, then re-enables .eased after two frames.
  doc.hidden = false;
  fire("visibilitychange");
  assert.equal(expMap.classList.contains("eased"), false, "catch-up draw snaps before re-enabling transitions");
  assert.deepEqual(expMap.polygons.map(p => p.getAttribute("class")), ["t2", "t2", "t0", "t0"]);
  assert.ok(getVisEl("#p-req").innerHTML.includes("r_3"), "returning redraws the active pane from the latest state");
  assert.ok(rafId > rafsBefore, "returning restarts animation scheduling");
  flushRafs(1);
  assert.equal(expMap.classList.contains("eased"), false);
  flushRafs(1);
  assert.equal(expMap.classList.contains("eased"), true, "easing returns after the catch-up frame commits");

  // Hiding again before the double-rAF completes cancels the pending re-enable.
  doc.hidden = true;
  fire("visibilitychange");
  doc.hidden = false;
  fire("visibilitychange");
  doc.hidden = true;
  fire("visibilitychange");
  flushRafs(3);
  assert.equal(expMap.classList.contains("eased"), false, "stale rAF from brief visibility does not re-enable .eased");

  // A page can count as visible while no frame is drawn (a locked screen, a covered window). Updates with frames between them
  // keep easing; the second update without a frame drops .eased and the map's animations, and later ones start none.
  doc.hidden = false;
  fire("visibilitychange");
  flushRafs(3);
  const update = (...snap) => { visCtx.BTViews.console.state(makeSnap(...snap)); finishDraw?.(); };
  cancelledAnims.length = 0;
  expMap.fakeAnims = [{ cancel: () => cancelledAnims.push("b1") }];
  update("r_4", [0, 2, 0, 2], [10, 50, 20, 40], [5, 10, 2, 8]);
  flushRafs(1);
  update("r_5", [2, 0, 2, 0], [90, 5, 80, 10], [1, 20, 4, 15]);
  assert.equal(expMap.classList.contains("eased"), true, "a drawn page keeps easing");
  assert.deepEqual(cancelledAnims, [], "a drawn page keeps its transitions");
  update("r_6", [0, 0, 2, 2], [10, 50, 20, 40], [5, 10, 2, 8]);
  assert.equal(expMap.classList.contains("eased"), false, "an update without a frame since the last one drops .eased");
  assert.deepEqual(cancelledAnims, ["b1"], "and cancels the unfinished transitions");
  const queuedUndrawn = rafQueue.length;
  for (let i = 0; i < 50; i++) update("r_7", i % 2 ? [0, 2, 0, 2] : [2, 0, 2, 0], [i, 50, 20, 40], [5, 10, 2, 8]);
  assert.equal(expMap.classList.contains("eased"), false, "an undrawn page stays un-eased");
  assert.equal(rafQueue.length, queuedUndrawn, "and does not pile up frame callbacks");
  assert.deepEqual(expMap.polygons.map(p => p.getAttribute("class")), ["t0", "t2", "t0", "t2"], "the map still follows the data");
  flushRafs(2);
  assert.equal(expMap.classList.contains("eased"), true, "easing returns once frames are drawn again");

  // Resizes rebuild the map even if the browser hasn't drawn it. Only the last build needs to resume easing.
  const resize = width => {
    expMap.clientWidth = width;
    update("r_8", [0, 2, 0, 2], [10, 50, 20, 40], [5, 10, 2, 8]);
  };
  const pending = () => rafQueue.filter(item => !item.cancelled).length;
  resize(481);
  const afterResize = pending();
  for (let i = 0; i < 20; i++) resize(480 + i % 2);
  assert.equal(pending(), afterResize, "undrawn rebuilds do not accumulate easing callbacks");
  flushRafs(1);
  resize(480);
  flushRafs(1);
  assert.equal(expMap.classList.contains("eased"), false, "the replaced map's second frame cannot ease its successor");
  flushRafs(1);
  assert.equal(expMap.classList.contains("eased"), true, "the latest build eases after its own second frame");

  // stop() removes the visibilitychange listener and snaps the map cleanly.
  doc.hidden = false;
  fire("visibilitychange");
  flushRafs(2);
  assert.equal(expMap.classList.contains("eased"), true);
  visCtx.BTViews.console.stop();
  assert.equal(expMap.classList.contains("eased"), false);
  assert.equal((listeners.get("visibilitychange") || new Set()).size, 0, "stop() unregisters visibilitychange");
}

console.log("Log SSE parser and web log handler: passed");
