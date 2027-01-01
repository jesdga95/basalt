"use strict";
// BUG-20261219-10 regression: the requests pane's keyed reconciliation must end every tick with exactly the rows the
// state holds — none left behind, none duplicated, none unkeyed. The repo's other web tests run on a DOM that does not
// parse innerHTML, so reqTable's reconcile paths never ran in them; this one parses the pane's regular table shape
// (table/thead/tbody/tr/td, nothing nested) and drives reqTable directly, tick after tick.
const assert = require("node:assert/strict");
const fs = require("node:fs"); const path = require("node:path"); const vm = require("node:vm");
const web = f => fs.readFileSync(path.join(__dirname, "../web", f), "utf8");
// the console files are wrapped IIFEs; lift their code to the top level, as test_web_logs.cjs does
const unwrap = src => src.replace(/\r\n/g, "\n").replace(/^(?:\(globalThis\.BTViews|const BTConsole\w+ = )[^\n]*\n/m, "")
  .replace(/\nreturn \{[^\n]*\n\}\)\(\);\s*$/, "\n").replace(/^const \{[^\n]*\} = BTConsole\w+;\n/gm, "");

/* ---- the mini DOM: enough of the Element API for reqTable, parsing the pane's regular table HTML ---- */
const THEAD_RE = /<thead>([\s\S]*?)<\/thead>/, TBODY_RE = /<tbody>([\s\S]*?)<\/tbody>/;
const TR_RE = /<tr([^>]*)>([\s\S]*?)<\/tr>/g, TD_RE = /<td([^>]*)>([\s\S]*?)<\/td>/g;
const attr = (s, name) => { const m = new RegExp(`${name}="([^"]*)"`).exec(s); return m ? m[1] : ""; };
function makeEl(tag) {
  return {
    localName: tag, tagName: tag.toUpperCase(), children: [], parentElement: null, dataset: {}, className: "", _raw: "",
    get innerHTML() { return this._raw; },
    set innerHTML(v) { setHTML(this, v); },
    get firstElementChild() { return this.children[0] || null; },
    get nextElementSibling() { const p = this.parentElement; return p ? p.children[p.children.indexOf(this) + 1] || null : null; },
    get textContent() { return this._raw.replace(/<[^>]*>/g, "") + this.children.map(c => c.textContent).join(""); },
    append(c) { c.parentElement = this; this.children.push(c); },
    insertBefore(c, ref) {
      if (c.parentElement) { const i = c.parentElement.children.indexOf(c); if (i >= 0) c.parentElement.children.splice(i, 1); }
      c.parentElement = this;
      if (ref) this.children.splice(this.children.indexOf(ref), 0, c); else this.children.push(c);
    },
    remove() { if (this.parentElement) { const i = this.parentElement.children.indexOf(this); if (i >= 0) this.parentElement.children.splice(i, 1); this.parentElement = null; } },
    querySelector(tag) { return findOne(this, tag); },
    querySelectorAll(sel) { const [outer, inner] = sel.split(" "); const host = findOne(this, outer); return host ? host.children.filter(c => c.localName === inner) : []; },
  };
}
function findOne(el, tag) { for (const c of el.children) { if (c.localName === tag) return c; const d = findOne(c, tag); if (d) return d; } return null; }
function setHTML(el, html) {
  el._raw = html; el.children = [];
  const tbm = TBODY_RE.exec(html);
  if (!tbm) return;                                   // the qnone note or the skeleton: nothing to reconcile
  const table = makeEl("table"); el.append(table);
  const htm = THEAD_RE.exec(html);
  if (htm) { const th = makeEl("thead"); th._raw = htm[1]; table.append(th); }
  const tb = makeEl("tbody"); table.append(tb);
  let m; TR_RE.lastIndex = 0;
  while ((m = TR_RE.exec(tbm[1]))) {
    const tr = makeEl("tr"); tr.className = attr(m[1], "class"); tb.append(tr);
    let d; TD_RE.lastIndex = 0;
    while ((d = TD_RE.exec(m[2]))) { const td = makeEl("td"); td._raw = d[2]; td.className = attr(d[1], "class"); tr.append(td); }
  }
}

/* ---- the page's code, as the page loads it: topbar and lock raw, the console's files unwrapped ---- */
const enCtx = { window: {} };
vm.runInNewContext(web("i18n-en.js"), enCtx);
const en = enCtx.window.BASALT_LOCALES.en;
const ctx = vm.createContext({
  document: { createElement: makeEl, querySelector: () => null, addEventListener() {} },
  sessionStorage: { getItem: () => null, setItem() {} }, location: { hash: "", host: "localhost" },
  fetch: () => new Promise(() => {}), ResizeObserver: class { observe() {} }, matchMedia: () => ({ matches: true }),
  requestAnimationFrame() {}, setTimeout() { return 1; }, clearTimeout() {}, performance: { now: () => 0 },
  devicePixelRatio: 1, window: { addEventListener() {} }, console,
  AbortController: class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } },
  TextDecoder,
  BTI18N: {
    t: (key, params) => { let s = en.strings[key] || key; if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => params[k] != null ? params[k] : m); return s; },
    stateLabel: s => en.states[s] || ((s || "idle").charAt(0).toUpperCase() + (s || "idle").slice(1)),
    num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
    date: ts => new Date(ts).toLocaleDateString("en-US"), tag: "en-US", lang: "en", onChange() {}, apply() {},
  },
});
for (const f of ["topbar.js", "lock.js"]) vm.runInContext(web(f), ctx, { filename: f });
for (const f of ["console-kit.js", "console-panes.js"]) vm.runInContext(unwrap(web(f)), ctx, { filename: f });

/* ---- the scenarios: every tick ends keyed, exact and unduplicated ---- */
const req = id => ({ id, time: 1700000000, path: "/v1/chat/completions", prompt_tokens: 900, reused: 600,
  output_tokens: 120, decode_tok_s: 95.5, prompt_ms: 300, duration_s: 1.6, ttft_s: 0.3, finish: "stop", slot: 0 });
const REQS = Array.from({ length: 12 }, (_, i) => req(`r_${String(100 - i).padStart(4, "0")}`));
const IDLE = { state: "idle", queued: 0, slots: { total: 1, active: 0 } };
const BUSY = { state: "generating", queued: 0, tok_s: 90, generated: 40, elapsed_s: 1, slots: { total: 1, active: 1 } };
const rowsOf = host => host.querySelector("tbody").children;
const keyed = host => rowsOf(host).every(t => t.dataset.k !== undefined);
const unique = host => new Set(rowsOf(host).map(t => t.dataset.k)).size === rowsOf(host).length;

// 1. the first draw rebuilds the table: every row it leaves must carry its key — unkeyed rows are what leaked
const host = makeEl("div");
ctx.reqTable(host, IDLE, REQS, false);
assert.equal(rowsOf(host).length, 12, "first draw: the pane holds the state's rows");
assert.ok(keyed(host), "first draw left rows without a key");

// 2. the state shrinks: the reconciliation ends with exactly the new rows — no duplicates, no stragglers draining
ctx.reqTable(host, IDLE, REQS.slice(0, 5), false);
assert.equal(rowsOf(host).length, 5, "shrunk state: no rows left behind");
assert.ok(keyed(host) && unique(host), "shrunk state: rows keyed and unique");

// 3. the columns come and go (the thead changes → rebuild): keyed again, and the next tick reconciles clean
ctx.reqTable(host, IDLE, REQS.slice(0, 5), true);       // a Slot column joins: the thead changes
assert.equal(rowsOf(host).length, 5, "thead change: the pane holds the state's rows");
assert.ok(keyed(host), "thead-change rebuild left rows without a key");
ctx.reqTable(host, IDLE, REQS.slice(0, 8), true);
assert.equal(rowsOf(host).length, 8, "after the rebuild: the pane tracks the state again");
assert.ok(keyed(host) && unique(host), "after the rebuild: rows keyed and unique");

// 4. the Running row: keyed "run" while it runs, and it leaves whole when the state does
ctx.reqTable(host, BUSY, REQS.slice(0, 3), false);
assert.equal(rowsOf(host).length, 4, "running: one Running row plus the finished ones");
assert.ok(rowsOf(host).some(t => t.dataset.k === "run"), "running: the Running row carries its key");
assert.ok(keyed(host) && unique(host), "running: rows keyed and unique");
ctx.reqTable(host, IDLE, REQS.slice(0, 3), false);      // generation ends: the run row must go, whole
assert.equal(rowsOf(host).length, 3, "generation ended: no row left behind");
assert.ok(keyed(host) && unique(host), "generation ended: rows keyed and unique");

// The pane survives language changes. Apply the real locale switch to the headings drawReq created.
const pane = makeEl("div"), queue = makeEl("div"), recent = makeEl("div");
pane.querySelector = sel => pane.innerHTML ? ({ ".req-q": queue, ".req-t": recent })[sel] : null;
ctx.document.querySelector = sel => sel === "#p-req" ? pane : null;
ctx.drawReq(IDLE, REQS, 1);
const headings = Array.from(pane.innerHTML.matchAll(/<h3([^>]*)>([^<]*)<\/h3>/g), ([, attrs, textContent]) => ({
  textContent, childNodes: [], getAttribute: name => attr(attrs, name), key: attr(attrs, "data-i18n"),
}));
assert.deepEqual(headings.map(h => h.textContent), ["Queue", "Recent requests"]);
vm.runInNewContext(web("i18n-es.js"), enCtx);
ctx.window.BASALT_LOCALES = enCtx.window.BASALT_LOCALES;
ctx.navigator = { language: "en" };
ctx.localStorage = { getItem() {}, setItem() {} };
ctx.document.documentElement = {};
ctx.document.querySelectorAll = sel => sel === "[data-i18n]" ? headings.filter(h => h.key) : [];
ctx.window.BASALT_LOCALE_FILES = { en: { name: "English", src: "web/i18n-en.js" }, es: { name: "Español", src: "web/i18n-es.js" } };
vm.runInContext(web("i18n.js"), ctx);
ctx.window.BTI18N.setLang("es");
assert.deepEqual(headings.map(h => h.textContent), ["Cola", "Peticiones recientes"]);

console.log("Requests pane reconciliation (keyed rows, no duplicates): passed");