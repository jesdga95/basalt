"use strict";
// The split grip must never let the page scroll: the clamp keeps the panel inside
// viewport - (header + grip + footer) - hero floor, and the CSS floors the hero there.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

// --- the CSS contract: the hero is floored and clips, so it cannot inflate the body ---
const css = fs.readFileSync(path.join(__dirname, "../web/app.css"), "utf8");
const heroRule = css.split(/\n/).find(l => l.startsWith(".hero {"));
assert.match(heroRule, /min-height:\s*var\(--hero-floor,\s*340px\)/, ".hero must floor its height with --hero-floor");
assert.match(heroRule, /overflow:\s*hidden/, ".hero must clip instead of inflating the page");

// --- a DOM small enough to run app.js, big enough to drag the grip ---
function makeEl(tag = "div", cls = "") {
  const classes = new Set(cls.split(/\s+/).filter(Boolean));
  const listeners = {};
  return {
    tagName: tag.toUpperCase(), children: [], dataset: {}, hidden: false, title: "", textContent: "", innerHTML: "",
    offsetHeight: 0, scrollTop: 0, scrollHeight: 0, clientHeight: 0,
    style: { setProperty() {}, removeProperty() {} },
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
    remove() {}, setAttribute() {}, removeAttribute() {}, hasAttribute: () => false,
    querySelector() { return null; }, querySelectorAll() { return []; },
    addEventListener(t, fn) { (listeners[t] = listeners[t] || []).push(fn); },
    dispatch(t, e) { (listeners[t] || []).forEach(fn => fn(e)); },
    getBoundingClientRect: () => ({ x: 0, y: 0, width: 0, height: 0 }),
    setPointerCapture() {},
  };
}
const HEADER_H = 64, GRIP_H = 13, FOOTER_H = 36, HERO_FLOOR = 340;
const VIEW = { h: 900 };
const els = new Map();
const store = new Map();
const rootStyle = {};
const root = {
  style: { setProperty: (k, v) => { rootStyle[k] = v; }, removeProperty: k => { delete rootStyle[k]; } },
  scrollHeight: 0,
};
const getEl = sel => {
  if (!els.has(sel)) els.set(sel, makeEl(sel.startsWith(".") ? "div" : "section"));
  return els.get(sel);
};
getEl("#split").offsetHeight = GRIP_H;   // the grip has real height in a layout window
const winListeners = {};
const ctx = {
  document: {
    documentElement: root,
    querySelector: sel => {   // app.js uses header.top / .tail / #split selectors inside chromeH()
      if (sel === "header.top") return Object.assign(getEl("header.top"), { offsetHeight: HEADER_H });
      if (sel === ".tail") return Object.assign(getEl(".tail"), { offsetHeight: FOOTER_H });
      if (sel === "#split") { const g = getEl("#split"); g.offsetHeight = GRIP_H; return g; }
      return getEl(sel);
    },
    createElement: makeEl, addEventListener() {}, hidden: false,
  },
  localStorage: { getItem: k => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)), removeItem: k => store.delete(k) },
  sessionStorage: { getItem: () => null, setItem() {} },
  location: { hash: "", host: "localhost" },
  history: { pushState() {}, replaceState() {} },
  fetch: () => new Promise(() => {}),
  ResizeObserver: class { observe() {} disconnect() {} },
  AbortController: class { constructor() { this.signal = { aborted: false }; } abort() { this.signal.aborted = true; } },
  matchMedia: () => ({ matches: false, addEventListener() {} }),
  requestAnimationFrame() {}, setTimeout() { return 1; }, clearTimeout() {},
  performance: { now: () => 0 }, devicePixelRatio: 1,
  console,
  get innerHeight() { return VIEW.h; },
  addEventListener(t, fn) { (winListeners[t] = winListeners[t] || []).push(fn); },
};
const baseStyle = el => ({
  getPropertyValue: p => (p === "--hero-floor" ? String(HERO_FLOOR) : p === "--panel-h" ? (rootStyle["--panel-h"] || "") : ""),
  display: "flex",
});
ctx.getComputedStyle = el => baseStyle(el);
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(path.join(__dirname, "../web/app.js"), "utf8"), ctx);
const RESIZE_FNS = winListeners.resize || [];
if (!RESIZE_FNS.length) throw new Error("no resize listener captured: winKeys=" + JSON.stringify(Object.keys(winListeners)));

// --- drag the grip 600 px up on a 900 px window: the panel stops at the hero floor, no overflow ---
const grip = getEl("#split");
const panelH = () => parseInt(rootStyle["--panel-h"] || "0");
grip.dispatch("pointerdown", { preventDefault() {}, clientY: 500, pointerId: 1 });
for (const dy of [100, 300, 600, 1200]) grip.dispatch("pointermove", { clientY: 500 - dy, pointerId: 1 });
const maxed = panelH();
assert.ok(maxed > 0, "the drag set --panel-h");
assert.ok(VIEW.h - maxed - (HEADER_H + GRIP_H - 3 + FOOTER_H) >= HERO_FLOOR,
  `panel ${maxed} leaves the hero less than its ${HERO_FLOOR}px floor on a ${VIEW.h}px window`);
assert.equal(store.get("basalt.split"), String(maxed), "the stored drag is the clamped height, not the oversized ask");

// --- keyboard nudges cannot push past the clamp either ---
for (let i = 0; i < 40; i++) grip.dispatch("keydown", { key: "ArrowUp", preventDefault() {} });
assert.ok(panelH() <= maxed, `ArrowUp mowed past the clamp: ${panelH()} > ${maxed}`);

// --- a shorter window re-clamps the stored drag (resize listener); a hidden grip (small-window mode) does not touch it ---
VIEW.h = 800;
RESIZE_FNS.forEach(fn => fn());
const shrunk = panelH();
assert.ok(shrunk < maxed && shrunk > 0, `resize to 800 should shrink the drag: ${shrunk}`);
assert.ok(VIEW.h - shrunk - (HEADER_H + GRIP_H - 3 + FOOTER_H) >= HERO_FLOOR, "re-clamped drag must keep the hero floor on 800px");
assert.equal(store.get("basalt.split"), String(shrunk), "the store follows the re-clamped height");

VIEW.h = 700;                                    // small-window mode: the grip is display:none and the page scrolls on purpose
const shown = ctx.getComputedStyle;
ctx.getComputedStyle = el => (el === grip ? { display: "none", getPropertyValue: () => "" } : shown(el));
RESIZE_FNS.forEach(fn => fn());
assert.equal(panelH(), shrunk, "a hidden grip must leave --panel-h alone");
ctx.getComputedStyle = shown;

console.log("split clamp ok:", maxed, "px on", 900, "px; re-clamped to", shrunk, "px on 800 px");
