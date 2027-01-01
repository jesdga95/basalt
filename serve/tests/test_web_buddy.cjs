"use strict";
/* Salty in the chat drawer (buddy.js), in a page of stand-ins with a clock of its own: which state goes first, where he and his tip are, and
   that he draws nothing while he is hidden or nothing may move. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => path.join(__dirname, "../web", f);
const { buddyWait } = require(web("buddy.js"));
const { BUDDY_ART } = require(web("buddy-art.js"));

// a state stays at least 1.2 s (sending 2 s), except that the person, and what waits for the person, goes first
assert.equal(buddyWait("read", "search", 200), 1000);
assert.equal(buddyWait("send", "think", 500), 1500);
assert.equal(buddyWait("read", "search", 1300), 0);
assert.equal(buddyWait("idle", "think", 0), 0);
for (const first of ["send", "waiting", "failed", "typing", "hello", "idle"]) assert.equal(buddyWait("read", first, 0), 0, first);

// the table and the picture belong together: the rows of frames fill the sheet exactly (a lossless WebP holds its size in bits 0 to 27)
{
  const file = fs.readFileSync(web("salty-pixel.webp")), at = file.indexOf("VP8L") + 9, bits = file.readUInt32LE(at);
  assert.deepEqual([(bits & 0x3fff) + 1, ((bits >>> 14) & 0x3fff) + 1], [BUDDY_ART.width, BUDDY_ART.height]);
  const v = i => { const c = BUDDY_ART.frames.charCodeAt(i); return c > 92 ? c - 36 : c - 35; };
  let x = 0, y = 0, row = 0;
  for (let i = 0; i < BUDDY_ART.frames.length; i += 4) { if (x + v(i) > BUDDY_ART.width) { x = 0; y += row; row = 0; } x += v(i); row = Math.max(row, v(i + 1)); }
  assert.equal(y + row, BUDDY_ART.height);
}

// a page with one drawer, 420 x 640: the log over the field, whose top is at 560. `still`: prefers-reduced-motion; `luck`: every random number
async function page({ still = false, luck } = {}) {
  let now = 0, id = 0, drawn = 0;
  const timers = new Map(), watchers = [];
  const node = (rect = [0, 0, 0, 0]) => {
    const classes = new Set(), on = {};
    return { rect, style: { setProperty(k, v) { this[k] = v; }, getPropertyValue(k) { return this[k] || ""; }, removeProperty(k) { delete this[k]; } }, dataset: {}, hidden: false, width: 0, height: 0,
      offsetWidth: rect[2], offsetHeight: rect[3], classList: { contains: c => classes.has(c), add: c => classes.add(c), remove: c => classes.delete(c), toggle: (c, f) => (f ? classes.add(c) : classes.delete(c)) },
      getBoundingClientRect() { const [x, y, w, h] = this.rect; return { left: x, top: y, width: w, height: h, right: x + w, bottom: y + h }; },
      addEventListener(type, f) { on[type] = f; }, fire: (type, e) => on[type]?.(e), setAttribute() {}, append(el) { this.last = el; }, remove() { this.removed = true; }, contains: () => false,
      setPointerCapture() {}, getContext: () => ({ drawImage() { drawn++; }, clearRect() {}, fillRect() {}, measureText: s => ({ width: 7 * s.length }) }) };
  };
  const him = node(), hit = node(), all = [0, 0, 420, 640], root = node(all), log = Object.assign(node([0, 44, 420, 500]), { scrollHeight: 500, clientHeight: 500, scrollTop: 0 });
  let made = 0;
  const layer = Object.assign(node(all), { children: [him, node(), hit] });
  const box = node([16, 560, 312, 40]), bub = node([0, 0, 230, 74]), document = { documentElement: { dir: "" }, hidden: false, listeners: {}, addEventListener(type, f) { this.listeners[type] = f; }, removeEventListener(type, f) { if (this.listeners[type] === f) delete this.listeners[type]; },
    createElement: () => { if (!made++) return layer; const item = node(); return Object.assign(node(all), { firstChild: item, contains: t => t === item }); } };
  const math = Object.create(Math, luck === undefined ? {} : { random: { value: () => luck } });
  const ctx = { document, console, BUDDY_ART, BTI18N: { t: k => k }, Math: math, devicePixelRatio: 1, performance: { now: () => now }, localStorage: { getItem: () => null, setItem() {}, removeItem() {} },
    matchMedia: () => ({ matches: still, addEventListener() {} }), Image: class { decode() { return Promise.resolve(); } },
    ResizeObserver: class { constructor(f) { this.f = f; } observe() { watchers.push(this.f); } },
    setTimeout: (f, ms) => { timers.set(++id, { f, at: now + ms }); return id; }, clearTimeout: i => timers.delete(i), requestAnimationFrame: f => { timers.set(++id, { f, at: now + 16 }); return id; } };
  vm.runInNewContext(fs.readFileSync(web("buddy.js"), "utf8") + "\nglobalThis.BTBuddy = BTBuddy;", ctx);
  const settle = async () => { for (let i = 0; i < 12; i++) await null; };
  const run = async ms => {                                // the timers up to then, in order
    for (const end = now + ms; ;) {
      await settle();
      const [i, next] = [...timers].filter(([, t]) => t.at <= end).sort((a, b) => a[1].at - b[1].at)[0] || [];
      if (!next) { now = end; return; }
      now = Math.max(now, next.at); timers.delete(i); next.f();
    }
  };
  ctx.BTBuddy.attach(root, { log, box, send: node(), bub, tip() {}, changed() {} });
  watchers.forEach(f => f());
  const tell = v => ctx.BTBuddy.update({ open: true, empty: true, talk: true, mood: "idle", ...v });
  return { ctx, tell, run, him, hit, box, bub, log, layer, document, watchers, timers, count: () => drawn, reset: () => { drawn = 0; }, speaks: () => bub.classList.contains("on") };
}

(async () => {
  // an empty chat: he stands on the field with his tip. The first message takes the bubble away and leaves him where he is
  let p = await page();
  p.tell({}); await p.run(50);
  assert.ok(p.speaks() && p.bub.dataset.side === "over", "his tip is over him");
  await p.run(3000);
  const tipAt = p.bub.style.transform, stands = p.him.style.transform;
  assert.match(tipAt, /^translate\(\d+(\.\d+)?px,429px\)$/, "clear of the field and of him");
  p.reset(); p.box.rect = [16, 560, 314, 40]; p.tell({ empty: false, talk: false, mood: "send" }); p.watchers.forEach(f => f());      // Send became Stop: the field is wider
  assert.ok(!p.speaks(), "the bubble goes with the message");
  await p.run(1000);
  assert.ok(p.count() > 5, "he goes on to his next move");
  assert.equal(p.him.style.transform, stands, "on the same pixel");
  p.tell({}); await p.run(20);
  assert.ok(p.speaks() && p.bub.style.transform === tipAt, "a new chat brings his tip back");

  // hidden by the person, in a hidden tab, with the drawer shut: no picture is drawn and no timer is left
  const quiet = async why => { await p.run(100); p.reset(); await p.run(60000); assert.equal(p.count(), 0, why); assert.equal(p.timers.size, 0, why); };
  p.ctx.BTBuddy.hide(true); assert.ok(p.ctx.BTBuddy.hidden() && !p.speaks()); await quiet("hidden");
  p.ctx.BTBuddy.hide(false); await p.run(500); assert.ok(p.speaks());
  p.document.hidden = true; p.document.listeners.visibilitychange(); await quiet("tab hidden");
  p.document.hidden = false; p.document.listeners.visibilitychange(); p.reset(); await p.run(20000); assert.ok(p.count() > 0, "back again");
  p.tell({ open: false }); await quiet("drawer shut");

  // left alone he stirs by himself: with this luck a stroll of 27 px on the field first, then a look from behind it; with his tip or without
  for (const talk of [true, false]) {
    p = await page({ luck: .1 }); p.tell({ talk }); await p.run(3000);
    const at = () => +/^translate\((-?[\d.]+)px/.exec(p.him.style.transform)[1], from = at(), seen = new Set();
    let ducked = 0;
    for (let i = 0; i < 600; i++) { await p.run(50); seen.add(at()); if (p.him.style.clipPath !== "none") ducked++; }
    assert.equal(from - Math.min(...seen), 27, "a stroll");
    assert.ok(seen.size > 10 && Math.min(...seen) + 51 > 16 && Math.max(...seen) + 51 < 328, "step by step, on the field");
    assert.ok(ducked > 20, "a look from behind the field");
    assert.equal(p.speaks(), talk);
  }
  p = await page(); p.tell({}); await p.run(500);

  // a long chat: wherever it is scrolled to he stands at his place, whole, and can be picked up there
  p = await page({ luck: .5 }); p.tell({ empty: false, talk: false, mood: "write" }); await p.run(2000);
  const scroll = async to => { p.log.scrollTop = to; p.log.fire("scroll"); p.tell({ empty: false, talk: false, mood: "write" }); await p.run(500); };
  const place = () => [p.him.style.transform, p.him.style.clipPath, p.him.hidden, p.hit.style.transform, p.hit.style.height, p.hit.hidden];
  const stood = place();
  assert.deepEqual(stood.slice(1, 3), ["none", false]);
  p.log.scrollHeight = 2500;
  for (const to of [2000, 1990, 1200, 0, 700, 2000]) { await scroll(to); assert.deepEqual(place(), stood, `scrolled to ${to}`); }
  await scroll(300);
  const touch = (type, x, y, more) => p.hit.fire(type, { type, clientX: x, clientY: y, button: 0, isPrimary: true, pointerId: 1, pointerType: "mouse", currentTarget: p.hit, preventDefault() {}, ...more });
  touch("pointerdown", 290, 540); touch("pointermove", 280, 500); touch("pointermove", 100, 400); await p.run(300);
  assert.ok(p.hit.classList.contains("held"), "in the hand");
  touch("pointerup", 100, 400); await p.run(3000);
  assert.ok(!p.hit.classList.contains("held") && p.log.scrollTop === 300, "dropped, and the chat stayed where it was");
  assert.match(p.him.style.transform, /^translate\(49px,482px\)$/, "on the field, where he was let go");

  // the wheel over him, and a finger's stroke up or down that starts on him, scroll the chat; a zoom by wheel does not
  let kept = 0;
  p.hit.fire("wheel", { deltaY: 120, preventDefault() { kept++; } }); assert.deepEqual([p.log.scrollTop, kept], [420, 1]);
  p.hit.fire("wheel", { deltaY: 120, ctrlKey: true, preventDefault() { kept++; } }); assert.deepEqual([p.log.scrollTop, kept], [420, 1]);
  const finger = { pointerType: "touch" };
  touch("pointerdown", 100, 540, finger); touch("pointermove", 101, 528, finger); touch("pointermove", 130, 440, finger); await p.run(1000);
  assert.ok(!p.hit.classList.contains("held") && p.log.scrollTop === 520, "the stroke scrolls, he stays");
  touch("pointerup", 130, 440, finger); await p.run(1000);
  touch("pointerdown", 100, 540, finger); await p.run(300); touch("pointermove", 100, 500, finger); await p.run(50);
  assert.ok(p.hit.classList.contains("held") && p.log.scrollTop === 520, "held for a moment first, he is picked up");
  touch("pointerup", 100, 500, finger); await p.run(3000);

  // Typing on a second line wakes the idle figure. Hiding him stops the reaction to later edits.
  p = await page({ luck: .1 }); p.tell({ empty: false, talk: false }); await p.run(100); p.reset();
  await p.run(500); assert.equal(p.count(), 0, "standing still before typing");
  p.ctx.BTBuddy.typed({ value: "one\ntwo", selectionStart: 7 });
  await p.run(500);
  assert.ok(p.count() > 0);
  p.ctx.BTBuddy.hide(true);
  p.ctx.BTBuddy.typed({ value: "one\ntwo!", selectionStart: 8 });
  await quiet("typing while hidden");

  // his menu stays open on non-Escape keys so Tab, Enter and Space reach the menuitem; Escape and clicks shut it
  p = await page(); p.tell({}); await p.run(50);
  const openMenu = () => {
    let prevented = 0;
    p.hit.fire("contextmenu", { preventDefault() { prevented++; } });
    assert.equal(prevented, 1, "contextmenu prevented");
    assert.ok(p.layer.last && !p.layer.last.removed, "menu opened");
    return p.layer.last;
  };
  const key = k => {
    let prevented = 0, stopped = 0;
    p.document.listeners.keydown({ type: "keydown", key: k, preventDefault() { prevented++; }, stopPropagation() { stopped++; } });
    return { prevented, stopped };
  };
  let m = openMenu();
  for (const k of ["Tab", "Enter", " "]) {
    assert.deepEqual(key(k), { prevented: 0, stopped: 0 }, `${k} passes through`);
    assert.ok(!m.removed && p.document.listeners.keydown && p.document.listeners.pointerdown, `${k} leaves menu open`);
  }
  p.document.listeners.pointerdown({ type: "pointerdown", target: m.firstChild });
  assert.ok(!m.removed, "pointerdown inside menu leaves it open");
  assert.deepEqual(key("Escape"), { prevented: 1, stopped: 1 }, "Escape closes menu before drawer");
  assert.ok(m.removed && !p.document.listeners.keydown && !p.document.listeners.pointerdown, "Escape cleans up listeners");
  m = openMenu();
  p.document.listeners.pointerdown({ type: "pointerdown", target: {} });
  assert.ok(m.removed && !p.document.listeners.keydown && !p.document.listeners.pointerdown, "outside pointerdown closes menu");
  m = openMenu();
  assert.equal(m.firstChild.textContent, "chat.buddyHide");
  m.firstChild.onclick();
  assert.ok(m.removed && p.ctx.BTBuddy.hidden() && !p.document.listeners.keydown && !p.document.listeners.pointerdown, "menuitem hides buddy");

  // reduced motion: one still picture for each state
  p = await page({ still: true });
  p.tell({}); await p.run(5000); assert.ok(p.speaks()); p.reset();
  p.tell({ empty: false, talk: false, mood: "think" }); await p.run(60000);
  assert.equal(p.count(), 1, "one pose"); assert.equal(p.timers.size, 0);
})().catch(e => { console.error(e); process.exit(1); });
