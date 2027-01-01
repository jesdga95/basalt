"use strict";
/* The Share card: the GPUs it names (topbar.js), and its second look (share.js), where the poses fit the sheet of pictures and Salty is always
   drawn in whole pixels, unsmoothed. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => path.join(__dirname, "../web", f);
function canvas() {
  const calls = [], labels = [], state = { fillText: text => labels.push(text), createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }) }, ctx = new Proxy(state, { get: (s, k) => k === "drawImage" ? (img, ...a) => calls.push({ img, a, smooth: s.imageSmoothingEnabled }) : k === "measureText" ? t => ({ width: 8 * t.length })
    : k === "createLinearGradient" ? () => ({ addColorStop() {} }) : k in s ? s[k] : () => {} });
  return { width: 0, height: 0, calls, labels, getContext: () => ctx };
}
const page = { document: { createElement: canvas }, Path2D: class {}, BTI18N: { onChange() {}, t: k => k } };
vm.runInNewContext(fs.readFileSync(web("share.js"), "utf8") + "\nglobalThis.share = { POSES, drawSalty, drawSaltyFrame, shareWidth, BTShare, lockTerrain };", page);
const { POSES, drawSalty, drawSaltyFrame, shareWidth } = page.share, keys = Object.keys(POSES);

// a row of 48 frames for each pose, then the grounds (a lossless WebP holds its size in bits 0 to 27); the order is the generator's
const file = fs.readFileSync(web("salty-cards.webp")), bits = file.readUInt32LE(file.indexOf("VP8L") + 9);
assert.deepEqual([(bits & 0x3fff) + 1, ((bits >>> 14) & 0x3fff) + 1], [48 * 64, keys.length * 64 + 79]);
const made = fs.readFileSync(path.join(__dirname, "../../tools/salty_cards.py"), "utf8").match(/^POSES = \{(.*)\}$/m)[1];
assert.deepEqual([...made.matchAll(/"(\w+)": \(/g)].map(m => m[1]), keys);

const art = {}, bench = { rows: { conv: { tps: 1 }, struct: { tps: 2 }, prose: { tps: 3 }, prefill: { tps: 4 } } };
for (const pose of keys) for (const k of [2, 5, 8]) {
  const c = canvas(), d = { pose, art, bench, model: "M", date: "1 Jan 2026" }, under = drawSalty(c, d, k, POSES[pose].still);
  assert.ok(POSES[pose].still < 48);
  if (k === 8) assert.deepEqual([c.width, c.height], [1200, 630], "the size to post");
  const drawn = [...under.calls, ...c.calls].filter(x => x.img === art);
  assert.equal(drawn.length, 2, "the ground and him");
  for (const { a: [, , w, h, x, y, W, H], smooth } of drawn) {
    assert.equal(smooth, false);
    assert.deepEqual([W / w, H / h], [k, k]);
    assert.ok(Number.isInteger(x) && Number.isInteger(y));
  }
  assert.deepEqual(drawn[1].a.slice(0, 2), [POSES[pose].still * 64, keys.indexOf(pose) * 64]);
  drawSaltyFrame(c, under, d, k, 50);
  assert.equal(c.calls.at(-1).a[0], 2 * 64, "the frames go round");
}

// the dialog fits its window with the close button over the card and the buttons under it
for (const [w, h] of [[1440, 900], [1280, 720], [901, 700], [760, 900], [390, 844], [320, 640], [844, 390]]) {
  const wide = shareWidth(w, h);
  assert.ok(wide <= w - 20 && wide * 630 / 1200 <= h - 130, `${w} x ${h}`);
}

// the GPUs on the card are the model's own; the whole list when the state does not say which they are
const bar = { BTI18N: page.BTI18N };
vm.runInNewContext(fs.readFileSync(web("topbar.js"), "utf8") + "\nglobalThis.labels = { shortGpu, shortCpu, modelGpus, gpuNames, readOf, realRead, readRate, bestRead };", bar);
const A = { index: 0, name: "NVIDIA GeForce RTX 5090", bus: "0000:01:00.0" }, B = { index: 1, name: "NVIDIA GeForce RTX 5060 Ti", bus: "0000:0A:00.0" };
const both = "RTX 5090 + RTX 5060 Ti", noBus = [A, B].map(g => ({ ...g, bus: null }));
const names = (ids, engine = {}, more = {}) => bar.labels.gpuNames({ hardware_static: { gpus: [A, B] }, engine, models: [{ id: "other", basalt: { gpu_ids: [0] } }, { id: "m", basalt: { gpu_ids: ids } }], ...more }, "m");
for (const [ids, want] of [[[0], "RTX 5090"], [[1], "RTX 5060 Ti"], [[0, 1], both], [[1, 0], both], [undefined, both], [[], both], [[0, 7], both]]) {
  assert.equal(names(ids), want, `gpu_ids ${ids}`);
  assert.equal(names(ids, { model: "other", gpus: "0000:01:00.0" }), want, "another model's engine says nothing of this one");
}
assert.equal(names([0], { model: "m", gpus: "00000000:0a:00.0" }), "RTX 5060 Ti", "the engine's own PCI address decides");
assert.equal(names([0], { model: "m", gpus: "0000:0a:00.0,0000:01:00.0" }), both);
assert.equal(names([0], { model: "m", gpus: "0000:05:00.0" }), both, "a GPU that is not on the list");
assert.equal(names([1], { model: "m", gpus: "0000:01:00.0" }, { hardware_static: { gpus: noBus } }), "RTX 5060 Ti", "no addresses to compare");
assert.equal(names([0], { model: "m", gpus: "0000:01:00.0" }, { replicas: [{ gpu: 0 }, { gpu: 1 }] }), both, "a pool runs on every replica's GPU");

// Reused tokens do not count towards the 512-token minimum for best prefill.
{
  const labels = bar.labels;
  const read = { id: "r1", prompt_tokens: 1024, reused: 512, prompt_ms: 250, time: 1 };
  const short = { ...read, id: "r2", reused: 513, prompt_ms: 1 };
  const known = { id: "r3", tok_s: 3000 };
  assert.equal(labels.readOf(read), 512);
  assert.equal(labels.realRead(short), false);
  assert.equal(labels.readRate(read), 2048);
  assert.deepEqual({ ...labels.bestRead({}, [short, read]) }, { id: "r1", tok_s: 2048, read_tokens: 512, time: 1, recent: true });
  assert.equal(labels.bestRead({ prefill: known }, [short, read]), known);
  const state = { hardware_static: { gpus: [A, B] }, models: [{ id: "m", basalt: { gpu_ids: [1] } }] };
  assert.deepEqual(labels.modelGpus(state, "m"), [B]);
  assert.equal(labels.shortCpu("Chip(TM) 8-Core Processor"), "Chip");
  assert.equal(labels.shortGpu(A.name), "RTX 5090");
  assert.equal(labels.gpuNames(state, "m"), "RTX 5060 Ti");
}

// Exercise the exported card, including a late PNG callback after closing the dialog.
async function checkExport() {
  const { BTShare, lockTerrain } = page.share;
  const bg = Object.assign(canvas(), { clientWidth: 200, clientHeight: 90 });
  lockTerrain(bg);
  assert.deepEqual([bg.width, bg.height], [400, 180]);

  const png = [], listeners = {}, made = [], written = [];
  const download = { href: "#", setAttribute(k, v) { this[k] = v; }, removeAttribute(k) { this[k] = ""; } };
  let nodes, focus = 0;
  const button = { focus() { focus++; } };
  Object.assign(page, {
    innerWidth: 1280, innerHeight: 900, window: {}, navigator: {}, matchMedia: () => ({ matches: true }),
    setTimeout() {}, clearTimeout() {}, fetch: async () => ({ text: async () => "<svg/>" }), btoa, Image: class { async decode() {} },
    addEventListener(k, f) { listeners[k] = f; }, removeEventListener(k) { delete listeners[k]; },
    URL: { createObjectURL(b) { made.push(b); return "blob:" + b; }, revokeObjectURL() {} },
  });
  page.BTI18N.apply = () => {};
  Object.assign(page.document, {
    body: { append() {} }, fonts: { load: async () => {} }, activeElement: button, contains: el => el === button,
    addEventListener: page.addEventListener, removeEventListener: page.removeEventListener,
    createElement(tag) {
      if (tag === "canvas") return canvas();
      nodes = { ".shr": { focus() {}, style: {} }, "#sh-dl": { ...download }, "#sh-copy": {}, "#sh-close": {}, "#sh-style": {}, "#sh-note": {},
        "#sh-card": { ...canvas(), toBlob(cb, type) { assert.equal(type, "image/png"); png.push(cb); } } };
      return { addEventListener() {}, remove() {}, querySelector: s => nodes[s] };
    },
  });
  await BTShare.open({ model: "A / B", dec: 120, pre: 2048, gpu: "GPU", cpu: "CPU" });
  const first = nodes["#sh-card"];
  assert.deepEqual([first.width, first.height], [1200, 630]);
  for (const s of ["A / B", "120", "2,048", "GPU", "CPU"]) assert.ok(first.labels.includes(s), s);
  BTShare.close();
  assert.equal(focus, 1);
  assert.deepEqual(Object.keys(listeners), []);

  await BTShare.open({ model: "Bench / M", bench });
  const card = nodes["#sh-card"], dl = nodes["#sh-dl"];
  assert.deepEqual(card.labels.filter(s => /^\d/.test(s)).slice(0, 4), ["1.0", "2.0", "3.0", "4"]);
  png[1]("new"); png[0]("old");
  assert.deepEqual(made, ["new"]);
  assert.deepEqual([dl.download, dl.href], ["basalt-bench-m.png", "blob:new"]);
  await nodes["#sh-copy"].onclick();
  assert.equal(nodes["#sh-note"].textContent, "topbar.clipboardOff");
  page.ClipboardItem = page.window.ClipboardItem = class { constructor(data) { this.image = data["image/png"]; } };
  page.navigator.clipboard = { write: async items => written.push(items[0].image) };
  await nodes["#sh-copy"].onclick();
  assert.deepEqual(written, ["new"]);
  assert.equal(nodes["#sh-note"].textContent, "");
  listeners.keydown({ key: "Escape", stopPropagation() {} });
  assert.equal(focus, 2);
  assert.deepEqual(Object.keys(listeners), []);

  // A rejected font load still waits for the other fonts and renders the fallback card.
  let releaseFont, fontCalls = 0, rejected = null;
  const slowFont = new Promise(r => { releaseFont = r; });
  const prevLoad = page.document.fonts.load;
  page.document.fonts.load = () => (++fontCalls === 1 ? Promise.reject(new Error("font failed")) : slowFont);
  try {
    const opening = BTShare.open({ model: "Fallback / M", dec: 42, pre: 900, gpu: "GPU", cpu: "CPU" });
    opening.catch(err => { rejected = err; });
    await new Promise(r => setImmediate(r));
    assert.equal(rejected, null, "font rejection must not reject open()");
    const fallbackCard = nodes["#sh-card"];
    assert.deepEqual(fallbackCard.labels, [], "waits for remaining font loads before drawing");
    releaseFont();
    await opening;
    assert.equal(fontCalls, 7);
    assert.deepEqual([fallbackCard.width, fallbackCard.height], [1200, 630]);
    for (const s of ["Fallback / M", "42", "900", "GPU", "CPU"]) assert.ok(fallbackCard.labels.includes(s), s);
    assert.equal(typeof nodes["#sh-style"].onclick, "function");
    png[2]("fallback");
    assert.deepEqual(made, ["new", "fallback"]);
    assert.deepEqual([nodes["#sh-dl"].download, nodes["#sh-dl"].href], ["basalt-fallback-m.png", "blob:fallback"]);
    assert.equal(nodes["#sh-dl"]["aria-disabled"], "");
    BTShare.close();
    assert.equal(focus, 3);
    assert.deepEqual(Object.keys(listeners), []);
  } finally {
    page.document.fonts.load = prevLoad;
  }
}

// Control decode, PNG publication and timers independently of drawing.
async function checkStyle() {
  const timers = new Map(), images = [], pngs = [], revoked = [];
  let host, next = 0;
  function element() {
    const children = {};
    return { style: {}, href: "#", focus() {}, remove() {}, addEventListener() {},
      querySelector(s) { return children[s] ??= element(); },
      setAttribute(k, v) { this[k] = v; },
      removeAttribute(k) { this[k] = ""; }, toBlob(fn) { pngs.push(fn); } };
  }
  const ctx = {
    document: { fonts: { load() {} }, createElement: element, body: { append(h) { host = h; } },
      addEventListener() {}, removeEventListener() {} },
    window: {}, innerWidth: 1200, innerHeight: 900, performance, matchMedia: () => ({ matches: true }),
    BTI18N: { onChange() {}, apply() {} }, addEventListener() {}, removeEventListener() {},
    URL: { createObjectURL: b => "blob:" + b, revokeObjectURL: u => revoked.push(u) },
    Image: class { decode() { return new Promise((resolve, reject) => images.push({ resolve, reject })); } },
    setTimeout(f) { timers.set(++next, f); return next; }, clearTimeout(i) { timers.delete(i); },
  };
  vm.runInNewContext(fs.readFileSync(web("share.js"), "utf8") +
    "\nglobalThis.card = BTShare; drawBest = drawSalty = () => {};", ctx);
  await ctx.card.open({ model: "model" });
  const style = host.querySelector("#sh-style").onclick, link = host.querySelector("#sh-dl");
  assert.equal(link["aria-disabled"], "true");
  const failed = style();
  images.shift().reject(new Error("decode failed"));
  await failed;
  assert.equal(timers.size, 0);
  pngs.shift()("plain");
  const a = style(), b = style();
  images.forEach(img => img.resolve());
  await Promise.all([a, b]);
  assert.deepEqual([link.href, timers.size], ["", 1], "old download gone, exactly one loop");
  assert.equal(link["aria-disabled"], "true");
  assert.deepEqual(revoked, ["blob:plain"]);
  await style();
  assert.equal(timers.size, 0, "no movement on a plain card");
  pngs.pop()("new");
  pngs.shift()("late");
  assert.equal(link.href, "blob:new");
  assert.equal(link["aria-disabled"], "");
  await style();
  pngs.shift()(null);
  assert.deepEqual([link.href, link["aria-disabled"]], ["", "true"]);
  ctx.card.close();
  assert.deepEqual(revoked, ["blob:plain", "blob:new"]);
}
checkStyle().then(checkExport).catch(e => { console.error(e); process.exitCode = 1; });
