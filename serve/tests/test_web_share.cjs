"use strict";
/* The Share card's second look (share.js): the poses fit the sheet of pictures, and Salty is always drawn in whole pixels, unsmoothed. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => path.join(__dirname, "../web", f);
function canvas() {
  const calls = [], state = {}, ctx = new Proxy(state, { get: (s, k) => k === "drawImage" ? (img, ...a) => calls.push({ img, a, smooth: s.imageSmoothingEnabled }) : k === "measureText" ? t => ({ width: 8 * t.length })
    : k === "createLinearGradient" ? () => ({ addColorStop() {} }) : k in s ? s[k] : () => {} });
  return { width: 0, height: 0, calls, getContext: () => ctx };
}
const page = { document: { createElement: canvas }, Path2D: class {}, BTI18N: { onChange() {}, t: k => k } };
vm.runInNewContext(fs.readFileSync(web("share.js"), "utf8") + "\nglobalThis.share = { POSES, drawSalty, drawSaltyFrame, shareWidth };", page);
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
