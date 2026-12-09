"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webDir = path.join(__dirname, "../web");

// English is the only locale in this change; other languages follow as
// their own dictionary files (same BASALT_LOCALES shape) in later PRs.
const codes = fs.readdirSync(webDir)
  .map(f => /^i18n-([a-z]+)\.js$/.exec(f))
  .filter(Boolean)
  .map(m => m[1])
  .sort();
assert.deepEqual(codes, ["en"]);

const locales = {};
{
  const ctx = { window: {} };
  vm.runInNewContext(fs.readFileSync(path.join(webDir, "i18n-en.js"), "utf8"), ctx);
  Object.assign(locales, ctx.window.BASALT_LOCALES);
}
const en = locales.en;
assert.ok(Object.keys(en.strings).length > 200, `en dictionary too small: ${Object.keys(en.strings).length} keys`);
for (const [key, value] of Object.entries(en.strings)) {
  assert.equal(typeof value, "string", `en.${key} is not a string`);
  assert.ok(value.length > 0, `en.${key} is empty`);
  assert.ok(!value.includes("<"), `en.${key} contains markup: ${value}`);
  assert.equal(value, value.trim(), `en.${key} has leading/trailing space (fragment?): ${JSON.stringify(value)}`);
  assert.ok(!value.includes("—"), `en.${key} uses an em dash`);
}

// Every key the code and pages reference must exist in the dictionary.
const referenced = new Set();
for (const f of ["app.js", "monitor.js"]) {
  const src = fs.readFileSync(path.join(webDir, f), "utf8");
  for (const m of src.matchAll(/'([a-z][\w]*(?:\.[\w]+)+)'/g)) referenced.add(m[1]);
}
for (const f of ["index.html", "monitor.html"]) {
  const src = fs.readFileSync(path.join(webDir, f), "utf8");
  for (const m of src.matchAll(/data-i18n(?:-[\w-]+)?="([\w.]+)"/g)) referenced.add(m[1]);
}
for (const key of referenced) {
  assert.ok(key in en.strings, `referenced key missing from en dictionary: ${key}`);
}

// The loader builds BTI18N from the dictionary the page loaded with a
// classic script tag: no document.write, no text-matching tree walker.
const loaderSrc = fs.readFileSync(path.join(webDir, "i18n.js"), "utf8");
assert.ok(!/document\.write\s*\(/.test(loaderSrc), "loader must not use document.write");
assert.ok(!/createTreeWalker\s*\(/.test(loaderSrc), "loader must not walk English text");

function loadLoader() {
  const textEl = {
    childNodes: [{ nodeType: 3 }], firstChild: { nodeType: 3 }, textContent: "old",
    getAttribute: () => "hero.decode", setAttribute() {},
  };
  const titleEl = {
    attrs: {},
    getAttribute: () => "static.main.pricingAndTotals",
    setAttribute(k, v) { this.attrs[k] = v; },
  };
  const ctx = { console };
  ctx.window = ctx;
  ctx.document = {
    documentElement: {},
    readyState: "complete",
    addEventListener() {},
    querySelectorAll(sel) {
      if (sel === "[data-i18n]") return [textEl];
      if (sel === "[data-i18n-title]") return [titleEl];
      return [];
    },
  };
  // the classic script tags, in page order
  vm.runInNewContext(fs.readFileSync(path.join(webDir, "i18n-en.js"), "utf8"), ctx);
  vm.runInNewContext(loaderSrc, ctx);
  ctx.textEl = textEl;
  ctx.titleEl = titleEl;
  return ctx;
}
const { BTI18N } = loadLoader();
assert.equal(BTI18N.lang, "en");
assert.equal(BTI18N.tag, "en-US");
assert.equal(BTI18N.t("hero.decode"), "Decode");
assert.equal(BTI18N.stateLabel("queued"), "Queued");
assert.equal(BTI18N.stateLabel("completed"), "Completed");   // capitalised fallback, as before
assert.equal(BTI18N.num(1606), "1,606");
// whole sentences with named placeholders, values in any order
assert.equal(
  BTI18N.t("totals.tip", { generating: "G", reading: "R", reused: "U", prompt: "P", since: "S" }),
  "Since S: P prompt tokens (U reused), R reading, G generating");
assert.equal(BTI18N.t("ui.seconds", { n: 5 }), "5 s");
assert.equal(BTI18N.t("no.such.key"), "no.such.key");

// static labels: data-i18n text and data-i18n-title attribute were applied on load
const ctx2 = loadLoader();
assert.equal(ctx2.textEl.textContent, "Decode");
assert.equal(ctx2.titleEl.attrs.title, "Pricing and totals");

console.log("Web i18n dictionaries and loader: passed");
