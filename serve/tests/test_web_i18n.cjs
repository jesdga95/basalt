"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webDir = path.join(__dirname, "../web");

// Each locale is its own dictionary file (i18n-<code>.js) in the BASALT_LOCALES shape.
const codes = fs.readdirSync(webDir)
  .map(f => /^i18n-([a-z]+)\.js$/.exec(f))
  .filter(Boolean)
  .map(m => m[1])
  .sort();
assert.deepEqual(codes, ["ar", "en", "es", "fr", "hu", "it", "ko", "ru", "tr", "zh"]);

const locales = {};
for (const code of codes) {
  const ctx = { window: {} };
  vm.runInNewContext(fs.readFileSync(path.join(webDir, `i18n-${code}.js`), "utf8"), ctx);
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

// Other locales have exactly the English keys, no empty values, and the same {placeholders} per key.
const placeholders = v => [...v.matchAll(/\{(\w+)\}/g)].map(m => m[1]).sort();
for (const code of ["ar", "es", "fr", "hu", "it", "ko", "ru", "tr", "zh"]) {
  const dict = locales[code];
  for (const part of ["strings", "states"]) {
    assert.deepEqual(Object.keys(dict[part]).sort(), Object.keys(en[part]).sort(), `${code}.${part} keys differ from en`);
  }
  for (const [key, value] of Object.entries(dict.strings)) {
    assert.equal(typeof value, "string", `${code}.${key} is not a string`);
    assert.ok(value.length > 0, `${code}.${key} is empty`);
    assert.ok(!value.includes("<"), `${code}.${key} contains markup: ${value}`);
    assert.equal(value, value.trim(), `${code}.${key} has leading/trailing space: ${JSON.stringify(value)}`);
    if (code !== "ru") assert.ok(!value.includes("—"), `${code}.${key} uses an em dash`);   // Russian typography uses the dash; zh avoids it too
    assert.deepEqual(placeholders(value), placeholders(en.strings[key]), `${code}.${key} placeholders differ from en`);
  }
  for (const [key, value] of Object.entries(dict.states)) assert.ok(value.length > 0, `${code}.states.${key} is empty`);
}

// The monitor names each speaker through roles.*: every role the APIs carry has a label in every dictionary,
// and the transcript renders it through them rather than printing the raw role.
const roleKeys = ["user", "assistant", "system", "developer", "tool", "prompt", "message", "messages"];
for (const code of codes) {
  for (const r of roleKeys) assert.ok(`roles.${r}` in locales[code].strings, `${code}: roles.${r} is missing`);
}
const monitorSrc = fs.readFileSync(path.join(webDir, "monitor.js"), "utf8");
assert.ok(/esc\(roleLabel\(role\)\)/.test(monitorSrc), "monitor.js must render the role through roleLabel");
for (const r of roleKeys) assert.ok(monitorSrc.includes(`roles.${r}`), `monitor.js does not map the ${r} role`);

// Every key the code and pages reference must exist in the dictionary.
const referenced = new Set();
for (const f of ["console-kit.js", "console-panes.js", "app.js", "monitor.js", "shell.js", "topbar.js", "share.js", "bench.js"]) {
  const src = fs.readFileSync(path.join(webDir, f), "utf8");
  for (const m of src.matchAll(/'([a-z][\w]*(?:\.[\w]+)+)'/g)) referenced.add(m[1]);
}
for (const f of ["index.html"]) {
  const src = fs.readFileSync(path.join(webDir, f), "utf8");
  for (const m of src.matchAll(/data-i18n(?:-[\w-]+)?="([\w.]+)"/g)) referenced.add(m[1]);
}
for (const key of referenced) {
  assert.ok(key in en.strings, `referenced key missing from en dictionary: ${key}`);
}

// The loader builds BTI18N from the dictionary the page loaded with a
// classic script tag, not document.write or a text-matching tree walker.
const loaderSrc = fs.readFileSync(path.join(webDir, "i18n.js"), "utf8");
assert.ok(!/document\.write\s*\(/.test(loaderSrc), "loader must not use document.write");
assert.ok(!/createTreeWalker\s*\(/.test(loaderSrc), "loader must not walk English text");

function loadLoader({ stored, language } = {}) {
  const textEl = {
    childNodes: [{ nodeType: 3 }], firstChild: { nodeType: 3 }, textContent: "old",
    getAttribute: () => "hero.decode", setAttribute() {},
  };
  const titleEl = {
    attrs: {},
    getAttribute: () => "static.main.pricingAndTotals",
    setAttribute(k, v) { this.attrs[k] = v; },
  };
  const ctx = { console, reloads: 0, saved: {} };
  ctx.window = ctx;
  ctx.location = { reload() { ctx.reloads++; } };
  ctx.localStorage = { getItem: k => (k === "basalt-lang" && stored) || null, setItem(k, v) { ctx.saved[k] = v; } };
  ctx.navigator = { language };
  ctx.document = {
    documentElement: {},
    getElementById: () => null,
    readyState: "complete",
    addEventListener() {},
    querySelectorAll(sel) {
      if (sel === "[data-i18n]") return [textEl];
      if (sel === "[data-i18n-title]") return [titleEl];
      return [];
    },
  };
  // the classic script tags, in page order
  for (const code of codes) vm.runInNewContext(fs.readFileSync(path.join(webDir, `i18n-${code}.js`), "utf8"), ctx);
  vm.runInNewContext(loaderSrc, ctx);
  ctx.textEl = textEl;
  ctx.titleEl = titleEl;
  return ctx;
}
const { BTI18N } = loadLoader({ language: "de-DE" });   // no dictionary for the browser language: English
assert.equal(BTI18N.lang, "en");
assert.equal(BTI18N.tag, "en-US");
assert.equal(BTI18N.t("hero.decode"), "Decode");
assert.equal(BTI18N.stateLabel("queued"), "Queued");
assert.equal(BTI18N.stateLabel("completed"), "Completed");   // completed and error are dictionary states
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

// both pages load every dictionary before the loader and carry the top bar
for (const f of ["index.html"]) {
  const src = fs.readFileSync(path.join(webDir, f), "utf8");
  const at = c => src.indexOf(`<script src="web/${c}.js"></script>`);
  assert.ok(at("i18n-en") >= 0 && at("i18n-ar") > at("i18n-en") && at("i18n-es") > at("i18n-ar") && at("i18n-fr") > at("i18n-es") && at("i18n-hu") > at("i18n-fr") && at("i18n-it") > at("i18n-hu") && at("i18n-ko") > at("i18n-it") && at("i18n-ru") > at("i18n-ko") && at("i18n-tr") > at("i18n-ru") && at("i18n-zh") > at("i18n-tr") && at("i18n") > at("i18n-zh"), `${f}: dictionary scripts must precede i18n.js`);
  assert.ok(src.includes('<header class="top" id="top">'), `${f}: the top bar (topbar.js fills it, language menu included) is missing`);
  assert.ok(!src.includes("<select"), `${f}: the language list is the "..." menu, not a native select`);
  assert.ok(src.indexOf('<script defer src="web/topbar.js"></script>') > at("i18n"), `${f}: topbar.js must follow the loader`);
}

// selection order: stored choice, else browser language with a dictionary, else English
for (const [opts, lang, tag] of [
  [{ stored: "es", language: "en-US" }, "es", "es-ES"],
  [{ stored: "ar", language: "en-US" }, "ar", "ar-u-nu-latn"],
  [{ language: "ar-SA" }, "ar", "ar-u-nu-latn"],
  [{ language: "ar" }, "ar", "ar-u-nu-latn"],
  [{ stored: "fr", language: "en-US" }, "fr", "fr-FR"],
  [{ stored: "hu", language: "en-US" }, "hu", "hu-HU"],
  [{ language: "hu-HU" }, "hu", "hu-HU"],
  [{ stored: "it", language: "en-US" }, "it", "it-IT"],
  [{ stored: "ko", language: "en-US" }, "ko", "ko-KR"],
  [{ stored: "ru", language: "en-US" }, "ru", "ru-RU"],
  [{ stored: "zh", language: "en-US" }, "zh", "zh-CN"],
  [{ stored: "tr", language: "en-US" }, "tr", "tr-TR"],
  [{ language: "tr-TR" }, "tr", "tr-TR"],
  [{ language: "tr" }, "tr", "tr-TR"],
  [{ language: "zh-CN" }, "zh", "zh-CN"],
  [{ language: "zh" }, "zh", "zh-CN"],
  [{ stored: "en", language: "es-ES" }, "en", "en-US"],
  [{ language: "es-MX" }, "es", "es-ES"],
  [{ language: "es" }, "es", "es-ES"],
  [{ language: "fr-FR" }, "fr", "fr-FR"],
  [{ language: "fr-CA" }, "fr", "fr-FR"],
  [{ language: "fr" }, "fr", "fr-FR"],
  [{ language: "it-IT" }, "it", "it-IT"],
  [{ language: "it-CH" }, "it", "it-IT"],
  [{ language: "it" }, "it", "it-IT"],
  [{ language: "ko-KR" }, "ko", "ko-KR"],
  [{ language: "ko" }, "ko", "ko-KR"],
  [{ language: "ru-RU" }, "ru", "ru-RU"],
  [{ language: "ru" }, "ru", "ru-RU"],
  [{ language: "en-GB" }, "en", "en-US"],
  [{ language: "de-DE" }, "en", "en-US"],
  [{ stored: "xx", language: "es-MX" }, "es", "es-ES"],
  [{}, "en", "en-US"],
]) {
  const picked = loadLoader(opts);
  assert.equal(picked.BTI18N.lang, lang, JSON.stringify(opts));
  assert.equal(picked.BTI18N.tag, tag, JSON.stringify(opts));
  assert.equal(picked.document.documentElement.lang, lang);
  assert.equal(picked.document.documentElement.dir, lang === "ar" ? "rtl" : "ltr", `dir for ${lang}`);
}
const spanish = loadLoader({ language: "es-MX" });
assert.equal(spanish.BTI18N.t("totals.tip", { generating: "G", reading: "R", reused: "U", prompt: "P", since: "S" }),
  "Desde S: P tokens de prompt (U reusados), R leyendo, G generando");
assert.equal(spanish.BTI18N.stateLabel("queued"), "En cola");
assert.equal(spanish.titleEl.attrs.title, "Precios y totales");
const russian = loadLoader({ language: "ru-RU" });
assert.equal(russian.BTI18N.t("totals.tip", { generating: "G", reading: "R", reused: "U", prompt: "P", since: "S" }),
  "С S: P промпт-токенов (U из кеша), R чтение, G генерация");
assert.equal(russian.BTI18N.stateLabel("queued"), "Очередь");
assert.equal(russian.titleEl.attrs.title, "Цены и итоги");
const chinese = loadLoader({ language: "zh-CN" });
assert.equal(chinese.BTI18N.t("totals.tip", { generating: "G", reading: "R", reused: "U", prompt: "P", since: "S" }),
  "自 S 起：P 提示词 token（U 复用），读取 R，生成 G");
assert.equal(chinese.BTI18N.stateLabel("queued"), "排队");
assert.equal(chinese.titleEl.attrs.title, "定价与总计");
const italian = loadLoader({ language: "it-IT" });
assert.equal(italian.BTI18N.t("totals.tip", { generating: "G", reading: "R", reused: "U", prompt: "P", since: "S" }),
  "Dal S: P token di prompt (U riutilizzati), R in lettura, G in generazione");
assert.equal(italian.BTI18N.stateLabel("queued"), "In coda");
assert.equal(italian.titleEl.attrs.title, "Prezzi e totali");
const turkish = loadLoader({ language: "tr-TR" });
assert.equal(turkish.BTI18N.t("totals.tip", { generating: "G", reading: "R", reused: "U", prompt: "P", since: "S" }),
  "S tarihinden beri: P prompt token (U yeniden kullanıldı), R okuma, G üretim");
assert.equal(turkish.BTI18N.stateLabel("queued"), "Kuyrukta");
assert.equal(turkish.titleEl.attrs.title, "Fiyatlandırma ve toplamlar");
assert.equal(turkish.BTI18N.t("roles.user"), "Kullanıcı");
assert.equal(turkish.BTI18N.t("roles.assistant"), "Asistan");
const korean = loadLoader({ language: "ko-KR" });
assert.equal(korean.BTI18N.t("totals.tip", { generating: "G", reading: "R", reused: "U", prompt: "P", since: "S" }),
  "S부터: 프롬프트 P 토큰 (캐시 재사용 U), 읽기 R, 생성 G");
assert.equal(korean.BTI18N.stateLabel("queued"), "대기 중");
assert.equal(korean.titleEl.attrs.title, "가격 및 누계");
assert.equal(korean.BTI18N.t("roles.user"), "사용자");
assert.equal(korean.BTI18N.t("roles.assistant"), "어시스턴트");
const arabic = loadLoader({ language: "ar-SA" });
assert.equal(arabic.BTI18N.t("totals.tip", { generating: "G", reading: "R", reused: "U", prompt: "P", since: "S" }),
  "منذ S: P توكن برومبت (U منها من الكاش)، R قراءة، G توليد");
assert.equal(arabic.BTI18N.stateLabel("queued"), "في الانتظار");
assert.equal(arabic.titleEl.attrs.title, "الأسعار والإجماليات");
assert.equal(arabic.BTI18N.t("roles.user"), "المستخدم");
assert.equal(arabic.BTI18N.num(1234567), "1,234,567");   // Latin digits, so figures read the same as the English console
const french = loadLoader({ language: "fr-FR" });
assert.equal(french.BTI18N.t("totals.tip", { generating: "G", reading: "R", reused: "U", prompt: "P", since: "S" }),
  "Depuis S : P tokens de prompt (U réutilisés), R de lecture, G de génération");
assert.equal(french.BTI18N.stateLabel("queued"), "En attente");
assert.equal(french.titleEl.attrs.title, "Tarifs et totaux");
assert.equal(french.BTI18N.t("roles.user"), "Utilisateur");
assert.equal(french.BTI18N.t("roles.assistant"), "Assistant");

console.log("Web i18n dictionaries and loader: passed");

// Visible static text in the pages carries a data-i18n key (its own element), apart from the id and path text the scripts fill in.
for (const f of ["index.html"]) {
  const src = fs.readFileSync(path.join(webDir, f), "utf8").replace(/<(script|style|head)[\s\S]*?<\/\1>/g, "");
  for (const m of src.matchAll(/<(\w+)([^>]*)>([^<]*[A-Za-z][^<]*)</g)) {
    const text = m[3].trim();
    if (!text || m[2].includes("data-i18n=") || /^(Basalt|j|k|c|[1-4])$/.test(text) || ["option", "b", "em"].includes(m[1])) continue;
    assert.fail(`${f}: static text without data-i18n: <${m[1]}> ${text}`);
  }
}

// Switching language happens in place: no reload, the stored choice, <html lang>, the data-i18n markup and one signal to subscribers.
{
  const ctx = loadLoader({ language: "en-US" });
  const seen = [];
  const off = ctx.BTI18N.onChange(code => seen.push([code, ctx.BTI18N.t("totals.pricingAndTotals"), ctx.BTI18N.tag]));
  ctx.BTI18N.setLang("es");
  assert.equal(ctx.reloads, 0, "setLang must not reload the page");
  assert.equal(ctx.saved["basalt-lang"], "es");
  assert.equal(ctx.BTI18N.lang, "es");
  assert.equal(ctx.BTI18N.tag, "es-ES");
  assert.equal(ctx.document.documentElement.lang, "es");
  assert.equal(ctx.BTI18N.t("totals.pricingAndTotals"), "Precios y totales");
  assert.equal(ctx.BTI18N.stateLabel("queued"), "En cola");
  assert.equal(ctx.BTI18N.num(1234567), "1.234.567");   // number formatting follows the locale
  assert.equal(ctx.titleEl.attrs.title, "Precios y totales", "data-i18n attributes are re-applied");
  // subscribers run after the dictionary, <html lang> and the markup are switched, once per switch
  assert.deepEqual(seen, [["es", "Precios y totales", "es-ES"]]);
  ctx.BTI18N.setLang("es");                  // the same language: nothing to do
  ctx.BTI18N.setLang("xx");                  // no such dictionary: ignored
  assert.equal(seen.length, 1);
  assert.equal(ctx.BTI18N.lang, "es");
  ctx.BTI18N.setLang("ru");
  assert.equal(seen.length, 2);
  assert.equal(ctx.BTI18N.stateLabel("queued"), "Очередь");
  ctx.BTI18N.setLang("it");
  assert.equal(seen.length, 3);
  assert.equal(ctx.BTI18N.lang, "it");
  assert.equal(ctx.BTI18N.tag, "it-IT");
  assert.equal(ctx.BTI18N.stateLabel("queued"), "In coda");
  assert.equal(ctx.BTI18N.num(1234567), "1.234.567");
  off();
  ctx.BTI18N.setLang("zh");
  assert.equal(seen.length, 3, "an unsubscribed listener is not called");
  assert.equal(ctx.reloads, 0);
  // a subscriber that throws does not stop the others
  let reached = false;
  ctx.BTI18N.onChange(() => { throw new Error("boom"); });
  ctx.BTI18N.onChange(() => { reached = true; });
  const real = console.error; console.error = () => {};
  ctx.BTI18N.setLang("en");
  console.error = real;
  assert.ok(reached);
}

// A right-to-left language switches <html dir> in place, and a left-to-right one switches it back.
{
  const ctx = loadLoader({ language: "en-US" });
  assert.equal(ctx.document.documentElement.dir, "ltr");
  ctx.BTI18N.setLang("ar");
  assert.equal(ctx.document.documentElement.dir, "rtl");
  assert.equal(ctx.document.documentElement.lang, "ar");
  assert.equal(ctx.BTI18N.stateLabel("queued"), "في الانتظار");
  ctx.BTI18N.setLang("ko");
  assert.equal(ctx.document.documentElement.dir, "ltr");
  ctx.BTI18N.setLang("ar");
  ctx.BTI18N.setLang("hu");
  assert.equal(ctx.document.documentElement.dir, "ltr");
  assert.equal(ctx.document.documentElement.lang, "hu");
  assert.equal(ctx.BTI18N.t("roles.user"), "Felhasználó");
  assert.equal(ctx.BTI18N.t("roles.assistant"), "Asszisztens");
  assert.equal(ctx.reloads, 0);
}

// A module that draws from its own state redraws in the new language on the signal: the top bar, over the real loader.
{
  const ctx = loadLoader({ language: "en-US" });
  const bar = { innerHTML: "", addEventListener(type, fn) { this[type] = fn; }, contains: () => false, querySelector: () => null };
  ctx.document.addEventListener = () => {};
  ctx.document.activeElement = null;
  ctx.CSS = { escape: x => x };
  ctx.BTLock = { key: () => "" };
  vm.runInNewContext(fs.readFileSync(path.join(webDir, "topbar.js"), "utf8") + "\nglobalThis.BTBar = BTBar;", ctx);
  ctx.BTBar.init(bar, "console");
  ctx.BTBar.update({ live: { state: "idle", slots: {} }, engine: {}, models: [] });
  assert.ok(bar.innerHTML.includes(">Console<") && bar.innerHTML.includes(">Requests<"), bar.innerHTML);
  assert.ok(!bar.innerHTML.includes('class="ver'));
  // the build tag: from the state's build, idle with no engine facts; the version, the commit beside it for the hover
  ctx.BTBar.update({ live: { state: "idle", slots: {} }, engine: {}, models: [], build: { version: "0.8.0", commit: "4503d9a78a" } });
  assert.ok(bar.innerHTML.includes('aria-label="v0.8.0 (4503d9a78a), Copy version and commit"'), bar.innerHTML);
  assert.ok(bar.innerHTML.includes('>v0.8.0<span class="vtip" aria-hidden="true">4503d9a78a</span></button>'), bar.innerHTML);
  ctx.BTBar.update({ live: { state: "starting" }, engine: {}, models: [], build: { version: "0.8.0", commit: null } });
  assert.ok(bar.innerHTML.includes('>v0.8.0</button>'), bar.innerHTML);   // no commit: no tip
  ctx.BTBar.update({ live: { state: "idle", slots: {} }, engine: { version: "0.8.0" }, models: [], build: null });
  assert.ok(!bar.innerHTML.includes('class="ver'), "the engine's facts are not the build");

  // The menu shows and copies the client API URL, even when the console has its own port.
  let copied;
  ctx.URL = URL;
  ctx.BTBuddy = { hidden: () => false };
  ctx.isSecureContext = true;
  ctx.navigator.clipboard = { writeText(text) { copied = text; } };
  ctx.setTimeout = ctx.clearTimeout = () => {};
  const click = dataset => bar.click({ target: { closest: () => ({ dataset, getAttribute: () => null }) } });
  ctx.location = new URL("http://127.0.0.1:8091/");
  ctx.BT_API_ORIGIN = "http://127.0.0.1:8090/";
  click({ dd: "more" });
  assert.ok(bar.innerHTML.includes('aria-label="Copy API base URL"'));
  click({ act: "copy" });
  assert.equal(copied, "http://127.0.0.1:8090/v1");
  assert.ok(bar.innerHTML.includes(`>${copied}</span>`));
  delete ctx.BT_API_ORIGIN;
  ctx.location = new URL("https://example.org/proxy/api-monitor/?id=7#log");
  ctx.BTBar.setPage("requests");
  click({ act: "copy" });
  assert.equal(copied, "https://example.org/proxy/v1");
  assert.ok(bar.innerHTML.includes(`>${copied}</span>`));

  ctx.BTI18N.setLang("es");
  assert.ok(!bar.innerHTML.includes(">Console<"), "the bar redrew on the language signal");
  assert.ok(bar.innerHTML.includes(`>${ctx.BTI18N.t("topbar.console")}<`) && bar.innerHTML.includes(`aria-label="${ctx.BTI18N.t("topbar.menu")}"`), bar.innerHTML);
  assert.notEqual(ctx.BTI18N.t("topbar.console"), "Console");
  assert.equal(ctx.reloads, 0);
}

// Lock screen: submitting the key works initially and after an in-place language switch (no keep-parameter shadowing).
{
  const ctx = loadLoader({ language: "en-US" });
  const sess = {};
  const els = {
    "#key": { value: "", type: "password", focus() {} },
    "#lk-eye": { innerHTML: "", title: "", setAttribute() {} },
    ".inp": { classList: { remove() {}, toggle() {} } },
    ".note": { textContent: "" },
    "form": { onsubmit: null },
    "canvas": {},
  };
  const lockHost = {
    hidden: true, innerHTML: "",
    contains: () => true, replaceChildren() {},
    querySelector: sel => els[sel] || null,
  };
  ctx.sessionStorage = { getItem: k => sess[k] || null, setItem(k, v) { sess[k] = v; } };
  ctx.location.host = "localhost:8080";
  ctx.lockTerrain = () => {};
  ctx.addEventListener = () => {};
  ctx.document.body = { classList: { add() {}, remove() {} } };
  ctx.document.getElementById = id => (id === "lock" ? lockHost : null);
  ctx.document.activeElement = els["#key"];
  vm.runInNewContext(fs.readFileSync(path.join(webDir, "lock.js"), "utf8") + "\nglobalThis.BTLock = BTLock;", ctx);
  const got = [];
  ctx.BTLock.init(k => got.push(k));
  ctx.BTLock.show(false);
  assert.ok(lockHost.innerHTML.includes(`>${ctx.BTI18N.t("lock.connect")}<`));
  els["#key"].value = "  secret-1  ";
  els.form.onsubmit({ preventDefault() {} });
  assert.deepEqual(got, ["secret-1"]);
  assert.equal(ctx.BTLock.key(), "secret-1");
  assert.equal(sess["basalt.key"], "secret-1");

  els["#key"].value = "secret-2";
  ctx.BTI18N.setLang("es");
  assert.ok(lockHost.innerHTML.includes(`>${ctx.BTI18N.t("lock.connect")}<`));
  assert.equal(els["#key"].value, "secret-2");
  els.form.onsubmit({ preventDefault() {} });
  assert.deepEqual(got, ["secret-1", "secret-2"]);
  assert.equal(ctx.BTLock.key(), "secret-2");
  assert.equal(sess["basalt.key"], "secret-2");
}

// No module reloads the page to change language, and every module that draws strings subscribes.
for (const f of fs.readdirSync(webDir).filter(f => f.endsWith(".js") && f !== "marked.js")) {
  const src = fs.readFileSync(path.join(webDir, f), "utf8").replace(/\/\*[\s\S]*?\*\//g, "");
  assert.ok(!/location\.reload/.test(src), `${f} reloads the page`);
}
for (const f of ["app.js", "monitor.js", "topbar.js", "chat.js", "bench.js", "share.js", "lock.js", "shell.js"]) {
  assert.ok(/BTI18N\.onChange\(/.test(fs.readFileSync(path.join(webDir, f), "utf8")), `${f} does not subscribe to the language signal`);
}
console.log("Web i18n in-place switch: passed");
