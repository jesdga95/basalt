"use strict";
/* The shell: the URL-to-view map, a view's start and stop on every switch, nav clicks, Back/Forward, title, focus and the nav marking. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");

function boot(url) {
  const log = [], listeners = {}, els = {};
  const mkEl = id => ({ id, hidden: /^(view|foot)-(requests|models)$/.test(id), focused: 0, focus() { this.focused++; log.push("focus " + id); } });
  const loc = { href: "", pathname: "" };
  const setUrl = u => { const x = new URL(u, "http://h/"); loc.href = x.href; loc.pathname = x.pathname; };
  setUrl(url);
  const doc = {
    title: "", getElementById: id => els[id] || (els[id] = mkEl(id)),
    addEventListener: (t, f) => { listeners[t] = f; },
  };
  const count = () => ({ console: { start: 0, stop: 0 }, models: { start: 0, stop: 0 }, requests: { start: 0, stop: 0 } });
  const n = count();
  const view = name => ({ start() { n[name].start++; log.push("start " + name); }, stop() { n[name].stop++; log.push("stop " + name); } });
  const ctx = {
    document: doc, location: loc, console,
    history: { pushState(_s, _t, href) { setUrl(href); log.push("push " + loc.pathname); } },
    window: { addEventListener: (t, f) => { listeners[t] = f; } },
    BTViews: { console: view("console"), models: view("models"), requests: view("requests") },
    BTI18N: { t: k => ({ "static.monitor.basaltRequests": "Basalt requests", "models.title": "Models" })[k] ?? k, onChange(fn) { ctx.onLang = fn; } },
    BTBar: { page: null, init(_el, p) { this.page = p; log.push("bar " + p); }, setPage(p) { this.page = p; }, follow(cb) { ctx.onState = cb; return () => log.push("reconnect"); } },
    BTLock: { init(cb) { ctx.onKey = cb; } },
  };
  vm.runInNewContext(web("shell.js") + "\nglobalThis.BTShell = BTShell;", ctx);
  const click = (name, mods = {}) => {
    const a = { dataset: { view: name }, href: new URL({ console: "./", models: "model-catalog", requests: "api-monitor" }[name], loc.href).href };
    const e = { defaultPrevented: false, button: 0, target: { closest: () => a }, preventDefault() { this.defaultPrevented = true; }, ...mods };
    listeners.click(e);
    return e;
  };
  return { ctx, log, n, els, doc, loc, listeners, click, setUrl };
}

// the URL to view map: both pages, the trailing slash, anything else is the Console
const { BTShell } = boot("/").ctx;
for (const [p, v] of [["/", "console"], ["/api-monitor", "requests"], ["/api-monitor/", "requests"], ["/proxy/api-monitor", "requests"], ["/model-catalog", "models"], ["/model-catalog/", "models"], ["/proxy/model-catalog", "models"], ["/model-catalog-x", "console"], ["/api/model-catalog", "console"], ["/other", "console"], ["/api-monitor-x", "console"]])
  assert.equal(BTShell.viewOf(p), v, p);

// a cold load of each URL starts exactly its view and hides the other
for (const [url, shown] of [["/", "console"], ["/model-catalog", "models"], ["/api-monitor", "requests"]]) {
  const t = boot(url);
  const others = ["console", "models", "requests"].filter(n => n !== shown);
  assert.equal(t.n[shown].start, 1);
  for (const hidden of others) assert.equal(t.n[hidden].start, 0);
  assert.equal(t.els["view-" + shown].hidden, false); assert.equal(t.els["foot-" + shown].hidden, false);
  for (const hidden of others) {
    assert.equal(t.els["view-" + hidden].hidden, true); assert.equal(t.els["foot-" + hidden].hidden, true);
  }
  assert.equal(t.ctx.BTBar.page, shown);
  assert.equal(t.doc.title, shown === "console" ? "Basalt" : shown === "models" ? "Basalt Models" : "Basalt requests");
  assert.equal(t.els["view-" + shown].focused, 0, "a cold load leaves focus alone");
}

// Console -> Requests -> Console by nav clicks: no reload, one start per show, one stop per hide, focus on the view
{
  const t = boot("/");
  const e = t.click("requests");
  assert.ok(e.defaultPrevented);
  assert.equal(t.loc.pathname, "/api-monitor");
  assert.deepEqual([t.n.console.stop, t.n.requests.start, t.n.requests.stop], [1, 1, 0]);
  assert.equal(t.doc.title, "Basalt requests");
  assert.equal(t.ctx.BTBar.page, "requests");
  assert.equal(t.els["view-requests"].focused, 1);
  assert.equal(t.els["view-console"].hidden, true); assert.equal(t.els["view-requests"].hidden, false);
  t.click("console");
  assert.equal(t.loc.pathname, "/");
  assert.deepEqual([t.n.console.start, t.n.console.stop, t.n.requests.start, t.n.requests.stop], [2, 1, 1, 1]);
  assert.equal(t.doc.title, "Basalt");
  assert.equal(t.els["view-console"].focused, 1);
  // a click on the current view's own link neither pushes nor restarts
  const pushes = t.log.filter(x => x.startsWith("push")).length;
  t.click("console");
  assert.equal(t.log.filter(x => x.startsWith("push")).length, pushes);
  assert.deepEqual([t.n.console.start, t.n.console.stop], [2, 1]);

  // Back and Forward: popstate follows the URL
  t.setUrl("/api-monitor"); t.listeners.popstate();
  assert.deepEqual([t.n.requests.start, t.n.console.stop], [2, 2]);
  assert.equal(t.doc.title, "Basalt requests");
  t.listeners.popstate();                                  // the same URL again: nothing changes
  assert.equal(t.n.requests.start, 2);
  t.setUrl("/"); t.listeners.popstate();
  assert.deepEqual([t.n.console.start, t.n.requests.stop], [3, 2]);

  // at every moment at most one view is running
  for (const name of ["console", "models", "requests"]) assert.ok(t.n[name].start - t.n[name].stop <= 1);
  assert.equal(["console", "models", "requests"].reduce((sum, name) => sum + t.n[name].start - t.n[name].stop, 0), 1);
}

// the Models view is a third page on the same shell: its own URL, title, focus and one start per show
{
  const t = boot("/");
  const e = t.click("models");
  assert.ok(e.defaultPrevented);
  assert.equal(t.loc.pathname, "/model-catalog");
  assert.deepEqual([t.n.console.stop, t.n.models.start, t.n.models.stop], [1, 1, 0]);
  assert.equal(t.doc.title, "Basalt Models");
  assert.equal(t.ctx.BTBar.page, "models");
  assert.equal(t.els["view-models"].focused, 1);
  assert.equal(t.els["view-console"].hidden, true); assert.equal(t.els["view-models"].hidden, false);
  t.setUrl("/api-monitor"); t.listeners.popstate();
  assert.deepEqual([t.n.requests.start, t.n.models.stop], [1, 1]);
  t.setUrl("/model-catalog"); t.listeners.popstate();
  assert.equal(t.n.models.start, 2);
  assert.equal(t.n.requests.stop, 1);
}

// modified clicks and other buttons are left to the browser
{
  const t = boot("/");
  for (const mods of [{ ctrlKey: true }, { metaKey: true }, { shiftKey: true }, { altKey: true }, { button: 1 }]) {
    const e = t.click("requests", mods);
    assert.ok(!e.defaultPrevented, JSON.stringify(mods));
  }
  assert.equal(t.n.requests.start, 0); assert.equal(t.loc.pathname, "/");
}

// the state stream is the shell's: it reaches only the view on screen; a key reconnects it and wakes the view
{
  const t = boot("/");
  const seen = [];
  t.ctx.BTViews.console.state = d => seen.push(d);
  t.ctx.BTViews.console.unlocked = () => seen.push("unlocked");
  t.ctx.onState({ a: 1 }); t.ctx.onState(null);
  t.ctx.onKey("k");
  assert.deepEqual(JSON.parse(JSON.stringify(seen)), [{ a: 1 }, null, "unlocked"]);
  assert.ok(t.log.includes("reconnect"));
  t.click("requests");
  t.ctx.onState({ a: 2 });                                  // the Requests view has no state(): nothing throws
  assert.equal(seen.length, 3);
}

// both real views register with the calls the shell makes
for (const [file, name] of [["app.js", "console"], ["models.js", "models"], ["monitor.js", "requests"]]) {
  const src = web(file);
  assert.ok(src.includes(`(globalThis.BTViews ??= {}).${name} = (() => {`), `${file} registers as ${name}`);
  assert.ok(/\r?\nreturn \{ start, stop[^}]*\};\r?\n\}\)\(\);\s*$/.test(src), `${file} returns start and stop`);
}
// the shell page serves both views, each with its footer, the top bar and the shell script last
{
  const html = web("index.html");
  for (const id of ["view-console", "foot-console", "view-models", "foot-models", "view-requests", "foot-requests"]) assert.ok(html.includes(`id="${id}"`), id);
  assert.ok(html.indexOf("web/shell.js") > html.indexOf("web/models.js") && html.indexOf("web/models.js") > html.indexOf("web/monitor.js") && html.indexOf("web/monitor.js") > html.indexOf("web/app.js"));
  const ids = [...html.matchAll(/ id="([^"]+)"/g)].map(m => m[1]);
  assert.deepEqual(ids.filter((x, i) => ids.indexOf(x) !== i), [], "element ids are unique across both views");
  const bar = web("topbar.js");
  assert.ok(bar.indexOf('data-act="config"') > 0 && bar.indexOf('data-act="config"') < bar.indexOf('menu("more"'), "the cogwheel stands before the menu");
  assert.ok(!/morePop[^]*?data-act="config"[^]*?function sharePop/.test(bar), "and the menu has no entry of its own for the config");
  assert.ok(bar.includes('data-view="console"') && bar.includes('data-view="models"') && bar.includes('data-view="requests"'));
}
// a language switch re-titles the page in place
{
  const b = boot("/api-monitor");
  b.ctx.BTI18N.t = k => (k === "static.monitor.basaltRequests" ? "Solicitudes de Basalt" : k);
  b.ctx.onLang("es");
  assert.equal(b.doc.title, "Solicitudes de Basalt");
  const m = boot("/model-catalog");
  m.ctx.BTI18N.t = k => (k === "models.title" ? "Modelos" : k);
  m.ctx.onLang("es");
  assert.equal(m.doc.title, "Basalt Modelos");
}

// A direct view switch leaves the URL alone. Navigation updates it even within the same view.
{
  const t = boot("/proxy/"), shell = t.ctx.BTShell;
  assert.equal(shell.current(), "console");
  shell.show("requests", false);
  assert.equal(t.loc.pathname, "/proxy/");
  assert.equal(shell.current(), "requests");
  shell.go("requests", "http://h/proxy/api-monitor");
  assert.equal(t.loc.pathname, "/proxy/api-monitor");
  assert.equal(t.n.requests.start, 1);
}

console.log("Web shell: passed");
