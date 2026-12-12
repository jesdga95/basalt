"use strict";
/* The upgrade control (web/upgrade.js): what the bar draws from a snapshot, and what a click sends. The vm context stands in
   for the page: fetch, BTLock, BTI18N, BTBar and the timers, so no request leaves and no timer keeps the process alive. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webDir = path.join(__dirname, "../web");
const src = fs.readFileSync(path.join(webDir, "upgrade.js"), "utf8");

function dictionary() {
  const box = { window: {} };
  vm.runInNewContext(fs.readFileSync(path.join(webDir, "i18n-en.js"), "utf8"), box);
  return box.window.BASALT_LOCALES.en.strings;
}

function boot(options) {
  options = options || {};
  const calls = [];
  const timers = [];
  const reloads = [];
  const strings = dictionary();
  const ctx = {
    console,
    document: { readyState: "loading", addEventListener() {} },   // the page's DOMContentLoaded is not fired here
    setTimeout(fn, ms) { timers.push({ fn, ms }); return timers.length; },
    clearTimeout() {},
    location: { reload() { reloads.push(1); } },
    BTLock: { key: () => options.key || "" },
    BTBar: { refresh() {} },
    BTI18N: {
      t(key, params) {
        let s = strings[key] || key;
        if (params) for (const name of Object.keys(params)) s = s.split("{" + name + "}").join(String(params[name]));
        return s;
      },
    },
    fetch: async (url, opts) => {
      calls.push({ url, opts: opts || {} });
      if (options.respond) return options.respond(url, opts || {});
      return { status: 200, ok: true, json: async () => options.snapshot };
    },
  };
  ctx.window = ctx;
  vm.runInNewContext(src + ";globalThis.__BT = BTUpgrade;", ctx);
  return { up: ctx.__BT, calls, timers, reloads };
}

const IDLE = { state: "idle", available: true, latest: "v0.9.0", current: "v0.7.3", source_tree: false, total: 0, done: 0, error: null };

function snapshot(extra) { return Object.assign({}, IDLE, extra); }
function reply(body, status) {
  status = status || 200;
  return { status, ok: status >= 200 && status < 300, json: async () => body };
}

(async () => {
  // a newer release: the control names it, the first load carries the key, and the slow poll is armed
  {
    const env = boot({ snapshot: IDLE, key: "k1" });
    await env.up.load();
    assert.equal(env.calls.length, 1);
    assert.equal(env.calls[0].url, "api/upgrade");
    assert.equal(env.calls[0].opts.headers.Authorization, "Bearer k1");
    assert.equal(env.calls[0].opts.cache, "no-store");
    const html = env.up.button();
    assert.ok(html.includes("Update to v0.9.0"), html);
    assert.ok(html.includes("data-act=\"upgrade\""), html);
    assert.equal(env.timers.length, 1);
    assert.equal(env.timers[0].ms, 60000);
  }

  // nothing newer: no control; a source tree: no control either (the server refuses the swap)
  {
    const env = boot({ snapshot: snapshot({ available: false }) });
    await env.up.load();
    assert.equal(env.up.button(), "");
  }
  {
    const env = boot({ snapshot: snapshot({ source_tree: true }) });
    await env.up.load();
    assert.equal(env.up.button(), "");
  }

  // a download: the control is the progress and the click cancels it
  {
    const env = boot({ snapshot: snapshot({ state: "downloading", total: 1000, done: 500 }) });
    await env.up.load();
    const html = env.up.button();
    assert.ok(html.includes("Updating 50%"), html);
    assert.ok(html.includes("Cancel the download"), html);
    assert.equal(env.timers[env.timers.length - 1].ms, 400);
  }
  {
    const events = [];
    const env = boot({
      key: "k2",
      respond(url, opts) {
        events.push({ url, method: opts.method, body: opts.body, auth: (opts.headers || {}).Authorization });
        if (url === "api/upgrade") return reply(snapshot({ state: "downloading", total: 1000, done: 500 }));
        return reply(snapshot({ state: "idle", done: 0, total: 0 }));
      },
    });
    await env.up.load();
    await env.up.activate();
    const cancel = events.find(e => e.url === "api/upgrade/cancel");
    assert.ok(cancel, JSON.stringify(events));
    assert.equal(cancel.method, "POST");
    assert.equal(cancel.auth, "Bearer k2");
    assert.equal(env.up.snapshot().state, "idle");
  }

  // an idle click asks for the download and takes the snapshot it answers with
  {
    const events = [];
    const env = boot({
      snapshot: IDLE,
      respond(url, opts) {
        events.push({ url, method: opts.method });
        if (url === "api/upgrade/download") return reply(snapshot({ state: "downloading", total: 10, done: 0 }));
        return reply(IDLE);
      },
    });
    await env.up.load();
    await env.up.activate();
    const ask = events.find(e => e.url === "api/upgrade/download");
    assert.ok(ask, JSON.stringify(events));
    assert.equal(ask.method, "POST");
    assert.equal(env.up.snapshot().state, "downloading");
  }

  // a refused click: the control turns into the retry, titled with the server's reason
  {
    const env = boot({
      snapshot: IDLE,
      respond(url) {
        if (url === "api/upgrade/download") return reply({ error: { message: "this server runs from a source tree" } }, 409);
        return reply(IDLE);
      },
    });
    await env.up.load();
    await env.up.activate();
    const html = env.up.button();
    assert.ok(html.includes("Update failed, retry"), html);
    assert.ok(html.includes("this server runs from a source tree"), html);
  }

  // the swap is in place: the control says the server is restarting, and the page reloads once health answers
  {
    const healthy = [];
    const env = boot({
      readyState: "complete",
      respond(url) {
        if (url === "health") { healthy.push(1); return reply({ status: "ok" }); }
        return reply(snapshot({ state: "restarting" }));
      },
    });
    await env.up.load();
    const html = env.up.button();
    assert.ok(html.includes("Restarting the server"), html);
    const wait = env.timers[env.timers.length - 1];
    assert.equal(wait.ms, 1500);
    await wait.fn();
    assert.equal(healthy.length, 1);
    assert.equal(env.reloads.length, 1);
  }

  // a locked server (401): no snapshot, no control, and the check comes back later
  {
    const env = boot({ respond: () => reply({ error: { message: "unauthorized" } }, 401) });
    await env.up.load();
    assert.equal(env.up.snapshot(), null);
    assert.equal(env.up.button(), "");
    assert.equal(env.timers[env.timers.length - 1].ms, 60000);
  }

  console.log("Web upgrade control: passed");
})();