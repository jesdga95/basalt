"use strict";
/* The shell: one page, two views. "/" is the Console and "/api-monitor" is Requests; the server sends this page for both, and a click on
   the top bar's nav (history.pushState) or Back/Forward (popstate) switches the view without a reload, so the top bar, the chat drawer
   (a reply mid-stream included), Share, Bench and the lock screen are made once and keep their state.
   A view (app.js, monitor.js) registers as BTViews[name] = { start, stop, state?, unlocked? }. start() runs when it is shown and stop()
   when it is hidden: its polling, streams, timers and key handlers live between the two. The one state stream belongs to the shell;
   it hands each state to the view on screen. */
const BTShell = (function () {
  const VIEWS = { console: { path: "./", title: () => "Basalt" }, requests: { path: "api-monitor", title: () => BTI18N.t("static.monitor.basaltRequests") } };
  const parts = name => [document.getElementById("view-" + name), document.getElementById("foot-" + name)];
  let current = null, connect = null, boot = null;

  // the view a URL path names: "/api-monitor" with or without a trailing slash, anything else is the Console
  function viewOf(pathname) { return /(^|\/)api-monitor\/?$/.test(pathname) ? "requests" : "console"; }

  function show(name, focus) {
    if (name === current) return;
    const was = current && BTViews[current];
    if (was) was.stop();
    for (const other of Object.keys(VIEWS)) if (other !== name) parts(other).forEach(el => { el.hidden = true; });
    current = name;
    parts(name).forEach(el => { el.hidden = false; });     // shown first: a view measures itself in start()
    document.title = VIEWS[name].title();
    BTBar.setPage(name);
    BTViews[name].start();
    if (focus) parts(name)[0].focus({ preventScroll: true });
  }

  // a plain left click on a nav link switches in place; a modified click or a middle click opens a tab as it always did
  function onClick(e) {
    if (e.defaultPrevented || e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    const a = e.target.closest && e.target.closest("a[data-view]");
    if (!a || (a.target && a.target !== "_self")) return;
    e.preventDefault();
    go(a.dataset.view, a.href);
  }
  function go(name, href) {
    if (name !== current || href !== location.href) history.pushState(null, "", href);
    show(name, true);
  }

  // a language switch: the page title is the shell's; each view and the bar redraw themselves from their own subscriptions
  BTI18N.onChange(() => { if (current) document.title = VIEWS[current].title(); });

  function init() {
    // The page --open opened carries its one-time token in the hash: exchange it for the key before the first
    // stream opens, so the lock screen never asks what the server already told the browser. A spent, expired or
    // off-machine token leaves the key form as it was.
    const m = /#bootstrap=([A-Za-z0-9_-]+)/.exec(location.hash || "");
    boot = m ? bootstrap(m[1]).then(start) : (start(), Promise.resolve());
  }

  function bootstrap(token) {
    return fetch("api/bootstrap?t=" + encodeURIComponent(token))
      .then(r => (r.ok ? r.json() : null))
      .then(j => { if (j && j.key) BTLock.keep(j.key); })
      .catch(() => {})
      .finally(() => { history.replaceState(null, "", location.pathname + location.search); });
  }

  function start() {
    BTBar.init(document.getElementById("top"), viewOf(location.pathname));
    BTLock.init(() => { connect(); if (BTViews[current].unlocked) BTViews[current].unlocked(); });
    connect = BTBar.follow(data => {
      const v = BTViews[current];
      if (v && v.state) v.state(data);
      if (typeof BTChat !== "undefined" && BTChat) BTChat.sync();     // the drawer names the model it sends to
    });
    document.addEventListener("click", onClick);
    window.addEventListener("popstate", () => show(viewOf(location.pathname), true));
    show(viewOf(location.pathname), false);
  }
  return { init, viewOf, show, go, current: () => current, ready: () => boot };
})();
BTShell.init();
