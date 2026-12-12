"use strict";
/* Automatic upgrades from the project's GitHub releases.

   The server checks the project's newest release (serve/upgrade.py) and this is the console's view of it: the top bar shows
   "Update to vX" once a release is newer than the engine, a click downloads that release's archive for this platform, and the
   server swaps its files and restarts itself; the page then waits for the new server and reloads.

   GET api/upgrade is the snapshot; POST api/upgrade/download and POST api/upgrade/cancel are the actions. Requests carry the
   key through BTLock.key() like the rest of the page. A state change redraws the bar through BTBar.refresh(), which reads
   BTUpgrade.button(). While a download runs the snapshot is polled fast; while the server restarts, health is polled and the
   page reloads once it answers. A source tree is not swapped: the server refuses it and the control stays hidden. */
const BTUpgrade = (function () {
  const API = "api/upgrade";
  const SLOW_MS = 60000;    // a release appears rarely: one check a minute while the page is open
  const FAST_MS = 400;      // during a download and its install
  const HEALTH_MS = 1500;   // after the swap, until the new server answers

  const t = (key, params) => BTI18N.t(key, params);
  const esc = s => String(s == null ? "" : s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  let snap = null;          // the last snapshot the server sent
  let slow = null, fast = null, health = null;
  let stuck = "";           // the reason the last click could not start, when the snapshot does not carry one
  let started = false;

  function key() { try { return BTLock.key() || ""; } catch (e) { return ""; } }
  function headers(json) {
    const h = {};
    if (json) h["Content-Type"] = "application/json";
    const k = key();
    if (k) h.Authorization = "Bearer " + k;   // the header the server reads; never the URL
    return h;
  }
  function redraw() { if (typeof BTBar !== "undefined" && BTBar) BTBar.refresh(); }

  function apply(body) {
    snap = body;
    stuck = "";
    redraw();            // the bar's markup holds the control, so it redraws from this snapshot
    arms();              // and the next poll depends on the state
  }

  // the polling rhythm of the state the server reports
  function arms() {
    clearTimeout(slow); slow = null;
    clearTimeout(fast); fast = null;
    clearTimeout(health); health = null;
    if (!snap) return;
    const s = snap.state;
    if (s === "downloading" || s === "installing") { fast = setTimeout(load, FAST_MS); return; }
    if (s === "restarting") { waitForServer(); return; }
    slow = setTimeout(load, SLOW_MS);
  }

  async function load() {
    let r;
    try { r = await fetch(API, { cache: "no-store", headers: headers(false) }); }
    catch (e) { slow = setTimeout(load, SLOW_MS); return; }
    if (r.status === 401) { slow = setTimeout(load, SLOW_MS); return; }   // the lock panel holds the key
    if (!r.ok) { slow = setTimeout(load, SLOW_MS); return; }
    let body;
    try { body = await r.json(); } catch (e) { slow = setTimeout(load, SLOW_MS); return; }
    apply(body);
  }

  // the swap is in place: the old server is closing, the new one binds in a moment; reload when it answers
  function waitForServer() {
    health = setTimeout(async () => {
      try {
        const r = await fetch("health", { cache: "no-store" });
        if (r.ok) { location.reload(); return; }
      } catch (e) { /* not up yet */ }
      waitForServer();
    }, HEALTH_MS);
  }

  // the control in the top bar: one string, from the snapshot; empty when there is nothing to offer
  function button() {
    if (!snap || snap.source_tree) return "";   // a source tree is updated with git, not from the page
    const s = snap.state;
    if (s === "downloading") {
      const pct = snap.total ? Math.round(100 * snap.done / snap.total) : 0;
      return "<button type=\"button\" class=\"up busy\" data-act=\"upgrade\" title=\"" + esc(t("upgrade.cancelTip")) + "\">" + esc(t("upgrade.updating", { percent: pct })) + "</button>";
    }
    if (s === "installing") return "<span class=\"up busy\">" + esc(t("upgrade.installing", { version: snap.latest || "" })) + "</span>";
    if (s === "restarting") return "<span class=\"up busy\">" + esc(t("upgrade.restarting")) + "</span>";
    if (s === "failed") return "<button type=\"button\" class=\"up bad\" data-act=\"upgrade\" title=\"" + esc(stuck || snap.error || "") + "\">" + esc(t("upgrade.retry")) + "</button>";
    if (!snap.available) return "";
    return "<button type=\"button\" class=\"up\" data-act=\"upgrade\" title=\"" + esc(t("upgrade.tip", { version: snap.latest || "" })) + "\">" + esc(t("upgrade.update", { version: snap.latest || "" })) + "</button>";
  }

  // the click: download, cancel a running download, or retry a failed one
  async function activate() {
    if (!snap) return;
    const s = snap.state;
    if (s === "downloading") { await post("cancel"); return; }
    if (s === "installing" || s === "restarting") return;
    await post("download");
  }

  async function post(what) {
    let r;
    try { r = await fetch(API + "/" + what, { method: "POST", cache: "no-store", headers: headers(true), body: "{}" }); }
    catch (e) { stuck = String(e && e.message || e); if (snap) snap.state = "failed"; redraw(); return; }
    let body = null;
    try { body = await r.json(); } catch (e) { /* no body: the snapshot poll tells the rest */ }
    if (!r.ok) {
      stuck = body && body.error && body.error.message || "HTTP " + r.status;
      if (snap) snap.state = "failed";
      redraw();
      return;
    }
    if (body && body.state) apply(body); else load();
  }

  function start() {
    if (started) return;
    started = true;
    load();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();

  return { start, load, button, activate, snapshot: () => snap };
})();