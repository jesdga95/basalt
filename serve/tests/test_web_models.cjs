"use strict";
/* The Models view: the catalog drawn as cards, the summary and foot line, the top bar's loaded state, Refresh, the
   error paths and the poll that stop() ends. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");
const M = "/root/basalt-src/model/";     // the folder the fixture's packs sit in: a row is addressed by its path

const EN = {
  "models.badgeDownloaded": "Downloaded", "models.badgeNotDownloaded": "Not downloaded",
  "models.config": "Configured", "models.onDisk": "On disk", "models.noPack": "No pack here yet",
  "models.configAdd": "Add to config", "models.delete": "Delete", "models.deleteAsk": "Delete this pack from disk?",
  "models.deleteAskConfig": "Delete this pack from disk and remove it from the config?",
  "models.packFailed": "Could not change the pack: {why}", "models.restartToLoad": "Restart the server to load this pack",
  "models.cancel": "Cancel", "models.pause": "Pause", "models.paused": "Paused", "models.progress": "{percent}% \u00b7 {done} / {total}",
  "models.repo": "Hugging Face", "models.resume": "Resume", "models.footHint": "The server loads the packs its config names",
  "models.noConfig": "This server was not started from a config file", "models.loading": "Loading the model list",
  "models.failed": "Could not read the model list", "models.needKey": "This server asks for a key",
  "models.gib": "{n} GiB", "models.contextK": "{n}K", "models.contextM": "{n}M",
  "models.kindMoe": "MoE", "models.kindDense": "Dense",
  "models.inputText": "Text", "models.inputImage": "Image", "models.inputVideo": "Video",
  "models.fType": "Type", "models.fContext": "Context", "models.fDrafter": "Drafter",
  "models.fInputs": "Inputs", "models.fPrecision": "Precision", "models.fPack": "Pack", "models.docs": "Docs",
  "models.summary": "{supported} supported \u00b7 {downloaded} downloaded \u00b7 {configured} configured",
  "models.title": "Models", "models.refresh": "Refresh",
  "models.dirLabel": "Model folder", "models.dirEdit": "Change", "models.dirSave": "Save",
  "models.dirCancel": "Cancel", "models.dirReset": "Use default", "models.dirSaving": "Saving\u2026",
  "models.dirScanned": "Scanned {n} packs",
  "models.localTitle": "Local packs", "models.localHint": "These packs are not in the model list, but were found on this machine",
  "ui.loaded": "Loaded", "ui.load": "Load", "ui.loading": "Loading", "ui.failed": "Failed", "ui.checking": "Checking",
  "ui.unload": "Unload", "models.serveFailed": "Could not change the loaded model: {why}",
};

const t = (key, params) => (EN[key] ?? key).replace(/\{(\w+)\}/g, (_, n) => params && n in params ? String(params[n]) : "");

function catalog() {
  return {
    configured: true, dir: "/root/basalt-src/model", custom: false, found: 2,
    models: [
      { id: "Alpha-Model", name: "Alpha Model", type: "moe", maxContext: 262144, drafter: "DFlash 2", input: ["text", "image", "video"],
        pack: "https://huggingface.co/x/Alpha-Model", precision: "precision/alpha.md", downloaded: true, configured: true,
        packs: [{ alias: "Alpha-NVFP4", file: "Alpha-NVFP4.basalt", path: M + "Alpha-NVFP4.basalt", size: 34 * 1024 ** 3, registered: true,
                  serve: { loaded: true, loading: false, asleep: false } }] },
      { id: "Beta-27B", name: "Beta 27B", type: "dense", maxContext: 524288, drafter: "MTP", input: ["text"],
        pack: "https://huggingface.co/x/Beta-27B", precision: "models/beta.md#against-the-bf16-reference", downloaded: false, configured: false, packs: [] },
      { id: "Gamma", name: "Gamma", type: "moe", maxContext: 131072, input: ["text"],
        pack: null, downloaded: false, configured: false,
        packs: [{ alias: null, file: "Gamma-OLD.basalt", path: M + "Gamma-OLD.basalt", size: 2 * 1024 ** 3, registered: false }] },
      { id: "Delta-7B", name: "Delta 7B", type: "dense", maxContext: 32768, input: ["text"],
        pack: null, downloaded: true, configured: true,
        packs: [{ alias: "Delta-NVFP4", file: "Delta-NVFP4.basalt", path: M + "Delta-NVFP4.basalt", size: 4 * 1024 ** 3, registered: true,
                  serve: { loaded: false, loading: false, asleep: false } }] },
    ],
    local: [
      { alias: "Swift-Qwen4-35B-A3B-MXFP8", file: "Swift-Qwen4-35B-A3B-MXFP8.basalt", path: M + "Swift-Qwen4-35B-A3B-MXFP8.basalt", size: 57 * 1024 ** 3, registered: true,
        serve: { loaded: false, loading: false, asleep: false } },
      { alias: null, file: "Orphan-Pack.basalt", path: M + "Orphan-Pack.basalt", size: 2 * 1024 ** 3, registered: false, serve: null },
    ],
  };
}

function boot() {
  const els = { grid: mkEl(), sum: mkEl(), foot: mkEl(), btn: mkEl(), dir: mkEl(), input: mkEl(), local: mkEl() };
  const doc = {
    querySelector: s => ({ "#mcat-grid": els.grid, "#mcat-sum": els.sum, "#mcat-foot": els.foot,
      "#mcat-dir": els.dir, "#mcat-local": els.local })[s] || null,
    getElementById: id => id === "mcat-refresh" ? els.btn : id === "mcat-dir-input" ? els.input : null,
  };
  const state = { calls: 0, timer: null, cleared: [], answer: { status: 200, body: catalog() },
    downloadsAnswer: { status: 200, body: { downloads: {} } },
    dirAnswer: { status: 200, body: Object.assign(catalog(), { dir: "/root/basalt-src/model", custom: false, found: 2 }) },
    configAnswer: { status: 200, body: catalog() }, deleteAnswer: { status: 200, body: catalog() },
    posted: [], urls: [], lang: EN, confirmYes: true };
  const ctx = {
    document: doc, console,
    fetch: async (url, opts) => { state.calls++; state.urls.push(String(url));
      if (opts && opts.body) state.posted.push(JSON.parse(opts.body));
      const a = String(url).endsWith("/downloads") ? state.downloadsAnswer
        : String(url).endsWith("/dir") ? state.dirAnswer
        : String(url).endsWith("/config") ? state.configAnswer
        : String(url).endsWith("/delete") ? state.deleteAnswer : state.answer;
      return { status: a.status, ok: a.status >= 200 && a.status < 300, json: async () => a.body }; },
    setTimeout: (fn, ms) => { state.timer = { fn, ms }; return 1; },
    clearTimeout: id => state.cleared.push(id),
    BTI18N: { t: (k, p) => t(k, p), num: n => String(n), onChange(fn) { state.onLang = fn; } },
    BTLock: { key: () => null, hide() { state.hidden = (state.hidden || 0) + 1; }, show() { state.shown = true; } },
    BTViews: { console: { confirm: async ask => { state.asked = (state.asked || 0) + 1; state.ask = ask; return state.confirmYes; } } },
  };
  vm.runInNewContext(web("models.js"), ctx);
  return { ctx, els, state, view: ctx.BTViews.models };
}

function mkEl() {
  return { innerHTML: "", textContent: "", _h: undefined, value: "", focused: false, listeners: {},
    addEventListener(type, fn) { (this.listeners[type] ||= []).push(fn); },
    click(ev) { for (const fn of this.listeners.click || []) fn(ev || {}); },
    focus() { this.focused = true; } };
}

const tick = async () => { for (let i = 0; i < 4; i++) await new Promise(r => setImmediate(r)); };

async function main() {
  // a fresh catalog draws one card per model, with the badge, the facts, the packs, the tags and the repo link
  {
    const { els, state, view } = boot();
    view.start();
    assert.equal(state.calls, 2, "start fetches the catalog and the downloads");
    await tick();
    const html = els.grid.innerHTML;
    assert.equal((html.match(/class="mcard"/g) || []).length, 4);
    for (const name of ["Alpha Model", "Beta 27B", "Gamma"]) assert.ok(html.includes(">" + name + "<"), name);
    assert.ok(html.includes('aria-label="Downloaded"') && html.includes('aria-label="Not downloaded"'),
      "the download state is an icon badge labelled for assistive tech");
    assert.ok(html.includes('class="mstate done" role="img" aria-label="Downloaded"'), "a downloaded model shows the check badge");
    assert.ok(html.includes('class="mstate" role="img" aria-label="Not downloaded"'), "a model without a pack shows the download badge");
    assert.ok(html.includes('class="mstate cfg" role="img" aria-label="Configured"'),
      "a configured model shows the gear badge in its header");
    assert.equal((html.match(/class="mstate cfg"/g) || []).length, 2, "only a configured model carries the header gear");
    assert.ok(html.includes(">MoE<") && html.includes(">256K<") && html.includes(">Text \u00b7 Image \u00b7 Video<"));
    assert.ok(html.includes(">Drafter<") && html.includes(">DFlash 2<"));
    assert.ok(html.includes(">Dense<") && html.includes(">512K<"));
    assert.ok(html.includes(">MTP<"), "Beta names its drafter too");
    assert.ok(html.includes('href="https://github.com/jesdga95/basalt/blob/main/docs/precision/alpha.md"'));
    assert.ok(html.includes('href="https://github.com/jesdga95/basalt/blob/main/docs/models/beta.md#against-the-bf16-reference"'));
    assert.ok(html.includes("Alpha-NVFP4.basalt \u00b7 34.0 GiB"));
    assert.ok(html.includes('class="mstate sm cfg" role="img" aria-label="Configured"'),
      "a pack the config names marks its state with the blue gear badge");
    assert.ok(html.includes('class="mstate sm" role="img" aria-label="On disk"'),
      "a pack only on disk marks its state with the grey gear badge");
    assert.ok(!html.includes(">Configured<") && !html.includes(">On disk<"), "the configured state is an icon, not a text tag");
    assert.ok(html.includes("Gamma-OLD.basalt \u00b7 2.00 GiB"));
    assert.ok(html.includes(">No pack here yet<"));
    assert.ok(html.includes('href="https://huggingface.co/x/Alpha-Model"'));
    assert.ok(html.includes('data-act="unload"') && html.includes(">Unload<"), "a loaded pack offers unload");
    assert.ok(html.includes('data-act="load"') && html.includes(">Load<"), "an unloaded configured pack offers load");
    assert.equal((html.match(/class="mserve"/g) || []).length, 3,
      "a pack the config names has its load button, a pack on disk the add and delete buttons");
    assert.ok(html.includes('data-act="config" data-path="' + M + 'Gamma-OLD.basalt"') && html.includes(">Add to config<"),
      "a pack on disk offers to join the config");
    assert.ok(html.includes('data-act="delete" data-path="' + M + 'Gamma-OLD.basalt" aria-label="Delete"'),
      "a pack on disk offers to be deleted");
    assert.ok(html.includes('data-act="delete" data-path="' + M + 'Alpha-NVFP4.basalt" aria-label="Delete"')
      && html.includes('data-act="delete" data-path="' + M + 'Delta-NVFP4.basalt" aria-label="Delete"'),
      "a pack the config names offers to be deleted too, its config entries going with it");
    assert.equal(els.sum.textContent, "4 supported \u00b7 2 downloaded \u00b7 2 configured");
    assert.equal(els.foot.textContent, "The server loads the packs its config names");
    assert.equal((html.match(/<details class="mcard"/g) || []).length, 4, "each card is a details that folds");
    assert.ok(!html.includes(' open>'), "cards start folded");
    assert.ok(html.includes('class="msub"'), "the header carries the compact facts line");
    assert.ok(html.includes('class="minputs"') && html.includes('aria-label="Image"') && html.includes('aria-label="Video"'),
      "the facts line marks image and video inputs with the model list's icons");
    assert.equal((html.match(/class="minput"/g) || []).length, 2, "only the image and video inputs get an icon; text stays off the line");
    assert.equal((html.match(/class="mcard-body"/g) || []).length, 4, "the body sits under the header band");
    assert.equal((html.match(/class="mcell"/g) || []).length, 4 * 4 + 2, "each spec field is its own cell");

    // the packs no documented model claims sit under the cards: alias, tag, load button, file and size
    const local = els.local.innerHTML;
    assert.ok(local.includes('class="mlocal"') && local.includes("Local packs"), local.slice(0, 300));
    assert.ok(local.includes('class="mlocal-count">2<'), "the section counts its packs");
    assert.ok(local.includes("Swift-Qwen4-35B-A3B-MXFP8") && local.includes("Swift-Qwen4-35B-A3B-MXFP8.basalt \u00b7 57.0 GiB"), local);
    assert.ok(local.includes('data-act="load" data-serve="Swift-Qwen4-35B-A3B-MXFP8"'), "a configured local pack loads from its row");
    assert.ok(local.includes("Orphan-Pack.basalt") && local.includes('aria-label="On disk"'), local);
    assert.ok(local.includes('class="mstate sm cfg" role="img" aria-label="Configured"'), "a configured local pack carries the gear badge");
    assert.ok(!local.includes('data-serve="Orphan-Pack"'), "an unregistered local pack has no load button");
    assert.ok(local.includes('data-act="config" data-path="' + M + 'Orphan-Pack.basalt"')
      && local.includes('data-act="delete" data-path="' + M + 'Orphan-Pack.basalt"'), "a pack only on disk joins the config or goes");
    assert.ok(local.includes('data-act="delete" data-path="' + M + 'Swift-Qwen4-35B-A3B-MXFP8.basalt"'),
      "a local pack the config names is deleted from its row too");

    // an opened card stays open across the redraws the poll makes, and folds again
    const toggle = (els.grid.listeners.toggle || [])[0];
    assert.ok(toggle, "the grid listens for the folds");
    toggle({ target: { open: true, classList: { contains: c => c === "mcard" }, getAttribute: () => "Alpha-Model" } });
    els.btn.click(); await tick();
    assert.ok(els.grid.innerHTML.includes('data-model="Alpha-Model" open'), "an opened card redraws open");
    assert.ok(els.grid.innerHTML.includes('data-model="Beta-27B">'), "the others stay folded");
    toggle({ target: { open: false, classList: { contains: c => c === "mcard" }, getAttribute: () => "Alpha-Model" } });
    els.btn.click(); await tick();
    assert.ok(els.grid.innerHTML.includes('data-model="Alpha-Model">'), "folding again is kept too");
  
    // the top bar stream marks the pack whose runtime name is loaded
    view.start(); await tick();
    view.state({ models: [{ id: "Alpha-NVFP4", status: { value: "loaded" } }, { id: "Beta", status: { value: "loading" } }] });
    assert.ok(els.grid.innerHTML.includes('aria-label="Loaded"'), "the loaded state is an icon badge labelled for assistive tech");
    assert.ok(els.grid.innerHTML.includes('class="mstate hot" role="img" aria-label="Loaded"'));
    assert.ok(els.grid.innerHTML.includes('data-live="1"'), "the loaded card is marked");
    assert.equal((els.grid.innerHTML.match(/data-live="1"/g) || []).length, 1, "only the loaded card is marked");
    view.stop();
    console.log("models view: cards, packs, tags and the loaded mark pass");
  }
  
  // a pack the catalog reports loaded marks its card even when the top bar stream names another runtime id
  {
    const { els, state, view } = boot();
    const c = catalog();
    c.models[1] = Object.assign({}, c.models[1], {
      downloaded: true, configured: true,
      packs: [{ alias: "Beta-File.basalt", file: "Beta-File.basalt", path: "/root/basalt-src/model/Beta-File.basalt",
                size: 2 * 1024 ** 3, registered: true, serve: { loaded: true, loading: false, asleep: false } }],
    });
    state.answer = { status: 200, body: c };
    view.start(); await tick();
    view.state({ models: [{ id: "Beta-27B-Pack-Id", status: { value: "loaded" } }] });
    assert.ok(els.grid.innerHTML.includes('data-live="1" data-model="Beta-27B"'),
      "the catalog's loaded state marks the card when the runtime id is not the alias");
    view.stop();
    console.log("models view: a card follows the catalog's loaded state for an unaliased pack");
  }

  // no local packs: the section stays empty
  {
    const { els, state, view } = boot();
    const c = catalog(); delete c.local;
    state.answer = { status: 200, body: c };
    view.start(); await tick();
    assert.equal(els.local.innerHTML, "", "no local packs leaves the section empty");
    view.stop();
    console.log("models view: no local packs leaves the section empty");
  }

  // a server started without a --config file has no config to add a pack to: only delete is offered
  {
    const { els, state, view } = boot();
    const c = catalog(); c.configured = false;
    state.answer = { status: 200, body: c };
    view.start(); await tick();
    assert.ok(!els.grid.innerHTML.includes('data-act="config"'), "no config file, no add to config");
    assert.ok(!els.local.innerHTML.includes('data-act="config"'), "nor on a local pack");
    assert.ok(els.grid.innerHTML.includes('data-act="delete" data-path="' + M + 'Gamma-OLD.basalt"'), "delete stays");
    assert.ok(els.foot.textContent === "This server was not started from a config file");
    view.stop();
    console.log("models view: a server without a config file offers no add to config");
  }

  // Refresh asks again; a failed fetch draws the failure and a 401 says the server wants a key
  {
    const { els, state, view } = boot();
    view.start(); await tick();
    assert.equal(state.calls, 2);
    els.btn.click(); await tick();
    assert.equal(state.calls, 3, "Refresh fetches again");
    state.answer = { status: 500, body: { error: { message: "boom" } } };
    els.btn.click(); await tick();
    assert.ok(els.grid.innerHTML.includes("Could not read the model list: boom"), els.grid.innerHTML);
    state.answer = { status: 401, body: {} };
    els.btn.click(); await tick();
    assert.ok(els.grid.innerHTML.includes("This server asks for a key"));
    assert.equal(state.shown, true, "a 401 shows the lock");
    view.stop();
    console.log("models view: Refresh, failure and key paths pass");
  }
  
  // stop() ends the poll: the pending timer is cleared and no successful fetch leaves another
  {
    const { state, view } = boot();
    view.start(); await tick();
    const firstTimer = state.timer;
    assert.ok(firstTimer && firstTimer.ms === 15000, "the poll schedules 15 s");
    view.stop();
    assert.ok(state.cleared.length >= 1, "stop clears the poll");
    state.answer = { status: 200, body: catalog() };
    await tick();
    assert.equal(state.calls, 2, "no fetch after stop");
    console.log("models view: stop ends the poll");
  }
  
  // the view draws a download the server already holds (paused) as soon as it opens
  {
    const { els, state, view } = boot();
    state.downloadsAnswer = { status: 200, body: { downloads: {
      "Beta-27B": { state: "paused", file: "Beta.basalt", done: 25 * 1024 ** 2, total: 100 * 1024 ** 2, speed: 0, error: null } } } };
    view.start();
    await tick(); await tick();
    const html = els.grid.innerHTML;
    assert.ok(html.includes(">Paused<"), html.slice(0, 400));
    assert.ok(html.includes('data-act="resume"'), html.slice(0, 400));
    assert.ok(state.urls.some(u => u === "api/model-catalog/downloads"), state.urls.join(","));
    view.stop();
    console.log("models view: an existing paused download is drawn on open");
  }

  // a paused download draws the bar with Paused and the Resume and Cancel actions; a running one offers Pause
  {
    const { els, state, view } = boot();
    view.start(); await tick();
    state.downloadsAnswer = { status: 200, body: { downloads: {
      "Beta-27B": { state: "paused", file: "Beta.basalt", done: 50 * 1024 ** 2, total: 100 * 1024 ** 2, speed: 0, error: null } } } };
    await view.download("Beta-27B");
    await tick(); await tick();
    const paused = els.grid.innerHTML;
    assert.ok(paused.includes(">Paused<"), paused.slice(0, 400));
    assert.ok(paused.includes('data-act="resume"'), paused.slice(0, 400));
    assert.ok(paused.includes('data-act="cancel"'), paused.slice(0, 400));
    assert.ok(paused.includes('aria-valuenow="50"'), paused.slice(0, 400));
    state.downloadsAnswer = { status: 200, body: { downloads: {
      "Beta-27B": { state: "downloading", file: "Beta.basalt", done: 50 * 1024 ** 2, total: 100 * 1024 ** 2, speed: 1048576, error: null } } } };
    await view.pause("Beta-27B");
    await tick(); await tick();
    const running = els.grid.innerHTML;
    assert.ok(running.includes('data-act="pause"'), running.slice(0, 400));
    assert.ok(running.includes(">Pause<"), running.slice(0, 400));
    assert.ok(running.includes('data-act="cancel"'), running.slice(0, 400));
    assert.ok(running.includes(">Cancel<"), running.slice(0, 400));
    assert.ok(running.includes(">Resume<") === false, running.slice(0, 400));
    assert.ok(state.urls.some(u => u === "api/model-catalog/download/pause"), state.urls.join(","));
    await view.cancel("Beta-27B");
    await tick(); await tick();
    assert.ok(state.urls.some(u => u === "api/model-catalog/download/cancel"), state.urls.join(","));
    view.stop();
    console.log("models view: paused and running download actions pass");
  }

  // the folder line shows the path, Change posts a new one, and the answer draws the scanned count
  {
    const { els, state, view } = boot();
    view.start(); await tick();
    assert.ok(els.dir.innerHTML.includes("/root/basalt-src/model"), els.dir.innerHTML);
    assert.ok(els.dir.innerHTML.includes("data-dir-act='edit'"), els.dir.innerHTML);
    assert.ok(!els.dir.innerHTML.includes("Use default"), "the default folder offers no reset");
    els.dir.click({ target: { closest: () => ({ getAttribute: () => "edit" }) } });
    assert.ok(els.dir.innerHTML.includes("mcat-dir-input"), els.dir.innerHTML);
    assert.ok(els.dir.innerHTML.includes(">Save<"), els.dir.innerHTML);
    for (const fn of els.dir.listeners.input || []) fn({ target: { id: "mcat-dir-input", value: "/mnt/f/packs" } });
    state.dirAnswer = { status: 200, body: Object.assign(catalog(), { dir: "/mnt/f/packs", custom: true, found: 4 }) };
    for (const fn of els.dir.listeners.click || []) fn({ target: { closest: () => ({ getAttribute: () => "save" }) } });
    await tick(); await tick();
    assert.ok(state.urls.includes("api/model-catalog/dir"), state.urls.join(","));
    assert.ok(state.posted.some(b => b && b.dir === "/mnt/f/packs"), JSON.stringify(state.posted));
    assert.ok(els.dir.innerHTML.includes("/mnt/f/packs"), els.dir.innerHTML);
    assert.ok(els.dir.innerHTML.includes("Scanned 4 packs"), els.dir.innerHTML);
    assert.ok(els.dir.innerHTML.includes("Use default"), "a chosen folder offers the default");
    view.stop();
    console.log("models view: the folder line, its change and the scanned count pass");
  }

  // a refused folder stays in the editor with the server's reason; Use default posts null
  {
    const { els, state, view } = boot();
    view.start(); await tick();
    els.dir.click({ target: { closest: () => ({ getAttribute: () => "edit" }) } });
    for (const fn of els.dir.listeners.input || []) fn({ target: { id: "mcat-dir-input", value: "relative/path" } });
    state.dirAnswer = { status: 400, body: { error: { message: "dir: an absolute path" } } };
    for (const fn of els.dir.listeners.click || []) fn({ target: { closest: () => ({ getAttribute: () => "save" }) } });
    await tick(); await tick();
    assert.ok(els.dir.innerHTML.includes("dir: an absolute path"), els.dir.innerHTML);
    assert.ok(els.dir.innerHTML.includes("mcat-dir-input"), "the editor stays open");
    state.dirAnswer = { status: 200, body: Object.assign(catalog(), { dir: "/root/basalt-src/model", custom: false, found: 2 }) };
    for (const fn of els.dir.listeners.click || []) fn({ target: { closest: () => ({ getAttribute: () => "reset" }) } });
    await tick(); await tick();
    assert.ok(state.posted.some(b => b && b.dir === null), JSON.stringify(state.posted));
    view.stop();
    console.log("models view: a refused folder and the default reset pass");
  }

  // a refused Use default from the view line shows the server's reason there, not in a hidden editor state
  {
    const { els, state, view } = boot();
    state.answer = { status: 200, body: Object.assign(catalog(), { dir: "/mnt/f/packs", custom: true, found: 4 }) };
    view.start(); await tick();
    state.dirAnswer = { status: 409, body: { error: { message: "the model folder cannot change while a pack download is running or paused (Beta-27B): finish or cancel it first" } } };
    for (const fn of els.dir.listeners.click || []) fn({ target: { closest: () => ({ getAttribute: () => "reset" }) } });
    await tick(); await tick();
    assert.ok(els.dir.innerHTML.includes("mdir-view"), "no editor is opened by the reset");
    assert.ok(els.dir.innerHTML.includes("cannot change while a pack download is running"), els.dir.innerHTML);
    assert.ok(els.dir.innerHTML.includes("mdir-err"), "the refusal is announced");
    view.stop();
    console.log("models view: a refused reset shows its reason on the view line");
  }

  // a language switch redraws through BTI18N.onChange
  {
    const { els, state, view } = boot();
    view.start(); await tick();
    const zh = { "models.badgeDownloaded": "\u5df2\u4e0b\u8f7d", "models.badgeNotDownloaded": "\u672a\u4e0b\u8f7d",
      "models.summary": "{supported} \u4e2a\u652f\u6301 \u00b7 {downloaded} \u4e2a\u5df2\u4e0b\u8f7d \u00b7 {configured} \u4e2a\u5df2\u914d\u7f6e}" };
    for (const k of Object.keys(zh)) EN[k] = zh[k];
    state.onLang("zh");
    assert.ok(els.grid.innerHTML.includes("\u5df2\u4e0b\u8f7d"), els.grid.innerHTML.slice(0, 300));
    assert.ok(els.sum.textContent.startsWith("4 \u4e2a\u652f\u6301"));
    view.stop();
    console.log("models view: a language switch redraws");
  }
  
  // a pack the config names loads from its card and unloads again; the POST names the runtime alias
  {
    const { els, state, view } = boot();
    view.start(); await tick();
    const click = (act, alias) => els.grid.click({ target: { closest: () => ({ getAttribute: n =>
      ({ "data-act": act, "data-serve": alias })[n] }) } });
    click("load", "Delta-NVFP4");
    assert.ok(els.grid.innerHTML.includes(">Loading<"), "the card says loading while the request runs");
    await tick(); await tick();
    assert.ok(state.urls.includes("models/load"), state.urls.join(","));
    assert.ok(state.posted.some(b => b && b.model === "Delta-NVFP4"), JSON.stringify(state.posted));
    assert.equal(state.calls, 4, "the load and the catalog read that follows it");
    state.answer = { status: 409, body: { error: { message: "a request is running or queued" } } };
    click("load", "Delta-NVFP4");
    await tick(); await tick();
    const loadFail = "Could not change the loaded model: a request is running or queued";
    assert.equal(els.grid.innerHTML.split(loadFail).length - 1, 1, "the refused load is shown once, in the pack's row");
    state.answer = { status: 200, body: catalog() };
    click("unload", "Alpha-NVFP4");
    await tick(); await tick();
    assert.ok(state.urls.includes("models/unload"), state.urls.join(","));
    assert.ok(state.posted.some(b => b && b.model === "Alpha-NVFP4"), JSON.stringify(state.posted));
    const clickLocal = (act, alias) => els.local.click({ target: { closest: () => ({ getAttribute: n =>
      ({ "data-act": act, "data-serve": alias })[n] }) } });
    clickLocal("load", "Swift-Qwen4-35B-A3B-MXFP8");
    await tick(); await tick();
    assert.ok(state.posted.some(b => b && b.model === "Swift-Qwen4-35B-A3B-MXFP8"), "a local pack loads from its section");
    state.answer = { status: 409, body: { error: { message: "the local pack is busy" } } };
    clickLocal("load", "Swift-Qwen4-35B-A3B-MXFP8");
    await tick(); await tick();
    assert.equal(els.local.innerHTML.split("Could not change the loaded model: the local pack is busy").length - 1, 1,
      "a local pack's refused load is shown once, in its own row");
    assert.ok(!els.grid.innerHTML.includes("the local pack is busy"), "the local pack's failure does not leak into the cards");
    view.stop();
    console.log("models view: load and unload pass");
  }

  // a pack on disk joins the config in one click; the row then shows the gear and the restart that loads it
  {
    const { els, state, view } = boot();
    view.start(); await tick();
    const clickPack = (act, p) => els.grid.click({ target: { closest: () => ({ getAttribute: n =>
      ({ "data-act": act, "data-path": p })[n] }) } });
    const added = catalog();
    added.models[2].packs[0] = { alias: "Gamma-OLD", file: "Gamma-OLD.basalt", path: M + "Gamma-OLD.basalt",
      size: 2 * 1024 ** 3, registered: true, serve: null };
    state.configAnswer = { status: 200, body: added };
    clickPack("config", M + "Gamma-OLD.basalt");
    assert.ok(els.grid.innerHTML.includes('class="btn q sm" disabled'), "the button waits while the file is written");
    assert.ok(!els.grid.innerHTML.includes('data-act="config"'), "the button cannot be pressed again while it runs");
    await tick(); await tick();
    assert.ok(state.urls.includes("api/model-catalog/config"), state.urls.join(","));
    assert.ok(state.posted.some(b => b && b.path === M + "Gamma-OLD.basalt"), JSON.stringify(state.posted));
    const html = els.grid.innerHTML;
    assert.ok(!html.includes('data-act="config"'), "the added pack offers nothing more to add");
    assert.ok(html.includes("Restart the server to load this pack"), "the row says the restart loads it");
    assert.ok(html.includes('class="mstate sm cfg" role="img" aria-label="Configured"'), "the pack is configured at once");
    view.stop();
    console.log("models view: add to config passes");
  }

  // deleting a pack on disk asks in the console's dialog first; a refusal shows the server's reason
  {
    const { els, state, view } = boot();
    view.start(); await tick();
    const clickPack = (act, p) => els.grid.click({ target: { closest: () => ({ getAttribute: n =>
      ({ "data-act": act, "data-path": p })[n] }) } });
    state.confirmYes = false;
    clickPack("delete", M + "Gamma-OLD.basalt");
    await tick(); await tick();
    assert.equal(state.asked, 1, "deleting asks first");
    assert.equal(state.ask.title, "models.deleteAsk", "a pack on disk asks to delete the file");
    assert.ok(!state.urls.includes("api/model-catalog/delete"), "declining the dialog deletes nothing");
    clickPack("delete", M + "Alpha-NVFP4.basalt");
    await tick(); await tick();
    assert.equal(state.ask.title, "models.deleteAskConfig", "a pack the config names asks for its config entry too");
    assert.ok(!state.urls.includes("api/model-catalog/delete"), "declining that dialog deletes nothing either");
    state.confirmYes = true;
    state.deleteAnswer = { status: 409, body: { error: { message: "Gamma is loaded: unload it first" } } };
    clickPack("delete", M + "Gamma-OLD.basalt");
    await tick(); await tick();
    assert.ok(state.urls.includes("api/model-catalog/delete"), state.urls.join(","));
    assert.ok(els.grid.innerHTML.includes("Could not change the pack: Gamma is loaded: unload it first"), els.grid.innerHTML);
    const gone = catalog(); gone.models[2].packs = [];
    state.deleteAnswer = { status: 200, body: gone };
    clickPack("delete", M + "Gamma-OLD.basalt");
    await tick(); await tick();
    assert.ok(!els.grid.innerHTML.includes("Gamma-OLD.basalt"), "the deleted pack leaves the card");
    view.stop();
    console.log("models view: delete asks and passes");
  }

  // a pack whose file is gone offers no Load; a loaded one can still Unload
  {
    const cat = catalog();
    cat.models.push({ id: "Missing-7B", name: "Missing 7B", type: "dense", maxContext: 32768, input: ["text"],
      pack: null, downloaded: true, configured: true,
      packs: [
        { alias: "Missing-NVFP4", file: "Missing-NVFP4.basalt", path: M + "Missing-NVFP4.basalt", size: null, registered: true,
          serve: { loaded: false, loading: false, asleep: false } },
        { alias: "Loaded-Missing-NVFP4", file: "Loaded-Missing-NVFP4.basalt", path: M + "Loaded-Missing-NVFP4.basalt", size: null, registered: true,
          serve: { loaded: true, loading: false, asleep: false } },
      ] });
    const { els, state, view } = boot();
    state.answer = { status: 200, body: cat };
    view.start(); await tick();
    const html = els.grid.innerHTML;
    assert.ok(!html.includes('data-act="load" data-serve="Missing-NVFP4"'), "a missing pack offers no Load");
    assert.ok(html.includes('data-act="unload" data-serve="Loaded-Missing-NVFP4"'), "a loaded pack can still Unload");
    assert.ok(html.includes('data-act="load" data-serve="Delta-NVFP4"'), "a pack on disk still offers Load");
    assert.ok(html.includes('data-act="delete" data-path="' + M + 'Missing-NVFP4.basalt"'),
      "a configured pack whose file is gone can still be deleted");
    view.stop();
    console.log("models view: a pack missing from disk offers no Load");
  }

  // a slow lookup is polled at once, so the resolving record's Pause and Cancel show while its POST is in flight
  {
    const { ctx, els, state, view } = boot();
    view.start(); await tick();
    let release;
    const gate = new Promise(r => { release = r; });
    const realFetch = ctx.fetch;
    ctx.fetch = async (url, opts) => {
      if (String(url).endsWith("/download") && opts && opts.method === "POST") await gate;
      return realFetch(url, opts);
    };
    const pollsBefore = state.urls.filter(u => u === "api/model-catalog/downloads").length;
    const downloading = view.download("Beta-27B");
    await tick();
    assert.ok(state.urls.filter(u => u === "api/model-catalog/downloads").length > pollsBefore,
      "the lookup is polled while its POST is in flight");
    assert.ok(state.timer && state.timer.ms === 1000, "the poll keeps going while the request is pending");
    state.downloadsAnswer = { status: 200, body: { downloads: {
      "Beta-27B": { state: "resolving", file: "Beta.basalt", done: 0, total: 100, speed: 0, error: null } } } };
    await state.timer.fn();
    const html = els.grid.innerHTML;
    assert.ok(html.includes(">Pause<") && html.includes(">Cancel<"), "the resolving record's controls are drawn");
    release();
    await downloading; await tick(); await tick();
    view.stop();
    console.log("models view: a slow lookup is polled while its POST is in flight");
  }
  // the idle download poll keeps looking, so a download another page started shows up;
  // when it leaves the running state the catalog refreshes
  {
    const { els, state, view } = boot();
    view.start(); await tick(); await tick();
    const downloadPolls = () => state.urls.filter(u => u === "api/model-catalog/downloads").length;
    const catalogPolls = () => state.urls.filter(u => u === "api/model-catalog").length;
    const before = downloadPolls();
    assert.ok(state.timer && state.timer.ms === 15000, "with no download the slow poll is scheduled");
    state.downloadsAnswer = { status: 200, body: { downloads: {
      "Beta-27B": { state: "downloading", file: "Beta.basalt", done: 25 * 1024 ** 2, total: 100 * 1024 ** 2, speed: 1048576, error: null } } } };
    await state.timer.fn(); await tick(); await tick();
    assert.ok(downloadPolls() > before, "the slow poll asks the server for downloads even when none was running");
    assert.ok(els.grid.innerHTML.includes(">Pause<") && els.grid.innerHTML.includes(">Cancel<"),
      "a download another page started is drawn with its controls");
    assert.equal(state.timer.ms, 1000, "a running download switches the poll to 1 s");
    const catalogsBefore = catalogPolls();
    state.downloadsAnswer = { status: 200, body: { downloads: {} } };
    await state.timer.fn(); await tick(); await tick();
    assert.ok(catalogPolls() > catalogsBefore, "leaving the running state refreshes the catalog");
    assert.equal(state.timer.ms, 15000, "the poll goes back to slow when no download runs");
    view.stop();
    console.log("models view: downloads started elsewhere are polled and the catalog refreshes when they end");
  }

  // a fast download can finish before any poll sees it running; the catalog still refreshes
  {
    const { state, view } = boot();
    view.start(); await tick(); await tick();
    const catalogPolls = () => state.urls.filter(u => u === "api/model-catalog").length;
    const before = catalogPolls();
    state.downloadsAnswer = { status: 200, body: { downloads: {
      "Beta-27B": { state: "done", file: "Beta.basalt", done: 100 * 1024 ** 2, total: 100 * 1024 ** 2, speed: 0, error: null } } } };
    await state.timer.fn(); await tick(); await tick();
    assert.ok(catalogPolls() > before, "a download already done on the next poll refreshes the catalog");
    view.stop();
  }
  // and when this page's own POST overtakes the first downloads poll before it sees resolving
  {
    const { ctx, state, view } = boot();
    view.start(); await tick(); await tick();
    const catalogPolls = () => state.urls.filter(u => u === "api/model-catalog").length;
    const before = catalogPolls();
    const realFetch = ctx.fetch;
    let release, held = true;
    const gate = new Promise(r => { release = r; });
    ctx.fetch = async (url, opts) => {
      if (String(url).endsWith("/downloads") && held) { held = false; await gate; }
      return realFetch(url, opts);
    };
    state.downloadsAnswer = { status: 200, body: { downloads: {
      "Beta-27B": { state: "done", file: "Beta.basalt", done: 100 * 1024 ** 2, total: 100 * 1024 ** 2, speed: 0, error: null } } } };
    const downloading = view.download("Beta-27B");
    await tick(); await tick();
    release();
    await downloading; await tick(); await tick();
    assert.ok(catalogPolls() > before, "a pending download that reaches done refreshes the catalog");
    view.stop();
    console.log("models view: a fast download reaching done still refreshes the catalog");
  }

    console.log("Web models view: passed");
}

main().catch(e => { console.error(e); process.exit(1); });
