"use strict";
/* The Models view: every model the docs list, with the packs found on this machine and the ones the config loads, from
   /api/model-catalog. A model with no pack here can be downloaded: the page asks /api/model-catalog/download, polls
   /api/model-catalog/downloads for the progress, pauses through /api/model-catalog/download/pause and resumes or
   cancels through /api/model-catalog/download/resume|cancel. It registers
   with shell.js like the other views: start() fetches and polls while the page is shown, stop() ends the polls, and
   state() takes the top bar's stream to mark the packs that are loaded. */
(globalThis.BTViews ??= {}).models = (() => {
const $ = s => document.querySelector(s);
const apiKey = () => BTLock.key();
const headers = () => apiKey() ? { Authorization: `Bearer ${apiKey()}` } : {};
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const set = (el, html) => { if (el && el._h !== html) { el.innerHTML = html; el._h = html; } };
const int = n => BTI18N.num(n);
const POLL_MS = 15000;
const DOWNLOAD_POLL_MS = 1000;
const KIND = { moe: 'models.kindMoe', dense: 'models.kindDense' };
const INPUT = { text: 'models.inputText', image: 'models.inputImage', video: 'models.inputVideo' };
const DOCS_BLOB = "https://github.com/jesdga95/basalt/blob/main/docs/";
let active = false, catalog = null, error = "", timer = null, loaded = new Set(), expanded = new Set();
let downloads = {}, pending = new Set(), progressTimer = null;
let servePend = new Set(), serveErr = {};
let catDir = "", catCustom = false, dirEditing = false, dirBusy = false, dirError = "", dirSaved = 0, dirInput = "";

const gib = n => typeof n === "number" ? BTI18N.t('models.gib', { n: n >= 10737418240 ? (n / 1073741824).toFixed(1) : (n / 1073741824).toFixed(2) }) : "";
const rate = n => typeof n === "number" && n > 0
  ? (n >= 1073741824 ? `${(n / 1073741824).toFixed(1)} GiB` : n >= 1048576 ? `${(n / 1048576).toFixed(1)} MiB` : `${Math.max(1, Math.round(n / 1024))} KiB`)
  : "";
const ctx = n => !n ? "" : n >= 1048576 ? BTI18N.t('models.contextM', { n: int(n / 1048576) })
  : n >= 1024 ? BTI18N.t('models.contextK', { n: int(n / 1024) }) : String(n);

function statuses(data) {
  const ids = new Set();
  for (const m of (data && data.models) || []) if (m.status && m.status.value === "loaded") ids.add(m.id);
  return ids;
}

/* a pack the config names loads and unloads from its own row: the button, or the running load */
function serveCell(pack) {
  const s = pack.serve, alias = pack.alias || "";
  if (!s || !alias) return "";
  if (s.loading || servePend.has(alias)) {
    return `<span class="mserve"><button type="button" class="btn q sm" disabled>${esc(BTI18N.t('ui.loading'))}</button></span>`;
  }
  const act = s.loaded ? "unload" : "load";
  return `<span class="mserve"><button type="button" class="btn sm" data-act="${act}" data-serve="${esc(alias)}">${esc(BTI18N.t(act === "unload" ? 'ui.unload' : 'ui.load'))}</button></span>`;
}

function downloadBlock(model) {
  if (model.downloaded || !model.pack) return "";
  const rec = downloads[model.id];
  if (pending.has(model.id) && !rec) {
    return `<div class="mdown"><p class="mprogline"><span>${esc(BTI18N.t('models.starting'))}</span></p></div>`;
  }
  if (rec && (rec.state === "resolving" || rec.state === "downloading")) {
    const total = rec.total || 0, done = rec.done || 0;
    const pct = total ? Math.min(100, Math.floor((done * 100) / total)) : 0;
    const line = rec.state === "resolving"
      ? BTI18N.t('models.starting')
      : BTI18N.t('models.progress', { percent: pct, done: gib(done), total: total ? gib(total) : "?" });
    const speed = rec.state === "downloading" && rec.speed > 0 ? BTI18N.t('models.speed', { n: rate(rec.speed) }) : "";
    return `<div class="mdown">
      <div class="mprog" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></div>
      <div class="mprogline"><span>${esc(line)}</span>${speed ? `<span>${esc(speed)}</span>` : ""}<button type="button" class="btn q sm" data-act="pause" data-model="${esc(model.id)}">${esc(BTI18N.t('models.pause'))}</button></div>
    </div>`;
  }
  if (rec && rec.state === "paused") {
    const total = rec.total || 0, done = rec.done || 0;
    const pct = total ? Math.min(100, Math.floor((done * 100) / total)) : 0;
    const line = total
      ? BTI18N.t('models.progress', { percent: pct, done: gib(done), total: gib(total) })
      : BTI18N.t('models.paused');
    return `<div class="mdown">
      <div class="mprog" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="width:${pct}%"></i></div>
      <div class="mprogline"><span>${esc(BTI18N.t('models.paused'))}</span><span>${esc(line)}</span>
        <span class="macts"><button type="button" class="btn sm" data-act="resume" data-model="${esc(model.id)}">${esc(BTI18N.t('models.resume'))}</button><button type="button" class="btn q sm" data-act="cancel" data-model="${esc(model.id)}">${esc(BTI18N.t('models.cancel'))}</button></span></div>
    </div>`;
  }
  if (rec && rec.state === "failed") {
    return `<div class="mdown"><p class="mfail">${esc(BTI18N.t('models.downloadFailed', { why: rec.error || "" }))}</p>` +
      `<button type="button" class="btn sm" data-act="download" data-model="${esc(model.id)}">${esc(BTI18N.t('models.download'))}</button></div>`;
  }
  return `<div class="mdown"><button type="button" class="btn sm" data-act="download" data-model="${esc(model.id)}">${esc(BTI18N.t('models.download'))}</button></div>`;
}

function card(model) {
  const packs = model.packs || [];
  const kind = KIND[model.type] ? BTI18N.t(KIND[model.type]) : model.type;
  const context = ctx(model.maxContext);
  const inputs = (model.input || []).map(i => INPUT[i] ? BTI18N.t(INPUT[i]) : i).join(" · ");
  const badge = model.downloaded
    ? `<span class="mstate done">${esc(BTI18N.t('models.badgeDownloaded'))}</span>`
    : `<span class="mstate">${esc(BTI18N.t('models.badgeNotDownloaded'))}</span>`;
  const isLive = packs.some(p => loaded.has(p.alias));
  const live = isLive ? `<span class="mstate hot">${esc(BTI18N.t('ui.loaded'))}</span>` : "";
  const sub = [kind, context, model.drafter].filter(Boolean)
    .map(v => `<span>${esc(v)}</span>`).join(`<i class="msep" aria-hidden="true">·</i>`);
  const spec = [[BTI18N.t('models.fType'), esc(kind)], [BTI18N.t('models.fContext'), esc(context)]];
  if (model.drafter) spec.push([BTI18N.t('models.fDrafter'), esc(model.drafter)]);
  if (inputs) spec.push([BTI18N.t('models.fInputs'), esc(inputs)]);
  if (model.precision) spec.push([BTI18N.t('models.fPrecision'),
    `<a href="${esc(DOCS_BLOB + model.precision)}" target="_blank" rel="noopener">${esc(BTI18N.t('models.docs'))}</a>`]);
  if (model.pack) spec.push([BTI18N.t('models.fPack'),
    `<a href="${esc(model.pack)}" target="_blank" rel="noopener">${esc(BTI18N.t('models.repo'))}</a>`]);
  const specHtml = spec.map(([k, v]) => `<div class="mcell"><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join("");
  const rows = packs.map(p => `<div class="mpack">
      <span class="mfile">${esc(p.alias || p.file)}</span>
      <span class="mtag${p.registered ? "" : " dim"}">${esc(BTI18N.t(p.registered ? 'models.config' : 'models.onDisk'))}</span>
      ${serveCell(p)}
      <span class="mmeta">${esc(p.file)}${p.size != null ? ` · ${esc(gib(p.size))}` : ""}</span>
    </div>`).join("");
  const why = packs.map(p => p.alias && serveErr[p.alias]).find(Boolean);
  return `<details class="mcard" role="listitem"${isLive ? ' data-live="1"' : ""} data-model="${esc(model.id)}"${expanded.has(model.id) ? " open" : ""}>
    <summary class="mhead"><h2>${esc(model.name || model.id)}</h2><div class="msub">${sub}</div><div class="mflags">${badge}${live}</div></summary>
    <div class="mcard-body">
      <dl class="mspec">${specHtml}</dl>
      <div class="mbody">${rows || `<p class="mempty">${esc(BTI18N.t('models.noPack'))}</p>`}</div>
      ${why ? `<p class="mfail">${esc(BTI18N.t('models.serveFailed', { why }))}</p>` : ""}
      ${downloadBlock(model)}
    </div>
  </details>`;
}

/* the folder the page finds packs in: its path, the change form and the saved note */
function dirLine() {
  const dir = (catalog && catalog.dir) || '';
  if (!dir) return '';
  const label = esc(BTI18N.t('models.dirLabel'));
  if (dirEditing) {
    const off = dirBusy ? ' disabled' : '';
    const reset = catCustom ? `<button type='button' class='btn q sm' data-dir-act='reset'${off}>${esc(BTI18N.t('models.dirReset'))}</button>` : '';
    const err = dirError ? `<span class='mdir-err'>${esc(dirError)}</span>` : '';
    return `<div class='mdir-edit'>
      <label class='mdir-lab' for='mcat-dir-input'>${label}</label>
      <input id='mcat-dir-input' type='text' autocomplete='off' spellcheck='false' value='${esc(dirInput)}'${off}>
      <button type='button' class='btn sm' data-dir-act='save'${off}>${esc(BTI18N.t(dirBusy ? 'models.dirSaving' : 'models.dirSave'))}</button>
      <button type='button' class='btn q sm' data-dir-act='cancel'${off}>${esc(BTI18N.t('models.dirCancel'))}</button>
      ${reset}${err}
    </div>`;
  }
  const reset = catCustom ? `<button type='button' class='btn q sm' data-dir-act='reset'>${esc(BTI18N.t('models.dirReset'))}</button>` : '';
  const ok = dirSaved ? `<span class='mdir-ok'>${esc(BTI18N.t('models.dirScanned', { n: int(dirSaved) }))}</span>` : '';
  return `<div class='mdir-view'>
    <span class='mdir-lab'>${label}</span>
    <code class='mdir-path' title='${esc(dir)}'>${esc(dir)}</code>
    <button type='button' class='btn q sm' data-dir-act='edit'>${esc(BTI18N.t('models.dirEdit'))}</button>
    ${reset}${ok}
  </div>`;
}

async function saveDir(value) {
  if (dirBusy) return;
  dirBusy = true; dirError = '';
  set($('#mcat-dir'), dirLine());
  try {
    const r = await fetch('api/model-catalog/dir', { method: 'POST', cache: 'no-store',
      headers: Object.assign({ 'Content-Type': 'application/json' }, headers()),
      body: JSON.stringify({ dir: value == null ? null : value }) });
    const body = await r.json().catch(() => ({}));
    if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
    if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    BTLock.hide();
    catalog = body; catDir = body.dir || ''; catCustom = !!body.custom;
    dirSaved = typeof body.found === 'number' ? body.found : 0;
    dirEditing = false; dirError = '';
  } catch (e) {
    dirError = e.message || String(e);
  }
  dirBusy = false;
  set($('#mcat-dir'), dirLine());
  draw();
}

function focusDirInput() {
  const input = document.getElementById('mcat-dir-input');
  if (input && input.focus) input.focus();
}

function onDirAction(ev) {
  const btn = ev && ev.target && ev.target.closest ? ev.target.closest('[data-dir-act]') : null;
  if (!btn) return;
  const act = btn.getAttribute('data-dir-act');
  if (act === 'edit') { dirInput = catDir; dirEditing = true; dirError = ''; set($('#mcat-dir'), dirLine()); focusDirInput(); }
  else if (act === 'save') saveDir(dirInput.trim());
  else if (act === 'cancel') { dirEditing = false; dirError = ''; set($('#mcat-dir'), dirLine()); }
  else if (act === 'reset') saveDir(null);
}

function onDirInput(ev) { if (ev.target && ev.target.id === 'mcat-dir-input') dirInput = ev.target.value; }

function onDirKey(ev) {
  if (!ev.target || ev.target.id !== 'mcat-dir-input') return;
  if (ev.key === 'Enter') { if (ev.preventDefault) ev.preventDefault(); saveDir(dirInput.trim()); }
  else if (ev.key === 'Escape') { dirEditing = false; dirError = ''; set($('#mcat-dir'), dirLine()); }
}
function draw() {
  const grid = $("#mcat-grid");
  if (!grid) return;
  const sum = $("#mcat-sum"), foot = $("#mcat-foot");
  const dirEl = $("#mcat-dir");
  if (dirEl && !dirEditing) set(dirEl, dirLine());
  if (error) { set(grid, `<p class="mempty">${esc(error)}</p>`); if (sum) sum.textContent = ""; }
  else if (!catalog) { set(grid, `<p class="mempty">${esc(BTI18N.t('models.loading'))}</p>`); if (sum) sum.textContent = ""; }
  else {
    const models = catalog.models || [];
    set(grid, models.map(card).join(""));
    if (sum) sum.textContent = BTI18N.t('models.summary', {
      supported: int(models.length), downloaded: int(models.filter(m => m.downloaded).length),
      configured: int(models.filter(m => m.configured).length) });
  }
  if (foot) foot.textContent = catalog ? BTI18N.t(catalog.configured ? 'models.footHint' : 'models.noConfig') : "";
}

async function refresh() {
  if (!active) return;
  clearTimeout(timer);
  try {
    const r = await fetch("api/model-catalog", { cache: "no-store", headers: headers() });
    if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
    const body = await r.json();
    if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    BTLock.hide();
    catalog = body; error = "";
    catDir = body.dir || ""; catCustom = !!body.custom;
  } catch (e) { error = `${BTI18N.t('models.failed')}: ${e.message || e}`; }
  draw();
  if (active) timer = setTimeout(refresh, POLL_MS);
}

async function pollDownloads() {
  clearTimeout(progressTimer);
  progressTimer = null;
  if (!active) return;
  try {
    const r = await fetch("api/model-catalog/downloads", { cache: "no-store", headers: headers() });
    if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
    const body = await r.json();
    if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    BTLock.hide();
    downloads = body.downloads || {};
    for (const id of Array.from(pending)) if (downloads[id]) pending.delete(id);
    draw();
    const running = Object.values(downloads).some(d => d.state === "downloading" || d.state === "resolving");
    if (running) { progressTimer = setTimeout(pollDownloads, DOWNLOAD_POLL_MS); return; }
    if (Object.values(downloads).some(d => d.state === "done")) refresh();
  } catch (e) {
    if (active) progressTimer = setTimeout(pollDownloads, DOWNLOAD_POLL_MS * 3);
  }
}

async function requestDownload(id) {
  if (!id || pending.has(id)) return;
  pending.add(id);
  delete downloads[id];
  draw();
  try {
    const r = await fetch("api/model-catalog/download", { method: "POST", cache: "no-store",
      headers: Object.assign({ "Content-Type": "application/json" }, headers()),
      body: JSON.stringify({ model: id }) });
    const body = await r.json().catch(() => ({}));
    if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
    if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    pollDownloads();
  } catch (e) {
    pending.delete(id);
    downloads[id] = { state: "failed", error: e.message || String(e) };
    draw();
  }
}

async function requestServe(act, alias) {
  if (!alias || servePend.has(alias)) return;
  servePend.add(alias);
  delete serveErr[alias];
  draw();
  let ok = false;
  try {
    const r = await fetch(act === "load" ? "models/load" : "models/unload", { method: "POST", cache: "no-store",
      headers: Object.assign({ "Content-Type": "application/json" }, headers()),
      body: JSON.stringify({ model: alias }) });
    const body = await r.json().catch(() => ({}));
    if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
    if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    BTLock.hide();
    ok = true;
  } catch (e) {
    serveErr[alias] = e.message || String(e);
  }
  servePend.delete(alias);
  if (ok) refresh(); else draw();
}

async function send(path, id) {
  const r = await fetch(path, { method: "POST", cache: "no-store",
    headers: Object.assign({ "Content-Type": "application/json" }, headers()),
    body: JSON.stringify({ model: id }) });
  const body = await r.json().catch(() => ({}));
  if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
  if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
  pollDownloads();
}

async function cancelDownload(id) {
  if (!id) return;
  try { await send("api/model-catalog/download/cancel", id); } catch (e) { /* the next poll shows the server's state */ }
}

async function pauseDownload(id) {
  if (!id) return;
  try { await send("api/model-catalog/download/pause", id); } catch (e) { /* the next poll shows the server's state */ }
}

async function resumeDownload(id) {
  if (!id) return;
  try { await send("api/model-catalog/download/resume", id); } catch (e) { /* the next poll shows the server's state */ }
}

/* the header folds a card away, folded by default; the set keeps what was opened across the redraws the poll makes */
function onToggle(ev) {
  const d = ev.target;
  if (!d || !d.classList || !d.classList.contains("mcard")) return;
  const id = d.getAttribute("data-model");
  if (d.open) expanded.add(id); else expanded.delete(id);
}

function onAction(ev) {
  const btn = ev.target && ev.target.closest ? ev.target.closest("[data-act]") : null;
  if (!btn) return;
  const id = btn.getAttribute("data-model"), act = btn.getAttribute("data-act");
  if (act === "load" || act === "unload") return requestServe(act, btn.getAttribute("data-serve"));
  if (!id) return;
  if (act === "download") requestDownload(id);
  else if (act === "cancel") cancelDownload(id);
  else if (act === "pause") pauseDownload(id);
  else if (act === "resume") resumeDownload(id);
}

function resumePolling() { pollDownloads(); }
function start() { active = true; draw(); refresh(); resumePolling(); }
function stop() { active = false; clearTimeout(timer); clearTimeout(progressTimer); progressTimer = null; }
function unlocked() { refresh(); resumePolling(); }
function state(data) { loaded = statuses(data); if (active) draw(); }
BTI18N.onChange(() => { if (active) draw(); });
const refreshBtn = document.getElementById("mcat-refresh");
if (refreshBtn) refreshBtn.addEventListener("click", refresh);
const gridEl = $("#mcat-grid");
if (gridEl) { gridEl.addEventListener("click", onAction); gridEl.addEventListener("toggle", onToggle, true); }
const dirEl = $("#mcat-dir");
if (dirEl) {
  dirEl.addEventListener("click", onDirAction);
  dirEl.addEventListener("input", onDirInput);
  dirEl.addEventListener("keydown", onDirKey);
}
return { start, stop, state, unlocked, download: requestDownload, cancel: cancelDownload, pause: pauseDownload, resume: resumeDownload };
})();
