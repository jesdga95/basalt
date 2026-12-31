"use strict";
/* The Models view: every model the docs list, with the packs found on this machine and the ones the config loads, from
   /api/model-catalog. A model with no pack here can be downloaded: the page asks /api/model-catalog/download, polls
   /api/model-catalog/downloads for the progress, pauses through /api/model-catalog/download/pause and resumes or
   cancels through /api/model-catalog/download/resume|cancel. A pack on disk joins the --config file through
   /api/model-catalog/config (the next start loads it) and is deleted through /api/model-catalog/delete once the
   console's dialog is confirmed — with the config's entries that name it. It registers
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
const DOWNLOAD_SLOW_MS = 15000;   // while no transfer runs, another page may start one: look as often as the catalog
const KIND = { moe: 'models.kindMoe', dense: 'models.kindDense' };
const INPUT = { text: 'models.inputText', image: 'models.inputImage', video: 'models.inputVideo' };
/* the image and video marks of the facts line: the model list's own icons (topbar.js), text is the default and stays off it */
const INPUT_ICON = {
  image: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="1.5"/><circle cx="8.5" cy="10" r="1.5"/><path d="m4 17 5-4 4 3 3-2.5 4 3.5"/></svg>`,
  video: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="6" width="13" height="12" rx="1.5"/><path d="m16 10.5 5-3v9l-5-3z"/></svg>`,
};
const DOCS_BLOB = "https://github.com/jesdga95/basalt/blob/main/docs/";
/* the card's status and action icons: 16 px, stroke currentColor, decorative (the badge carries the label) */
const ICON = {
  downloaded: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6"/><path d="M5.2 8.2l2 2 3.6-4.2"/></svg>`,
  notDownloaded: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.5v7.5M5 7.2 8 10.2l3-3M3 13.5h10"/></svg>`,
  loaded: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8.8 1.8 3.6 8.8h3.4l-.8 5.4 5.2-7h-3.4z"/></svg>`,
  configured: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M10.3 5.3L10.5 2.9L13.5 2.9L13.7 5.3L15.6 6.1L17.3 4.5L19.5 6.7L17.9 8.4L18.7 10.3L21.1 10.5L21.1 13.5L18.7 13.7L17.9 15.6L19.5 17.3L17.3 19.5L15.6 17.9L13.7 18.7L13.5 21.1L10.5 21.1L10.3 18.7L8.4 17.9L6.7 19.5L4.5 17.3L6.1 15.6L5.3 13.7L2.9 13.5L2.9 10.5L5.3 10.3L6.1 8.4L4.5 6.7L6.7 4.5L8.4 6.1z"/><circle cx="12" cy="12" r="2.9"/></svg>`,
  delete: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M3 4.7h10M6.2 4.7V3h3.6v1.7M4.5 4.7l.6 8.3h5.8l.6-8.3M6.8 7.3v3.8M9.2 7.3v3.8"/></svg>`,
  restart: `<svg class="ic" viewBox="0 0 24 24" aria-hidden="true"><path d="M19.6 13.4a7.8 7.8 0 1 1-1.9-6.7L20 9M20 4.2V9h-4.8"/></svg>`,
  download: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.5v7.5M5 7.2 8 10.2l3-3M3 13.5h10"/></svg>`,
  unload: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 10.2V2.7M5 5.5 8 2.5l3 3M3 13.5h10"/></svg>`,
  spinner: `<svg class="ic spin" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.2a5.8 5.8 0 1 0 5.8 5.8"/></svg>`,
  pause: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M6 3.5v9M10 3.5v9"/></svg>`,
  play: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M5 3.2 12 8l-7 4.8z"/></svg>`,
  cancel: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg>`,
  warn: `<svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 2.2 14.2 13H1.8z"/><path d="M8 6.4v3.2M8 11.3v.1"/></svg>`,
};
let active = false, catalog = null, error = "", timer = null, loaded = new Set(), expanded = new Set();
let downloads = {}, pending = new Set(), starting = new Set(), progressTimer = null, pollSeq = 0, downloadsRunning = false;
let servePend = new Set(), serveErr = {};
let configing = new Set(), deleting = new Set(), packErr = {};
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
function serveButton(pack) {
  const s = pack.serve, alias = pack.alias || "";
  if (!s || !alias) return "";
  if (s.loading || servePend.has(alias)) {
    return `<button type="button" class="btn q sm" disabled>${ICON.spinner}<span>${esc(BTI18N.t('ui.loading'))}</span></button>`;
  }
  if (pack.size == null && !s.loaded) return "";   // a missing file cannot be loaded; a loaded one can still unload
  const act = s.loaded ? "unload" : "load";
  return `<button type="button" class="btn sm" data-act="${act}" data-serve="${esc(alias)}">${act === "unload" ? ICON.unload : ICON.download}<span>${esc(BTI18N.t(act === "unload" ? 'ui.unload' : 'ui.load'))}</span></button>`;
}

/* a pack's configured state: the blue gear of a pack the config names, the grey one of a pack only on disk */
function configBadge(pack) {
  const key = pack.registered ? 'models.config' : 'models.onDisk';
  return `<span class="mstate sm${pack.registered ? " cfg" : ""}" role="img" aria-label="${esc(BTI18N.t(key))}" title="${esc(BTI18N.t(key))}">${ICON.configured}</span>`;
}

function liveBadge(pack) {
  return pack && pack.serve && pack.serve.loaded
    ? `<span class="mstate hot" role="img" aria-label="${esc(BTI18N.t('ui.loaded'))}" title="${esc(BTI18N.t('ui.loaded'))}">${ICON.loaded}</span>` : "";
}

function configButton(pack) {
  const label = `<span>${esc(BTI18N.t('models.configAdd'))}</span>`;
  if (configing.has(pack.path)) return `<button type="button" class="btn q sm" disabled>${ICON.spinner}${label}</button>`;
  return `<button type="button" class="btn sm" data-act="config" data-path="${esc(pack.path)}">${ICON.configured}${label}</button>`;
}

function deleteButton(pack) {
  const label = esc(BTI18N.t('models.delete'));
  const busy = deleting.has(pack.path);
  return `<button type="button" class="btn q sm mdel" data-act="delete" data-path="${esc(pack.path)}" aria-label="${label}" title="${label}"${busy ? " disabled" : ""}>${busy ? ICON.spinner : ICON.delete}</button>`;
}

/* a pack's row: its configured state, what can be done with it — load or unload where the config names it, else add
   it to the config, and delete it (with its config entries) — and its file. A pack the config names but the server
   does not serve yet waits for a restart, which the row says. */
function packRow(pack, live) {
  const acts = [live, serveButton(pack)];
  if (pack.size != null && !pack.registered && catalog && catalog.configured) {
    acts.push(configButton(pack));     // no --config file: nothing to add it to
  }
  if (pack.size != null || pack.registered) {
    acts.push(deleteButton(pack));     // a config entry naming a file that is gone can still leave
  }
  const buttons = acts.filter(Boolean).join("");
  const why = packErr[pack.path];
  const serveWhy = pack.alias ? serveErr[pack.alias] : "";
  const restart = pack.registered && pack.size != null && !pack.serve
    ? `<p class="mnote">${ICON.restart}<span>${esc(BTI18N.t('models.restartToLoad'))}</span></p>` : "";
  return `<div class="mpack">
      <span class="mfile">${esc(pack.alias || pack.file)}</span>
      ${configBadge(pack)}
      ${buttons ? `<span class="mserve">${buttons}</span>` : ""}
      <span class="mmeta">${esc(pack.file)}${pack.size != null ? ` · ${esc(gib(pack.size))}` : ""}</span>
      ${restart}
      ${why ? `<p class="mfail">${ICON.warn}<span>${esc(BTI18N.t('models.packFailed', { why }))}</span></p>` : ""}
      ${serveWhy ? `<p class="mfail">${ICON.warn}<span>${esc(BTI18N.t('models.serveFailed', { why: serveWhy }))}</span></p>` : ""}
    </div>`;
}

/* the packs no documented model claims: the config's own entries, listed under the cards */
function localSection() {
  const local = (catalog && catalog.local) || [];
  if (!local.length) return "";
  const rows = local.map(pack => packRow(pack, liveBadge(pack))).join("");
  return `<section class="mlocal" aria-label="${esc(BTI18N.t('models.localTitle'))}">
    <h2 class="mlocal-title">${esc(BTI18N.t('models.localTitle'))} <span class="mlocal-count">${int(local.length)}</span></h2>
    <p class="mlocal-hint">${esc(BTI18N.t('models.localHint'))}</p>
    <div class="mlocal-list">${rows}</div>
  </section>`;
}

function downloadBlock(model) {
  if (model.downloaded || !model.pack) return "";
  const rec = downloads[model.id];
  const name = esc(model.name || model.id);
  const waiting = pending.has(model.id) && (!rec || (starting.has(model.id)
    && rec.state !== "resolving" && rec.state !== "downloading"));
  if (waiting) {
    return `<div class="mdown"><p class="mprogline"><span class="mstat">${ICON.spinner}<span>${esc(BTI18N.t('models.starting'))}</span></span></p></div>`;
  }
  if (rec && (rec.state === "resolving" || rec.state === "downloading")) {
    const total = rec.total || 0, done = rec.done || 0;
    const pct = total ? Math.min(100, Math.floor((done * 100) / total)) : 0;
    const line = rec.state === "resolving"
      ? BTI18N.t('models.starting')
      : BTI18N.t('models.progress', { percent: pct, done: gib(done), total: total ? gib(total) : "?" });
    const speed = rec.state === "downloading" && rec.speed > 0 ? BTI18N.t('models.speed', { n: rate(rec.speed) }) : "";
    return `<div class="mdown">
      <div class="mprog" role="progressbar" aria-label="${name}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="transform:scaleX(${pct / 100})"></i></div>
      <div class="mprogline"><span class="mstat">${rec.state === "resolving" ? ICON.spinner : ICON.download}<span>${esc(line)}</span></span>${speed ? `<span>${esc(speed)}</span>` : ""}<span class="macts"><button type="button" class="btn q sm" data-act="pause" data-model="${esc(model.id)}">${ICON.pause}<span>${esc(BTI18N.t('models.pause'))}</span></button><button type="button" class="btn q sm" data-act="cancel" data-model="${esc(model.id)}">${ICON.cancel}<span>${esc(BTI18N.t('models.cancel'))}</span></button></span></div>
    </div>`;
  }
  if (rec && rec.state === "paused") {
    const total = rec.total || 0, done = rec.done || 0;
    const pct = total ? Math.min(100, Math.floor((done * 100) / total)) : 0;
    const line = total
      ? BTI18N.t('models.progress', { percent: pct, done: gib(done), total: gib(total) })
      : BTI18N.t('models.paused');
    return `<div class="mdown">
      <div class="mprog" role="progressbar" aria-label="${name}" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${pct}"><i style="transform:scaleX(${pct / 100})"></i></div>
      <div class="mprogline"><span class="mstat">${ICON.pause}<span>${esc(BTI18N.t('models.paused'))}</span></span><span>${esc(line)}</span>
        <span class="macts"><button type="button" class="btn sm" data-act="resume" data-model="${esc(model.id)}">${ICON.play}<span>${esc(BTI18N.t('models.resume'))}</span></button><button type="button" class="btn q sm" data-act="cancel" data-model="${esc(model.id)}">${ICON.cancel}<span>${esc(BTI18N.t('models.cancel'))}</span></button></span></div>
    </div>`;
  }
  if (rec && rec.state === "failed") {
    return `<div class="mdown"><p class="mfail" role="alert">${ICON.warn}<span>${esc(BTI18N.t('models.downloadFailed', { why: rec.error || "" }))}</span></p>` +
      `<button type="button" class="btn sm" data-act="download" data-model="${esc(model.id)}">${ICON.download}<span>${esc(BTI18N.t('models.download'))}</span></button></div>`;
  }
  return `<div class="mdown"><button type="button" class="btn sm" data-act="download" data-model="${esc(model.id)}">${ICON.download}<span>${esc(BTI18N.t('models.download'))}</span></button></div>`;
}

function card(model) {
  const packs = model.packs || [];
  const kind = KIND[model.type] ? BTI18N.t(KIND[model.type]) : model.type;
  const context = ctx(model.maxContext);
  const inputs = (model.input || []).map(i => INPUT[i] ? BTI18N.t(INPUT[i]) : i).join(" · ");
  const badge = model.downloaded
    ? `<span class="mstate done" role="img" aria-label="${esc(BTI18N.t('models.badgeDownloaded'))}" title="${esc(BTI18N.t('models.badgeDownloaded'))}">${ICON.downloaded}</span>`
    : `<span class="mstate" role="img" aria-label="${esc(BTI18N.t('models.badgeNotDownloaded'))}" title="${esc(BTI18N.t('models.badgeNotDownloaded'))}">${ICON.notDownloaded}</span>`;
  const isLive = packs.some(p => loaded.has(p.alias) || (p.serve && p.serve.loaded));
  const live = isLive ? `<span class="mstate hot" role="img" aria-label="${esc(BTI18N.t('ui.loaded'))}" title="${esc(BTI18N.t('ui.loaded'))}">${ICON.loaded}</span>` : "";
  const configured = model.configured
    ? `<span class="mstate cfg" role="img" aria-label="${esc(BTI18N.t('models.config'))}" title="${esc(BTI18N.t('models.config'))}">${ICON.configured}</span>` : "";
  const subParts = [kind, context, model.drafter].filter(Boolean).map(v => `<span>${esc(v)}</span>`);
  const inputIcons = (model.input || []).filter(i => INPUT_ICON[i]);
  if (inputIcons.length) subParts.push(`<span class="minputs">${inputIcons.map(i =>
    `<span class="minput" role="img" aria-label="${esc(BTI18N.t(INPUT[i]))}" title="${esc(BTI18N.t(INPUT[i]))}">${INPUT_ICON[i]}</span>`).join("")}</span>`);
  const sub = subParts.join(`<i class="msep" aria-hidden="true">·</i>`);
  const spec = [[BTI18N.t('models.fType'), esc(kind)], [BTI18N.t('models.fContext'), esc(context)]];
  if (model.drafter) spec.push([BTI18N.t('models.fDrafter'), esc(model.drafter)]);
  if (inputs) spec.push([BTI18N.t('models.fInputs'), esc(inputs)]);
  if (model.precision) spec.push([BTI18N.t('models.fPrecision'),
    `<a href="${esc(DOCS_BLOB + model.precision)}" target="_blank" rel="noopener">${esc(BTI18N.t('models.docs'))}</a>`]);
  if (model.pack) spec.push([BTI18N.t('models.fPack'),
    `<a href="${esc(model.pack)}" target="_blank" rel="noopener">${esc(BTI18N.t('models.repo'))}</a>`]);
  const specHtml = spec.map(([k, v]) => `<div class="mcell"><dt>${esc(k)}</dt><dd>${v}</dd></div>`).join("");
  const rows = packs.map(p => packRow(p, "")).join("");
  return `<details class="mcard" role="listitem"${isLive ? ' data-live="1"' : ""} data-model="${esc(model.id)}"${expanded.has(model.id) ? " open" : ""}>
    <summary class="mhead"><h2>${esc(model.name || model.id)}</h2><div class="msub">${sub}</div><div class="mflags">${badge}${configured}${live}</div></summary>
    <div class="mcard-body">
      <dl class="mspec">${specHtml}</dl>
      <div class="mbody">${rows || `<p class="mempty">${esc(BTI18N.t('models.noPack'))}</p>`}</div>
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
    const err = dirError ? `<span class='mdir-err' role='alert'>${esc(dirError)}</span>` : '';
    return `<div class='mdir-edit'>
      <label class='mdir-lab' for='mcat-dir-input'>${label}</label>
      <input id='mcat-dir-input' name='model-dir' type='text' autocomplete='off' spellcheck='false' value='${esc(dirInput)}'${off}>
      <button type='button' class='btn sm' data-dir-act='save'${off}>${esc(BTI18N.t(dirBusy ? 'models.dirSaving' : 'models.dirSave'))}</button>
      <button type='button' class='btn q sm' data-dir-act='cancel'${off}>${esc(BTI18N.t('models.dirCancel'))}</button>
      ${reset}${err}
    </div>`;
  }
  const reset = catCustom ? `<button type='button' class='btn q sm' data-dir-act='reset'>${esc(BTI18N.t('models.dirReset'))}</button>` : '';
  const ok = dirSaved ? `<span class='mdir-ok'>${esc(BTI18N.t('models.dirScanned', { n: int(dirSaved) }))}</span>` : '';
  const err = dirError ? `<span class='mdir-err' role='alert'>${esc(dirError)}</span>` : '';
  return `<div class='mdir-view'>
    <span class='mdir-lab'>${label}</span>
    <code class='mdir-path' title='${esc(dir)}'>${esc(dir)}</code>
    <button type='button' class='btn q sm' data-dir-act='edit'>${esc(BTI18N.t('models.dirEdit'))}</button>
    ${reset}${ok}${err}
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
  const dirEl = $("#mcat-dir"), localEl = $("#mcat-local");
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
  if (localEl) set(localEl, catalog && !error ? localSection() : "");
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
  const seq = ++pollSeq;
  try {
    const r = await fetch("api/model-catalog/downloads", { cache: "no-store", headers: headers() });
    if (seq !== pollSeq || !active) return;
    if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
    const body = await r.json();
    if (seq !== pollSeq || !active) return;
    if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    BTLock.hide();
    const previous = downloads;
    downloads = body.downloads || {};
    let settled = Object.keys(downloads).some(id =>
      downloads[id].state === "done" && (!previous[id] || previous[id].state !== "done"));
    for (const id of Array.from(pending)) if (downloads[id] && !starting.has(id)) {
      pending.delete(id);
      if (downloads[id].state === "done") settled = true;   // the POST can overtake the first poll, which then never sees it running
    }
    draw();
    const running = pending.size > 0 || Object.values(downloads).some(d => d.state === "downloading" || d.state === "resolving");
    if (running) { downloadsRunning = true; progressTimer = setTimeout(pollDownloads, DOWNLOAD_POLL_MS); return; }
    if (downloadsRunning || settled) { downloadsRunning = false; refresh(); }   // the transfer left the running state: the pack list changed
    progressTimer = setTimeout(pollDownloads, DOWNLOAD_SLOW_MS);
  } catch (e) {
    if (active && seq === pollSeq) progressTimer = setTimeout(pollDownloads, DOWNLOAD_POLL_MS * 3);
  }
}

async function requestDownload(id) {
  if (!id || pending.has(id)) return;
  pending.add(id);
  starting.add(id);
  delete downloads[id];
  draw();
  try {
    const response = fetch("api/model-catalog/download", { method: "POST", cache: "no-store",
      headers: Object.assign({ "Content-Type": "application/json" }, headers()),
      body: JSON.stringify({ model: id }) });
    pollDownloads();      // the lookup can take a while: keep showing the resolving record it already holds
    const r = await response;
    const body = await r.json().catch(() => ({}));
    if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
    if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    starting.delete(id);
    pollDownloads();
  } catch (e) {
    starting.delete(id);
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

/* a pack on disk joins the --config file: the server loads it at its next start, so the row says the restart waits.
   A row is its file's path, so two folders holding a pack of the same name keep their own. */
async function requestConfig(path) {
  if (!path || configing.has(path)) return;
  configing.add(path);
  delete packErr[path];
  draw();
  try {
    const r = await fetch("api/model-catalog/config", { method: "POST", cache: "no-store",
      headers: Object.assign({ "Content-Type": "application/json" }, headers()),
      body: JSON.stringify({ path }) });
    const body = await r.json().catch(() => ({}));
    if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
    if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    BTLock.hide();
    catalog = body; error = "";
  } catch (e) {
    packErr[path] = e.message || String(e);
  }
  configing.delete(path);
  draw();
}

/* the pack of a row, wherever the page lists it: its configured state names the dialog a delete asks in */
function findPack(path) {
  for (const m of (catalog && catalog.models) || []) {
    const pack = (m.packs || []).find(p => p.path === path);
    if (pack) return pack;
  }
  return ((catalog && catalog.local) || []).find(p => p.path === path) || null;
}

/* deleting a pack on disk asks first, in the console's own dialog; a pack the config names leaves it too */
async function requestDelete(path) {
  if (!path || deleting.has(path)) return;
  const box = BTViews.console, pack = findPack(path);
  const ask = pack && pack.registered ? "models.deleteAskConfig" : "models.deleteAsk";
  const yes = box && box.confirm
    ? await box.confirm({ title: ask, yes: "models.delete", no: "models.cancel" }) : false;
  if (!yes) return;
  deleting.add(path);
  delete packErr[path];
  draw();
  try {
    const r = await fetch("api/model-catalog/delete", { method: "POST", cache: "no-store",
      headers: Object.assign({ "Content-Type": "application/json" }, headers()),
      body: JSON.stringify({ path }) });
    const body = await r.json().catch(() => ({}));
    if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t('models.needKey')); }
    if (!r.ok) throw new Error((body.error && body.error.message) || `HTTP ${r.status}`);
    BTLock.hide();
    catalog = body; error = "";
  } catch (e) {
    packErr[path] = e.message || String(e);
  }
  deleting.delete(path);
  draw();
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
  if (act === "config") return requestConfig(btn.getAttribute("data-path"));
  if (act === "delete") return requestDelete(btn.getAttribute("data-path"));
  if (!id) return;
  if (act === "download") requestDownload(id);
  else if (act === "cancel") cancelDownload(id);
  else if (act === "pause") pauseDownload(id);
  else if (act === "resume") resumeDownload(id);
}

function resumePolling() { pollDownloads(); }
function start() { active = true; draw(); refresh(); resumePolling(); }
function stop() { active = false; pollSeq++; downloadsRunning = false; clearTimeout(timer); clearTimeout(progressTimer); progressTimer = null; }
function unlocked() { refresh(); resumePolling(); }
function state(data) { loaded = statuses(data); if (active) draw(); }
BTI18N.onChange(() => { if (active) draw(); });
const refreshBtn = document.getElementById("mcat-refresh");
if (refreshBtn) refreshBtn.addEventListener("click", refresh);
const gridEl = $("#mcat-grid");
if (gridEl) { gridEl.addEventListener("click", onAction); gridEl.addEventListener("toggle", onToggle, true); }
const localList = $("#mcat-local");
if (localList) localList.addEventListener("click", onAction);
const dirEl = $("#mcat-dir");
if (dirEl) {
  dirEl.addEventListener("click", onDirAction);
  dirEl.addEventListener("input", onDirInput);
  dirEl.addEventListener("keydown", onDirKey);
}
return { start, stop, state, unlocked, download: requestDownload, cancel: cancelDownload, pause: pauseDownload, resume: resumeDownload };
})();
