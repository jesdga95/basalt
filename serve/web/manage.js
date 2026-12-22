"use strict";
/* The Manage view: the configured models (load, unload, sleep, the same controls the top bar's menu has), the packs the
   Hugging Face repos offer (a download with progress and sha256 checks, then registered into the config) and the
   settings the config file holds (edited and saved through the server's own config checks; every setting applies when
   the server restarts). Registers with shell.js like monitor.js: start() when shown, stop() when hidden; the catalog
   and the download job are polled here, the model rows come from the one state stream. */
(globalThis.BTViews ??= {}).manage = (() => {
const $ = s => document.querySelector(s);
const apiKey = () => BTLock.key();
const headers = () => apiKey() ? { Authorization: `Bearer ${apiKey()}` } : {};
let active = false;                    // shown: the only time the polls run
let tab = "installed";                 // installed, catalog, settings
let packs = null, packsErr = null;     // the catalog's last answer, and what reading it said
let job = null;                        // the download job's last snapshot
let registering = null;                // the finished pack waiting for its alias: {file, alias, bytes}
let cfg = null, cfgErr = null;         // the config as on disk, and what reading it said
let dirty = false, savedNote = null;   // unsaved edits, and the last save's changed list
let saveErr = null, restartErr = null; // what the server refused, shown beside the Save and Restart buttons
let restarting = false;                // a restart was asked: the page waits for the server to come back
let deleting = null;                   // a delete being confirmed: {file, step, plan}
let delErr = null;                     // what the server refused about it, read inside the card
let settingsSel = 0;                   // which model entry the settings tab edits
let pending = [];                      // saved changes that wait for the restart to take effect
let unreg = null;                      // an unregister armed for its second click: {alias, until}
let caps = {};                         // the engine's word on a pack: {alias: {modes, kv_supported}}
let dd = null;                         // an open dropdown: { key } for setting rows, "__add" for the add-a-setting list
let addPick = {};                      // the add-a-setting picker's chosen key per control id
let timer = 0, catalogRound = 0, cfgRound = 0;   // one guard per refresher: they run side by side, not in each other's way

const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const set = (el, h) => { if (el._h !== h) { el.innerHTML = h; el._h = h; } };
const gib = n => typeof n === "number" && n > 0 ? BTI18N.num(Math.round(n / 1024 ** 3)) : null;
const speed = n => typeof n === "number" && n > 0 ? `${BTI18N.num(Math.round(n / 1024 ** 2))} MB/s` : "";
const bar = f => `<div class="mgr-bar"><i style="width:${(Math.min(Math.max(f || 0, 0), 1) * 100).toFixed(1)}%"></i></div>`;

async function get(path) {
  const r = await fetch(path, { cache: "no-store", headers: headers() });
  if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t("manage.needsApiKey")); }
  const body = await r.json();
  if (!r.ok) throw new Error(body.error?.message ?? `HTTP ${r.status}`);
  BTLock.hide();
  return body;
}
async function post(path, body) {
  const r = await fetch(path, { method: "POST", cache: "no-store",
    headers: { ...headers(), "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (r.status === 401) { BTLock.show(!!apiKey()); throw new Error(BTI18N.t("manage.needsApiKey")); }
  const out = await r.json();
  if (!r.ok) throw new Error(out.error?.message ?? `HTTP ${r.status}`);
  BTLock.hide();
  return out;
}

/* ---------- installed: the configured models, the top bar's controls ---------- */
function drawInstalled() {
  const M = typeof BTBar !== "undefined" && BTBar ? BTBar.snapshot() : null;
  const models = (M && M.models) || [];
  const el = $("#mgr-installed");
  if (!cfg) refreshConfig();                       // the delete button names the pack file; it comes from the config
  const entryOf = id => ((cfg && cfg.config && cfg.config.models) || []).find(e => e.alias === id);
  if (!models.length) { set(el, `<p class="mgr-none">${esc(BTI18N.t("manage.noModels"))}</p>`); return; }
  set(el, models.map(m => {
    const c = m.basalt || {}, word = m.asleep && m.status.value === "loaded" ? BTI18N.t("ui.asleep")
      : BTI18N.stateLabel(m.status.value);
    const busy = m.status.value === "loading" || m.status.value === "starting";
    const loaded = m.status.value === "loaded";
    const off = busy ? " disabled" : "";
    const e = entryOf(m.id), pack = e ? String(e.model || "").split("/").pop() : "";
    const err = m.status.value === "failed" && (m.status.error || "") ? `<div class="mgr-err">${esc(m.status.error)}</div>` : "";
    return `<div class="mgr-row">
      <div class="mgr-name"><b>${esc(m.id)}</b><span class="state" data-s="${esc(m.status.value)}">${esc(word)}</span></div>
      ${err}
      <div class="mgr-facts">${[m.context_length ? BTI18N.num(m.context_length) : "", c.kv ? `KV ${esc(c.kv)}` : "",
        c.gpus ? `${esc(c.gpus)} GPU` : ""].filter(Boolean).map(s => `<span>${esc(s)}</span>`).join("")}</div>
      <div class="mgr-acts">
        ${loaded ? `<button type="button" class="btn q sm" data-do="unload" data-m="${esc(m.id)}"${off}>${esc(BTI18N.t("topbar.unload"))}</button>` : ""}
        ${!loaded && m.status.value !== "loading" ? `<button type="button" class="btn sm" data-do="load" data-m="${esc(m.id)}">${esc(BTI18N.t("ui.load"))}</button>` : ""}
        ${loaded && !m.asleep ? `<button type="button" class="btn q sm" data-do="sleep" data-m="${esc(m.id)}"${off}>${esc(BTI18N.t("topbar.sleepModel"))}</button>` : ""}
        ${loaded && m.asleep ? `<button type="button" class="btn q sm" data-do="wake" data-m="${esc(m.id)}"${off}>${esc(BTI18N.t("topbar.wakeModel"))}</button>` : ""}
        ${pack && !deleting && !restarting ? `<button type="button" class="btn q sm danger" data-do="del" data-file="${esc(pack)}">${esc(BTI18N.t("manage.delete"))}</button>` : ""}
        ${pack && cfg.config.models.length > 1 ? `<button type="button" class="btn q sm" data-do="unreg" data-alias="${esc(m.id)}">${esc(BTI18N.t("manage.unregister"))}</button>` : ""}
      </div></div>`;
  }).join("")
    + `<p class="mgr-note">${esc(BTI18N.t("manage.registeredNote"))}</p>`);
}

/* ---------- catalog: the packs the repos offer, the engine maker's first, then a model's other makers ---------- */
function packName(p) { return p.model || p.file.replace(/\.basalt$/, ""); }
function partsNote(p) {
  return p.part_count > 1 ? BTI18N.t("manage.parts", { n: p.part_count }) : "";
}
/* the pending changes in words: the server's paths (`models[2].kv`, `engine.max-context`, `models[4] added (alias)`)
   grouped per model and section, so the callout names the settings rather than the indexes */
function humanizeChanges() {
  const lines = [], groups = new Map();   // model index -> { added, removed, keys[] }, in first-seen order
  for (const c of pending) {
    let m = /^models\[(\d+)\] (added|removed) \((.*)\)$/.exec(c);
    if (m) { const g = groups.get(+m[1]) || { keys: [] }; g[m[2]] = m[3]; groups.set(+m[1], g); continue; }
    m = /^models\[(\d+)\]\.([-\w]+)$/.exec(c);
    if (m) { const g = groups.get(+m[1]) || { keys: [] }; g.keys.push(m[2]); groups.set(+m[1], g); continue; }
    m = /^(server|engine)\.([-\w]+)$/.exec(c);
    if (m) { lines.push(`${m[1]}: ${m[2]}`); continue; }
    lines.push(c);
  }
  const aliasOf = i => (cfg && cfg.config && cfg.config.models && cfg.config.models[i] || {}).alias || `#${i}`;
  for (const [i, g] of groups) {
    const a = aliasOf(i);
    const head = g.added ? `added ${g.added}` : g.removed ? `removed ${g.removed}` : a;
    lines.push(g.keys.length ? `${head}: ${g.keys.join(", ")}` : head);
  }
  return lines;
}
function restartCallout() {
  if (restarting) return `<div class="mgr-callout"><b>${esc(BTI18N.t("manage.restartTitle"))}</b>
    <p>${esc(BTI18N.t("manage.restarting"))}</p></div>`;
  if (!pending.length) return "";
  const err = restartErr ? `<p class="mgr-err">${esc(restartErr)}</p>` : "";
  const lines = humanizeChanges().map(l => `<p class="mono">${esc(l)}</p>`).join("");
  return `<div class="mgr-callout"><b>${esc(BTI18N.t("manage.restartTitle"))}</b>
    <p>${esc(BTI18N.t("manage.restartNote"))}</p>
    ${err}${lines}
    <div class="mgr-acts"><button type="button" class="btn" data-do="restart">${esc(BTI18N.t("manage.restartNow"))}</button></div></div>`;
}
function deleteCard() {
  if (!deleting) return "";
  const ask = title => `<div class="mgr-callout danger"><b>${esc(title)}</b>
    <div class="mgr-acts"><button type="button" class="btn q" data-do="del-no">${esc(BTI18N.t("manage.deleteKeep"))}</button></div></div>`;
  if (!deleting.plan) return ask(BTI18N.t("manage.deleteTitle", { name: deleting.file }));   // the plan is still on its way
  const plan = deleting.plan, gb = gib(plan.bytes);
  const files = [plan.files.join(", "), plan.totals ? "totals" : ""].filter(Boolean).join(" · ");
  if (deleting.step === 1) {
    return `<div class="mgr-callout danger"><b>${esc(BTI18N.t("manage.deleteTitle", { name: deleting.file }))}</b>
      <p>${esc(BTI18N.t("manage.deleteAsk", { n: plan.files.length, gb: gb || "0" }))}${files ? ` <span class="mono">${esc(files)}</span>` : ""}</p>
      <div class="mgr-acts"><button type="button" class="btn danger" data-do="del-yes">${esc(BTI18N.t("manage.deleteNext"))}</button>
        <button type="button" class="btn q" data-do="del-no">${esc(BTI18N.t("manage.deleteKeep"))}</button></div></div>`;
  }
  return `<div class="mgr-callout danger"><b>${esc(BTI18N.t("manage.deleteSure", { name: deleting.file }))}</b>
    <p>${esc(plan.alias ? BTI18N.t("manage.deleteAndEntry", { alias: plan.alias }) : BTI18N.t("manage.deleteOnlyFiles"))}</p>
    ${delErr ? `<p class="mgr-err">${esc(delErr)}</p>` : ""}
    <div class="mgr-acts"><button type="button" class="btn danger" data-do="del-yes">${esc(BTI18N.t("manage.deleteForever"))}</button>
      <button type="button" class="btn q" data-do="del-no">${esc(BTI18N.t("manage.deleteKeep"))}</button></div></div>`;
}
function showCard() {
  const c = $("#mgr-catalog .mgr-callout");          // the asks render at the pane's top: bring them to a thumb's reach
  if (c && c.scrollIntoView) c.scrollIntoView({ block: "center", behavior: "smooth" });
}
function drawCatalog() {
  const el = $("#mgr-catalog");
  if (packsErr && !packs) { set(el, `<p class="mgr-none">${esc(packsErr)}</p>`); return; }
  if (!packs) { set(el, `<p class="mgr-none">${esc(BTI18N.t("manage.readingCatalog"))}</p>`); return; }
  const byRepo = new Map();
  const local = [];
  for (const p of packs.packs) {
    if (p.local) { local.push(p); continue; }
    if (!byRepo.has(p.repo)) byRepo.set(p.repo, []);
    byRepo.get(p.repo).push(p);
  }
  let h = deleteCard() + restartCallout();
  const badge = (text, ok) => `<span class="mgr-badge${ok ? " ok" : ""}">${esc(text)}</span>`;
  const row = p => {
    const size = gib(p.bytes) ? `${gib(p.bytes)} GB` : "";
    const tags = [p.quant ? badge(p.quant) : "",
      p.local ? "" : p.official ? badge(BTI18N.t("manage.official")) : "",
      p.installed ? badge(BTI18N.t("manage.onDisk"), true) : "",
      p.alias ? badge(BTI18N.t("manage.registeredAs", { alias: p.alias }), true) : "",
      partsNote(p) ? badge(partsNote(p)) : ""].join("");
    const pulls = job && job.state === "downloading";
    const jobFor = pulls && job.files.some(f => (p.files || []).some(x => x.name === f.name));
    const name = `<div class="mgr-name"><b>${esc(packName(p))}</b>` +
      (p.max_context ? `<span>${esc(BTI18N.num(p.max_context))}</span>` : "") + "</div>";
    const facts = `<div class="mgr-facts"><span>${esc(size)}</span>` +
      (p.max_gpus ? `<span>up to ${BTI18N.num(p.max_gpus)} GPUs</span>` : "") +
      (p.input || []).filter(x => x !== "text").map(x => `<span>${esc(x)}</span>`).join("") + "</div>";
    const prog = !jobFor ? "" : `<div class="mgr-prog">${bar(job.done / (job.total || 1))}<span>` +
      esc(BTI18N.t("manage.downloading", { percent: job.percent ?? 0 })) + " " + esc(speed(job.bytes_per_s)) + "</span></div>";
    const armed = unreg && unreg.alias === p.alias && Date.now() < unreg.until;
    const acts = p.installed
      ? `${p.alias ? `<button type="button" class="btn q sm${armed ? " danger" : ""}" data-do="unreg" data-alias="${esc(p.alias)}">${esc(armed ? BTI18N.t("manage.unregisterSure") : BTI18N.t("manage.unregister"))}</button>`
                    : `<button type="button" class="btn q sm" data-do="reg" data-file="${esc(p.file)}">${esc(BTI18N.t("manage.register"))}</button>`}`
        + `<button type="button" class="btn q sm danger" data-do="del" data-file="${esc(p.file)}"${restarting ? " disabled" : ""}>${esc(BTI18N.t("manage.delete"))}</button>`
      : jobFor
      ? `<button type="button" class="btn q sm danger" data-do="cancel">Cancel</button>`
      : `<button type="button" class="btn sm" data-do="pull" data-repo="${esc(p.repo)}" data-file="${esc(p.file)}"` +
        (pulls ? " aria-disabled=\"true\"" : "") + `>${esc(BTI18N.t("manage.download"))}</button>`;
    return `<div class="mgr-row">${name}<div class="mgr-mid">${facts}<div class="mgr-tags">${tags}</div></div>${prog}<div class="mgr-acts">${acts}</div></div>`;
  };
  for (const [repo, list] of byRepo) {
    h += `<h3 class="mgr-repo">${esc(repo.split("/")[0])}<span>${esc(repo.split("/")[1])}</span></h3>`;
    h += list.map(row).join("");
  }
  if (local.length) h += `<h3 class="mgr-repo">${esc(BTI18N.t("manage.localSection"))}</h3>` + local.map(row).join("");
  h = registerCard() + h;
  set(el, (h || `<p class="mgr-none">${esc(BTI18N.t("manage.noPacks"))}</p>`));
}

function registerCard() {
  if (!registering) return "";
  return `<div class="mgr-reg">
    <h3>${esc(BTI18N.t("manage.registerTitle"))}</h3>
    <p>${esc(registering.file)}</p>
    <label class="mgr-field"><span>${esc(BTI18N.t("manage.registerAlias"))}</span>
      <input id="mgr-alias" type="text" value="${esc(registering.alias)}" autocomplete="off" spellcheck="false"></label>
    <div class="mgr-acts"><button type="button" class="btn" data-do="register">${esc(BTI18N.t("manage.register"))}</button>
      <button type="button" class="btn q" data-do="dismiss">${esc(BTI18N.t("manage.later"))}</button></div>
    <p class="mgr-note">${esc(BTI18N.t("manage.registerNote"))}</p></div>`;
}

/* ---------- settings: the config file's object, edited in place ---------- */
const EDITABLE = new Set(["alias", "kv", "max-context", "spec", "gpu", "gpu-mode", "gpu-share", "max-running",
  "vision", "drafter", "kv-pool", "idle-unload", "idle-sleep", "min-free-vram-mib", "temperature", "top-p", "top-k",
  "min-p", "seed", "reasoning-effort"]);
function field(sector, path, key, value, choices) {
  const id = `mgr-f-${sector}-${path}-${key}`.replace(/[^\w-]/g, "_");
  const name = `${sector}${path !== "" ? `[${path}]` : ""}.${key}`;
  let control;
  if (choices && choices.values && choices.values.length) {
    if (!choices.values.includes(String(value ?? ""))) choices.values.unshift(String(value ?? ""));
    const cur = String(value ?? "");
    const chev = `<svg class="mgr-chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>`;
    const opts = choices.values.map(v =>
      `<button type="button" class="mgr-dd-opt${v === cur ? " sel" : ""}" role="option" aria-selected="${v === cur}" data-ddpick="${esc(name)}" data-v="${esc(v)}">${esc(v)}</button>`).join("");
    control = `<div class="mgr-dd"><button type="button" class="mgr-dd-btn" data-ddopen="${esc(name)}" aria-haspopup="listbox" aria-expanded="${dd === name ? "true" : "false"}">${esc(cur)}${chev}</button>${dd === name ? `<div class="mgr-dd-list" role="listbox">${opts}</div>` : ""}</div>`;
  } else if (typeof value === "boolean") {
    control = `<input id="${id}" type="checkbox" data-key="${esc(name)}" ${value ? "checked" : ""}>`;
  } else {
    control = `<input id="${id}" type="text" data-key="${esc(name)}" data-was="${esc(JSON.stringify(value ?? ""))}"
      value="${esc(value == null ? "" : String(value))}" autocomplete="off" spellcheck="false">`;
  }
  const rm = key === "alias" ? "" :
    `<button type="button" class="mgr-rm" data-do="rm-setting" data-key="${esc(name)}" title="${esc(BTI18N.t("manage.remove"))}" aria-label="${esc(BTI18N.t("manage.remove") + " " + key)}">×</button>`;
  return `<div class="mgr-field"><span class="mgr-lab"><label for="${id}">${esc(key)}</label></span>
    <span class="mgr-val">${control}${rm}</span>${choices && choices.refused
      ? `<p class="mgr-err">${esc(choices.refused)}</p>` : ""}</div>`;
}
function objectRows(sector, obj, path = "", skip = ["model"], choices) {
  return Object.keys(obj || {}).filter(k => !skip.includes(k) && EDITABLE.has(k)).sort()
    .map(k => field(sector, path, k, obj[k], choices ? choices(k) : null)).join("");
}
/* the options catalog the server sends with the config: a section's add-a-setting list is what the section may hold
   and does not hold yet, each with the type, choices and default the flag table spells */
function optionsFor(sector) {
  const o = (cfg && cfg.options) || {};
  const cat = sector === "models" ? [...(o.entry || []), ...(o.engine || [])] : o[sector] || [];
  return cat.slice().sort((a, b) => a.key.localeCompare(b.key));
}
function addControl(sector, path, obj) {
  const missing = optionsFor(sector).filter(o => !Object.keys(obj || {}).includes(o.key));
  if (!missing.length) return "";
  const ctl = `__add-${sector}-${path}`;
  const chosen = addPick[ctl] && missing.some(o => o.key === addPick[ctl]) ? addPick[ctl] : missing[0].key;
  const chev = `<svg class="mgr-chev" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 6l4 4 4-4" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>`;
  const opts = missing.map(o =>
    `<button type="button" class="mgr-dd-opt${o.key === chosen ? " sel" : ""}" role="option" aria-selected="${o.key === chosen}" data-ddpickadd="${ctl}" data-k="${esc(o.key)}">${esc(o.key)}</button>`).join("");
  return `<div class="mgr-field add"><span>${esc(BTI18N.t("manage.addSetting"))}</span>
    <span class="add"><span class="mgr-dd"><button type="button" class="mgr-dd-btn" data-ddopen="${esc(ctl)}" aria-haspopup="listbox" aria-expanded="${dd === ctl ? "true" : "false"}">${esc(chosen)}${chev}</button>${dd === ctl ? `<div class="mgr-dd-list" role="listbox">${opts}</div>` : ""}</span>
    <button type="button" class="btn q sm" data-do="add-setting" data-sector="${sector}" data-path="${path}" data-addctl="${esc(ctl)}">${esc(BTI18N.t("manage.add"))}</button></span></div>`;
}
async function fetchCaps(alias) {
  caps[alias] = null;                                  // asked: the rows draw as text until the answer lands
  try {
    const r = await get(`api/manage/probe?alias=${encodeURIComponent(alias)}`);
    if (!r.none) caps[alias] = r;
  } catch (_) { /* the rows stay free-text */ }
  if (tab === "settings") drawSettings();
}
function choicesFor(alias, key, current) {
  if (key === "vision") {
    const M = typeof BTBar !== "undefined" && BTBar ? BTBar.snapshot() : null;
    const row = (M && M.models || []).find(x => x.id === alias) || {};
    const reads = ((row.architecture || {}).input_modalities || []).includes("image");
    const values = reads ? ["off", "dynamic"] : ["off"];
    if (current && !values.includes(current)) values.unshift(current);
    return { values, refused: !reads && current && current !== "off" ? "this pack ships no vision" : null };
  }
  const cap = caps[alias];
  if (!cap) return null;
  if (key === "kv" && cap.kv_supported && cap.kv_supported.length) {
    const values = [...cap.kv_supported];
    if (cap.kv_default && !values.includes(cap.kv_default)) values.unshift(cap.kv_default);
    if (current && !values.includes(current)) values.unshift(current);
    return { values, refused: current && !cap.kv_supported.includes(current) ? current : null };
  }
  if (key === "gpu-mode") {
    const modes = cap.modes || {};
    const ok = Object.keys(modes).filter(k => modes[k].ok);
    const refused = current && !ok.includes(current) ? cap.modes[current].reason : null;
    const values = [...ok];
    if (current && !values.includes(current)) values.unshift(current);
    return { values: values.length ? values : [current || "peer"], refused };
  }
  return null;
}
function drawSettings() {
  const el = $("#mgr-settings");
  if (cfgErr && !cfg) { set(el, `<p class="mgr-none">${esc(cfgErr)}</p>`); return; }
  if (!cfg || !cfg.config) { set(el, `<p class="mgr-none">${esc(BTI18N.t("manage.noConfig"))}</p>`); return; }
  const c = cfg.config;
  // which models set an engine key themselves: the engine section says so under the row
  const overridesOf = k => (c.models || [])
    .filter(m => m[k] !== undefined)
    .map(m => m.alias || String(m.model || "").split("/").pop().replace(/\.basalt$/, ""));
  const section = (title, body, cls) => `<h3 class="mgr-repo">${esc(title)}</h3><div class="mgr-sec${cls ? " " + cls : ""}">${body}</div>`;
  const models = c.models || [];
  if (settingsSel >= models.length) settingsSel = 0;
  const m = models[settingsSel];
  const modelPick = models.length > 1
    ? `<div class="mgr-field"><span>${esc(BTI18N.t("manage.chooseModel"))}</span>
       <select id="mgr-model-sel">${models.map((e, i) =>
         `<option value="${i}"${i === settingsSel ? " selected" : ""}>${esc(e.alias || `#${i + 1}`)}</option>`).join("")}</select></div>`
    : "";
  if (m && !caps[m.alias]) fetchCaps(m.alias);
  let h = modelPick;
  if (m) {
    const extra = Object.keys(m).filter(k => !EDITABLE.has(k) && k !== "model");
    h += section(BTI18N.t("manage.modelN", { alias: m.alias || `#${settingsSel + 1}` }),
      `<p class="mgr-note mono">${esc(m.model || "")}</p>`
      + objectRows("models", m, String(settingsSel), ["model"], k => choicesFor(m.alias, k, m[k]))
      + addControl("models", String(settingsSel), m)
      + (extra.length ? `<p class="mgr-note">${esc(BTI18N.t("manage.otherKeys", { keys: extra.join(", ") }))}</p>` : ""));
  }
  const engineOverrides = k => overridesOf(k).length
    ? `<p class="mgr-ovr">${esc(BTI18N.t("manage.overriddenBy", { aliases: overridesOf(k).join(", ") }))}</p>` : "";
  const engineRows = Object.keys(c.engine || {}).sort()
    .map(k => field("engine", "", k, c.engine[k]) + engineOverrides(k)).join("");
  h += section(BTI18N.t("manage.engineSection"), engineRows + addControl("engine", "", c.engine), "alt");
  h += section(BTI18N.t("manage.serverSection"), objectRows("server", c.server, "", ["models-dir", "mock-engine", "script", "tokenizer"]) + addControl("server", "", c.server), "alt");
  h += `<div class="mgr-acts"><button type="button" class="btn" data-do="save"${dirty && !restarting ? "" : " disabled"}>${esc(BTI18N.t("manage.save"))}</button></div>`;
  if (saveErr) h += `<p class="mgr-err">${esc(saveErr)}</p>`;
  if (savedNote && !savedNote.changed.length) h += `<p class="mgr-note">${esc(BTI18N.t("manage.savedNothing"))}</p>`;
  h += restartCallout();
  set(el, h);
}

/* a change marks the page dirty and keeps the value's original JSON type (a number stays a number, a path a string) */
function setValueByKey(key, value) {
  if (!cfg || !cfg.config) return false;
  const parts = key.split(/[\[\].]/).filter(Boolean);
  let o = cfg.config;
  for (let i = 0; i < parts.length - 1; i++) {
    const p = parts[i];
    o = Array.isArray(o) ? (o[+p] ??= {}) : (o[p] ??= {});
  }
  if (o[parts[parts.length - 1]] === undefined) return false;
  o[parts[parts.length - 1]] = value;
  dirty = true;
  const btn = $('[data-do="save"]'); if (btn) btn.disabled = false;
  return true;
}
function onEdit(input) {
  setValueByKey(input.dataset.key, typeOf(input, input.dataset.was));   // no redraw: a keystroke must not steal the field's focus
}
function typeOf(input, was) {
  if (input.type === "checkbox") return input.checked;
  const text = input.value.trim();
  let old = null;
  try { old = JSON.parse(was); } catch (_) { /* absent */ }
  if (typeof old === "number" && /^-?\d+(\.\d+)?$/.test(text)) return Number(text);
  if (text === "" && typeof old === "number") return old;   // emptied: keep the number's place until Save says otherwise
  return text;
}

/* ---------- data ---------- */
async function refreshCatalog() {
  const mine = ++catalogRound;
  try {
    const r = await get("api/manage/catalog");
    if (!active || mine !== catalogRound) return;
    packs = r; packsErr = null;
  } catch (err) { if (!active || mine !== catalogRound) return; packsErr = err.message; }
  drawCatalog(); drawFoot();
}
async function refreshJob() {
  try {
    const r = await get("api/manage/pull/status");
    if (!active) return;
    job = r.job;
  } catch (err) { if (!active) return; job = null; packsErr = err.message; }
  drawCatalog(); drawFoot();
}
async function refreshConfig() {
  const mine = ++cfgRound;
  try {
    const r = await get("api/manage/config");
    if (!active || mine !== cfgRound) return;
    cfg = r; cfgErr = null;
    if (!dirty) { drawSettings(); }
  } catch (err) { if (!active || mine !== cfgRound) return; cfgErr = err.message; if (!dirty) drawSettings(); }
}

/* a delete, asked twice: the first ask shows what goes (files, bytes, the config entry), the second does not come
   back. The plan comes from the server; only its confirm does the deed. */
async function delPlan(file) {
  if (deleting) return;
  deleting = { file, step: 1, plan: null };
  delErr = null;
  tab = "catalog";
  document.querySelectorAll("#mgr-tabs [data-t]").forEach(b => b.setAttribute("aria-selected", String(b.dataset.t === "catalog")));
  ["installed", "catalog", "settings"].forEach(n => { $(`#mgr-${n}`).hidden = n !== "catalog"; });
  drawCatalog();
  showCard();
  try {
    const plan = await post("api/manage/delete", { file });
    deleting = deleting && deleting.file === file ? { file, step: 1, plan } : deleting;
  } catch (err) { deleting = null; packsErr = err.message; }
  drawCatalog(); drawInstalled(); drawFoot();
  showCard();
}
async function delGo(file, step) {
  if (!deleting || deleting.file !== file) return;
  if (step === 1) { deleting.step = 2; delErr = null; drawCatalog(); showCard(); return; }
  try {
    const out = await post("api/manage/delete", { file, confirm: true });
    deleting = null; delErr = null;
    pending = out.changed || []; savedNote = pending.length ? { changed: pending } : null;
    packs = null;
    await refreshCatalog(); refreshConfig();
  } catch (err) { delErr = err.message; drawCatalog(); drawFoot(); showCard(); }
}

/* the alias the register form starts from: the pack's name, free among the configured models */
function aliasFor(file) {
  const M = BTBar.snapshot(), taken = new Set(((M && M.models) || []).map(m => m.id.toLowerCase()));
  let stem = file.replace(/\.basalt$/, "").toLowerCase().replace(/[^\w]+/g, "-").replace(/^-+|-+$/g, "");
  let alias = stem, n = 1;
  while (taken.has(alias)) { n += 1; alias = `${stem}-${n}`; }
  return alias;
}

async function startPull(repo, file) {
  const p = (packs && packs.packs || []).find(q => q.repo === repo && q.file === file);
  const names = p ? p.files.map(f => f.name) : [file];
  try {
    await post("api/manage/pull", { repo, files: names });
    await refreshJob();
    pollJob();
  } catch (err) { packsErr = err.message; drawCatalog(); drawFoot(); }
}
function pollJob() {
  clearTimeout(timer);
  if (!active) return;
  timer = setTimeout(async () => {
    await refreshJob();
    if (active && job && job.state === "downloading") pollJob();
    else if (active && job && job.state === "success" && registering === null) {
      const file = job.files[0]?.name || "";
      const pack = (packs && packs.packs || []).find(q => q.files.some(f => f.name === file));
      registering = { file: pack ? pack.file : file, alias: aliasFor(pack ? pack.file : file) };
      packs = null; await refreshCatalog();     // the pack is on disk now: the catalog's badge turns over
    } else if (active) pollJob();               // an error or a cancel stays on screen until the next start
  }, 700);
}

function drawFoot() {
  const line = restarting ? BTI18N.t("manage.restarting")
    : job && job.state === "downloading"
    ? BTI18N.t("manage.footDownloading", { percent: job.percent ?? 0, speed: speed(job.bytes_per_s) })
    : packsErr ? packsErr
    : packs ? BTI18N.t("manage.footLine", { n: packs.packs.length })
    : BTI18N.t("manage.readingCatalog");
  $("#mgr-foot").textContent = line;
}

/* a restart: the answer comes first, the server then takes the engines down and re-execs itself; this page polls
   /health until it answers again, then reads everything fresh, the way a first load would. Nothing reloads the page:
   the state stream in the top bar reconnects on its own. */
async function restartNow() {
  if (restarting) return;
  restarting = true; restartErr = null;
  drawSettings(); drawFoot();
  try { await post("api/manage/restart", {}); }
  catch (err) { restarting = false; restartErr = err.message; drawSettings(); drawFoot(); return; }
  const poll = setInterval(async () => {
    let up = false;
    try { up = (await fetch("health", { cache: "no-store" })).ok; } catch (_) { /* down while the engines stop */ }
    if (!up) return;
    clearInterval(poll);
    packs = null; cfg = null; job = null; savedNote = null; dirty = false; registering = null; restarting = false;
    pending = []; saveErr = null; restartErr = null;
    drawInstalled(); refreshCatalog(); refreshConfig();
    refreshJob().then(() => { if (job && job.state === "downloading") pollJob(); });
  }, 2000);
}

/* ---------- clicks ---------- */
document.addEventListener("click", async e => {
  const t = e.target.closest("[data-do],[data-t],[data-ddopen],[data-ddpick],[data-ddpickadd]");
  if (!t) return;
  if (t.dataset.t) {
    tab = t.dataset.t;
    document.querySelectorAll("#mgr-tabs [data-t]").forEach(b => b.setAttribute("aria-selected", String(b === t)));
    ["installed", "catalog", "settings"].forEach(n => { $(`#mgr-${n}`).hidden = n !== tab; });
    if (tab === "catalog" && !packs) refreshCatalog();
    if (tab === "settings") refreshConfig();
    return;
  }
  if (t.dataset.ddopen) { dd = dd === t.dataset.ddopen ? null : t.dataset.ddopen; drawSettings(); return; }
  if (t.dataset.ddpick) {
    setValueByKey(t.dataset.ddpick, t.dataset.v);      // the value lands in the entry; Save carries it
    dd = null;
    drawSettings();
    return;
  }
  if (t.dataset.ddpickadd) {
    addPick[t.dataset.ddpickadd] = t.dataset.k;
    dd = null;
    drawSettings();
    return;
  }
  if (!e.target.closest(".mgr-dd") && dd) { dd = null; drawSettings(); }
  const act = t.dataset.do;
  if (act === "load" || act === "unload" || act === "sleep" || act === "wake") {
    BTBar.control(act === "load" ? "v1/load" : act === "unload" ? "v1/unload" : act, t.dataset.m);
    setTimeout(drawInstalled, 400);
  } else if (act === "pull") startPull(t.dataset.repo, t.dataset.file);
  else if (act === "register") {
    const alias = ($("#mgr-alias") || {}).value || registering.alias;
    try {
      const out = await post("api/manage/register", { file: registering.file, alias });
      registering = null;
      pending = out.changed || []; savedNote = { changed: pending };
      tab = "settings";
      document.querySelectorAll("#mgr-tabs [data-t]").forEach(b => b.setAttribute("aria-selected", String(b.dataset.t === "settings")));
      ["installed", "catalog", "settings"].forEach(n => { $(`#mgr-${n}`).hidden = n !== "settings"; });
      refreshConfig(); refreshCatalog();
    } catch (err) { packsErr = err.message; drawCatalog(); drawFoot(); }
  } else if (act === "dismiss") { registering = null; drawCatalog(); }
  else if (act === "reg") {
    registering = { file: t.dataset.file, alias: aliasFor(t.dataset.file) };
    tab = "catalog";
    drawCatalog();
  }
  else if (act === "unreg") {
    const alias = t.dataset.alias;
    if (unreg && unreg.alias === alias && Date.now() < unreg.until) {
      unreg = null;
      try {
        const out = await post("api/manage/delete", { alias, unregister: true, confirm: true });
        pending = out.changed || [];
        refreshConfig(); refreshCatalog(); drawInstalled();
      } catch (err) { packsErr = err.message; drawCatalog(); drawFoot(); }
    } else {
      unreg = { alias, until: Date.now() + 5000 };
      drawCatalog(); drawInstalled();
    }
  }
  else if (act === "del") delPlan(t.dataset.file);
  else if (act === "del-yes") { if (deleting) delGo(deleting.file, deleting.step); }
  else if (act === "del-no") { deleting = null; drawCatalog(); drawInstalled(); }
  else if (act === "cancel") {
    await post("api/manage/pull/cancel", {}).catch(() => {});
    await refreshJob();
    pollJob();
  }
  else if (act === "restart") restartNow();
  else if (act === "rm-setting") {
    const key = t.dataset.key;
    if (!key || !cfg || !cfg.config) return;
    const parts = key.split(/[\[\].]/).filter(Boolean);
    let o = cfg.config;
    for (const p of parts.slice(0, -1)) o = Array.isArray(o) ? o[+p] : o[p];
    if (!o || o[parts[parts.length - 1]] === undefined) return;
    delete o[parts[parts.length - 1]];
    dirty = true;
    const save = $('[data-do="save"]'); if (save) save.disabled = false;
    drawSettings();
  }
  else if (act === "add-setting") {
    const sector = t.dataset.sector, path = t.dataset.path;
    const key = addPick[t.dataset.addctl];
    if (!key || !cfg || !cfg.config) return;
    delete addPick[t.dataset.addctl];
    const o = optionsFor(sector).find(x => x.key === key);
    const numTypes = ["int", "i64", "count", "float", "cost", "sampling", "budget", "video-tokens"];
    const init = o && o.default != null ? o.default
      : o && o.choices && o.choices.length ? o.choices[0]
      : o && numTypes.includes(o.type) ? 0
      : o && (o.action === "switch" || o.action === "on-off") ? false
      : "";
    const target = sector === "models" ? (cfg.config.models || [])[+path] : cfg.config[sector];
    if (!target || target[key] !== undefined) return;
    target[key] = init;
    dirty = true;
    const save = $('[data-do="save"]'); if (save) save.disabled = false;
    drawSettings();
  }
  else if (act === "save") {
    try {
      const out = await post("api/manage/config", { config: cfg.config });
      dirty = false; saveErr = null; pending = out.changed || []; savedNote = { changed: pending };
      drawSettings();
    } catch (err) { saveErr = err.message; savedNote = null; drawSettings(); }
  }
});
document.addEventListener("input", e => { if (e.target.closest("#mgr-settings") && e.target.dataset.key) onEdit(e.target); });
document.addEventListener("change", e => {
  if (e.target.id === "mgr-model-sel") { settingsSel = +e.target.value; drawSettings(); return; }
  if (e.target.closest("#mgr-settings") && e.target.dataset.key && (e.target.type === "checkbox" || e.target.tagName === "SELECT")) onEdit(e.target);
});

document.addEventListener("keydown", e => {
  if (e.key === "Escape" && dd) { dd = null; drawSettings(); }
});

/* ---- a language switch redraws every tab from the state held ---- */
BTI18N.onChange(() => { drawInstalled(); drawCatalog(); drawSettings(); drawFoot(); });

/* ---- the shell's calls ---- */
function start() {
  active = true;
  drawInstalled(); refreshCatalog(); refreshConfig();
  if (job === null) refreshJob().then(() => { if (job && job.state === "downloading") pollJob(); });
  else if (job.state === "downloading") pollJob();
}
function stop() {
  active = false;
  ++catalogRound; ++cfgRound;                       // a poll that lands after its view was hidden drops its result
  clearTimeout(timer);
}
function unlocked() { packs = null; cfg = null; job = null; start(); }
// a state from the stream: the installed rows follow the models' states
function state() { if (active) drawInstalled(); }
return { start, stop, unlocked, state };
})();
