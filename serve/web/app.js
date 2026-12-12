"use strict";
/* The Console view: the dashboard (model, slots, live numbers). It registers with shell.js, which calls start() when the view is shown and
   stop() when it is hidden; everything that runs on its own (the log stream, the animation frames, the saver) lives between the two. */
(globalThis.BTViews ??= {}).console = (() => {
const $ = s => document.querySelector(s);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const num = v => typeof v === "number" && Number.isFinite(v);
const fmt = (v, d = 0) => num(v) ? BTI18N.num(v, d) : "-";
const p2 = n => String(n).padStart(2, "0");
const clock = ms => { const d = new Date(ms); return `${p2(d.getHours())}:${p2(d.getMinutes())}:${p2(d.getSeconds())}`; };
const gib = n => num(n) ? (n / 1024 ** 3).toFixed(1) : "-";
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ESC[c]);
const drawn = new WeakMap();
const html = (el, h) => { if (drawn.get(el) !== h) { el.innerHTML = h; drawn.set(el, h); } };   // skip unchanged redraws
const text = (el, v) => { if (el.textContent !== v) el.textContent = v; };
const HIST = 60;
const kt = n => n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : n >= 100000 ? `${Math.round(n / 1000)}k` : n >= 1000 ? `${(n / 1000).toFixed(1)}k` : String(n);   // 41.2k, 262k, 1M
const lim = n => n >= 10000 ? kt(n) : fmt(n);   // token limit: 8,192, 41.2k, 262k
const tick = n => n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : n >= 1000 ? `${+(n / 1000).toFixed(1)}k` : String(Math.round(n));
const API = { openai: "OpenAI", anthropic: "Anthropic" };

const storeGet = k => { try { return sessionStorage.getItem(k); } catch (_) { return null; } };
const storeSet = (k, v) => { try { sessionStorage.setItem(k, v); } catch (_) { /* private mode */ } };
const apiKey = () => BTLock.key();

async function get(path) {
  const r = await fetch(path, { cache: "no-store", headers: apiKey() ? { Authorization: `Bearer ${apiKey()}` } : {} });
  if (r.status === 401) { BTLock.show(!!apiKey()); throw Object.assign(new Error("locked"), { locked: true }); }
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
let M = null;          // the last combined state snapshot
let active = false;    // shown: the only time anything here draws or runs

/* ---- fields the page draws once the server sends them. Each is read only through ahead(); until it arrives, its panel is
   hidden or shows what the server sends now, never a made-up figure. Keyed by where the field lives. ---- */
const PENDING = {
  hardware: ["ram_bw_gbs"],                              // RAM bandwidth, measured while serving
};
const ahead = (o, k) => o == null ? undefined : o[k];

/* ---- series and charts ---- */
// the last HIST samples, padded at the start with null (no line) so the newest sample sits at the right edge
const tail = a => { const v = (a || []).slice(-HIST).map(x => num(x) ? x : null); while (v.length < HIST) v.unshift(null); return v; };
const stats = a => {
  const v = a.filter(num);
  return v.length ? { min: Math.min(...v), max: Math.max(...v), avg: v.reduce((t, x) => t + x, 0) / v.length, last: v[v.length - 1] } : null;
};
const busyStats = a => stats(a.map(x => x > 0 ? x : null));     // over the samples that ran
const STEPS = [10, 20, 50, 100, 120, 150, 160, 200, 250, 300, 400, 500, 600, 800, 1000, 1200, 1500, 2000, 3000, 4000, 5000,
  8000, 10000, 16000, 20000, 32000, 50000];
const nice = v => STEPS.find(s => s >= v * 1.15) || Math.ceil(v * 1.15 / 10000) * 10000;
// polyline points in a 0..W x 0..100 box; a null sample breaks the line
function lines(a, y, W = 100) {
  const out = []; let cur = [];
  a.forEach((v, i) => {
    if (v == null) { if (cur.length) out.push(cur); cur = []; return; }
    cur.push(`${(i / (a.length - 1) * W).toFixed(2)},${y(v).toFixed(2)}`);
  });
  if (cur.length) out.push(cur);
  return out.map(c => c.length === 1 ? [c[0], c[0].replace(/^[\d.]+/, x => String(+x + .01))] : c);
}
const poly = (pts, attrs) => `<polyline points="${pts.join(" ")}" fill="none" vector-effect="non-scaling-stroke" stroke-linejoin="round" ${attrs}/>`;
const area = (pts, fill) => `<polygon points="${pts[0].split(",")[0]},100 ${pts.join(" ")} ${pts[pts.length - 1].split(",")[0]},100" fill="${fill}"/>`;
const baseLine = `<line x1="0" y1="100" x2="100" y2="100" stroke="var(--line)" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
let gid = 0;
// a hardware chart: filled line between lo and hi; `limit` draws a dashed line at the top. With a `key` the chart
// joins the hover overlay like the rate strips: the series and its axis go into hwSeries, the key rides the element
const hwSeries = new Map(), hwHover = new Map();   // hwSeries is rebuilt each draw; hwHover keeps the pointer's sample across redraws
function sbChart(a, lo, hi, accent, limit, key) {
  const id = `sbg${++gid}`, tint = accent ? "255,122,61" : "154,164,173";
  const segs = lines(a, v => clamp(100 - (v - lo) / (hi - lo) * 100, 1, 99));
  return `<div class="sb-ch"${key ? ` data-hw="${key}"` : ""}><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">`
    + `<stop offset="0" stop-color="rgba(${tint},.16)"/><stop offset="1" stop-color="rgba(${tint},.02)"/></linearGradient></defs>${baseLine}`
    + (limit ? `<line x1="0" y1="1" x2="100" y2="1" stroke="var(--basalt-500)" stroke-width="1" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>` : "")
    + segs.map(p => area(p, `url(#${id})`) + poly(p, `stroke="${accent ? "var(--accent)" : "var(--fg-2)"}" stroke-width="1.5"`)).join("")
    + `</svg></div>`;
}
function spark(a, max, key) {
  const segs = lines(a, v => 100 - Math.min(v, max) / max * 96 - 2);
  if (key) hwSeries.set(key, { a, yf: v => 100 - Math.min(v, max) / max * 96 - 2, unit: " MB/s", dec: 1 });
  return `<div class="spark"${key ? ` data-hw="${key}"` : ""}><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">${baseLine}`
    + segs.map(p => area(p, "rgba(154,164,173,.08)") + poly(p, `stroke="var(--fg-2)" stroke-width="1.4"`)).join("") + `</svg></div>`;
}
// a hero chart: one 60 s line with its fill, and the top of the axis as the only tick
// `shown`: the number above the chart, so an idle chart's axis is not smaller than its headline
function miniChart(a, color, fill, shown) {
  const max = nice(Math.max(40, num(shown) ? shown : 0, ...a.filter(num)));
  const y = v => 100 - 3 - Math.min(v, max) / max * 90;
  return `<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" data-max="${max}">${baseLine}`
    + lines(a, y).map(p => area(p, fill) + poly(p, `stroke="${color}" stroke-width="1.6"`)).join("") + `</svg>`
    + `<span class="tk">${tick(max)}</span><span class="tk mid">${tick(max / 2)}</span><span class="tk zero">0</span>`;
}
// hover on a hero chart: a guide line, a dot and "412 tok/s · 23 s ago" at the sample under the pointer (mouse or touch). The
// chart is redrawn on every poll, so the pointer's position is kept on the container and the overlay is put back after each draw.
// `el._unit` (hardware charts) swaps the tok/s label for "{rate}{unit} · ..."; `data-pin` keeps the detail in the
// chart's corner instead of at the pointer; the detail steps aside the header text it crosses,
// in a rate strip's legend or a hardware metric's row alike.
// the disk row's value cell: hidden but still holding its box, with an absolutely-positioned span carrying the
// hovered speed in its place - the row's grid never reflows, like the default graphs' overlay
function valNote(el, s) {
  let vn = el._valNote;
  if (!vn || !vn.isConnected) {
    vn = el._valNote = document.createElement("span");
    vn.className = "hv-val";
    el._noteInto.parentElement.append(vn);
  }
  text(vn, s);
  el._noteInto.style.visibility = "hidden";
}
function hoverChart(el, a, yf) {
  el._a = a; el._yf = yf || null; el._pin = !!el.dataset.pin;   // pinned: the detail sits top-right over the max tick instead of riding the pointer
  const paint = () => {
    let g = el.querySelector(".hv");
    const svg = el.querySelector("svg"), i = el._i;
    const strip = el.closest(".strip"), met = strip ? null : el.closest(".sb-met"), head = strip || met, hq = strip ? ".sh > span" : met ? ".sb-row > span" : null;
    if (i == null || !svg) { if (g) g.remove(); const nt0 = el.querySelector(".hv-note"); if (nt0) nt0.hidden = true; if (el._noteInto) { el._noteInto.style.visibility = ""; if (el._valNote) el._valNote.remove(); } if (head) head.querySelectorAll(hq + ".obstructed").forEach(s => s.classList.remove("obstructed")); return; }
    const v = a[i], max = +svg.dataset.max, x = i / (a.length - 1) * 100, ago = a.length - 1 - i;
    if (!g) { g = document.createElement("div"); g.className = "hv"; g.innerHTML = `<i></i><b></b><span></span>`; el.append(g); }
    const sr = svg.getBoundingClientRect(), er = el.getBoundingClientRect();   // offsetLeft is an HTMLElement property - an svg has none
    g.style.left = `${sr.left - er.left + sr.width * x / 100}px`;
    g.classList.toggle("flip", x > 60);
    g.classList.toggle("off", v == null);
    g.children[1].style.top = v == null ? "" : `${el._yf ? el._yf(v) : 100 - 3 - Math.min(v, max) / max * 90}%`;
    const rate = el._unit ? fmt(v, el._dec || 0) + el._unit : fmt(v);
    const label = v == null ? BTI18N.t('ui.hoverIdle', { ago }) : ago ? BTI18N.t(el._unit ? 'ui.valAgo' : 'ui.rateAgo', { rate, ago }) : BTI18N.t(el._unit ? 'ui.valNow' : 'ui.rateNow', { rate });
    if (el._pin && el._noteInto) {
      text(g.children[2], "");
      valNote(el, v == null ? "-" : rate);   // the row's value cell swaps to the hovered speed, box and all
    } else if (el._pin) {
      text(g.children[2], "");   // the pinned detail is anchored to the chart's corner, not to the guide
      let nt = el.querySelector(".hv-note");
      if (!nt) { nt = document.createElement("span"); nt.className = "hv-note"; el.append(nt); }
      nt.textContent = label; nt.hidden = false;
    } else text(g.children[2], label);
    if (head) {   // only the header text the detail actually crosses steps aside - the rest of the line stays readable.
      // the compare is against each span's TEXT box, not its element box: the legend span is flex:1 and its empty tail
      // reaching under the detail must not hide the legend
      const det = el._pin ? el.querySelector(".hv-note") : g.children[2];
      const dr = det.getBoundingClientRect();
      head.querySelectorAll(hq).forEach(s => {
        const rg = document.createRange(); rg.selectNodeContents(s);
        const hr = rg.getBoundingClientRect(); rg.detach();
        s.classList.toggle("obstructed", !(dr.right < hr.left || dr.left > hr.right || dr.bottom < hr.top || dr.top > hr.bottom));
      });
    }
  };
  el._paint = paint;
  if (!el._hover) {
    el._hover = true;
    const at = e => {
      const svg = el.querySelector("svg"); if (!svg) return;
      const r = svg.getBoundingClientRect(), n = el._a.length;
      el._i = clamp(Math.round((e.clientX - r.left) / r.width * (n - 1)), 0, n - 1);
      el._paint();
    };
    el.addEventListener("pointerdown", at);
    el.addEventListener("pointermove", at);
    for (const t of ["pointerleave", "pointercancel"]) el.addEventListener(t, () => { el._i = null; el._paint(); });
  }
  paint();
}

/* ---- session figures ---- */
const big = n => !num(n) ? "-" : n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : kt(n);
const dur = ms => !num(ms) || ms <= 0 ? "-" : ms < 60000 ? BTI18N.t('ui.seconds', { n: Math.round(ms / 1000) }) : ms < 3600000 ? BTI18N.t('ui.minutes', { n: Math.round(ms / 60000) }) : BTI18N.t('ui.hours', { n: (ms / 3600000).toFixed(1) });
const uptime = () => M && M.totals && num(M.totals.since) ? dur(Date.now() - M.totals.since * 1000) : "-";
// the conversation cache, only when something is cached and a model is up
const cached = (conv, live) => !["unloaded", "asleep", "loading"].includes(live.state) && conv && num(conv.parked) && conv.parked > 0;
const usd = v => !num(v) || v === 0 ? "$0" : v < 0.01 ? `$${v.toFixed(4)}` : v < 1 ? `$${v.toFixed(3)}` : v < 100 ? `$${v.toFixed(2)}` : `$${fmt(v, 2)}`;
function drawTotals(t) {
  const n = t && num(t.requests) ? t : null;
  const cost = n && num(n.cost_usd) && n.cost_usd > 0 ? `<b>${usd(n.cost_usd)}</b> · ` : "";
  html($("#totals"), n ? `${cost}<b>${esc(BTI18N.t('totals.line', { requests: fmt(n.requests), prompt: big(n.prompt), output: big(n.written) }))}</b>` : "");
  const tip = n ? BTI18N.t('totals.tip', { since: new Date((n.since || 0) * 1000).toLocaleDateString(BTI18N.tag), prompt: fmt(n.prompt), reused: fmt(n.reused), reading: dur(n.prompt_ms), generating: dur(n.decode_ms) }) : "";
  const ci = n ? (n.cost_input_per_million || 0) : 0;
  const cachePrices = n && ((n.cost_cache_write_per_million != null && n.cost_cache_write_per_million !== ci) || (n.cost_cache_hit_per_million != null && n.cost_cache_hit_per_million !== ci));
  const pricing = n && (ci || n.cost_output_per_million) ? BTI18N.t(cachePrices ? 'totals.pricingCache' : 'totals.pricingBase', { input: ci, output: n.cost_output_per_million, write: n.cost_cache_write_per_million ?? ci, hit: n.cost_cache_hit_per_million ?? ci }) : "";
  $("#totals").title = (tip + (pricing ? `\n${pricing}` : "")) || BTI18N.t('totals.pricingAndTotals');
  lastTotals = t;
  $("#totals").onclick = () => openPricing();
}

/* ---- the heat scale: 0..400 tok/s and up; only the colour of the live decode and prefill numbers uses it ---- */
const HEAT = [[0, [42, 51, 60]], [.30, [90, 42, 30]], [.48, [184, 64, 26]], [.64, [242, 102, 43]], [.82, [255, 181, 71]], [1, [255, 241, 214]]];
function heatAt(t) {
  t = clamp(t, 0, 1);
  const i = HEAT.findIndex(s => s[0] >= t), b = HEAT[Math.max(1, i)], a = HEAT[Math.max(0, i - 1)];
  const f = b[0] === a[0] ? 0 : (t - a[0]) / (b[0] - a[0]);
  return `rgb(${a[1].map((c, k) => Math.round(c + (b[1][k] - c) * f)).join(",")})`;
}
const heatTop = (best, v) => Math.max(400, Math.ceil((Math.max(best || 0, v || 0) * 1.1) / 100) * 100);


/* ---- Speed: each figure is a number and one 60 s chart. Best, the cache, the last prompt and the prefix hit are in the number's
   tooltip and in Requests; the per-slot lines are in Slots ---- */
function drawHero(live, hist, reqs, best, slots, total) {
  const generating = live.state === "generating", reading = live.state === "reading";
  // the live rate while generating, else the newest finished request's that has one
  const r = reqs[0], rd = reqs.find(x => num(x.decode_tok_s)), last = rd ? rd.decode_tok_s : null;
  const liveDec = generating && num(live.tok_s), dec = liveDec ? live.tok_s : last;
  html($("#dec-k"), `${esc(BTI18N.t('hero.decode'))}${!liveDec && last != null ? `<span>${esc(BTI18N.t('hero.decodeLastRequest'))}</span>` : total > 1 && liveDec ? `<span>${esc(BTI18N.t('hero.allSlots'))}</span>` : ""}`);
  html($("#dec-v"), num(dec) ? `${dec.toFixed(1)}<small>tok/s</small>` : "-");
  $("#dec-v").classList.toggle("idle", !liveDec);
  $("#dec-v").style.color = liveDec ? heatAt(Math.max(.56, clamp(dec / heatTop(best.decode && best.decode.tok_s, dec), 0, 1))) : "";
  html($("#dec-chart"), miniChart(tail(hist.tok_s), liveDec ? "var(--accent)" : "var(--fg-2)", liveDec ? "rgba(255,122,61,.14)" : "rgba(154,164,173,.08)", dec));
  hoverChart($("#dec-chart"), tail(hist.tok_s));
  const bd = best.decode, bp = bestRead(best, reqs), conv = M.conversation, pDec = (M.p85 || {}).decode, pPre = (M.p85 || {}).prefill;
  const act = slots.filter(x => x.is_processing).length;
  text($("#dec-sub"), total > 1 ? act ? BTI18N.t('hero.slotsBusy', { total, active: act }) : BTI18N.t('hero.slotsIdle', { total }) : act ? BTI18N.t('hero.oneSlotBusy') : BTI18N.t('hero.oneSlotIdle'));
  $("#dec-v").title = [bd ? BTI18N.t('hero.bestDecodeTitle', { rate: fmt(bd.tok_s, 1), id: bd.id, tokens: fmt(bd.output_tokens), time: clock(bd.time * 1000) }) : "",
    pDec ? BTI18N.t('hero.p85DecodeTitle', { rate: fmt(pDec.tok_s, 1), n: fmt(pDec.n), min: fmt(pDec.min_tokens) }) : "",
    BTI18N.t('hero.clickDistributionTitle'),
    cached(conv, live) ? BTI18N.t('hero.chatCachedLine', { n: conv.parked, gib: gib(conv.bytes) }) : ""].filter(Boolean).join("\n");

  // the live read rate while reading, else the newest finished request's that really read its prompt (a follow-up that read a
  // few tokens past its cache has no meaningful rate)
  const rp = reqs.find(realRead), lastPre = rp ? readRate(rp) : null;
  const livePre = reading && num(live.prefill_tok_s_mean) && live.prefill_tok_s_mean > 0;
  const pre = livePre ? live.prefill_tok_s_mean : lastPre;
  html($("#pre-k"), `${esc(BTI18N.t('hero.prefill'))}${!livePre && lastPre != null ? `<span>${rp === reqs[0] ? esc(BTI18N.t('hero.prefillLastRequest')) : esc(BTI18N.t('hero.lastRead'))}</span>` : ""}`);
  html($("#pre-v"), num(pre) ? `${fmt(pre)}<small>tok/s</small>` : "-");
  $("#pre-v").classList.toggle("idle", !livePre);
  $("#pre-v").style.color = livePre ? heatAt(Math.max(.56, clamp(pre / heatTop(bp && bp.tok_s, pre), 0, 1))) : "";
  const pa = tail(hist.prefill_tok_s_mean).map(v => v > 0 ? v : v === 0 ? 0 : null);
  html($("#pre-chart"), miniChart(pa, livePre ? "var(--accent)" : "var(--fg-2)", "rgba(154,164,173,.08)", pre));
  hoverChart($("#pre-chart"), pa);
  const lp = r && num(r.prompt_tokens) ? { tokens: fmt(r.prompt_tokens), seconds: num(r.prompt_ms) ? (r.prompt_ms / 1000).toFixed(2) : null } : null;
  const hit = r && r.prompt_tokens > 0 && num(r.reused) ? Math.round(r.reused / r.prompt_tokens * 100) : null;
  text($("#pre-sub"), lp ? BTI18N.t(lp.seconds != null ? (hit != null ? 'hero.lastPromptTimedCached' : 'hero.lastPromptTimed') : (hit != null ? 'hero.lastPromptPlainCached' : 'hero.lastPromptPlain'), { ...lp, pct: hit }) : "");
  $("#pre-v").title = [lp ? BTI18N.t(lp.seconds != null ? 'hero.lastPromptTitleTimed' : 'hero.lastPromptTitlePlain', lp) : "", hit != null ? BTI18N.t('hero.prefixCacheHitLine', { pct: hit }) : "",
    bp ? BTI18N.t('hero.bestPrefillTitle', { rate: fmt(bp.tok_s), id: bp.id, tokens: fmt(bp.read_tokens) }) : "",
    pPre ? BTI18N.t('hero.p85PrefillTitle', { rate: fmt(pPre.tok_s), n: fmt(pPre.n), min: fmt(pPre.min_tokens) }) : "",
    BTI18N.t('hero.clickDistributionTitle')].filter(Boolean).join("\n");
}

/* ---- modal: one overlay, reused by the error view and the rate distributions ---- */
let modalEl = null, modalKey = null, slotModal = null;   // slotModal: which slot an open popup shows, so the Slots tab repaints it live
function openModal(titleHtml, bodyHtml, tone) {
  closeModal();
  modalEl = document.createElement("div");
  modalEl.className = "modal";
  html(modalEl, `<div class="mbox" role="dialog" aria-modal="true">`
    + `<div class="mhd ${tone || ""}"><span>${titleHtml}</span><button type="button" aria-label="${esc(BTI18N.t('modal.close'))}">×</button></div>`
    + `<div class="mbd">${bodyHtml}</div></div>`);
  modalEl.addEventListener("click", e => { if (e.target === modalEl || e.target.tagName === "BUTTON") closeModal(); });
  document.body.appendChild(modalEl);
  modalKey = e => { if (e.key === "Escape") closeModal(); };
  document.addEventListener("keydown", modalKey);
}
function closeModal() {
  if (!modalEl) return;
  modalEl.remove(); modalEl = null; slotModal = null;
  if (modalKey) { document.removeEventListener("keydown", modalKey); modalKey = null; }
}

/* ---- rate distributions: click the big Decode/Prefill numbers ----
   histogram of the per-request rates of EVERY finished request the engine kept
   (its history deque, ≤500 since the engine started), fed by /metrics .rates. */
$(".hero").addEventListener("click", e => {
  const d = e.target.closest(".col.dec, .col.pc"); if (!d) return;
  openDist(d.classList.contains("pc") ? "prefill" : "decode");
});
function openDist(kind) {
  const v = (((M || {}).rates) || {})[kind] || [];
  const gate = kind === "decode" ? BTI18N.t('modal.gateDecode') : BTI18N.t('modal.gatePrefill');
  const title = kind === "decode" ? esc(BTI18N.t('modal.distDecodeTitle')) : esc(BTI18N.t('modal.distPrefillTitle'));
  if (!v.length) { openModal(title, `<div class="empty">${esc(BTI18N.t(kind === "decode" ? 'modal.noDecodeRates' : 'modal.noPrefillRates'))}</div>`); return; }
  const st = stats(v);
  const W = 560, H = 176, padL = 34, padB = 20, padT = 10;
  const lo = v[0], hi = v[v.length - 1];
  const iw = W - padL, ih = H - padB - padT;
  const fill = kind === "decode" ? "var(--accent)" : "var(--fg-2)";
  const grid = [0, .5, 1].map(f => `<line x1="${padL}" x2="${W}" y1="${padT + ih - f * ih}" y2="${padT + ih - f * ih}" stroke="${f === 0 ? "var(--line)" : "var(--line-soft)"}" vector-effect="non-scaling-stroke"/>`).join("");
  // binner: n bins over [lo, hi]; the count axis top is the ladder rung over the max bin
  function binned(nWanted) {
    const n = clamp(Math.max(1, Math.min(nWanted, new Set(v).size)), 1, nWanted);
    const bw2 = (hi - lo) / n || 1;
    const bs = new Array(n).fill(0);
    v.forEach(x => bs[clamp(Math.floor((x - lo) / bw2), 0, n - 1)]++);
    const top2 = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find(s2 => s2 >= Math.max(...bs)) || Math.ceil(Math.max(...bs) / 1000) * 1000;
    return { n, bw: bw2, b: bs, top: top2, bwid: iw / n };
  }
  function yLabels(top2) { return `<span class="mtk yl" style="top:0">${tick(top2)}</span><span class="mtk yl" style="top:50%">${tick(top2 / 2)}</span>`; }

  // panel 1: the bars (adaptive bin count; the number under EVERY bar = that bin's lower bound)
  const nb = clamp(Math.ceil(Math.log2(v.length) + 1), 1, Math.min(20, new Set(v).size));
  const B = binned(nb);
  let barRects = "", barTicks = "";
  B.b.forEach((c, i) => {
    if (!c) return;
    const hh = c / B.top * ih;
    barRects += `<rect x="${(padL + i * B.bwid + B.bwid * .12).toFixed(1)}" y="${(padT + ih - hh).toFixed(1)}" width="${(B.bwid * .76).toFixed(1)}" height="${hh.toFixed(1)}" fill="${fill}" opacity=".9"/>`;
    barTicks += `<span class="mtk" style="left:${(padL + i * B.bwid + B.bwid * .5) / W * 100}%">${tick(lo + i * B.bw)}</span>`;
  });
  if (hi > lo) barTicks += `<span class="mtk end" style="right:0">${tick(hi)}</span>`;
  const barSvg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${grid}${barRects}</svg>`;

  // panel 2: the line: FIXED 20 bins, the curve through the bin midpoints,
  // the tok/s of every bin's lower bound under every dot; no end tick, the max is in the stats row
  const L = binned(20);
  const pts = L.b.map((c, i) => [padL + i * L.bwid + L.bwid * .5, padT + ih - (c / L.top) * ih]);
  const path = "M" + pts.map(pt => `${pt[0].toFixed(1)},${pt[1].toFixed(1)}`).join("L");
  const area = `M${pts[0][0].toFixed(1)},${padT + ih} L` + pts.map(pt => `${pt[0].toFixed(1)},${pt[1].toFixed(1)}`).join("L") + ` L${pts[pts.length - 1][0].toFixed(1)},${padT + ih} Z`;
  const dots = pts.map(pt => `<circle cx="${pt[0].toFixed(1)}" cy="${pt[1].toFixed(1)}" r="2.2" fill="var(--surface)" stroke="${fill}" stroke-width="1.4"/>`).join("");
  const lineTicks = L.b.map((c, i) => `<span class="mtk" style="left:${(padL + i * L.bwid + L.bwid * .5) / W * 100}%">${tick(lo + i * L.bw)}</span>`).join("");
  const lineSvg = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${grid}<path d="${area}" fill="${fill}" opacity=".10"/><path d="${path}" fill="none" stroke="${fill}" stroke-width="1.8" vector-effect="non-scaling-stroke" stroke-linejoin="round"/>${dots}</svg>`;

  openModal(title, `<div class="mstat"><span><b>${fmt(v.length)}</b> ${esc(BTI18N.t('modal.wordRequests'))}</span>`
    + `<span>${esc(BTI18N.t('modal.statMin'))} <b>${fmt(st.min, 1)}</b></span><span>${esc(BTI18N.t('modal.statMedian'))} <b>${fmt(q(v, .5), 1)}</b></span>`
    + `<span>${esc(BTI18N.t('modal.statP85'))} <b>${fmt(q(v, .85), 1)}</b></span><span>${esc(BTI18N.t('modal.statP95'))} <b>${fmt(q(v, .95), 1)}</b></span>`
    + `<span>${esc(BTI18N.t('modal.statMax'))} <b>${fmt(st.max, 1)}</b></span></div>`
    + `<div class="msub">${esc(BTI18N.t(nb === 1 ? 'modal.barBinsOne' : 'modal.barBins', { n: nb }))}</div>`
    + `<div class="mchart">${barSvg}${yLabels(B.top)}${barTicks}</div>`
    + `<div class="msub">${esc(BTI18N.t('modal.lineBins'))}</div>`
    + `<div class="mchart">${lineSvg}${yLabels(L.top)}${lineTicks}</div>`
    + `<div class="mnote">${esc(BTI18N.t('modal.distNote', { n: fmt(v.length), gate }))}</div>`);
}

const q = (sorted, p) => sorted.length ? sorted[clamp(Math.ceil(sorted.length * p) - 1, 0, sorted.length - 1)] : null;

/* ---- the expert map. Its cells fill the column. Without a per-expert map from the server (PENDING) it is the last request's lookup
   split drawn as cells: one cell per 1/N of the lookups, in tier order, static until the next request. A dense model's weights
   are drawn the same way, by bytes. With a map, each cell is a slice of the model's (layer, expert) pairs, 576 of them: colour for the slowest tier serving over a
   quarter of its lookups, a light outline for a lookup off the GPUs in the last second; the heat drawn over it is the routing. Cells change only when the data does. ---- */
const T_VRAM = "var(--t-vram)", T_PEER = "var(--t-peer)", T_CPU = "var(--t-cpu)", T_SSD = "var(--warn)";
const TIERS = ["t0", "t1", "t2", "t3"], SPLIT_CELLS = 640;
let mapKey = "";
const MAP_CELLS = 576;   // the engine's map: every model's experts (or a dense model's weights) over 576 cells
const MAP_SHAPES = [72, 64, 48, 36, 32, 24, 18, 16, 12];   // column counts that make a full block of 576
let mapCols = 36;   // the drawn block's columns: each row is a band of layers, top to bottom
function mapLayout(N, W, H, g = 2, pad = 0) {
  if (N === MAP_CELLS) {   // a full block in the shape whose cells come out largest for the panel (pad: columns kept free on the left)
    let best = null;
    for (const c of MAP_SHAPES) {
      const r = N / c, wW = W / (c + .5 + pad) - g, wH = ((H - r * g * .87) / (r * .75 + .25)) / 1.1547, w = Math.max(3, Math.min(wW, wH));
      if (!best || w > best.w + .01 || (Math.abs(w - best.w) <= .01 && c === 36)) best = { c, r, w, h: w * 1.1547 };
    }
    return best;
  }
  let best = null;
  for (let c = 8; c <= 90; c++) {
    const w = W / (c + .5) - g, r = Math.ceil(N / c), h = w * 1.1547, need = r * (h * .75 + g * .87) + h * .25;
    if (w > 3 && need <= H && (!best || w > best.w)) best = { c, r, w, h };
  }
  return best || { c: 40, r: Math.ceil(N / 40), w: 8, h: 9.2 };
}
function buildMap(N, pad = 0) {
  const el = $("#exp-map"), W = el.clientWidth, H = el.clientHeight;
  if (!W || !H) return false;
  const key = `${N}|${W}x${H}|${pad}`;
  if (key === mapKey) return true;
  mapKey = key;
  const { c, r, w, h } = mapLayout(N, W, H, 2, pad), g = 2, sx = w + g, sy = h * .75 + g * .87;
  mapCols = c;
  const usedW = c * sx + sx / 2 - g, usedH = r * sy + h * .25, ox = 1 + pad * sx, oy = (H - usedH) / 2;   // flush left with the text above, centred in the height
  const pts = (cx, cy) => [0, 1, 2, 3, 4, 5].map(k => { const a = Math.PI / 3 * k - Math.PI / 2; return `${(cx + Math.cos(a) * h / 2).toFixed(1)},${(cy + Math.sin(a) * h / 2).toFixed(1)}`; }).join(" ");
  let p = "";
  const xs = new Float32Array(N), ys = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const row = Math.floor(i / c), col = i % c;
    xs[i] = ox + w / 2 + col * sx + (row % 2 ? sx / 2 : 0); ys[i] = oy + h / 2 + row * sy;
    p += `<polygon points="${pts(xs[i], ys[i])}"/>`;
  }
  el.classList.remove("eased");     // a rebuilt map paints at once; only later changes ease
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">${p}</svg><canvas class="act" aria-hidden="true"></canvas>`;
  actGeom(el.lastElementChild, W, H, xs, ys, h / 2, sx);
  requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add("eased")));
  return true;
}
// cls[i], op[i]: each cell's class and fill opacity ("" keeps the stylesheet's)
function paintMap(cls, op, pad = 0) {
  if (!buildMap(cls.length, pad)) return;
  $("#exp-map").querySelectorAll("polygon").forEach((el, i) => {
    if (el.getAttribute("class") !== cls[i]) el.setAttribute("class", cls[i]);
    if (el.style.fillOpacity !== op[i]) el.style.fillOpacity = op[i];
  });
}
// a tier split as cells: largest remainder, so the cells add up to n; no split leaves every cell an outline
function splitCells(tiers, n) {
  const tot = tiers.reduce((a, t) => a + (t[2] || 0), 0);
  if (!tot) return Array(n).fill("off");
  const share = tiers.map(t => (t[2] || 0) / tot * n), whole = share.map(Math.floor);
  let left = n - whole.reduce((a, b) => a + b, 0);
  share.map((c, i) => [c - Math.floor(c), i]).sort((a, b) => b[0] - a[0]).forEach(([, i]) => { if (left > 0) { whole[i]++; left--; } });
  return whole.flatMap((k, i) => Array(k).fill(`${tiers[i][3]} flat`));
}
function drawSplit(tiers, tip) {
  const cls = splitCells(tiers, SPLIT_CELLS);
  paintMap(cls, cls.map(() => ""));
  $("#exp-map").title = tip;
}
function drawExpertMap(map) {
  const per = Math.max(1, Math.round(map.total / map.tier.length));
  // the stone: each cell's tier at a low opacity, lifted by its recent lookups against the typical cell's
  const med = [...map.recent].sort((a, b) => a - b)[map.recent.length >> 1] || 1;
  paintMap(map.tier.map(t => TIERS[t] || "t2"), map.recent.map(v => (.14 + .26 * (1 - Math.exp(-(v || 0) / med / 6))).toFixed(2)));
  XA.sweep = null;
  actFeed(map.routed);
  $("#exp-map").title = BTI18N.t('experts.mapTitle', { cells: fmt(map.tier.length), total: fmt(map.total), per: fmt(per) });
}

/* ---- the experts at work: a canvas over the cells draws the routing in every mode, over the tier colours. Each cell's lookups a second
   (the server's map, once a second, the sum of its experts') set its heat, which rises fast and cools slowly in the ember scale of the decode
   number; between frames each cell sparks at its own measured rate (scaled down so the whole map sparks ~90 times a
   second at most), and the busiest cells send out a hex ripple. Only drawn while there is heat, paused in a hidden tab;
   prefers-reduced-motion keeps the heat and drops the sparks and ripples, one still frame a second. ---- */
const XA = { sweep: null, cv: null, W: 0, H: 0, xs: null, ys: null, R: 0, sx: 0, rate: null, base: 0, scale: 1, heat: null, spark: null, rip: [], raf: 0, last: 0, spr: 0 };
function actGeom(cv, W, H, xs, ys, R, sx) {
  const dpr = Math.min(2, devicePixelRatio || 1);
  cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr);
  cv.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
  const n = xs.length, keep = XA.heat && XA.heat.length === n;
  Object.assign(XA, { cv, W, H, xs, ys, R, sx, rip: [] });
  if (!keep) { XA.heat = new Float32Array(n); XA.spark = new Float32Array(n); XA.rate = null; }
  actKick();
}
// rates: each cell's lookups a second, or null when there is no map
function actFeed(rates) {
  if (!XA.cv) return;
  if (!rates || rates.length !== XA.heat.length) { XA.rate = null; XA.rip = []; actKick(); return; }
  XA.rate = Float32Array.from(rates, v => v > 0 ? v : 0);
  // the scale: from the quieter cells (the 30th percentile) to the busy end (the 97th), so a cell glows for being busier than
  // most, not for being looked up at all (a cell sums a cluster of experts: nearly every one is)
  const all = Array.from(XA.rate).sort((a, b) => a - b), on = all.filter(v => v > 0);
  XA.base = all.length ? all[Math.floor(all.length * .3)] : 0;
  XA.scale = Math.max(1, (all.length ? all[Math.min(all.length - 1, Math.floor(all.length * .97))] : 0) - XA.base);
  XA.spr = on.reduce((a, b) => a + b, 0);
  if (still()) { for (let i = 0; i < XA.heat.length; i++) XA.heat[i] = actTarget(i); XA.spark.fill(0); actFrame(0); return; }
  actKick();
}
// a cell's heat for its rate: 0 at the quieter cells, 1 at the busy end
const actTarget = i => XA.rate ? Math.min(1, Math.max(0, XA.rate[i] - XA.base) / XA.scale) : 0;
function actKick() {
  if (XA.raf || still()) { if (still() && XA.cv) actFrame(0); return; }
  XA.last = performance.now();
  XA.raf = requestAnimationFrame(actLoop);
}
function actLoop(now) {
  XA.raf = 0;
  if (!active || !XA.cv || !XA.cv.isConnected) return;
  const dt = Math.min(.1, (now - XA.last) / 1000);
  if (document.hidden) { XA.last = now; XA.raf = requestAnimationFrame(actLoop); return; }
  if (dt < .022) { XA.raf = requestAnimationFrame(actLoop); return; }   // ~45 frames a second is plenty
  XA.last = now;
  const busy = actFrame(dt);
  if (busy) XA.raf = requestAnimationFrame(actLoop);
}
function actHex(g, x, y, R) {
  g.beginPath();
  for (let k = 0; k < 6; k++) { const a = Math.PI / 3 * k - Math.PI / 2, px = x + Math.cos(a) * R, py = y + Math.sin(a) * R; k ? g.lineTo(px, py) : g.moveTo(px, py); }
  g.closePath();
}
// one frame, dt seconds after the last (0: a still frame); true while anything is left to draw
function sweepFrame(dt) {
  // the forward pass a row at a time: each row a band of layers, top to bottom; the row being read lights whole, the ones
  // above fade behind it. One pass shown per sweep, quicker as decode is (log scale)
  const g = XA.cv.getContext("2d"), n = XA.heat.length, R = XA.R, sw = XA.sweep, rows = Math.ceil(n / mapCols);
  g.clearRect(0, 0, XA.W, XA.H);
  const period = clamp(3.4 - .5 * Math.log2(Math.max(1, sw.tps) / 25), 1.6, 3.4);
  const row0 = Math.floor(sw.pos) % rows;
  if (sw.on && dt) { sw.pos += dt * rows / period * (sw.slow[row0] ? .3 : 1); if (sw.pos >= rows) sw.pos -= rows; }
  const row = Math.floor(sw.pos) % rows, band = sw.prefill ? 3 : 1, down = 1 - Math.exp(-dt / (period / rows * 3.2));   // a trail of a few rows
  let busy = sw.on;
  for (let i = 0; i < n; i++) {
    let d = row - Math.floor(i / mapCols); if (d < 0) d += rows;
    const t = sw.on && d < band ? 1 : 0;
    let h = XA.heat[i]; h = t > h ? t : h + (t - h) * down; XA.heat[i] = h;
    if (h > .01) busy = true;
    if (h < .04) continue;
    const col = heatAt(.3 + .5 * h);
    g.globalAlpha = Math.min(1, h * 1.05); g.fillStyle = col; actHex(g, XA.xs[i], XA.ys[i], R * .96); g.fill();
    if (h > .6) { g.globalAlpha = (h - .6) * .5; g.lineWidth = 1; g.strokeStyle = heatAt(.86); actHex(g, XA.xs[i], XA.ys[i], R * .96); g.stroke(); }
  }
  g.globalAlpha = 1;
  return busy;
}
function actFrame(dt) {
  if (XA.sweep) return sweepFrame(dt);
  const g = XA.cv.getContext("2d"), n = XA.heat.length, R = XA.R, rate = XA.rate;
  g.clearRect(0, 0, XA.W, XA.H);
  const up = 1 - Math.exp(-dt / .25), down = 1 - Math.exp(-dt / 1.4), fade = Math.exp(-dt / .28);
  // sparks: Poisson at each cell's own rate, all of them scaled to ~90 a second at most
  const k = rate && XA.spr > 0 ? Math.min(1, 70 / XA.spr) : 0;
  let busy = false;
  for (let i = 0; i < n; i++) {
    const t = actTarget(i);
    let h = XA.heat[i];
    if (dt) h += (t - h) * (t > h ? up : down);
    XA.heat[i] = h;
    let s = XA.spark[i] * (dt ? fade : 1);
    if (dt && k && rate[i] > 0 && Math.random() < rate[i] * k * dt) {
      s = 1;
      if (t > .6 && XA.rip.length < 10 && Math.random() < .12) XA.rip.push({ i, a: 0 });
    }
    XA.spark[i] = s;
    const v = Math.max(h, s * .9);
    if (v > .01) busy = true;
    if (v < .04) continue;
    // the cell: the ember scale by heat, a spark lifts it toward gold
    const col = heatAt(.3 + .56 * Math.min(1, h + s * .45));
    g.globalCompositeOperation = "source-over";
    g.globalAlpha = Math.min(1, v * 1.15);
    g.fillStyle = col;
    actHex(g, XA.xs[i], XA.ys[i], R * .96); g.fill();
    g.globalCompositeOperation = "lighter";
    if (s > .3) { g.globalAlpha = (s - .3) * .8; g.fillStyle = heatAt(.9); actHex(g, XA.xs[i], XA.ys[i], R * .5); g.fill(); }
    // the glow: a wider, faint hex around the hot ones
    if (v > .5) { g.globalAlpha = (v - .5) * .3; g.fillStyle = col; actHex(g, XA.xs[i], XA.ys[i], R * 2); g.fill(); }
  }
  g.globalCompositeOperation = "lighter";
  // the ripples: an ember hex outline that widens and fades over ~0.9 s
  g.lineWidth = 1;
  XA.rip = XA.rip.filter(r => (r.a += dt / .9) < 1);
  for (const r of XA.rip) {
    g.globalAlpha = .28 * (1 - r.a) * (1 - r.a);
    g.strokeStyle = heatAt(.7 + .16 * (1 - r.a));
    actHex(g, XA.xs[r.i], XA.ys[r.i], R * (1.1 + r.a * 2.4)); g.stroke();
  }
  g.globalAlpha = 1; g.globalCompositeOperation = "source-over";
  return busy || XA.rip.length > 0 || (rate != null && XA.spr > 0);
}
new ResizeObserver(() => { mapKey = ""; if (M) draw(); }).observe($("#exp-map"));
// the column reads like decode and prefill: the first tier is the figure, the others and the held count are the line under it.
// ram: the CPU swatch drawn as the map draws a RAM cell (dark with an outline)
const swatch = (t, ram, inner) => `<span class="sw${ram && t[3] !== "t0" && t[3] !== "t1" ? " ram" : ""}" style="--c:${t[1]}">${inner}</span>`;
function legend(tiers, ram, value, unit, extra) {
  const [first, ...rest] = tiers;
  html($("#exp-v"), `${first[2] == null || first[4] ? "-" : esc(value(first[2]))}<small>${unit ? `${esc(unit)} ` : ""}${swatch(first, ram, esc(first[0]))}</small>`);
  html($("#exp-leg"), [...rest.map(t => swatch(t, ram, `${esc(t[0])} <b>${t[2] == null || t[4] ? "-" : esc(value(t[2]) + (unit ? ` ${unit}` : ""))}</b>`)),
    ...(extra ? [`<span>${esc(extra)}</span>`] : [])].join(""));   // the entries are spaced by the legend's gap, no separator
}
function drawExperts(eng, r, peers) {
  // a dense model has no experts: the column says where its weights live, and flags any that are off the GPU
  const wmap = M.experts_map && M.experts_map.kind === "weights" ? M.experts_map : null, dense = wmap || num(eng.host_weight_bytes);
  html($("#exp-h"), `${esc(dense ? BTI18N.t('experts.weights') : BTI18N.t('experts.experts'))}${!dense && r ? `<span>${esc(BTI18N.t('hero.decodeLastRequest'))}</span>` : ""}`);
  if (dense) { actFeed(null); return drawWeights(eng, wmap); }
  // the tier split of the last request's routed lookups; the peer tier shows only when the engine reports it, the SSD tier and
  // the warning only while experts are read from the SSD. Every expert in VRAM: no lookup ledger exists, and the split is all VRAM
  const resident = !eng.spill && num(eng.expert_slots) && num(eng.expert_total) && eng.expert_total > 0 && eng.expert_slots >= eng.expert_total;
  const peer = r && num(r.pcie_share) ? r.pcie_share : null, hit = resident ? 1 : r && num(r.hit_rate) ? r.hit_rate : null;
  const spill = eng.spill, ssd = spill ? (r && num(r.ssd_share) ? r.ssd_share : hit == null ? null : 0) : 0;
  const tiers = [["VRAM", T_VRAM, hit == null ? null : hit * (1 - (peer || 0)), "t0"]];
  if (peer != null) tiers.push([peers > 1 ? BTI18N.t('experts.peerCards', { n: peers }) : peers === 1 ? BTI18N.t('experts.peerCard') : BTI18N.t('experts.overPcie'), T_PEER, peer, "t1"]);
  tiers.push(["CPU", T_CPU, hit == null ? null : Math.max(0, (1 - hit) * (1 - (peer || 0)) - (ssd || 0)), "t2"]);
  if (spill) tiers.push(["SSD", T_SSD, ssd, "t3"]);
  $(".exp").classList.toggle("spill", !!spill);
  const held = num(eng.expert_slots) && num(eng.expert_total) ? BTI18N.t('experts.heldLine', { slots: fmt(Math.min(eng.expert_slots, eng.expert_total)), total: fmt(eng.expert_total) }) : "";
  $("#exp-leg").title = [spill ? BTI18N.t('experts.ssdInUse') : resident ? BTI18N.t('experts.allInVram') : BTI18N.t('experts.whereLastRequestLookupsServed'), held].filter(Boolean).join("\n");
  legend(tiers, !!M.experts_map, x => `${(x * 100).toFixed(1)}%`, "", "");
  const map = M.experts_map;
  const gb = spill ? (spill.bytes / 1024 ** 3).toFixed(1) : "";
  html($("#exp-key"), spill ? `<span class="warn"><b>${esc(BTI18N.t('experts.ssdLine', { n: spill.experts, gib: gb }))}</b></span>`
    : map ? `<span>${esc(BTI18N.t('experts.shownLine', { shown: fmt(map.tier.length), total: fmt(map.total), per: fmt(Math.max(1, Math.round(map.total / map.tier.length))) }))}</span>`
    : `<span>${held ? esc(BTI18N.t('experts.heldInVramLine', { slots: fmt(Math.min(eng.expert_slots, eng.expert_total)), total: fmt(eng.expert_total) })) : ""}</span><span>${resident ? esc(BTI18N.t('experts.allInVram')) : hit == null ? (r ? esc(BTI18N.t('experts.noLookupsReported')) : esc(BTI18N.t('experts.noRequestYet'))) : esc(BTI18N.t('experts.lastRequestLookups'))}</span>`);
  if (map) return drawExpertMap(map);
  actFeed(null);
  drawSplit(tiers, hit == null ? "" : [BTI18N.t('experts.splitTitle', { cells: SPLIT_CELLS }), held].filter(Boolean).join("\n"));
}
// the weights of a dense model, drawn like the experts: where they sit (VRAM, RAM, SSD), by bytes. The token embedding and the
// vision encoder kept in RAM on purpose count in the RAM tier; weights spilled to RAM or the SSD add a warning
function drawWeights(eng, wmap) {
  const B = n => num(n) && n > 0 ? n : 0, G = n => `${(n / 1024 ** 3).toFixed(1)}`;
  const spillRam = B(eng.host_weight_bytes), ssd = eng.spill ? B(eng.spill.bytes) : 0, emb = B(eng.host_embedding_bytes), vis = B(eng.host_vision_bytes);
  const gpu = num(eng.gpu_weight_bytes) ? eng.gpu_weight_bytes : null, ram = spillRam + emb + vis, bad = spillRam > 0 || ssd > 0;
  const tiers = [["VRAM", T_VRAM, gpu || 0, "t0", gpu == null], ["RAM", T_CPU, ram, "t2", false]];
  if (ssd > 0) tiers.push(["SSD", T_SSD, ssd, "t3", false]);
  $(".exp").classList.toggle("spill", bad);
  $("#exp-leg").title = ssd > 0 ? BTI18N.t('experts.ssdInUse') : spillRam > 0 ? BTI18N.t('experts.ramInUse') : BTI18N.t('experts.onTheGpu');
  const warn = ssd > 0 ? BTI18N.t('experts.weightsOnSsd', { gib: G(ssd) }) : BTI18N.t('experts.weightsInRam', { gib: G(spillRam) });
  legend(tiers, false, G, BTI18N.t('ui.gibAmount', { n: "" }).trim(), "");
  html($("#exp-key"), bad ? `<span class="warn"><b>${warn}</b> · ${esc(BTI18N.t('experts.slowerDecode'))}</span>` : "");
  if (!wmap) { XA.sweep = null; return drawSplit(tiers, BTI18N.t('experts.weightsSplitTitle', { cells: SPLIT_CELLS })); }
  // the weights in 576 slices, layer by layer, each where most of its bytes live; a forward pass sweeps them while a slot runs
  paintMap(wmap.tier.map(t => TIERS[t] || "t2"), wmap.tier.map(() => ".16"));
  const slots = M.slots || [], on = slots.some(s => s.is_processing), prefill = slots.some(s => s.is_processing && s.state === "prefill");
  const live = M.live || {}, tps = num(live.tok_s) && live.tok_s > 0 ? live.tok_s : 60;
  // a row is slow where most of its slices live in RAM or on the SSD
  const slow = Array.from({ length: Math.ceil(wmap.tier.length / mapCols) }, (_, r) => wmap.tier.slice(r * mapCols, (r + 1) * mapCols).filter(t => t >= 2).length * 2 > mapCols);
  if (!XA.sweep) XA.sweep = { pos: 0 };
  Object.assign(XA.sweep, { on, prefill, tps, slow });
  XA.rate = null; XA.rip = [];
  actKick();
  $("#exp-map").title = BTI18N.t('experts.weightsMapTitle');
}

/* ---- tabs: Requests | Stats | Slots | Hardware | Logs (keys 1-5 and L; #tab=req|stats|slots|hw|logs opens one) ---- */
const TABS = ["req", "stats", "slots", "hw", "logs"];
const fromHash = (/tab=(\w+)/.exec(location.hash) || [])[1];
let tab = (t => TABS.includes(t) ? t : "req")(fromHash || storeGet("basalt.tab3"));
function setTab(t) {
  if (!TABS.includes(t)) return;
  tab = t; storeSet("basalt.tab3", tab);
  draw(); drawPanes();
}
$("#tabs").addEventListener("click", e => { const b = e.target.closest("button[data-t]"); if (b) setTab(b.dataset.t); });

/* ---- split: the grip between hero and panel trades hero height for panel height; the setting is kept in localStorage ---- */
(() => {
  const KEY = "basalt.split", ROOT = document.documentElement;
  const heroFloor = () => parseInt(getComputedStyle(ROOT).getPropertyValue("--hero-floor")) || 340;   // the CSS floor: .hero's min-height, the absolute bottom
  let fitH = 0, fitAt = 0;   // the height the hero needs to show all of itself; measured, not guessed: the fixed floor let the charts squash past their min-heights and clip against the grip, so the graph-to-grip gap collapsed at the top of a drag
  const measureFit = () => {   // an off-flow auto-height clone: its grid and flex columns resolve to natural heights, so offsetHeight is exactly hero-min + padding
    const hero = $(".hero");
    if (!hero || typeof hero.cloneNode !== "function" || !hero.parentNode) return 0;
    const c = hero.cloneNode(true);
    Object.assign(c.style, { position: "absolute", top: "-99999px", left: "0", width: hero.offsetWidth + "px", height: "auto", minHeight: "0", flex: "none", gridTemplateRows: "auto auto", overflow: "visible", visibility: "hidden", pointerEvents: "none" });
    hero.parentNode.appendChild(c);
    const h = c.offsetHeight;   // synchronous read, clone removed before anything else can observe it
    c.remove();
    return h;
  };
  const floor = () => { const t = performance.now(); if (!fitH || t - fitAt > 250) { fitH = measureFit(); fitAt = t; } return Math.max(heroFloor(), fitH); };   // re-measured at ~4 Hz during a drag; content (sub- and legend-lines) changes shape
  const chromeH = () => {   // everything the two boxes share the viewport with: header + grip (its -3px margin pulls it into the hero's box) + footer
    const h = document.querySelector("header.top"), s = $("#split"), f = $(".tail");
    return (h ? h.offsetHeight : 64) + (s ? s.offsetHeight - 3 : 10) + (f ? f.offsetHeight : 36);
  };
  const clamp = h => Math.round(Math.max(300, Math.min(h, Math.max(320, innerHeight - chromeH() - floor()))));
  const read = () => { const v = getComputedStyle(ROOT).getPropertyValue("--panel-h"); return parseInt(v) || 360; };
  const put = h => { ROOT.style.setProperty("--panel-h", clamp(h) + "px"); fitStrips(); };   // the strips re-choose their axis numbers as the row height moves
  const clear = () => { ROOT.style.removeProperty("--panel-h"); fitStrips(); try { localStorage.removeItem(KEY); } catch (e) {} };
  const keep = h => { try { localStorage.setItem(KEY, String(clamp(h))); } catch (e) {} };   // the clamped value: a stored oversized height would overflow the page on the next load
  const el = $("#split"); if (!el) return;
  try { const s = parseInt(localStorage.getItem(KEY)); if (s) put(s); } catch (e) {}
  let y0 = 0, h0 = 0;
  el.addEventListener("pointerdown", e => { e.preventDefault(); y0 = e.clientY; h0 = read(); el.classList.add("drag"); el.setPointerCapture(e.pointerId); });
  el.addEventListener("pointermove", e => { if (el.classList.contains("drag")) { put(h0 + (y0 - e.clientY)); keep(read()); } });
  const end = () => { if (el.classList.remove("drag")) keep(read()); };
  el.addEventListener("pointerup", end); el.addEventListener("pointercancel", end);
  el.addEventListener("dblclick", clear);
  el.addEventListener("keydown", e => {
    if (e.key === "ArrowUp" || e.key === "ArrowDown") { put(read() + (e.key === "ArrowUp" ? 24 : -24)); keep(read()); e.preventDefault(); }
    else if (e.key === "Home") clear();
  });
  window.addEventListener("resize", () => {   // a smaller window must not keep the old drag: the grip (and the whole split layout) only lives above 760px of height
    if (getComputedStyle(el).display === "none") return;
    fitH = 0;   // width drives how tall the columns want to be: the measurement must not be reused across a resize
    try { const s = parseInt(localStorage.getItem(KEY)); put(s || read()); keep(read()); } catch (e) { put(read()); }
  });
})();
const onKey = e => {
  if (e.target.closest("input, textarea, .top") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k >= "1" && k <= "5") setTab(TABS[+k - 1]);
  else if (k === "l") setTab("logs");
};
$("#ticker").addEventListener("click", () => setTab("logs"));
function drawTabs(live, reqs, slots, total, G) {
  const n = live.queued || 0, active = slots.filter(s => s.is_processing).length;
  // while a slot runs, busy over all; otherwise the slot count, in grey
  const T = [["req", BTI18N.t('tabs.requests'), n ? BTI18N.t('tabs.queuedBadge', { n }) : reqs.length ? String(reqs.length) : "", n ? "hot" : ""],
    ["stats", BTI18N.t('tabs.stats'), "", ""],
    ["slots", BTI18N.t('tabs.slots'), active ? (total > 1 ? BTI18N.t('tabs.activeOf', { active, total }) : BTI18N.t('tabs.oneActive')) : total > 1 ? "" : BTI18N.t('tabs.oneSlot'), active ? "hot" : ""],
    ["hw", BTI18N.t('tabs.hardware'), G.length ? BTI18N.t(G.length === 1 ? 'tabs.gpuOne' : 'tabs.gpus', { n: G.length }) : "", ""],
    ["logs", BTI18N.t('tabs.logs'), warnCount ? BTI18N.t('tabs.warnBadge', { n: warnCount }) : logCount ? fmt(logCount) : "", warnCount ? "warn" : ""]];
  html($("#tabs"), T.map(t => `<button type="button" role="tab" data-t="${t[0]}" aria-selected="${t[0] === tab}">`
    + `<span>${esc(t[1])}</span>${t[2] ? `<em class="${t[3]}">${esc(t[2])}</em>` : ""}</button>`).join(""));
  $("#tabs").lastElementChild.title = warnCount ? BTI18N.t('tabs.logLinesWarnings', { n: fmt(logCount), warnings: warnCount }) : BTI18N.t('tabs.logLines', { n: fmt(logCount) });
}
function drawPanes() {
  TABS.forEach(t => { $(`#p-${t}`).hidden = t !== tab; });
  $("#lfilter").hidden = tab !== "logs"; if (tab !== "logs") $("#jump").hidden = true;
  if (tab === "logs" && follow) logEl.scrollTop = logEl.scrollHeight;   // a hidden log cannot scroll; catch up when shown
}

/* ---- Slots: 1 slot is one card across the panel, 2 side by side, 3 across with the sections in two stacked bands, 4 a 2x2 grid; past 4, two columns of compact rows ---- */
const link = g => num(g.pcie_gen_max ?? g.pcie_gen) ? `Gen${g.pcie_gen_max ?? g.pcie_gen}${num(g.pcie_width) ? ` x${g.pcie_width}` : ""}` : "";
const bar = f => `<div class="bar4"><i style="width:${(clamp(f || 0, 0, 1) * 100).toFixed(1)}%"></i></div>`;
const kc = n => n >= 1e6 ? `${n / 1048576 >= 10 ? Math.round(n / 1048576) : +(n / 1048576).toFixed(1)}M` : kt(n).replace("k", "K");
const kn = n => n >= 1e6 ? kc(n) : kt(n);   // a slot's context: 262k, 1M from a million up
const pctOf = (a, b) => b ? Math.round(a / b * 100) : 0;
const slotWord = s => !s.is_processing ? BTI18N.t('slots.idle') : s.state === "prefill" ? BTI18N.t('slots.reading') : BTI18N.t('slots.decoding');

const accept = s => s.drafts_offered > 20 ? Math.round(s.drafts_accepted / s.drafts_offered * 100) : null;
const prefixHit = s => num(s.reused) && s.prompt_tokens > 0 ? Math.round(s.reused / s.prompt_tokens * 100) : null;
const drafts = s => num(s.drafts_offered) || num(s.draft_len);     // a model with no drafting has no figures to show
// a slot's requests; a request the server did not place in a slot ran in the only one
const mine = (reqs, s) => reqs.filter(r => r.slot === s.id || (r.slot == null && s.id === 0));
// the request a slot is serving, named by its id (the X-Request-Id the client got): a short tail, the whole id in the tooltip
const ridChip = s => s.is_processing && s.request_id
  ? `<span class="rid" title="${esc(s.request_id)}">· ${esc(String(s.request_id).replace(/^[a-z]+[-_]/, "").slice(0, 8))}…</span>` : "";
function slotRows(rows, series, all = rows) {
  if (all === rows && rows.length > 4) {   // past 4 slots, two columns of compact rows
    const h = Math.ceil(rows.length / 2);
    return `<div class="sl2">${slotRows(rows.slice(0, h), series, all)}${slotRows(rows.slice(h), series, all)}</div>`;
  }
  const dense = all.length > 4, max = nice(Math.max(20, ...rows.flatMap(s => series[s.id].filter(num))));
  let h = `<div class="sl${dense ? " dense" : ""}"><div class="rw h"><span style="grid-column:1" title="${esc(BTI18N.t('slots.idleFiguresTitle'))}">${esc(BTI18N.t('slots.slot'))}</span><span class="e" style="grid-column:2">${esc(BTI18N.t('slots.tokS'))}</span><span class="sk" style="grid-column:3">${esc(BTI18N.t('slots.last60s'))}</span><span class="e" style="grid-column:4">${esc(BTI18N.t('slots.outputTok'))}</span><span class="e cx" style="grid-column:5">${esc(BTI18N.t('slots.context'))}</span><span class="e" style="grid-column:6" title="${esc(BTI18N.t('ui.draftAcceptanceNote'))}">${esc(BTI18N.t('slots.accept'))}</span></div>`;
  rows.forEach(s => {
    const a = series[s.id], st = busyStats(a), api = API[s.api] || s.api || "", acc = accept(s), hit = prefixHit(s);
    const pre = s.state === "prefill", run = s.is_processing;
    const rate = !run ? "-" : pre ? (num(s.prefill_done) && s.prompt_tokens ? `${Math.min(100, Math.round(s.prefill_done / s.prompt_tokens * 100))}%` : "…") : fmt(s.tok_s);
    h += `<div class="rw${run ? "" : " idle"}"><span class="p nm" style="grid-column:1" title="${esc(BTI18N.t('slots.slotTitle', { n: s.id + 1, state: slotWord(s) }))}">${esc(BTI18N.t('slots.slotNamed', { n: s.id + 1 }))}${dense ? `<span class="u"> · </span><span class="${run ? "api hot" : "api"}">${esc(api)}</span>` : ridChip(s)}</span>`
      + `<span class="p rate e" style="grid-column:2">${rate}</span>${spark(a, max)}`
      + `<span class="p e" style="grid-column:4">${run ? `${fmt(s.generated)}${num(s.max_tokens) ? `<span class="u">/${lim(s.max_tokens)}</span>${bar(s.generated / s.max_tokens)}` : ""}` : "-"}</span>`
      + `<span class="p e cx" style="grid-column:5">${kn(s.ctx_used || 0)}<span class="u">/${kn(s.n_ctx || 0)}</span>${bar(s.n_ctx ? s.ctx_used / s.n_ctx : 0)}</span>`
      + `<span class="p e" style="grid-column:6">${acc != null ? `${acc}<span class="u">%</span>` : "-"}</span>`
      + (dense ? "" : `<span class="s" style="grid-column:1">${run ? esc(api) + ridChip(s) : esc(BTI18N.t('slots.idle'))}</span>`
        + `<span class="s e" style="grid-column:2">${pre ? esc(BTI18N.t('slots.read')) : st ? esc(BTI18N.t('slots.avgRate', { n: Math.round(st.avg) })) : ""}</span>`
        + `<span class="s e" style="grid-column:4">${num(s.ttft_s) ? esc(BTI18N.t('slots.ttft', { n: s.ttft_s.toFixed(1) })) : ""}</span>`
        + `<span class="s e cx" style="grid-column:5">${hit != null ? esc(BTI18N.t('slots.hitPct', { pct: hit })) : ""}</span>`
        + `<span class="s e" style="grid-column:6">${num(s.draft_len) ? esc(BTI18N.t('slots.draftLen', { n: s.draft_len.toFixed(1) })) : ""}</span>`) + `</div>`;
  });
  return h + `</div>`;
}
const seg = parts => `<div class="sbar">${parts.map(p => `<i style="width:${(clamp(p[1], 0, 1) * 100).toFixed(2)}%;background:${p[0]}"></i>`).join("")}</div>`;
const ep = p => String(p || "-").replace("/v1/", "").replace("chat/completions", "chat");
const kv = (k, v) => `<div><dt>${k}</dt><dd>${v}</dd></div>`;
const kvs = rows => `<dl class="kv sm">${rows.filter(Boolean).map(r => kv(r[0], r[1])).join("")}</dl>`;
// each section: heading, the headline figure, its graphic right under it, then the rows that detail it. A row whose field the
// server does not send yet (PENDING) is left out
// an idle slot keeps its context and drafting counts but no request figures; those come from its last request
function settled(s, last) {
  if (s.is_processing || !last) return s;
  return { ...s, prompt_tokens: last.prompt_tokens, reused: last.reused, generated: last.output_tokens, ttft_s: last.ttft_s,
           draft_len: s.draft_len ?? last.draft_len, drafts_offered: s.drafts_offered ?? last.drafts_offered,
           drafts_accepted: s.drafts_accepted ?? last.drafts_accepted };
}
function slotParts(s) {
  const prompt = s.prompt_tokens || 0, cachedTok = clamp(s.reused || 0, 0, prompt), read = prompt - cachedTok, gen = s.generated || 0;
  const n = s.n_ctx || 1, used = s.ctx_used || 0, known = cachedTok + read + gen, k = known > 0 ? Math.min(1, used / known) : 0;
  return { n, used, cached: cachedTok * k, read: read * k, gen: gen * k, other: Math.max(0, used - known * k) };
}
function slotSections(slot, series, reqs, size) {
  const last = mine(reqs, slot)[0] || null, s = settled(slot, last);
  const run = s.is_processing, st = busyStats(series), acc = accept(s), now = Date.now() / 1000;
  const C = slotParts(s), hit = s.hit;
  const started = s.started, path = s.path, readMs = run ? s.prompt_ms : last ? last.prompt_ms : null;
  const pct = v => `${(v * 100).toFixed(1)}%`, per = v => num(v) ? `${big(v)} <span class="u">/ s</span>` : "-";
  const rate = run ? s.tok_s : last && num(last.decode_tok_s) ? last.decode_tok_s : st ? st.avg : null;
  const head = (h, fig) => `<h4>${h}</h4><div class="big">${fig}</div>`;
  const where = run ? path : last ? last.path : null, reading = run && s.state === "prefill";
  const prompt = s.prompt_tokens;
  // a slot reading its prompt shows how much it has read; a decoding one its rate
  const fig = reading ? `${num(s.prefill_done) && s.prompt_tokens ? Math.min(100, Math.round(s.prefill_done / s.prompt_tokens * 100)) + "%" : "-"}<small>${esc(BTI18N.t('slots.readSmall'))}</small>`
    : `${num(rate) ? fmt(rate, 1) : "-"}<small>tok/s</small>`;
  const request = `<section><h4>${run ? esc(BTI18N.t('slots.currentRequest')) : esc(BTI18N.t('slots.lastRequest'))}</h4><div class="xl${run ? " hot" : ""}">${fig}</div>`
    + kvs([[esc(BTI18N.t('slots.output')), run && num(s.max_tokens) ? `${fmt(s.generated)} <span class="u">/ ${lim(s.max_tokens)}</span>` : run ? fmt(s.generated) : last ? `${fmt(last.output_tokens)} <span class="u">tok</span>` : "-"],
      [esc(BTI18N.t('slots.prompt')), num(prompt) && prompt > 0 ? `${fmt(prompt)} <span class="u">tok</span>` : "-"],
      ["TTFT", num(s.ttft_s) ? esc(BTI18N.t('ui.seconds', { n: s.ttft_s.toFixed(1) })) : "-"],
      run ? (num(started) ? [esc(BTI18N.t('slots.elapsed')), esc(dur((now - started) * 1000))] : null) : [esc(BTI18N.t('slots.duration')), last && num(last.duration_s) ? esc(BTI18N.t('ui.seconds', { n: last.duration_s.toFixed(1) })) : "-"]])
    + `</section>`;
  const context = `<section>${head(esc(BTI18N.t('slots.context')), `<b>${kc(C.used)}</b><span class="u"> / ${kc(C.n)} · ${pctOf(C.used, C.n)}%</span>`)}`
    + `<div class="vis">${seg([["var(--fg-2)", C.cached / C.n], ["var(--fg-3)", (C.read + C.other) / C.n], ["var(--accent)", C.gen / C.n]])}</div>`
    + kvs([[esc(BTI18N.t('slots.cacheHit')), prefixHit(s) != null ? `${prefixHit(s)}%` : "-"],
      [esc(BTI18N.t('slots.cachedPrefix')), kc(Math.round(C.cached))], [esc(BTI18N.t('slots.promptRead')), kc(Math.round(C.read + C.other))],
      num(readMs) ? [esc(BTI18N.t('slots.readTime')), esc(BTI18N.t('ui.seconds', { n: (readMs / 1000).toFixed(2) }))] : null]) + `</section>`;
  const pos = s.accept_pos || [];
  const drafting = !drafts(s) ? "" : `<section>${head(esc(BTI18N.t('slots.drafting')), `<b>${acc != null ? `${acc}%` : "-"}</b><span class="u"> ${esc(BTI18N.t('slots.accepted'))}</span>`)}`
    + `<div class="vis grow">${pos.length ? `<div class="pos" title="${esc(BTI18N.t('slots.acceptanceTitle', { n: pos.length }))}">${pos.map((p, i) => `<i style="height:${(p * 100).toFixed(0)}%" title="${esc(BTI18N.t('slots.positionTitle', { n: i + 1, pct: Math.round(p * 100) }))}"></i>`).join("")}</div>` : ""}</div>`
    + kvs([[esc(BTI18N.t('slots.avgWindow')), num(s.draft_len) ? s.draft_len.toFixed(1) : "-"], [esc(BTI18N.t('slots.drafts')), num(s.drafts_offered) ? `${fmt(s.drafts_accepted)} <span class="u">/ ${fmt(s.drafts_offered)}</span>` : "-"],
      [esc(BTI18N.t('slots.tokensStep')), num(s.draft_len) && acc != null ? (1 + s.draft_len * acc / 100).toFixed(2) : "-"], [esc(BTI18N.t('slots.rejected')), num(s.drafts_offered) ? fmt(s.drafts_offered - s.drafts_accepted) : "-"]]) + `</section>`;
  const tiers = hit ? [["var(--t-vram)", hit.vram], ["var(--t-peer)", hit.peer || 0], ["var(--t-cpu)", hit.cpu]] : null;
  const experts = !hit ? "" : `<section>${head(esc(BTI18N.t('slots.expertLookups')), `<b>${pct(hit.vram)}</b><span class="u"> ${esc(BTI18N.t('slots.inVram'))}</span>`)}`
    + `<div class="vis grow">${size === "quarter" || size === "third" ? seg(tiers) : cellBlock(tiers)}</div>`
    + kvs([hit.peer != null ? [esc(BTI18N.t('slots.peerCard')), pct(hit.peer)] : null, [esc(BTI18N.t('slots.lookups')), per(hit.lookups_s)],
      hit.peer != null ? [esc(BTI18N.t('slots.overPcie')), per(hit.peer_s)] : null, [esc(BTI18N.t('slots.fromRam')), per(hit.ram_s)]]) + `</section>`;
  const H = mine(reqs, s).slice(0, 6);
  const history = `<section><h4>${esc(BTI18N.t('slots.recent'))}</h4>${H.length ? `<table class="mini"><thead><tr><th>${esc(BTI18N.t('slots.thTime'))}</th><th>${esc(BTI18N.t('slots.thEndpoint'))}</th><th class="r">${esc(BTI18N.t('slots.thOut'))}</th><th class="r">${esc(BTI18N.t('slots.tokS'))}</th></tr></thead><tbody>${H.map(r => `<tr><td>${clock(r.time * 1000)}</td><td class="dim">${esc(ep(r.path))}</td><td class="r">${fmt(r.output_tokens)}</td><td class="r">${num(r.decode_tok_s) ? r.decode_tok_s.toFixed(1) : "-"}</td></tr>`).join("")}</tbody></table>` : `<div class="dim">${esc(BTI18N.t('slots.noneYet'))}</div>`}</section>`;
  return { request, context, drafting, experts, history, where };
}
// a small block of hex cells in the tier colours, echoing the hero map: 60 cells, one per 1/60 of this slot's lookups
function cellBlock(parts) {
  const C = 15, R = 4, n = C * R, tot = parts.reduce((a, p) => a + p[1], 0) || 1;
  const k = parts.map(p => Math.round(p[1] / tot * n)); k[0] += n - k.reduce((a, b) => a + b, 0);
  const col = []; parts.forEach((p, i) => { for (let j = 0; j < k[i]; j++) col.push(p[0]); });
  const w = 10, h = w * 1.1547, sx = w + 1.6, sy = h * .75 + 1.4;
  let g = "";
  for (let r = 0, i = 0; r < R; r++) for (let c = 0; c < C; c++, i++) {
    const cx = w / 2 + c * sx + (r % 2 ? sx / 2 : 0), cy = h / 2 + r * sy;
    g += `<polygon points="${[0, 1, 2, 3, 4, 5].map(q => { const a = Math.PI / 3 * q - Math.PI / 2; return `${(cx + Math.cos(a) * h / 2).toFixed(1)},${(cy + Math.sin(a) * h / 2).toFixed(1)}`; }).join(" ")}" fill="${col[i]}"/>`;
  }
  return `<svg class="cb" viewBox="0 0 ${(C * sx + sx / 2).toFixed(1)} ${((R - 1) * sy + h).toFixed(1)}" preserveAspectRatio="xMinYMax meet" aria-hidden="true">${g}</svg>`;
}
// the one chart that spans a card: the slot's decode rate over 60 s; tokens accepted per window as faint ticks under it (PENDING)
function slotStrip(s, series, max, pin = true) {
  const A = tail(s.accept_hist || []).map(v => v > 0 ? v : null), amax = Math.max(1, ...A.filter(num));
  const y = v => 100 - 6 - Math.min(v, max) / max * 90;
  const ticks = A.map((v, i) => v == null ? "" : `<line x1="${(i / (A.length - 1) * 100).toFixed(2)}" x2="${(i / (A.length - 1) * 100).toFixed(2)}" y1="100" y2="${(100 - v / amax * 22).toFixed(1)}" stroke="var(--basalt-500)" stroke-width="1" vector-effect="non-scaling-stroke"/>`).join("");
  const run = s.is_processing, pre = s.state === "prefill";   // only the strip whose metric is CURRENT goes accent; the other waits in grey
  const line = lines(series, y).map(p => poly(p, `stroke="${run && !pre ? "var(--accent)" : run ? "var(--fg-2)" : "var(--fg-3)"}" stroke-width="1.4"`)).join("");
  const a = stats(A);
  return `<div class="strip"><div class="sh"><span>${esc(BTI18N.t('slots.decodeLast60Max', { max: tick(max) }))}</span><span>${a ? esc(BTI18N.t('slots.avgTokWindow', { avg: a.avg.toFixed(2) })) : ""}</span></div>`
    + `<div class="sc" data-sc="dec"${pin ? ' data-pin="1"' : ""}><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" data-max="${max}">${baseLine}${ticks}${line}</svg>`
    + `<span class="tk">${tick(max)}</span><span class="tk mid">${tick(max / 2)}</span><span class="tk zero">0</span></div></div>`;
}
function slotCard(s, series, reqs, max, size, want) {
  const run = s.is_processing, X = slotSections(s, series, reqs, size), gap = "<section></section>";
  // "Slot 1 · OpenAI · chat", the API name in orange while the slot runs, then the request's endpoint; the state word is the tooltip
  const clickable = size === "third" || size === "quarter";
  const head = `<header${clickable ? ' data-slot-head="1" tabindex="0"' : ""} title="${esc(BTI18N.t(clickable ? 'slots.clickFullSlot' : 'slots.slotTitle', { n: s.id + 1, state: slotWord(s) }))}"><b>${esc(BTI18N.t('slots.slotNamed', { n: s.id + 1 }))}</b><span class="sep">·</span><span class="${run ? "hot" : ""}">${esc(API[s.api] || s.api || slotWord(s))}</span>`
    + `${X.where ? `<span class="sep">·</span><span>${esc(ep(X.where))}</span>` : ""}${ridChip(s)}</header>`;
  // a section another slot shows and this one lacks keeps its column, empty, so the cards line up
  // each section names itself so a click can open it whole in the modal; the card keeps only its first rows
  const tag = (h, n) => h.startsWith("<section") ? h.replace("<section", `<section data-sec="${n}" title="${esc(BTI18N.t('slots.clickFullSlot'))}"`) : h;
  const body = tag(X.request, "request") + tag(X.context, "context") + (want.draft ? tag(X.drafting, "drafting") || gap : "") + (want.hit ? tag(X.experts, "experts") || gap : "") + (size === "full" ? X.history : "");
  return `<article class="scard ${size}${run ? "" : " idle"}" data-slot="${s.id}">${head}<div class="secs" style="--secs:${want.cols}">${body}</div>${size === "quarter" ? "" : slotStrip(s, series, max)}</article>`;
}
// no slot is up (no model, a load, sleep): the cards' layout, quiet
function slotsDown(total) {
  const n = Math.min(Math.max(1, total), 4), size = n === 1 ? "full" : n === 2 ? "half" : n === 3 ? "third" : "quarter";
  const card = k => `<article class="scard ${size} idle"><header><b>${esc(BTI18N.t('slots.slotNamed', { n: k + 1 }))}</b></header><div class="secs" style="--secs:repeat(2, minmax(0, 1fr))">`
    + `<section><h4>${esc(BTI18N.t('slots.lastRequest'))}</h4><div class="xl">-<small>tok/s</small></div></section>`
    + `<section><h4>${esc(BTI18N.t('slots.context'))}</h4><div class="big"><b>-</b></div><div class="vis">${seg([])}</div></section></div></article>`;
  return `<div class="sdown"><div class="scards n${n}">${Array.from({ length: n }, (_, k) => card(k)).join("")}</div></div>`;
}
// with many slots only the busy ones and those that ran in the last 60 s are listed, the rest being idle capacity
let slotsLast = null;   // the last drawn slots, series and requests, for the section click's modal
function drawSlots(all, allSeries, reqs, total) {
  const slots = all.filter((s, k) => total <= 4 || s.is_processing || allSeries[k].some(x => x > 0)), series = [];
  all.forEach((s, k) => { series[s.id] = allSeries[k]; });
  const n = slots.length;
  if (!all.length) return html($("#p-slots"), slotsDown(total));
  if (!n) return html($("#p-slots"), `<div class="sidle"><b>${esc(BTI18N.t('slots.noSlotsInUse'))}</b><span> ${esc(BTI18N.t('slots.slotsAvailable', { total }))}</span></div>`);
  if (n > 4) return html($("#p-slots"), slotRows(slots, series));
  // the strips' axis covers each card's number too, so an idle strip's axis is not under it
  const shown = slots.map(s => s.is_processing ? s.tok_s : (mine(reqs, s)[0] || {}).decode_tok_s).filter(num);
  const max = nice(Math.max(20, ...shown, ...series.flatMap(a => a.filter(num)))), size = n === 1 ? "full" : n === 2 ? "half" : n === 3 ? "third" : "quarter";
  // one column per section any slot shows
  const draft = slots.some(drafts), hit = slots.some(s => s.hit != null);
  const want = { draft, hit, cols: `repeat(${2 + draft + hit}, minmax(0, 1fr))${size === "full" ? " minmax(0, 1.3fr)" : ""}` };
  slotsLast = { slots, series, reqs, want, max };
  html($("#p-slots"), `<div class="scards n${n}">${slots.map(s => slotCard(s, series[s.id], reqs, max, size, want)).join("")}</div>`);
  bindStrips($("#p-slots"));
  if (slotModal != null) {   // an open slot popup rides the same tick as the cards: figures, rows and the strip stay live
    const pop = document.querySelector(".modal .secfull");
    if (!pop) slotModal = null;
    else {
      const s = slots.find(x => x.id === slotModal);
      if (s) { const P = slotPopup(s, slotsLast); pop.outerHTML = P.html;
        const hd = document.querySelector(".modal .mhd span"); if (hd) hd.innerHTML = P.title;
        const m = document.querySelector(".modal"); if (m) bindStrips(m); }
    }
  }
}
// a slot card's column opens the popup that holds the whole slot at its full density, strip included
$("#p-slots").addEventListener("click", e => {
  const sec = e.target.closest("section[data-sec], [data-slot-head]"); if (!sec) return;
  const card = sec.closest(".scard[data-slot]"); if (!card || !slotsLast) return;
  const s = slotsLast.slots[+card.dataset.slot]; if (!s) return;
  const P = slotPopup(s, slotsLast);
  openModal(P.title, P.html);
  const m = document.querySelector(".modal"); if (m) bindStrips(m);
  slotModal = s.id;
  const mb = document.querySelector(".modal .mbox"); if (mb) mb.classList.add("wide");
});
// the same click from the keyboard on a focused tile or slot header
$("#p-slots").addEventListener("keydown", e => {
  if (e.key !== "Enter" && e.key !== " ") return;
  const sec = e.target.closest("section[data-sec], [data-slot-head]"); if (!sec) return;
  e.preventDefault(); sec.click();
});
// per-slot prefill traces, recorded client-side: the server keeps only one global prefill history.
// one-second buckets: the delta of prefill_done while reading (capped - a cached prefix jumps through and
// fakes 20k+ t/s), and on every prefill->decode flip the WHOLE read is backfilled as a band of
// (prompt-reused)/prompt_ms per second - a 0.4 s prefill falls between two SSE ticks and would never show otherwise.
const prefillHist = new Map(), prefillMark = new Map();
function recordPrefill(M) {
  const now = Date.now(), sec = Math.floor(now / 1000);
  for (const s of M.slots || []) {
    const done = s.prefill_done || 0, m = prefillMark.get(s.id);
    let q = prefillHist.get(s.id); if (!q) { q = new Map(); prefillHist.set(s.id, q); }
    if (s.state === "prefill") {
      // the engine advances prefill_done in CHUNKS, not per second: the counter sits flat, then jumps. Divide
      // each jump by the time since it LAST moved and paint that true rate over every bucket since, else the
      // strip shows one detached spike per chunk boundary instead of the read
      let lc = now;
      if (m && m.on) lc = done > m.done ? now : done === m.done ? (m.lc || now) : now;   // done fell back: new prompt, fresh baseline
      if (m && m.on && done > m.done && now > (m.lc || m.t) + 150) {
        const v = Math.min(6000, (done - m.done) / ((now - (m.lc || m.t)) / 1000));
        const lo = Math.min(sec, Math.max(sec - 60, Math.floor((m.lc || m.t) / 1000) + 1));
        for (let b = lo; b <= sec; b++) q.set(b, Math.max(q.get(b) || 0, v));
      }
      prefillMark.set(s.id, { done, t: now, on: true, lc });
    } else {
      if (m && m.on && num(s.prompt_ms) && s.prompt_ms > 0 && num(s.prompt_tokens) && s.prompt_tokens > 0) {
        const rate = ((s.prompt_tokens - (s.reused || 0)) || s.prompt_tokens) / (s.prompt_ms / 1000);
        const span = Math.min(60, Math.max(2, Math.ceil(s.prompt_ms / 1000)));
        for (let k = 0; k < span; k++) { const b = sec - k; q.set(b, Math.max(q.get(b) || 0, rate)); }
      }
      prefillMark.set(s.id, { done, t: now, on: false });
    }
    for (const b of q.keys()) if (b < sec - 90) q.delete(b);
  }
}
// the slot's prefill trace as a 60-bucket series plus its scale: the strip's own drawing and its hover share one source
function prefillSeries(id) {
  const q = prefillHist.get(id) || new Map();
  const sec = Math.floor(Date.now() / 1000);
  // seconds without samples were seconds not reading: draw 0, not a gap, so the trace spans the whole window
  // and drops to the baseline when prefill hands over to decode (the line stops displaying)
  const a = Array.from({ length: 60 }, (_, j) => { const v = q.get(sec - 59 + j); return num(v) ? v : 0; });
  const nz = a.filter(v => v > 0);
  const max = nice(Math.max(1000, ...nz));
  return { a, max, y: v => 100 - 6 - Math.min(v, max) / max * 90 };
}
function prefillStrip(s, pin = false) {
  const P = prefillSeries(s.id), a = P.a, max = P.max;
  const nz = a.filter(v => v > 0);
  const y = P.y;
  const line = lines(a, y).map(p => poly(p, `stroke="${s.state === "prefill" ? "var(--accent)" : nz.length ? "var(--fg-2)" : "var(--fg-3)"}" stroke-width="1.4"`)).join("");
  return `<div class="strip"><div class="sh"><span>${esc(BTI18N.t('slots.prefillLast60Max', { max: tick(max) }))}</span></div>`
    + `<div class="sc" data-sc="pre"${pin ? ' data-pin="1"' : ""}><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" data-max="${max}">${baseLine}${line}</svg>`
    + `<span class="tk">${tick(max)}</span><span class="tk mid">${tick(max / 2)}</span><span class="tk zero">0</span></div></div>`;
}
// the strips' hover after every paint: cards and popups are rebuilt each poll, so the overlay is re-bound to fresh elements.
// a rebuild loses the element's hover index, which would blank the overlay until the pointer moves again: the index is
// kept per slot and strip kind and re-painted onto the fresh element (cards and the popup of one slot share it, so both guides agree)
const stripHover = new Map();
function bindStrips(scope) {
  if (!slotsLast) return;
  scope.querySelectorAll(".strip .sc[data-sc]").forEach(sc => {
    const card = sc.closest("[data-slot]"); if (!card) return;
    const id = +card.dataset.slot, P = sc.dataset.sc === "pre" ? prefillSeries(id) : null;
    const a = P ? P.a : slotsLast.series[id] || [];
    if (a.length > 1) hoverChart(sc, a, P ? P.y : (v => 100 - 6 - Math.min(v, slotsLast.max) / slotsLast.max * 90));
    const key = card.dataset.slot + ":" + sc.dataset.sc;
    const prev = stripHover.get(key);
    if (prev != null && prev < a.length) { sc._i = prev; if (sc._paint) sc._paint(); }
    const paint0 = sc._paint;
    sc._paint = () => { paint0(); if (sc._i == null) stripHover.delete(key); else stripHover.set(key, sc._i); };
  });
  fitStrips();
}
// the short a strip is, the fewer y-axis numbers fit: the mid guide yields first, then 0 - the max and 0 never overlap
function fitStrips() {
  document.querySelectorAll(".strip .sc").forEach(sc => {
    const h = sc.clientHeight; if (!h) return;
    sc.classList.toggle("tight", h < 44);
    sc.classList.toggle("bare", h < 26);
  });
}
// the hardware charts' hover after every paint, the same way the strips' are bound: the tab is rebuilt each poll, so
// the overlay is re-bound to fresh elements, and the pointer's sample index is kept per chart and re-painted onto the
// fresh one (a rebuild would otherwise blank the detail until the pointer moves again)
function bindHw() {
  $("#p-hw").querySelectorAll(".sb-ch[data-hw], .spark[data-hw]").forEach(el => {
    const key = el.dataset.hw, S = hwSeries.get(key);
    if (!S || S.a.length < 2) return;
    el._unit = S.unit || ""; el._dec = S.dec || 0;
    el.dataset.pin = "1";   // the detail sits in the chart's corner, not at the pointer
    const row = el.closest(".srow");   // the disk row: the hovered speed takes the momentary value's place
    // the value cell is the row's direct <b>; the hover overlay's dot is a <b> too, deeper in the row
    const cell = row && row.querySelector(":scope > b");
    if (cell) el._noteInto = cell;
    hoverChart(el, S.a, S.yf);
    const prev = hwHover.get(key);
    if (prev != null && prev < S.a.length) { el._i = prev; if (el._paint) el._paint(); }
    const paint0 = el._paint;
    el._paint = () => { paint0(); if (el._i == null) hwHover.delete(key); else hwHover.set(key, el._i); };
  });
}
// the popup's whole-card view, built from the last drawn data; drawSlots calls it too, so an open popup is live
function slotPopup(s, D) {
  const X = slotSections(s, D.series[s.id] || [], D.reqs, "full");
  const cols = `repeat(${2 + (D.want.draft ? 1 : 0) + (D.want.hit ? 1 : 0)}, minmax(0, 1fr))`;   // the full-size ladder ends in a phantom 1.3fr track meant for the card's 5-slot era - the popup needs exactly one even track per section
  const body = X.request + X.context + (D.want.draft ? X.drafting : "") + (D.want.hit ? X.experts : "");
  const api = API[s.api] || s.api;
  return { title: `${esc(BTI18N.t('slots.slotTitle', { n: s.id + 1, state: slotWord(s) }))}${api ? ` · ${esc(api)}` : ""}`,
           html: `<div class="scard full secfull" data-slot="${s.id}"><div class="secs" style="--secs:${cols}">${body}</div>${slotStrip(s, D.series[s.id] || [], D.max)}${prefillStrip(s, true)}</div>` };
}

/* ---- Requests: queue and history | tokens per request | last and best, cache | totals ---- */
function requestsPane(live, reqs, multi) {
  const rows = [];
  if (!multi && (live.state === "reading" || live.state === "generating"))
    rows.push({ t: Date.now() / 1000 - (live.elapsed_s || 0), id: BTI18N.t('requests.running'), path: "", out: live.generated, tps: live.tok_s, dur: live.elapsed_s, live: true });
  reqs.forEach(r => rows.push({ t: r.time, id: r.id, slot: r.slot, path: r.path, out: r.output_tokens, tps: r.decode_tok_s, dur: r.duration_s, finish: r.finish, err: r.error_msg, r }));
  if (!rows.length) return `<div class="qnone">${esc(BTI18N.t('requests.noRequestsYet'))}</div>`;
  // a finished request keeps what its slot card showed: prompt and cache, prefill rate, TTFT, drafting and expert lookups;
  // the drafting and experts columns appear only when some request has them
  const draft = reqs.some(drafts), hit = reqs.some(r => num(r.hit_rate));
  // counts in the table read short: 16.7k, 1.2k, 167k, 1.2M (the exact count is in the cell's title)
  const kn = n => { const t = n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e5 ? `${Math.round(n / 1e3)}k` : n >= 1e3 ? `${(n / 1e3).toFixed(1)}k` : String(Math.round(n));
                    return n >= 1e3 ? `<span title="${fmt(n)}">${t}</span>` : t; };
  const th = (k, r) => `<th${r ? ` class="r"` : ""}>${esc(BTI18N.t(k))}</th>`, td = v => `<td class="r">${v}</td>`;
  // prefill is the rate the hero's "last read" uses, so a follow-up that read only a few tokens past its cache shows none
  const before = r => !r ? td("-") + td("-") + td("-") + td("-")
    : td(num(r.prompt_tokens) && r.prompt_tokens > 0 ? kn(r.prompt_tokens) : "-") + td(prefixHit(r) != null ? `${prefixHit(r)}%` : "-")
      + td(realRead(r) ? kn(readRate(r)) : "-") + td(num(r.ttft_s) ? esc(BTI18N.t('ui.seconds', { n: r.ttft_s.toFixed(1) })) : "-");
  const after = r => (draft ? td(r && accept(r) != null ? `${accept(r)}%` : "-") : "") + (hit ? td(r && num(r.hit_rate) ? `${(r.hit_rate * 100).toFixed(1)}%` : "-") : "");
  return `<table><thead><tr><th>${esc(BTI18N.t('requests.thTime'))}</th><th>${esc(BTI18N.t('requests.thId'))}</th>${multi ? `<th>${esc(BTI18N.t('requests.thSlot'))}</th>` : ""}<th>${esc(BTI18N.t('requests.thEndpoint'))}</th><th class="r">${esc(BTI18N.t('requests.thDuration'))}</th>`
    + th('requests.thPrompt', 1) + th('requests.thCache', 1) + th('requests.thPrefill', 1) + th('requests.thTtft', 1)
    + `<th class="r">${esc(BTI18N.t('requests.thOutput'))}</th><th class="r">${esc(BTI18N.t('requests.thRate'))}</th>`
    + (draft ? th('requests.thDraft', 1) : "") + (hit ? th('requests.thExperts', 1) : "") + `</tr></thead><tbody>`
    + rows.map(r => {
      // a request that did not simply stop is marked on its id, with the reason;
      // the short reason is clickable and opens the exact message
      const odd = r.finish && r.finish !== "stop" ? (r.finish === "error" ? "err" : "warn") : "";
      const reason = r.finish && r.finish !== "stop"
        ? ` · <span class="ereason" data-id="${esc(r.id)}" data-t="${r.t}" data-ep="${esc(r.path ? ep(r.path) : "-")}" data-msg="${esc(r.err || r.finish)}" tabindex="0" title="${esc(BTI18N.t('requests.clickExactMessage', { reason: r.err || r.finish }))}">${esc(shortReason(r.finish, r.err))}</span>`
        : "";
      return `<tr${r.live ? ` class="live"` : ""}><td>${clock(r.t * 1000)}</td><td class="${odd}">${esc(r.id)}${reason}</td>`
        + (multi ? `<td class="dim">${num(r.slot) ? esc(BTI18N.t('requests.slotLabel', { n: r.slot + 1 })) : "-"}</td>` : "")
        + `<td>${r.live ? "-" : esc(ep(r.path))}</td><td class="r">${num(r.dur) ? esc(BTI18N.t('ui.seconds', { n: r.dur.toFixed(1) })) : "-"}</td>${before(r.r)}<td class="r">${num(r.out) ? kn(r.out) : "-"}</td><td class="r">${num(r.tps) ? r.tps.toFixed(1) : "-"}</td>${after(r.r)}</tr>`;
    }).join("") + `</tbody></table>`;
}
// the chip's short label: the last meaningful segment of the message
function shortReason(finish, errMsg) {
  if (!errMsg) return finish;
  const last = String(errMsg).split("|").pop().trim();
  const m = last.match(/Error type:\s*(.+)/);
  const core = (m ? m[1] : last).replace(/"/g, "");
  return core.length > 42 ? core.slice(0, 41) + "…" : core || finish;
}
$("#p-req").addEventListener("click", e => {
  const s = e.target.closest(".ereason"); if (!s || !s.dataset.msg) return;
  openModal(esc(BTI18N.t('modal.requestTitle', { id: s.dataset.id, time: clock((+s.dataset.t * 1000) || Date.now()) }))
    + (s.dataset.ep && s.dataset.ep !== "-" ? ` · ${esc(s.dataset.ep)}` : ""),
    `<div class="emsg">${esc(s.dataset.msg)}</div>`, "error");
});
const mss = s => `${Math.floor(s / 60)}:${p2(Math.floor(s % 60))}`;
function queuePane(live) {
  const q = live.queue || [], n = live.queued || 0;
  if (!n && !q.length) return `<div class="qnone">${esc(BTI18N.t('requests.queueEmpty'))}</div>`;
  const toks = q.reduce((t, r) => t + (num(r.prompt_tokens) ? r.prompt_tokens : 0), 0);
  return `<div class="qsum"><span>${esc(BTI18N.t('requests.promptWaiting', { n: fmt(Math.max(n, q.length)) }))}</span><span>${esc(BTI18N.t('requests.tokToRead', { n: fmt(toks) }))}</span></div>`
    + `<table><thead><tr><th>${esc(BTI18N.t('requests.thApi'))}</th><th class="r">${esc(BTI18N.t('requests.thPromptTok'))}</th><th class="r">${esc(BTI18N.t('requests.thWaiting'))}</th></tr></thead><tbody>`
    + q.map(r => `<tr><td>${esc(API[r.api] || r.api || "-")}</td><td class="r">${num(r.prompt_tokens) ? fmt(r.prompt_tokens) : "-"}</td><td class="r">${mss(r.waited_s || 0)}</td></tr>`).join("")
    + `</tbody></table>`;
}
// stacked columns, one per recent request, oldest first: prompt read (the uncached part) / generated, scaled to the largest
function ctxHistory(reqs) {
  const h = reqs.slice(0, 24).reverse().map(r => ({ p: (r.prompt_tokens || 0) - clamp(r.reused || 0, 0, r.prompt_tokens || 0), g: r.output_tokens || 0 }));
  if (!h.length) return `<h3>${esc(BTI18N.t('requests.tokensPerRequest'))}</h3><div class="qnone">${esc(BTI18N.t('requests.noRequestsYet'))}</div>`;
  const W = 480, H = 100, step = W / h.length, bw = step * .62;
  const top = nice(Math.max(1, ...h.map(r => r.p + r.g)) / 1.15);
  let g = "";
  h.forEach((r, i) => {
    let y = H; const x = i * step + (step - bw) / 2;
    [["p", "rgba(154, 164, 173, .5)"], ["g", "var(--accent)"]].forEach(([k, col]) => {
      const hh = r[k] / top * H; y -= hh;
      g += `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${hh.toFixed(1)}" fill="${col}"/>`;
    });
  });
  return `<div class="cx-hist"><h3>${esc(BTI18N.t('requests.tokensPerRequest'))}<span>${esc(BTI18N.t('requests.lastN', { n: h.length }))}</span></h3>`
    + `<div class="lg"><span style="--c:rgba(154,164,173,.6)">${esc(BTI18N.t('requests.legendPromptRead'))}</span><span style="--c:var(--accent)">${esc(BTI18N.t('requests.legendGenerated'))}</span></div><div class="cx-chart">`
    + `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="${esc(BTI18N.t('requests.tokensPerRequest'))}">`
    + `<line x1="0" x2="${W}" y1="${H}" y2="${H}" stroke="var(--line)"/><line x1="0" x2="${W}" y1="${H / 2}" y2="${H / 2}" stroke="var(--line-soft)" stroke-dasharray="2 4"/>${g}</svg>`
    + `<span class="tk" style="top:0">${kc(top)}</span><span class="tk" style="top:50%">${kc(top / 2)}</span><span class="tk" style="top:100%">0</span>`
    + `<div class="xl"><span>${esc(BTI18N.t('requests.oldest'))}</span><span>${esc(BTI18N.t('requests.latest'))}</span></div></div></div>`;
}
function lastList(reqs, best) {
  const r = reqs[0], bd = best.decode, bp = bestRead(best, reqs), p = M.p85 || {}, pd = p.decode, pp = p.prefill;
  return `<h3>${esc(BTI18N.t('requests.lastRequest'))}</h3><dl class="kv">`
    + kv(esc(BTI18N.t('requests.prompt')), r && num(r.prompt_tokens) ? num(r.prompt_ms) ? esc(BTI18N.t('requests.promptTokensTimed', { tokens: fmt(r.prompt_tokens), seconds: (r.prompt_ms / 1000).toFixed(2) })) : esc(BTI18N.t('requests.promptTokensPlain', { tokens: fmt(r.prompt_tokens) })) : "-")
    + kv(esc(BTI18N.t('requests.prefixCacheHit')), r && r.prompt_tokens > 0 && num(r.reused) ? `${Math.round(r.reused / r.prompt_tokens * 100)}%` : "-")
    + kv(esc(BTI18N.t('requests.decode')), r && num(r.decode_tok_s) ? `${r.decode_tok_s.toFixed(1)} tok/s` : "-") + `</dl>`
    + `<h3>${esc(BTI18N.t('requests.bestSinceStarted'))}</h3><dl class="kv">`
    + (bd ? `<div title="${esc(BTI18N.t('requests.bestDecodeTitle', { id: bd.id, tokens: fmt(bd.output_tokens), time: clock(bd.time * 1000) }))}"><dt>${esc(BTI18N.t('requests.decode'))}</dt><dd>${fmt(bd.tok_s, 1)} tok/s</dd></div>` : kv(BTI18N.t('requests.decode'), "-"))
    + (pd ? `<div title="${esc(BTI18N.t('requests.p85DecodeTitle', { n: fmt(pd.n), min: fmt(pd.min_tokens) }))}"><dt>${esc(BTI18N.t('requests.decodeP85'))}</dt><dd>${fmt(pd.tok_s, 1)} tok/s</dd></div>` : "")
    + (bp ? `<div title="${esc(BTI18N.t('requests.bestPrefillTitle', { id: bp.id, tokens: fmt(bp.read_tokens), time: clock(bp.time * 1000) }) + (bp.recent ? `, ${esc(BTI18N.t('requests.fastestRecent'))}` : ""))}"><dt>${esc(BTI18N.t('requests.prefill'))}</dt><dd>${fmt(bp.tok_s)} tok/s</dd></div>` : kv(BTI18N.t('requests.prefill'), "-"))
    + (pp ? `<div title="${esc(BTI18N.t('requests.p85PrefillTitle', { n: fmt(pp.n), min: fmt(pp.min_tokens) }))}"><dt>${esc(BTI18N.t('requests.prefillP85'))}</dt><dd>${fmt(pp.tok_s)} tok/s</dd></div>` : "") + `</dl>`;
}
function cacheList(conv, live) {
  const up = !["unloaded", "asleep", "loading"].includes(live.state) && conv, refused = up && num(conv.refused) && conv.refused > 0;
  if (!cached(conv, live) && !refused) return "";
  return `<h3>${esc(BTI18N.t('requests.conversationCache'))}</h3><dl class="kv">${cached(conv, live) ? kv(esc(BTI18N.t('requests.cached')), esc(BTI18N.t('requests.chatCachedLine', { n: conv.parked, gib: gib(conv.bytes) }))) : ""}`
    + (num(conv.evictions) && cached(conv, live) ? kv(esc(BTI18N.t('requests.evictedToMakeRoom')), fmt(conv.evictions)) : "")
    + (refused ? kv(esc(BTI18N.t('requests.parkingRefused')), fmt(conv.refused)) : "")
    + (num(conv.restored) && cached(conv, live) ? kv(esc(BTI18N.t('requests.lastRestore')), num(conv.restored_ms) ? esc(BTI18N.t('requests.restoredTimed', { tokens: fmt(conv.restored), ms: Math.round(conv.restored_ms) })) : esc(BTI18N.t('requests.restoredPlain', { tokens: fmt(conv.restored) }))) : "") + `</dl>`;
}
function sessionList(t) {
  const n = t && num(t.requests) ? t : null;
  return `<h3>${esc(BTI18N.t('requests.totals'))}</h3><dl class="kv">`
    + (n ? kv(esc(BTI18N.t('requests.requestsServed')), fmt(n.requests)) + kv(esc(BTI18N.t('requests.tokensWritten')), fmt(n.written)) + kv(esc(BTI18N.t('requests.promptTokens')), fmt(n.prompt)) + kv(esc(BTI18N.t('requests.reusedFromCache')), fmt(n.reused))
      + kv(esc(BTI18N.t('requests.timeReading')), esc(dur(n.prompt_ms))) + kv(esc(BTI18N.t('requests.timeGenerating')), esc(dur(n.decode_ms)))
      + kv(esc(BTI18N.t('requests.averageDecode')), n.decode_ms > 0 ? `${(n.written / (n.decode_ms / 1000)).toFixed(1)} <span class="u">tok/s</span>` : "-")
      + kv(esc(BTI18N.t('requests.averageRead')), n.prompt_ms > 0 ? `${fmt((n.prompt - n.reused) / (n.prompt_ms / 1000))} <span class="u">tok/s</span>` : "-")
      + kv(esc(BTI18N.t('requests.uptime')), esc(uptime())) : kv(esc(BTI18N.t('requests.requestsServed')), "-")) + `</dl>`;
}
function drawReq(live, reqs, total) {
  html($("#p-req"), `<div class="rq"><div class="rq-main"><h3>${esc(BTI18N.t('requests.queue'))}</h3>${queuePane(live)}<h3>${esc(BTI18N.t('requests.recentRequests'))}</h3>${requestsPane(live, reqs, total > 1)}</div></div>`);
}
// Stats: the tokens of the recent requests, the last request with the best since the server started, and the totals
function drawStats(live, reqs) {
  html($("#p-stats"), `<div class="stats-tab"><div class="rq-side chart">${ctxHistory(reqs)}</div><div class="rq-side fixed">${lastList(reqs, M.best || {})}${cacheList(M.conversation, live)}</div>`
    + `<div class="rq-side fixed">${sessionList(M.totals)}</div></div>`);
}

/* ---- Hardware: 1-2 cards get the rich columns, 3-4 the compact ones, 5+ a table; the System column at the right ---- */
const sbRow = (k, v, u, st) => `<div class="sb-row"><span class="k">${k}</span>${st ? `<span class="st">${st}</span>` : ""}<span class="num">${v}${u ? `<span class="u">${u}</span>` : ""}</span></div>`;
const r0 = v => num(v) ? String(Math.round(v)) : "-";
function sbLoad(h, now, label = esc(BTI18N.t('hardware.load')), key) {
  const s = stats(h);
  if (key) hwSeries.set(key, { a: h, yf: v => clamp(100 - v, 1, 99), unit: "%" });
  return `<div class="sb-met">${sbRow(label, num(now) ? `${Math.round(now)}%` : "-", "", s ? esc(BTI18N.t('hardware.minAvg', { min: Math.round(s.min), avg: Math.round(s.avg) })) : "")}${sbChart(h, 0, 100, true, null, key)}</div>`;
}
function sbPower(h, now, lim, key) {
  const s = stats(h), top = num(lim) && lim > 0 ? lim : Math.max(1, s ? s.max : 1);
  if (key) hwSeries.set(key, { a: h, yf: v => clamp(100 - v / top * 100, 1, 99), unit: " W" });
  return `<div class="sb-met">${sbRow(esc(BTI18N.t('hardware.power')), `${r0(now)}${num(lim) ? ` / ${Math.round(lim)}` : ""}`, "W", s ? esc(BTI18N.t('hardware.avgW', { avg: Math.round(s.avg) })) : "")}${sbChart(h, 0, top, false, num(lim), key)}</div>`;
}
function sbTemp(h, now, key) {
  const s = stats(h), lo = Math.min(40, s ? Math.floor(s.min) - 5 : 40), hi = Math.max(85, s ? Math.ceil(s.max) + 5 : 85);
  if (key) hwSeries.set(key, { a: h, yf: v => clamp(100 - (v - lo) / (hi - lo) * 100, 1, 99), unit: " °C" });
  return `<div class="sb-met">${sbRow(esc(BTI18N.t('hardware.temp')), r0(now), "°C", s ? esc(BTI18N.t('hardware.minMaxTemp', { min: Math.round(s.min), max: Math.round(s.max) })) : "")}${sbChart(h, lo, hi, false, null, key)}</div>`;
}
const gpuMeta = g => `${num(g.temp) ? `<b>${Math.round(g.temp)}</b> °C` : ""}${num(g.temp) && link(g) ? " · " : ""}${esc(link(g))}`;
const vramRow = g => `<div class="sb-met">${sbRow(esc(BTI18N.t('hardware.vram')), num(g.mem_used) ? `${gib(g.mem_used)} / ${gib(g.mem_total)}` : "-", "GiB")}${bar(num(g.mem_total) ? g.mem_used / g.mem_total : 0)}</div>`;
function sbGpu(g, h, name, short, foot) {
  return `<div class="gpu"><div class="gh" title="${esc(name)}"><span class="gn">${esc(short || name)}</span><span class="gm">${gpuMeta(g)}</span></div>`
    + vramRow(g) + `<div class="gch">${sbLoad(tail(h.util), g.util, undefined, g.index + ":util")}${sbPower(tail(h.power), g.power, g.power_limit, g.index + ":power")}${sbTemp(tail(h.temp), g.temp, g.index + ":temp")}</div>`
    + (foot ? `<div class="gfoot" title="${esc(BTI18N.t('hardware.gpuFootTitle'))}">${foot}</div>` : "") + `</div>`;
}
function sbTable(G, H, names) {
  let h = `<div class="sb-tbl"><div class="h l">${esc(BTI18N.t('hardware.thGpu'))}</div><div class="h">${esc(BTI18N.t('hardware.thLoad'))}</div><div class="h">${esc(BTI18N.t('hardware.thVramGib'))}</div><div class="h">${esc(BTI18N.t('hardware.thPowerW'))}</div><div class="h">${esc(BTI18N.t('hardware.thTempC'))}</div><div class="h">${esc(BTI18N.t('hardware.thLink'))}</div>`;
  G.forEach(g => {
    h += `<div class="t">${esc(names(g))}</div><div class="c">${num(g.util) ? `${Math.round(g.util)}%` : "-"}</div>`
      + `<div class="c">${gib(g.mem_used)}<span class="u">/${gib(g.mem_total)}</span></div>`
      + `<div class="c">${r0(g.power)}<span class="u">/${r0(g.power_limit)}</span></div><div class="c">${r0(g.temp)}</div><div class="c dim">${esc(link(g))}</div>`;
  });
  // the mean load and total power of all cards, sample by sample
  const series = k => tail(H[0] ? H[0][k] : []).map((_, i) => {
    const v = H.map(x => tail(x[k])[i]).filter(num);
    return v.length ? v.reduce((t, x) => t + x, 0) / (k === "util" ? v.length : 1) : null;
  });
  const sum = k => G.reduce((t, g) => t + (num(g[k]) ? g[k] : 0), 0);
  const load = G.filter(g => num(g.util)), mean = load.length ? load.reduce((t, g) => t + g.util, 0) / load.length : null;
  return h + `</div><div class="gpu agg"><div class="gh"><span class="gn">${esc(BTI18N.t('hardware.allGpus', { n: G.length }))}</span></div><div class="gch">`
    + sbLoad(series("util"), mean, esc(BTI18N.t('hardware.meanLoad')), "agg:util") + sbPower(series("power"), sum("power"), sum("power_limit") || null, "agg:power") + `</div></div>`;
}
// a labelled stacked bar: every segment's name and value sit under the bar. A label stays at its slice's start and
// slides right only as far as it must to clear its neighbour; a term that would overrun the bar falls back to the
// short form at the same start, and a label that still cannot fit inside the bar leaves the row - its slice keeps
// the title, so the figure stays one hover away. parts: [short, colour, bytes, whole term?] - hovering either the
// slice or the label names it fully
function labelledBar(parts, T, px) {
  // the span stacks name over value and the two lines differ in size: the 11px name runs ~7.1px a
  // character and the 12px value ~7.8px on this stack's font, so the reservation covers the wider
  // of the two lines, plus 2px of slack
  const need = (w, v) => (Math.max(w.length * 7.1, v.length * 7.8) + 2) / px * 100;
  let at = 0;
  const segs = parts.map(p => {
    const w = p[2] / T * 100, term = p[3] || p[0], v = gib(p[2]);
    const c = { ...p, at, w, v, term, short: p[0], needT: need(term, v), needS: need(p[0], v) };
    at += w; return c;
  });
  const all = segs.slice();   // the bar keeps every slice; only a label that cannot sit inside leaves the row
  // a label slides right just far enough to clear its neighbour and stays at its slice's start when the
  // room is there; a term that would overrun the bar falls back to the short form at the same start; a
  // label that still cannot fit inside the bar leaves the row - its slice keeps the title, so the figure
  // stays one hover away - and the row is re-placed until clean
  const place = () => {
    let prevEnd = 0;
    for (const c of segs) {
      c.pos = Math.max(c.at, prevEnd);
      c.need = c.needT; c.name = c.term;
      if (c.w < c.needT && c.short !== c.term) { c.need = c.needS; c.name = c.short; }   // slice narrower than the term
      if (c.pos + c.need > 100 && c.short !== c.term) { c.need = c.needS; c.name = c.short; }
      prevEnd = c.pos + c.need + 0.8;                                                   // a breath between labels
    }
    // the tail slice ends at the bar's edge: its label right-anchors there, under the tail's free
    // space, and claims that end first - a neighbour that cannot clear it leaves the row
    const last = segs[segs.length - 1];
    if (last && last.at + last.w >= 99.9) last.pos = Math.min(last.pos, 100 - last.need);
    // a label that lands on the next one tries its own slice's right edge, then the gap just before
    // that label, then the same two places in the short form, before it gives up the row
    for (let i = 0; i + 1 < segs.length; ++i) {
      const c = segs[i];
      if (c.pos + c.need + 0.8 > segs[i + 1].pos) {
        const lower = i ? segs[i - 1].pos + segs[i - 1].need : 0;
        const forms = [[c.need, c.name]];
        if (c.short !== c.name) forms.push([c.needS, c.short]);
        for (const [d, nm] of forms) {
          let done = false;
          for (const p of [c.at + c.w - d, segs[i + 1].pos - d - 0.8])
            if (p >= lower && p + d + 0.8 <= segs[i + 1].pos) { c.pos = p; c.need = d; c.name = nm; done = true; break; }
          if (done) break;
        }
      }
    }
  };
  place();
  for (;;) {
    let bad = -1;
    for (let i = 0; i < segs.length; ++i) {
      if (segs[i].pos + segs[i].need > 100) { bad = i; break; }
      if (i + 1 < segs.length && segs[i].pos + segs[i].need > segs[i + 1].pos) { bad = i; break; }
    }
    if (bad < 0 || !segs.length) break;
    segs.splice(bad, 1);
    place();
  }
  const title = c => esc(BTI18N.t('hardware.segmentTitle', { name: c[3] || c[0], gib: gib(c[2]) }));
  return `<div class="lbar"><div class="sbar">${all.map(c => `<i style="width:${c.w.toFixed(2)}%;background:${c[1]}" title="${title(c)}"></i>`).join("")}</div>`
    + `<div class="lb">${segs.map(c => `<span style="left:${c.pos.toFixed(2)}%" title="${title(c)}"><em>${esc(c.name)}</em><b>${gib(c[2])}</b></span>`).join("")}</div></div>`;
}
// the expert slots, the KV cache (when the engine says), the card's fixed weights (when it counts them) and the rest
// in use: the CUDA context and workspaces. Without a weight count the engine's own bytes stay under the "Other" name.
const VP = w => [["experts", BTI18N.t('hardware.expertsShort'), "var(--t-vram)", BTI18N.t('hardware.experts')],
                 ["kv", "KV", "var(--t-peer)", BTI18N.t('hardware.kvCache')]]
  .concat(w ? [["weights", BTI18N.t('hardware.weightsShort'), "var(--fg-3)", BTI18N.t('hardware.weights')]] : [])
  .concat([["other", w ? BTI18N.t('hardware.ctxShort') : BTI18N.t('hardware.other'), "var(--fg-2)", w ? BTI18N.t('hardware.cudaContext') : BTI18N.t('hardware.other')]]);
function vramSplit(g, px) {
  const v = g.vram_parts, T = g.mem_total || 1;
  // always draw the labelled bar: the label row is part of the column's height, so a card without
  // a component breakdown must not stretch its graphs and drop its VRAM bar relative to its peer
  const parts = (v ? VP(v.weights != null).filter(p => v[p[0]] > 0).map(p => [p[1], p[2], v[p[0]], p[3]])
                   : [[BTI18N.t('hardware.inUse'), "var(--fg-2)", g.mem_used || 0]])
    .concat([[BTI18N.t('hardware.free'), "var(--basalt-800)", Math.max(0, T - g.mem_used)]]);
  return labelledBar(parts, T, px);
}
const mb = v => num(v) ? v >= 1000 ? `${(v / 1000).toFixed(1)} GB/s` : `${Math.round(v)} MB/s` : "-";
// stat cells: label above value, in a grid; a cell whose field is missing is left out
const cells = rows => `<dl class="cells">${rows.filter(Boolean).map(r => `<div${r[2] ? ` title="${esc(r[2])}"` : ""}><dt>${r[0]}</dt><dd>${r[1]}</dd></div>`).join("")}</dl>`;
const when = (v, row) => v == null ? null : row;
function gpuDetail(g) {
  const sm = g.sm_clock, mem = g.mem_clock, h2d = g.h2d_gbps, held = g.expert_slots, thr = g.throttle;
  return cells([when(sm, [esc(BTI18N.t('hardware.smClock')), `${fmt(sm)} <span class="u">MHz</span>`]), when(mem, [esc(BTI18N.t('hardware.memoryClock')), `${fmt(mem)} <span class="u">MHz</span>`]),
    link(g) ? [esc(BTI18N.t('hardware.pcieLink')), esc(link(g))] : null,
    when(h2d, [esc(BTI18N.t('hardware.hostToGpu')), `${h2d} <span class="u">GB/s</span>`, BTI18N.t('hardware.measuredHostToDevice')]),
    [esc(BTI18N.t('hardware.trafficIn')), mb(g.pcie_rx_mb)], [esc(BTI18N.t('hardware.trafficOut')), mb(g.pcie_tx_mb)],
    when(held, [esc(BTI18N.t('hardware.expertsHeld')), fmt(held)]), when(thr, [esc(BTI18N.t('hardware.throttling')), thr || esc(BTI18N.t('hardware.throttleNone'))])]);
}
function gpuRich(g, h, name, cls) {
  // the label row reserves in percentages, so it needs the bar's real width: the previous frame's is a
  // measurement, the guess only serves the first draw before any bar exists
  const prevVb = [...$("#p-hw").querySelectorAll(".gpu .vb")][g.index];
  return `<div class="gpu ${cls}"><div class="gh"><span class="gn">${esc(name)}</span><span class="gm">${gpuMeta(g)}</span></div>`
    + `<div class="gch3">${sbLoad(tail(h.util), g.util, undefined, g.index + ":util")}${sbPower(tail(h.power), g.power, g.power_limit, g.index + ":power")}${sbTemp(tail(h.temp), g.temp, g.index + ":temp")}</div>`
    + `<section class="vb"><h4>${esc(BTI18N.t('hardware.vram'))} <span>${gib(g.mem_used)} / ${gib(g.mem_total)} GiB</span></h4>${vramSplit(g, prevVb ? prevVb.clientWidth : (cls === "one" ? 960 : 455))}</section>${gpuDetail(g)}</div>`;
}
function gpuFoot(g) {
  const sm = g.sm_clock, h2d = g.h2d_gbps, held = g.expert_slots;
  return [num(sm) ? `${fmt(sm)} MHz` : "", num(h2d) ? `${h2d} GB/s` : "", num(held) ? big(held) : ""].filter(Boolean).join(" · ");
}
function drawHw(hw, st, hist, eng) {
  gid = 0;
  hwSeries.clear();
  const G = hw.gpus || [], H = Object.fromEntries((hist.gpus || []).map(x => [x.index, x]));
  const named = Object.fromEntries((st.gpus || []).map(g => [g.index, shortGpu(g.name)]));
  const title = g => `GPU ${g.index} · ${named[g.index] || "GPU"}`;
  const gpus = !G.length ? `<div class="empty">${esc(BTI18N.t('hardware.noGpuReadings'))}</div>`
    : G.length > 4 ? `<div class="gtab">${sbTable(G, G.map(g => H[g.index] || {}), title)}</div>`
    : G.length <= 2 ? `<div class="gpus rich n${G.length}">${G.map(g => gpuRich(g, H[g.index] || {}, title(g), G.length === 1 ? "one" : "two")).join("")}</div>`
    : `<div class="gpus n${G.length}">${G.map(g => sbGpu(g, H[g.index] || {}, title(g), named[g.index], gpuFoot(g))).join("")}</div>`;
  const R = hw.ram_parts, T = hw.ram_total || 1, dh = hw.disk_hist, bw = ahead(hw, "ram_bw_gbs"), commit = eng.commit;
  const ccd = (hw.cpu_ccd || []).map((v, i) => `<div class="ccd"><span>CCD ${i}</span>${bar(num(v) ? v / 100 : 0)}<b>${num(v) ? `${Math.round(v)}%` : "-"}</b></div>`).join("");
  // RAM: the engine's expert tier, the kernel's own bytes and the processes around them; the page cache is a
  // separate reading that shows as a stat cell. While the kernel sample is missing its bytes sit in a lump still
  // named "Other" (an engine-side roll keeps it honest)
  const kr = R && R.kernel > 0, ap = R && (R.apps != null ? R.apps : R.other);
  const rams = [...$("#p-hw").querySelectorAll(".hw-s .lbar")];
  const prevRam = rams.length ? rams[rams.length - 1] : null;
  const ram = R ? labelledBar([[esc(BTI18N.t('hardware.experts')), "var(--t-cpu)", R.experts],
    kr ? [esc(BTI18N.t('hardware.kernelShort')), "var(--fg-2)", R.kernel, esc(BTI18N.t('hardware.kernel'))] : null,
    [esc(kr ? BTI18N.t('hardware.appsShort') : BTI18N.t('hardware.other')), "var(--raised)", ap, kr ? esc(BTI18N.t('hardware.processes')) : null],
    [esc(BTI18N.t('hardware.available')), "var(--basalt-800)", T - hw.ram_used]].filter(Boolean), T, prevRam ? prevRam.clientWidth : 340)
    : bar(num(hw.ram_total) ? hw.ram_used / T : 0);
  const diskCell = `${num(hw.disk_read_mb) ? hw.disk_read_mb.toFixed(1) : "-"} <span class="u">MB/s</span>`;
  const disk = dh ? `<div class="dsk">${spark(tail(dh), nice(Math.max(10, ...dh.filter(num))), "disk")}</div>` : "<span></span>";
  const held = num(eng.expert_slots) && num(eng.expert_total) && eng.expert_total > 0 ? `${fmt(eng.expert_slots)} <span class="u">of ${fmt(eng.expert_total)}</span>` : null;
  // four blocks spread over the column's height, so a block without its pending rows leaves no hole
  const sys = `<div class="blk"><h4 title="${esc(st.cpu_name || "")}">${esc(shortCpu(st.cpu_name) || "CPU")} <span>${num(hw.cpu) ? `${Math.round(hw.cpu)}%` : ""}</span></h4>${ccd}</div>`
    + `<div class="blk"><h4>RAM <span>${gib(hw.ram_used)} / ${gib(hw.ram_total)} GiB</span></h4>${ram}</div>`
    + `<div class="blk"><div class="srow"><span>${esc(BTI18N.t('hardware.read'))}</span>${disk}<b>${diskCell}</b></div></div>`
    + cells([R ? [esc(BTI18N.t('hardware.pageCache')), `${gib(R.page_cache)} <span class="u">GiB</span>`] : null,
      when(bw, [esc(BTI18N.t('hardware.ramBandwidth')), `${bw} <span class="u">GB/s</span>`]), held ? [esc(BTI18N.t('hardware.expertsInVram')), held, BTI18N.t('hardware.expertsHeldInVram')] : null, [esc(BTI18N.t('hardware.uptime')), esc(uptime())],
      [esc(BTI18N.t('hardware.driver')), st.driver ? `${esc(st.driver)} <span class="u">CUDA ${esc(st.cuda || "-")}</span>` : "-"],
      eng.version ? ["Basalt", `${esc(eng.version)}${commit ? ` <span class="u">${esc(commit)}</span>` : ""}`] : null]);
  html($("#p-hw"), `<div class="hw"><div class="hw-g">${gpus}</div><div class="hw-s">${sys}</div></div>`);
  bindHw();
}

/* ---- the no-model screen saver: a field of basalt column tops seen from above, on its own. A soft band of light crosses it every ~40 s,
   and now and then one column flares ember and cools back to stone over ~9 s. The mark's seven columns sit at the centre, its
   middle one ember. Canvas at 8 frames a second, skipped while the tab is hidden and stopped when a model loads;
   prefers-reduced-motion draws one still frame. ---- */
const SS = { on: false, timer: 0, cells: [], hot: [], mark: [], W: 0, H: 0, R: 19, t0: 0 };
const STONE = [[26, 32, 37], [34, 42, 49], [40, 49, 58], [44, 53, 62], [31, 38, 44]];
const mix = (a, b, f) => a.map((x, k) => Math.round(x + (b[k] - x) * f));
function saverLayout() {
  const c = $("#ss"), r = c.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
  SS.W = r.width; SS.H = r.height; c.width = Math.round(r.width * dpr); c.height = Math.round(r.height * dpr);
  c.getContext("2d").setTransform(dpr, 0, 0, dpr, 0, 0);
  const R = SS.R, w = R * Math.sqrt(3), sy = R * 1.5;
  SS.cells = [];
  for (let y = 0, row = 0; y < SS.H + R; y += sy, row++)
    for (let x = row % 2 ? w / 2 : 0; x < SS.W + w; x += w) SS.cells.push({ x, y, base: STONE[(row * 7 + Math.round(x / w) * 13) % STONE.length] });
  if (!SS.cells.length) return;
  // the mark: the cell nearest the centre and its six neighbours
  const near = (px, py) => SS.cells.reduce((b, c, i) => Math.hypot(c.x - px, c.y - py) < Math.hypot(SS.cells[b].x - px, SS.cells[b].y - py) ? i : b, 0);
  const m = SS.cells[near(SS.W / 2, SS.H * .44)];
  SS.mark = [near(m.x, m.y)].concat([0, 1, 2, 3, 4, 5].map(k => near(m.x + Math.cos(Math.PI / 3 * k) * w, m.y + Math.sin(Math.PI / 3 * k) * w)));
}
function hexPath(g, x, y, R) {
  g.beginPath();
  for (let k = 0; k < 6; k++) { const a = Math.PI / 3 * k - Math.PI / 2, px = x + Math.cos(a) * (R - 1.2), py = y + Math.sin(a) * (R - 1.2); k ? g.lineTo(px, py) : g.moveTo(px, py); }
  g.closePath();
}
function saverFrame(still) {
  const g = $("#ss").getContext("2d"), t = (performance.now() - SS.t0) / 1000;
  g.clearRect(0, 0, SS.W, SS.H);
  // the light band: along the diagonal, one crossing every 40 s
  const span = SS.W + SS.H, pos = still ? span * .35 : ((t / 40 + .3) % 1) * (span + 600) - 300;
  if (!still && SS.cells.length && Math.random() < .08 && SS.hot.length < 5) {
    const i = Math.floor(Math.random() * SS.cells.length);
    if (!SS.mark.includes(i)) SS.hot.push({ i, t });
  }
  SS.hot = SS.hot.filter(h => t - h.t < 9);
  const heat = new Map(SS.hot.map(h => [h.i, 1 - (t - h.t) / 9]));
  SS.cells.forEach((c, i) => {
    const d = (c.x + c.y) - pos, band = Math.exp(-(d * d) / (2 * 200 * 200));
    let col = mix(c.base, [92, 104, 116], band * .7);
    if (SS.mark.includes(i)) col = mix(col, [70, 82, 94], .75);
    const h = heat.get(i);
    if (h != null) col = h > .7 ? mix([242, 102, 43], [255, 181, 71], (h - .7) / .3) : mix(col, h > .35 ? [242, 102, 43] : [184, 64, 26], Math.min(1, h / .35));
    if (i === SS.mark[0]) col = [242, 102, 43];
    hexPath(g, c.x, c.y, SS.R); g.fillStyle = `rgb(${col})`; g.fill();
  });
}
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
function saverLoop() {
  if (!SS.on) return;
  if (!document.hidden) saverFrame(false);
  SS.timer = setTimeout(saverLoop, 125);   // 8 frames a second is plenty for a 40 s sweep and 9 s fades
}
function saver(on) {
  if (on === SS.on) return;
  SS.on = on; clearTimeout(SS.timer);
  if (!on) return;
  SS.t0 = performance.now(); SS.hot = [];
  saverLayout();
  if (still()) return saverFrame(true);
  saverLoop();
}
new ResizeObserver(() => { if (SS.on) { saverLayout(); saverFrame(true); } }).observe($(".hero"));

/* ---- the whole page ---- */
function draw() {
  if (!M || !active) return;
  const live = M.live || {}, eng = M.engine || {}, hist = M.history || {}, reqs = M.requests || [];
  const total = (live.slots || {}).total || 1, slots = M.slots || [];
  const models = M.models || [];
  const none = models.length > 0 && !models.some(m => (m.status.value === "loaded" && m.parked_mib == null) || m.status.value === "loading");
  drawTotals(M.totals);
  // no model: the screen saver takes the hero, with one line on how to load one
  $(".hero").classList.toggle("empty", none);
  $("#none").hidden = !none;
  if (none && !$("#ss")) html($("#none"), `<canvas id="ss" aria-hidden="true"></canvas>`);
  saver(none);
  drawHero(live, hist, reqs, M.best || {}, slots, total);
  if (!none) drawExperts(eng, reqs[0], Math.max(0, ((M.hardware || {}).gpus || []).length - 1));
  drawTabs(live, reqs, slots, total, (M.hardware || {}).gpus || []);
  // only the open pane is drawn; the others are drawn when opened
  if (tab === "req") drawReq(live, reqs, total);
  else if (tab === "stats") drawStats(live, reqs);
  else if (tab === "slots") drawSlots(slots, slots.map(s => tail((hist.slot_tok_s || [])[s.id])), reqs, total);
  else if (tab === "hw") drawHw(M.hardware || {}, M.hardware_static || {}, hist, eng);
}

/* ---- logs: a level class per line, a warning count, the footer ticker; the level filter's buttons carry the
   server's lifetime counts, and a level's own newest lines come from the server ---- */
// the engine's long conversation cache lines, shortened for the panel (the log and the API keep the raw line)
function shortLog(msg) {
  const k = n => n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : n >= 1000 ? `${Math.round(n / 1000)}k` : String(n), g = b => BTI18N.t('ui.gibAmount', { n: (b / 1024 ** 3).toFixed(1) });
  let m = /conversation cache: parked (\d+) tokens in [\d.]+ ms; parked=(\d+) bytes=(\d+)/.exec(msg);
  if (m) return BTI18N.t('logs.parkedLine', { tokens: k(+m[1]), cached: m[2], gib: g(+m[3]) });
  m = /conversation cache: restored (\d+) tokens \(\w+\) in ([\d.]+) ms/.exec(msg);
  return m ? BTI18N.t('logs.restoredLine', { tokens: k(+m[1]), ms: Math.round(+m[2]) }) : msg;
}
const logEl = $("#log"), MAXLOG = 400;
let logCount = 0, warnCount = 0, follow = true;
let logRaw = [];        // the entries on screen as the server sent them: a language switch redraws the lines from these
let logNote = null;     // the note shown in place of lines: a dictionary key (see clearLog), or null
let logConn = "connecting";   // the log stream's last status, for the status line
let logLevels = null, logTab = storeGet("basalt.logtab") || "all";
let logWin = null, logWinMax = 0;      // the open level's newest lines, fetched from the server's whole ring
const logShown = e => logTab === "all" || e.lvl === logTab;
const srcTag = s => s === "srv" ? BTI18N.t('ui.server') : s === "eng" ? BTI18N.t('ui.engine') : s;
function lineEl(e) {
  const d = document.createElement("div");
  d.className = e.lvl === "info" ? "" : e.lvl;
  const t = document.createElement("i"); t.textContent = clock(e.t * 1000);
  const s = document.createElement("u"); s.textContent = srcTag(e.src);
  const m = document.createElement("span"); m.textContent = shortLog(e.msg);
  d.append(t, s, m); d.title = e.msg;
  return d;
}
function levelCount(l) {               // the server's lifetime counts, not the ones this client happened to keep
  return !logLevels ? 0 : l === "all" ? (logLevels.info || 0) + (logLevels.warn || 0) + (logLevels.err || 0) : (logLevels[l] || 0);
}
function drawLFilter() {
  $("#lfilter").querySelectorAll("button").forEach(b => {
    b.setAttribute("aria-pressed", String(b.dataset.f === logTab));
    const word = b.dataset.f === "warn" ? BTI18N.t('static.main.warnings') : b.dataset.f === "err" ? BTI18N.t('static.main.errors') : BTI18N.t('static.main.all');
    b.textContent = logLevels ? `${word} (${fmt(levelCount(b.dataset.f))})` : word;
  });
}
function emptyNote(text) {
  const d = document.createElement("div"); d.className = "empty"; d.textContent = text; logEl.replaceChildren(d);
}
function domAppend(lines) {
  if (!lines.length) return;
  logEl.querySelector(".empty")?.remove();
  logEl.append(...lines.map(lineEl));
  logRaw.push(...lines);
  while (logEl.childElementCount > MAXLOG) { logEl.firstChild.remove(); logRaw.shift(); }
  logNote = null;
}
function renderLogs() {                // the All level shows the client's own newest lines
  const lines = logRaw.filter(logShown);
  if (lines.length) { logEl.replaceChildren(...lines.map(lineEl)); if (follow) logEl.scrollTop = logEl.scrollHeight; }
  else emptyNote(BTI18N.t('ui.noLogLinesYet'));
}
async function showLogs() {            // the level buttons ask the server for the newest lines at their level,
  drawLFilter();                       // so boot-time lines show up although no client kept them
  if (logTab === "all") { logWin = null; renderLogs(); return; }
  const tab = logTab;
  logWin = null;
  try {
    const r = await get(`api/logs?level=${tab}&limit=${MAXLOG}&after=0`);
    if (logTab !== tab) return;        // another level was chosen while this was in flight
    logWin = r.lines; logWinMax = logWin.length ? logWin[logWin.length - 1].id : 0;
    if (logWin.length) { logEl.replaceChildren(...logWin.map(lineEl)); if (follow) logEl.scrollTop = logEl.scrollHeight; }
    else emptyNote(logLevels && logLevels[tab] ? `The ${tab === "warn" ? "warning" : "error"} lines are older than what the server keeps.` : `No ${tab === "warn" ? "warnings" : "errors"}.`);
  } catch (e) { /* the metrics poll reports the connection */ }
}
function append(lines) {
  if (!lines || !lines.length) return;      // SSE delivers empty frames; the ticker reads lines[len-1]
  logCount += lines.length; warnCount += lines.filter(l => l.lvl === "warn" || l.lvl === "err").length;
  const z = lines[lines.length - 1];
  lastLogLine = z; drawTicker();
  $("#ticker").dataset.lvl = z.lvl;
  if (logTab === "all") domAppend(lines);
  else if (logWin) {                   // a live line at the open level joins the window's lines
    const fresh = lines.filter(e => e.lvl === logTab && e.id > logWinMax);
    if (fresh.length) { logWinMax = fresh[fresh.length - 1].id; domAppend(fresh); }
  }
  draw();
}
logEl.addEventListener("scroll", () => { follow = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 12; $("#jump").hidden = follow; });
$("#jump").onclick = () => { follow = true; logEl.scrollTop = logEl.scrollHeight; $("#jump").hidden = true; };
$("#lfilter").addEventListener("click", e => {
  const b = e.target.closest("button[data-f]"); if (!b || b.dataset.f === logTab) return;
  logTab = b.dataset.f; storeSet("basalt.logtab", logTab);
  showLogs();
});
// the footer's newest line, and the log itself: the entries, or the note that stands in for them
let lastLogLine = null;
const drawTicker = () => text($("#ticker-t"), lastLogLine ? `${clock(lastLogLine.t * 1000)}  ${srcTag(lastLogLine.src)}  ${shortLog(lastLogLine.msg)}` : "");
function drawLogNote() {
  const d = document.createElement("div"); d.className = "empty"; d.textContent = BTI18N.t(logNote); logEl.replaceChildren(d);
}
function clearLog(noteKey) {
  logCount = 0; warnCount = 0; logRaw = []; logNote = noteKey; lastLogLine = null;
  logWin = null; logWinMax = 0;
  drawLogNote(); drawTicker();
  $("#ticker").dataset.lvl = "";
}

/* ---- streamed logs (stream() is topbar.js's; the state stream is the shell's, handed to state() below) ---- */
let lastLog = null, logInstance = null;
const connectLogs = stream(() => "api/logs/stream" + (lastLog === null ? "" :
  `?after=${lastLog}&instance=${encodeURIComponent(logInstance)}`), data => {
  const reset = data.reset || (logInstance !== null && logInstance !== data.instance_id);
  if (reset) {
    clearLog('ui.serverRestarted'); lastLog = null;
  }
  logInstance = data.instance_id;
  if (data.dropped) append([{ t: Date.now() / 1000, src: "srv", lvl: "warn", msg: BTI18N.t('ui.logLinesDropped') }]);
  const fresh = (data.lines || []).filter(line => lastLog === null || line.id > lastLog);
  append(fresh);
  lastLog = data.next;
  if (!logCount && !reset) clearLog('ui.noLogLinesYet');
  if (reset && !fresh.length && !data.dropped) draw();
}, state => { logConn = state; drawLogStatus(); }, apiKey);
const drawLogStatus = () => text($("#log-status"), { connecting: BTI18N.t('ui.connecting'), locked: BTI18N.t('ui.apiKeyRequired'),
  live: BTI18N.t('ui.live'), offline: BTI18N.t('ui.disconnectedRetrying') }[logConn]);

/* the server's lifetime level counts: /api/logs answers with them on every call, so a line-free
   poll keeps the level buttons' numbers current without touching the SSE line transport */
let levelTimer = 0;
async function pollLevels() {
  try {
    const r = await get("api/logs?after=9e18&limit=1");
    if (r.levels) { logLevels = r.levels; drawLFilter(); }
  } catch (e) { /* the state stream reports the connection */ }
  if (active) levelTimer = setTimeout(pollLevels, 2000);
}

/* ---- pricing dialog ---- */
/* ---- support: the footer heart opens a quiet dialog of links; it never opens by itself ---- */
function openSupport() {
  let d = $("#support-dlg");
  if (!d) {
    d = document.createElement("dialog"); d.id = "support-dlg"; d.className = "price";
    const out = `<svg viewBox="0 0 16 16" width="14" height="14" aria-hidden="true"><path d="M6 3h7v7M13 3 5 11" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    const link = (href, name, note) => `<a class="support-link" href="${href}" target="_blank" rel="noopener noreferrer"><b>${name}</b><span data-i18n="${note}"></span>${out}</a>`;
    d.innerHTML = `<form method="dialog"><div class="price-head"><h3 data-i18n="support.title"></h3><p><span data-i18n="support.ledeFree"></span> <span data-i18n="support.ledeSponsorship"></span></p></div><div class="support-links">${link("https://github.com/sponsors/jesdga95", "GitHub Sponsors", "support.monthlyOrOneTime")}${link("https://ko-fi.com/jesdga", "Ko-fi", "support.oneTime")}${link("https://paypal.me/jesdga", "PayPal", "support.oneTime")}</div><p class="support-alt"><span data-i18n="support.altBefore"></span> <a href="https://github.com/jesdga95/basalt/blob/main/docs/community.md" target="_blank" rel="noopener noreferrer" data-i18n="support.altLinkText"></a> <span data-i18n="support.altAfter"></span></p><div class="price-foot"><span class="grow"></span><button type="submit" class="price-ghost" data-i18n="support.close"></button></div></form>`;
    BTI18N.apply(d);
    document.body.append(d);
    d.onclick = e => { if (e.target === d) d.close(); };
  }
  d.showModal();
}
$("#support").onclick = openSupport;

let lastTotals = null;
const priceVal = id => { const v = $(id).value.trim(); return v === "" ? null : Math.max(0, parseFloat(v) || 0); };
// the dialog's live figure: the same formula as serve/totals.py, from the counts and the rates as typed
function pricePreview() {
  const t = lastTotals || {}, inp = priceVal("#p-in") ?? 0, out = priceVal("#p-out") ?? 0;
  const cw = priceVal("#p-cw") ?? inp, ch = priceVal("#p-ch") ?? inp;
  const given = t.prompt || 0, held = Math.min(t.reused || 0, given);
  const cost = ((given - held) * cw + held * ch + (t.written || 0) * out) / 1e6;
  $("#p-cost").textContent = usd(cost);
  for (const id of ["#p-cw", "#p-ch"]) $(id).placeholder = String(inp);
}
function openPricing() {
  let d = $("#pricing-dlg");
  if (!d) {
    d = document.createElement("dialog"); d.id = "pricing-dlg"; d.className = "price";
    const field = (id, label, ph = "") => `<label class="price-f"><span data-i18n="${label}"></span><span class="price-in"><i>$</i>`
      + `<input id="${id}" type="number" inputmode="decimal" step="any" min="0" placeholder="${ph}" autocomplete="off"></span></label>`;
    d.innerHTML = `<form method="dialog" id="p-form"><div class="price-head"><h3 data-i18n="pricing.title"></h3><p data-i18n="pricing.lede"></p></div><div class="price-sum"><div class="cost" id="p-cost">$0</div><div class="meta" id="p-meta"></div></div><div class="price-since" id="p-since"></div><div class="price-grid">${field("p-in", "pricing.input", "0")}${field("p-out", "pricing.output", "0")}${field("p-cw", "pricing.cacheWrite")}${field("p-ch", "pricing.cacheHit")}<div class="price-note" data-i18n="pricing.note"></div></div><div class="price-all" id="p-all" hidden></div><div class="price-foot"><button type="button" class="price-reset" id="p-reset" data-i18n="pricing.resetTotals"></button><span class="price-msg" id="p-msg"></span><span class="grow"></span><button type="button" class="price-ghost" id="p-close" data-i18n="pricing.cancel"></button><button type="submit" class="price-save" data-i18n="pricing.save"></button></div></form>`;
    BTI18N.apply(d);
    document.body.append(d);
    $("#p-form").onsubmit = e => { e.preventDefault(); savePricing(); };
    $("#p-close").onclick = () => d.close();
    $("#p-reset").onclick = resetTotals;
    d.addEventListener("input", pricePreview);
    d.onclick = e => { if (e.target === d) d.close(); };
  }
  const t = lastTotals || {}, ci = t.cost_input_per_million || 0;
  $("#p-in").value = ci || "";
  $("#p-out").value = t.cost_output_per_million || "";
  $("#p-cw").value = t.cost_cache_write_per_million != null && t.cost_cache_write_per_million !== ci ? t.cost_cache_write_per_million : "";
  $("#p-ch").value = t.cost_cache_hit_per_million != null && t.cost_cache_hit_per_million !== ci ? t.cost_cache_hit_per_million : "";
  sinceNow = false;
  const reset = $("#p-reset"); resetLabel(reset, 'pricing.resetTotals'); reset.classList.remove("armed");
  priceMsg("");
  drawPricing();
  pricePreview();
  d.showModal();
  $("#p-in").focus();
  fillLifetime();
}
// the summary card's right side, two lines: requests, then tokens in and out, short (2.4M, 1.28B)
const short = v => v >= 1e9 ? `${(v / 1e9).toFixed(2)}B` : v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(1)}K` : String(v);
const priceMeta = t => `<b>${esc(BTI18N.t('pricing.metaRequests', { n: short(t.requests || 0) }))}</b><br><b>${esc(BTI18N.t('pricing.metaPromptOutput', { prompt: short(t.prompt || 0), output: short(t.written || 0) }))}</b>`;
// the dialog's message: { key, params } said in the language shown now, { text } a server's own words, "" nothing
let priceSay = "", priceKind = "", sinceNow = false;
function priceMsg(say, kind = "") {
  priceSay = say; priceKind = kind;
  const m = $("#p-msg");
  m.textContent = !say ? "" : say.key ? BTI18N.t(say.key, say.params) : say.text;
  m.className = "price-msg" + (kind ? " " + kind : "");
}
// what the open dialog shows of the totals and the date: redrawn on a language switch with the rest
function drawPricing() {
  const t = lastTotals || {};
  html($("#p-meta"), priceMeta(t));
  $("#p-since").textContent = sinceNow ? BTI18N.t('ui.countingSinceNow')
    : t.since ? BTI18N.t('pricing.countingSinceLine', { date: new Date(t.since * 1000).toLocaleDateString(BTI18N.tag, { day: "numeric", month: "short", year: "numeric" }) }) : "";
}
const resetLabel = (b, key) => { b.setAttribute("data-i18n", key); BTI18N.apply(b); };
// lifetime counts of every model this server knows, each read from its own counters (metrics?model=);
// the ribbon's figure is one model, this table adds its siblings and the sum of them all
async function fillLifetime() {
  const el = $("#p-all");
  el.innerHTML = ""; el.hidden = true;
  const ids = ((M && M.models) || []).map(m => m && m.id).filter(Boolean);
  if (ids.length < 2) return;
  const rows = (await Promise.all(ids.map(id => get(`metrics?model=${encodeURIComponent(id)}`)
    .then(d => d && d.totals ? { id, t: d.totals } : null).catch(() => null)))).filter(Boolean);
  if (rows.length < 2) return;
  rows.sort((a, b) => (b.t.prompt || 0) - (a.t.prompt || 0));
  const sum = k => rows.reduce((n, r) => n + (r.t[k] || 0), 0);
  const ever = rows.map(r => r.t.since).filter(Boolean);
  const day = s => s ? new Date(s * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "";
  const row = (id, t, cls) => `<div class="pa-row${cls ? ` ${cls}` : ""}" title="${t.since ? esc(BTI18N.t('pricing.rowSinceTitle', { id, date: day(t.since) })) : esc(id)}">`
    + `<span class="pa-m">${esc(id)}</span><span>${fmt(t.requests || 0)}</span><span>${short(t.prompt || 0)}</span><span>${short(t.written || 0)}</span></div>`;
  el.innerHTML = `<div class="pa-head">${esc(BTI18N.t('pricing.lifetimeAllModels'))}</div>`
    + `<div class="pa-row pa-cols"><span></span><span>${esc(BTI18N.t('pricing.colReq'))}</span><span>${esc(BTI18N.t('pricing.colIn'))}</span><span>${esc(BTI18N.t('pricing.colOut'))}</span></div>`
    + rows.map(r => row(r.id, r.t)).join("")
    + row(BTI18N.t('pricing.allModels'), { requests: sum("requests"), prompt: sum("prompt"), written: sum("written"),
                          since: ever.length ? Math.min(...ever) : 0 }, "pa-sum");
  el.hidden = false;
}
const authHeaders = () => ({ "Content-Type": "application/json", ...(apiKey() ? { Authorization: `Bearer ${apiKey()}` } : {}) });
async function savePricing() {
  const body = { cost_input_per_million: priceVal("#p-in") ?? 0, cost_output_per_million: priceVal("#p-out") ?? 0,
                 cost_cache_write_per_million: priceVal("#p-cw"), cost_cache_hit_per_million: priceVal("#p-ch") };
  try {
    const r = await fetch("api/pricing", { method: "POST", headers: authHeaders(), body: JSON.stringify(body) });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return priceMsg(d.error?.message ? { text: d.error.message } : { key: 'ui.errorStatus', params: { status: r.status } }, "err");
    $("#pricing-dlg").close();
  } catch (e) { priceMsg({ text: e.message }, "err"); }
}
// two clicks: the first arms it (and says what it does), the second resets
async function resetTotals() {
  const b = $("#p-reset");
  if (!b.classList.contains("armed")) {
    b.classList.add("armed"); resetLabel(b, 'ui.clickAgainToReset');
    priceMsg({ key: 'ui.currentTotalsKeptInPrevJson' });
    clearTimeout(b._t); b._t = setTimeout(() => { b.classList.remove("armed"); resetLabel(b, 'ui.resetTotals'); priceMsg(""); }, 4000);
    return;
  }
  clearTimeout(b._t); b.classList.remove("armed"); resetLabel(b, 'ui.resetTotals');
  try {
    const r = await fetch("api/totals-reset", { method: "POST", headers: authHeaders(), body: "{}" });
    const d = await r.json().catch(() => ({}));
    if (!r.ok) return priceMsg(d.error?.message ? { text: d.error.message } : { key: 'ui.errorStatus', params: { status: r.status } }, "err");
    priceMsg({ key: 'ui.totalsReset' }, "ok");
    lastTotals = { ...(lastTotals || {}), requests: 0, prompt: 0, reused: 0, written: 0, since: Date.now() / 1000 };
    sinceNow = true; drawPricing(); pricePreview();
  } catch (e) { priceMsg({ text: e.message }, "err"); }
}

/* ---- a language switch: every string on this view is read from state at draw time, so redraw from it. The static markup was
   re-applied by BTI18N already; what is left is what this file builds: the page, the log, and the two dialogs when they exist ---- */
BTI18N.onChange(() => {
  drawLogStatus();
  // the log lines are rebuilt from their entries (source tags and shortened cache lines are translated); the scroll position stays
  const top = logEl.scrollTop;
  if (logNote) drawLogNote(); else renderLogs();
  if (follow) logEl.scrollTop = logEl.scrollHeight; else logEl.scrollTop = top;
  drawTicker();
  if (active) { drawPanes(); draw(); }
  if ($("#pricing-dlg")) {
    const b = $("#p-reset");
    if (b.classList.contains("armed")) resetLabel(b, 'ui.clickAgainToReset');
    drawPricing(); fillLifetime(); pricePreview(); priceMsg(priceSay, priceKind);
  }
});

/* ---- the shell's three calls ---- */
// shown: draw what the bar already holds and open the log stream (it resumes after the last line it took)
function start() {
  active = true;
  document.addEventListener("keydown", onKey);
  M = BTBar.snapshot();
  drawPanes(); draw(); connectLogs(); showLogs(); pollLevels();
}
// hidden: close the stream, stop the frames and the saver; the DOM and the log lines stay as they are
function stop() {
  active = false;
  document.removeEventListener("keydown", onKey);
  connectLogs.stop();
  clearTimeout(levelTimer);
  cancelAnimationFrame(XA.raf); XA.raf = 0;
  saver(false);
}
// the shell's state stream, while shown: null when the server is locked or offline
function state(data) { M = data; if (data) { recordPrefill(data); draw(); } }
// the key was accepted: the log stream starts over with it
function unlocked() { connectLogs(); }
return { start, stop, state, unlocked };
})();
