"use strict";
/* The Console view: the dashboard (model, slots, live numbers). It registers with shell.js, which calls start() when the view is shown and
   stop() when it is hidden; everything that runs on its own (the log stream, the animation frames, the saver) lives between the two. */
(globalThis.BTViews ??= {}).console = (() => {
const { $, clamp, num, fmt, clock, gib, esc, html, text, storeGet, storeSet, tail, stats, nice, lines, poly, area, baseLine, spark, miniChart, hoverChart, big, dur, cached, usd, heatAt, heatTop, hwSeries, hwHover } = BTConsoleKit;
const { link, bar, kv, drawSlots, ctxHistory, lastList, cacheList, drawReq, fitStrips, bindHw, bindStrips, slotPopup, getSlotsLast, drawExperts, syncConsole, stopExperts } = BTConsolePanes;
const apiKey = () => BTLock.key();
let M = null;          // the last combined state snapshot
let active = false;    // shown: the only time anything here draws or runs

/* ---- fields the page draws once the server sends them. Each is read only through ahead(); until it arrives, its panel is
   hidden or shows what the server sends now, never a made-up figure. Keyed by where the field lives. ---- */
const PENDING = {
  hardware: ["ram_bw_gbs"],                              // RAM bandwidth, measured while serving
};
const ahead = (o, k) => o == null ? undefined : o[k];

let gid = 0;
// a hardware chart: filled line between lo and hi; `limit` draws a dashed line at the top
// a hardware chart: filled line between lo and hi; `limit` draws a dashed line at the top. With a `key` the chart
// joins the hover overlay like the rate strips: the series and its axis go into hwSeries, the key rides the element
function sbChart(a, lo, hi, accent, limit, key) {
  const id = `sbg${++gid}`, tint = accent ? "255,122,61" : "154,164,173";
  const segs = lines(a, v => clamp(100 - (v - lo) / (hi - lo) * 100, 1, 99));
  return `<div class="sb-ch"${key ? ` data-hw="${key}"` : ""}><svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1">`
    + `<stop offset="0" stop-color="rgba(${tint},.16)"/><stop offset="1" stop-color="rgba(${tint},.02)"/></linearGradient></defs>${baseLine}`
    + (limit ? `<line x1="0" y1="1" x2="100" y2="1" stroke="var(--basalt-500)" stroke-width="1" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>` : "")
    + segs.map(p => area(p, `url(#${id})`) + poly(p, `stroke="${accent ? "var(--accent)" : "var(--fg-2)"}" stroke-width="1.5"`)).join("")
    + `</svg></div>`;
}
/* ---- session figures ---- */
const uptime = () => M && M.totals && num(M.totals.since) ? dur(Date.now() - M.totals.since * 1000) : "-";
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
// a slot card's column opens the popup that holds the whole slot at its full density, strip included
$("#p-slots").addEventListener("click", e => {
  const sec = e.target.closest("section[data-sec], [data-slot-head]"); if (!sec) return;
  const card = sec.closest(".scard[data-slot]"), D = getSlotsLast(); if (!card || !D) return;
  const s = D.slots[+card.dataset.slot]; if (!s) return;
  const P = slotPopup(s, D);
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
// an open slot popup rides the same tick as the cards: figures, rows and the strip stay live
function repaintSlotPopup() {
  if (slotModal == null) return;
  const D = getSlotsLast(); if (!D) return;
  const pop = document.querySelector(".modal .secfull");
  if (!pop) { slotModal = null; return; }
  const s = D.slots.find(x => x.id === slotModal);
  if (s) { const P = slotPopup(s, D); pop.outerHTML = P.html;
    const hd = document.querySelector(".modal .mhd span"); if (hd) hd.innerHTML = P.title;
    const m = document.querySelector(".modal"); if (m) bindStrips(m); }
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

function sessionList(t) {
  const n = t && num(t.requests) ? t : null;
  return `<h3>${esc(BTI18N.t('requests.totals'))}</h3><dl class="kv">`
    + (n ? kv(esc(BTI18N.t('requests.requestsServed')), fmt(n.requests)) + kv(esc(BTI18N.t('requests.tokensWritten')), fmt(n.written)) + kv(esc(BTI18N.t('requests.promptTokens')), fmt(n.prompt)) + kv(esc(BTI18N.t('requests.reusedFromCache')), fmt(n.reused))
      + kv(esc(BTI18N.t('requests.timeReading')), esc(dur(n.prompt_ms))) + kv(esc(BTI18N.t('requests.timeGenerating')), esc(dur(n.decode_ms)))
      + kv(esc(BTI18N.t('requests.averageDecode')), n.decode_ms > 0 ? `${(n.written / (n.decode_ms / 1000)).toFixed(1)} <span class="u">tok/s</span>` : "-")
      + kv(esc(BTI18N.t('requests.averageRead')), n.prompt_ms > 0 ? `${fmt((n.prompt - n.reused) / (n.prompt_ms / 1000))} <span class="u">tok/s</span>` : "-")
      + kv(esc(BTI18N.t('requests.uptime')), esc(uptime())) : kv(esc(BTI18N.t('requests.requestsServed')), "-")) + `</dl>`;
}
// Stats: the tokens of the recent requests, the last request with the best since the server started, and the totals
function drawStats(live, reqs) {
  html($("#p-stats"), `<div class="stats-tab"><div class="rq-side chart">${ctxHistory(reqs)}</div><div class="rq-side fixed">${lastList(reqs, M.best || {}, M.p85 || {})}${cacheList(M.conversation, live)}</div>`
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
  syncConsole(M, active, draw);
  if (!M || !active) return;
  const live = M.live || {}, eng = M.engine || {}, hist = M.history || {}, reqs = M.requests || [];
  const total = (live.slots || {}).total || 1, slots = M.slots || [];
  const models = M.models || [];
  const listed = live.models ? M.loaded_requests : reqs;     // the Requests tab: with several models loaded, all of theirs
  const none = models.length > 0 && !models.some(m => (m.status.value === "loaded" && m.parked_mib == null) || m.status.value === "loading");
  drawTotals(M.totals);
  // no model: the screen saver takes the hero, with one line on how to load one
  $(".hero").classList.toggle("empty", none);
  $("#none").hidden = !none;
  if (none && !$("#ss")) html($("#none"), `<canvas id="ss" aria-hidden="true"></canvas>`);
  saver(none);
  drawHero(live, hist, reqs, M.best || {}, slots, total);
  if (!none) drawExperts(eng, reqs[0], Math.max(0, ((M.hardware || {}).gpus || []).length - 1));
  drawTabs(live, listed, slots, total, (M.hardware || {}).gpus || []);
  // only the open pane is drawn; the others are drawn when opened
  if (tab === "req") drawReq(live, listed, total);
  else if (tab === "stats") drawStats(live, reqs);
  else if (tab === "slots") { drawSlots(slots, slots.map(s => tail((hist.slot_tok_s || [])[s.id])), reqs, total); repaintSlotPopup(); }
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
  stopExperts();
  saver(false);
}
// the shell's state stream, while shown: null when the server is locked or offline
function state(data) { M = data; if (data) { recordPrefill(data); draw(); } }
// the key was accepted: the log stream starts over with it
function unlocked() { connectLogs(); }
return { start, stop, state, unlocked };
})();
