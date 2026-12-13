"use strict";
/* The Console's stateless helpers: formatters, chart builders and the heat scale. Loaded before console-panes.js and app.js. */
const BTConsoleKit = (() => {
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
/* ---- series and charts ---- */
// the last HIST samples, padded at the start with null (no line) so the newest sample sits at the right edge

async function get(path) {
  const r = await fetch(path, { cache: "no-store", headers: apiKey() ? { Authorization: `Bearer ${apiKey()}` } : {} });
  if (r.status === 401) { BTLock.show(!!apiKey()); throw Object.assign(new Error("locked"), { locked: true }); }
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}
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
// the hover overlay's state: a hardware chart's series and its axis go into hwSeries, the key rides the element
const hwSeries = new Map(), hwHover = new Map();   // hwSeries is rebuilt each draw; hwHover keeps the pointer's sample across redraws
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

const big = n => !num(n) ? "-" : n >= 1e6 ? `${+(n / 1e6).toFixed(1)}M` : kt(n);
const dur = ms => !num(ms) || ms <= 0 ? "-" : ms < 60000 ? BTI18N.t('ui.seconds', { n: Math.round(ms / 1000) }) : ms < 3600000 ? BTI18N.t('ui.minutes', { n: Math.round(ms / 60000) }) : BTI18N.t('ui.hours', { n: (ms / 3600000).toFixed(1) });
// the conversation cache, only when something is cached and a model is up
const cached = (conv, live) => !["unloaded", "asleep", "loading"].includes(live.state) && conv && num(conv.parked) && conv.parked > 0;
const usd = v => !num(v) || v === 0 ? "$0" : v < 0.01 ? `$${v.toFixed(4)}` : v < 1 ? `$${v.toFixed(3)}` : v < 100 ? `$${v.toFixed(2)}` : `$${fmt(v, 2)}`;
/* ---- the heat scale: 0..400 tok/s and up; only the colour of the live decode and prefill numbers uses it ---- */
const HEAT = [[0, [42, 51, 60]], [.30, [90, 42, 30]], [.48, [184, 64, 26]], [.64, [242, 102, 43]], [.82, [255, 181, 71]], [1, [255, 241, 214]]];
function heatAt(t) {
  t = clamp(t, 0, 1);
  const i = HEAT.findIndex(s => s[0] >= t), b = HEAT[Math.max(1, i)], a = HEAT[Math.max(0, i - 1)];
  const f = b[0] === a[0] ? 0 : (t - a[0]) / (b[0] - a[0]);
  return `rgb(${a[1].map((c, k) => Math.round(c + (b[1][k] - c) * f)).join(",")})`;
}
const heatTop = (best, v) => Math.max(400, Math.ceil((Math.max(best || 0, v || 0) * 1.1) / 100) * 100);
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
return { $, clamp, num, fmt, p2, clock, gib, esc, html, text, kt, lim, tick, API, storeGet, storeSet, tail, stats, busyStats, nice, lines, poly, area, baseLine, spark, miniChart, hoverChart, big, dur, cached, usd, heatAt, heatTop, still, hwSeries, hwHover };
})();
