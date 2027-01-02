"use strict";
const BTConsoleExperts = (() => {
const { $, clamp, num, fmt, esc, html, title, heatAt, still } = BTConsoleKit;

/* ---- the expert map. Its cells fill the column. Without a per-expert map from the server (PENDING) it is the last request's lookup
   split drawn as cells: one cell per 1/N of the lookups, in tier order, static until the next request. A dense model's weights
   are drawn the same way, by bytes. With a map, each cell is a slice of the model's (layer, expert) pairs, 576 of them: colour for the slowest tier serving over a
   quarter of its lookups, a light outline for a lookup off the GPUs in the last second; the heat drawn over it is the routing. Cells change only when the data does. ---- */
const T_VRAM = "var(--t-vram)", T_PEER = "var(--t-peer)", T_BUS = "var(--t-bus)", T_CPU = "var(--t-cpu)", T_SSD = "var(--warn)";
const TIERS = ["t0", "t1", "t2", "t3"], SPLIT_CELLS = 640;
let mapDrawn = true;    // a frame was drawn since the last map update
let mapKey = "", easeFrame = null;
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
function cancelEase() {
  if (easeFrame != null) cancelAnimationFrame(easeFrame);
  easeFrame = null;
}
function snapMap() {
  cancelEase();
  const el = $("#exp-map");
  el.classList.remove("eased");
  if (typeof el.getAnimations === "function") {
    const anims = el.getAnimations({ subtree: true });
    if (Array.isArray(anims)) for (const a of anims) a.cancel();
  }
}
function easeMap() {
  cancelEase();
  const el = $("#exp-map");
  el.classList.remove("eased");
  if (!mapActive() || document.hidden) return;
  easeFrame = requestAnimationFrame(() => {
    easeFrame = requestAnimationFrame(() => {
      easeFrame = null;
      if (mapActive() && !document.hidden) el.classList.add("eased");
    });
  });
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
  snapMap();     // a rebuilt map paints at once; only later changes ease
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">${p}</svg><canvas class="act" aria-hidden="true"></canvas>`;
  actGeom(el.lastElementChild, W, H, xs, ys, h / 2, sx);
  easeMap();
  return true;
}
// cls[i], op[i]: each cell's class and fill opacity ("" keeps the stylesheet's)
function paintMap(cls, op, pad = 0) {
  if (document.hidden || !buildMap(cls.length, pad)) return;
  // no frame since the last update: the page counts as visible but is not drawn (a locked screen, a covered window), so
  // transitions would never finish; drop them, and easeMap turns easing back on once frames return
  if (mapDrawn) { mapDrawn = false; requestAnimationFrame(() => { mapDrawn = true; }); }
  else if ($("#exp-map").classList.contains("eased")) { snapMap(); easeMap(); }
  $("#exp-map").querySelectorAll("polygon").forEach((el, i) => {
    if (el.getAttribute("class") !== cls[i]) el.setAttribute("class", cls[i]);
    // the decayed "recent" counts drift every frame and move the opacity by less than the eye can see: writing that
    // drift churns the DOM and restarts the ease. The cell keeps its last written value until the change is visible.
    const cur = el.style.fillOpacity, want = op[i];
    if (cur !== want && (cur === "" || Math.abs(+cur - +want) >= .02)) el.style.fillOpacity = want;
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
  title($("#exp-map"), tip);
}
function drawExpertMap(map) {
  const per = Math.max(1, Math.round(map.total / map.tier.length));
  // the stone: each cell's tier at a low opacity, lifted by its recent lookups against the typical cell's
  const med = [...map.recent].sort((a, b) => a - b)[map.recent.length >> 1] || 1;
  paintMap(map.tier.map(t => TIERS[t] || "t2"), map.recent.map(v => (.14 + .26 * (1 - Math.exp(-(v || 0) / med / 6))).toFixed(2)));
  XA.sweep = null;
  actFeed(map.routed);
  title($("#exp-map"), BTI18N.t('experts.mapTitle', { cells: fmt(map.tier.length), total: fmt(map.total), per: fmt(per) }));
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
  if (document.hidden) return;
  if (XA.raf || still()) { if (still() && XA.cv) actFrame(0); return; }
  XA.last = performance.now();
  XA.raf = requestAnimationFrame(actLoop);
}
function actLoop(now) {
  XA.raf = 0;
  if (!mapActive() || !XA.cv || !XA.cv.isConnected) return;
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

let mapActive;
function observeMap(isActive, redraw) {
  mapActive = isActive;
  new ResizeObserver(() => { mapKey = ""; redraw(); }).observe($("#exp-map"));
}
function stopMap() {
  snapMap();
  if (XA.raf) { cancelAnimationFrame(XA.raf); XA.raf = 0; }
}
function resumeMap() {
  if (mapKey) easeMap();
}

// the column reads like decode and prefill: the first tier is the figure, the others and the held count are the line under it.
// ram: the CPU swatch drawn as the map draws a RAM cell (dark with an outline)
const swatch = (t, ram, inner) => `<span class="sw${ram && t[3] !== "t0" && t[3] !== "t1" ? " ram" : ""}" style="--c:${t[1]}">${inner}</span>`;
function legend(tiers, ram, value, unit, extra) {
  const [first, ...rest] = tiers;
  html($("#exp-v"), `${first[2] == null || first[4] ? "-" : esc(value(first[2]))}<small>${unit ? `${esc(unit)} ` : ""}${swatch(first, ram, esc(first[0]))}</small>`);
  html($("#exp-leg"), [...rest.map(t => swatch(t, ram, `${esc(t[0])} <b>${t[2] == null || t[4] ? "-" : esc(value(t[2]) + (unit ? ` ${unit}` : ""))}</b>`)),
    ...(extra ? [`<span>${esc(extra)}</span>`] : [])].join(""));   // the entries are spaced by the legend's gap, no separator
}
function drawExperts(M, eng, r, peers) {
  // a dense model has no experts: the column says where its weights live, and flags any that are off the GPU
  const wmap = M.experts_map && M.experts_map.kind === "weights" ? M.experts_map : null, dense = wmap || num(eng.host_weight_bytes);
  html($("#exp-h"), `${esc(dense ? BTI18N.t('experts.weights') : BTI18N.t('experts.experts'))}${!dense && r ? `<span>${esc(BTI18N.t('hero.decodeLastRequest'))}</span>` : ""}`);
  if (dense) { actFeed(null); return drawWeights(M, eng, wmap); }
  // the tier split of the last request's routed lookups; the peer tier shows only when the engine reports it, the SSD tier and
  // the warning only while experts are read from the SSD. Every expert in VRAM: no lookup ledger exists, and the split is all VRAM
  const resident = !eng.spill && num(eng.expert_slots) && num(eng.expert_total) && eng.expert_total > 0 && eng.expert_slots >= eng.expert_total;
  const ml = (M.models || []).find(m => m.id === (eng.model || (M.engine || {}).model)) || (M.models || []).find(m => m.status && m.status.value === "loaded");
  const cards = ml && ml.experts && Array.isArray(ml.experts.cards) ? ml.experts.cards : null;
  const peerOn = cards ? cards.some(c => (c.resident_experts || 0) > 0) : peers > 0;
  const slotHit = r && r.slot != null ? ((M.slots || []).find(s => s.id === r.slot) || {}).hit : null;
  const haveHit = slotHit && num(slotHit.vram) && num(slotHit.peer) && num(slotHit.cpu);
  const mainShare = haveHit ? slotHit.vram + (num(slotHit.bus) ? slotHit.bus : 0) : null;
  const peer = haveHit ? slotHit.peer : peerOn && r && num(r.pcie_share) ? r.pcie_share : 0;
  const hit = mainShare != null ? mainShare : resident ? 1 : r && num(r.hit_rate) ? r.hit_rate : null;
  const spill = eng.spill, ssd = spill ? (r && num(r.ssd_share) ? r.ssd_share : hit == null ? null : 0) : 0;
  const tiers = [["VRAM", T_VRAM, hit, "t0"]];
  if (peer != null && peer > 0) tiers.push([peers > 1 ? BTI18N.t('experts.peerCards', { n: peers }) : BTI18N.t('experts.peerCard'), T_PEER, peer, "t1"]);
  tiers.push(["CPU", T_CPU, haveHit ? slotHit.cpu : hit == null ? null : Math.max(0, 1 - hit - (peer || 0) - (ssd || 0)), "t2"]);
  if (spill) tiers.push(["SSD", T_SSD, ssd, "t3"]);
  $(".exp").classList.toggle("spill", !!spill);
  const held = num(eng.expert_slots) && num(eng.expert_total) ? BTI18N.t('experts.heldLine', { slots: fmt(Math.min(eng.expert_slots, eng.expert_total)), total: fmt(eng.expert_total) }) : "";
  title($("#exp-leg"), [spill ? BTI18N.t('experts.ssdInUse') : resident ? BTI18N.t('experts.allInVram') : BTI18N.t('experts.whereLastRequestLookupsServed'), held].filter(Boolean).join("\n"));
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
function drawWeights(M, eng, wmap) {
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
  title($("#exp-map"), BTI18N.t('experts.weightsMapTitle'));
}

return { observeMap, drawExperts, snapMap, stopMap, resumeMap };
})();
