"use strict";
/* Salty in the chat drawer, animated: Cobble, drawn by DumiFlex (buddy-art.js, salty-pixel.webp). He stands on the message field, always the same
   size, and shows what the chat does; in an empty chat with Salty on his tip hangs over him in a bubble. chat.js says what goes on
   (update) and when the person types (typed); nothing here changes the chat. Dropped by hand from high up he makes the field dip and shake.
   A still picture costs nothing, so standing is one, with a blink now and then. No timer and no frame runs while the drawer is shut, the tab is
   hidden, he sleeps, is hidden, or behind the field, or with prefers-reduced-motion (one still pose for each state).
   Lengths: "picture pixels" are his own, k screen pixels each, k always whole; the rest is CSS pixels from the drawer's corner. */

/* One state at a time, each for at least 1.2 s: a tool call of a few milliseconds must not make him twitch. What the person does, and what
   waits for the person, goes first. How long `next` still waits when he has been in `state` for `ms` */
const BUDDY_FIRST = ["send", "waiting", "failed", "typing", "hello", "idle"];
const buddyWait = (state, next, ms) => BUDDY_FIRST.includes(next) || state === "idle" ? 0 : Math.max(0, (state === "send" ? 2000 : 1200) - ms);
if (typeof module !== "undefined") module.exports = { buddyWait };

const BTBuddy = typeof document === "undefined" ? null : (function () {
  const KEY = "basalt.buddy";
  const FX = 51, FY = 78;                          // where his feet stand on the 100 x 80 grid every frame is placed on
  const HEAD = 48, ROOM = 66;                      // his height, and what his widest moves need above the field
  const SPARK = ["#fffbe6", "#ffe08a", "#ffc04d", "#ff6b1c", "#c23a10", "#5a180c"], DUST = ["#9da0ab", "#777986", "#5a5b67"];
  const STOP = { stop: 1 };
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const still = () => reduced.matches || document.hidden;
  const now = () => performance.now(), rand = (a, b) => a + Math.random() * (b - a), any = a => a[Math.floor(Math.random() * a.length)];

  /* ---- the pictures: fetched when the drawer first opens ---- */
  const FRAME = [], CLIP = {};
  function unpack() {
    const v = c => c > 92 ? c - 36 : c - 35, at = (s, i) => v(s.charCodeAt(i));
    const list = s => { const l = []; for (let i = 0; i < (s || "").length; i += 2) l.push(at(s, i) * 80 + at(s, i + 1)); return l; };
    let x = 0, y = 0, high = 0;
    for (let i = 0; i < BUDDY_ART.frames.length; i += 4) {
      const [w, h, left, top] = [0, 1, 2, 3].map(j => at(BUDDY_ART.frames, i + j));
      if (x + w > BUDDY_ART.width) { x = 0; y += high; high = 0; }
      FRAME.push([x, y, w, h, left, top]); x += w; high = Math.max(high, h);
    }
    for (const [name, c] of Object.entries(BUDDY_ART.clips)) {
      CLIP[name] = { ...c, body: list(c.body), pre: list(c.pre), outs: Object.fromEntries(Object.entries(c.outs || {}).map(([k, l]) => [k, list(l)])), blink: c.blink ? list(c.blink)[0] : 0 };
    }
  }
  let sheet = null, asked = false;
  function load() {
    if (asked) return;
    asked = true;
    if (!FRAME.length) unpack();
    const img = new Image();
    img.src = "web/salty-pixel.webp";
    img.decode().then(() => { sheet = img; live(); measure(); }, () => { asked = false; });
  }

  let root, log, box, send, bub, changed, tip, layer, cv, pen, fx, X, hit, menu = null;
  let off = false;                                 // hidden by the person
  try { off = localStorage.getItem(KEY) === "off"; } catch (_) { /* private mode */ }
  let want = { open: false, empty: false, talk: false };        // what chat.js said last
  let here = false;                                // he is on the field
  let geo = null;                                  // the field and the drawer, as last measured
  let x = 0, y = 0, sink = 0, spot = null;         // his feet, how far he is down behind the field, and his place on it, from the end where a line starts
  let shown = -1, drawn = -1, k = 1;
  let grab = "", next = "";
  let mood = "idle", asking = "idle", state = "idle", since = 0, due = 0;
  let tok = { wakers: new Set() }, kick = null, watching = false, peeking = false;
  let caret = null, mouse = null;

  /* ---- the places: read when something was resized, never while a frame is drawn ---- */
  const rtl = () => document.documentElement.dir === "rtl";
  function measure() {
    if (!root || !want.open) return;
    const z = root.currentCSSZoom || 1, d = devicePixelRatio || 1, r = layer.getBoundingClientRect(), b = box.getBoundingClientRect(), l = log.getBoundingClientRect();
    if (!r.width) return;
    k = Math.max(1, Math.round(d * z));
    const u = k / d, shift = shake ? shake.y : 0, lo = b.left - r.left + 24 * u;
    geo = { z, d, u, rtl: rtl(), left: r.left, top: r.top, w: r.width, h: r.height, log: l.top - r.top, start: b.left - r.left, end: b.right - r.left,
      low: r.height < 200 * z,                     // a drawer this low has no lines to spare for him
      y: b.top - r.top - shift, lo, hi: Math.max(lo, b.right - r.left - 26 * u) };
    layer.style.zoom = z === 1 ? "" : 1 / z;
    if (spot === null) spot = geo.end - geo.start - 26 * u - .1 * (geo.hi - geo.lo);
    // the free lines at the end of the chat; a chat read at its end stays there
    const is = !!sheet && !off && !geo.low, room = is ? `${Math.ceil(Math.max(16, (ROOM * u - (b.top - shift - l.bottom)) / z))}px` : "";
    if (root.style.getPropertyValue("--buddy-room") !== room) {
      const end = push() <= 0;
      room ? root.style.setProperty("--buddy-room", room) : root.style.removeProperty("--buddy-room");
      if (end) log.scrollTop = log.scrollHeight;
    }
    if (is !== here) {                             // there or gone, at once
      leave(); here = is;
      if (is) { shown = CLIP.idle.body[0]; drawn = -1; if (push() > 0) sink = HEAD + 2; }
      wake("hard");
    }
    stand0();
  }
  // how far the text above has come down into his room, in picture pixels
  const push = () => (log.scrollHeight - log.clientHeight - log.scrollTop) * geo.z / geo.u - (ROOM - HEAD);
  const away = () => here && push() > 0;
  // his place on the field. Send turning into Stop makes the field a little wider or narrower: he keeps his pixel while his feet are on it
  const onField = v => { const p = geo.rtl ? geo.end - v : geo.start + v; return Math.max(geo.lo - 22 * geo.u, Math.min(geo.hi + 22 * geo.u, p)); };
  const keep = px => { spot = geo.rtl ? geo.end - px : px - geo.start; };
  function stand0() {
    if (!here) return;
    if (!grab) { x = onField(spot); y = geo.y; }
    place();
  }
  function leave() {
    clearTimeout(held); shakeStop(); closeMenu(); grab = ""; next = ""; here = false; sink = 0; bits = []; down = null;
    if (layer) { cv.hidden = hit.hidden = true; hit._s = ""; hit.classList.remove("held"); talk(); }
  }

  /* ---- drawing: one canvas of his size, moved about; nothing is read from the page here ---- */
  const snap = (v, o) => Math.round((v + o) * geo.d) / geo.d - o;
  function place() {
    const { d, u } = geo, side = 100 * k, dy = shake ? shake.y : 0;
    if (cv.width !== side || cv._d !== d) { cv._d = d; cv.width = side; cv.height = 80 * k; cv.style.width = `${side / d}px`; cv.style.height = `${80 * u}px`; drawn = -1; }
    const low = Math.round(sink) * u, move = `translate(${snap(x, geo.left) - FX * u}px,${snap(y + dy, geo.top) - FY * u + low}px)`;
    const clip = sink > 0 ? `inset(0 0 ${2 * u + low}px 0)` : "none", w = Math.max(44, 40 * u), up = Math.max(0, HEAD - sink) * u, over = up < 12 ? "" : `${x - w / 2} ${y - up} ${up}`;
    if (cv._m !== move) cv.style.transform = cv._m = move;
    if (cv._c !== clip) cv.style.clipPath = cv._c = clip;
    if (hit._s !== over) {
      hit._s = over; hit.hidden = !over;
      if (over) { hit.style.width = `${w}px`; hit.style.height = `${up}px`; hit.style.transform = `translate(${x - w / 2}px,${y - up}px)`; }
    }
    cv.hidden = false;
    draw(); talk(dy);
  }
  function draw() {
    if (shown === drawn || shown < 0 || cv.hidden) return;
    const f = FRAME[shown];
    pen.imageSmoothingEnabled = false;
    pen.clearRect(0, 0, cv.width, cv.height);
    pen.drawImage(sheet, f[0], f[1], f[2], f[3], f[4] * k, f[5] * k, f[2] * k, f[3] * k);
    drawn = shown;
  }
  const show = n => { shown = n; draw(); };

  /* ---- his tip: a bubble over him, its tail at him, inside the drawer and clear of the field. Where there is no height for it (held up high, a
     low drawer) it goes under him or beside him ---- */
  let size = null;                                 // the bubble's own size
  function talk(dy = 0) {
    const on = want.talk && here && !!size && (sink < 1 || peeking);
    let side = "";
    if (on) {
      const { u, z, w: W } = geo, [w, h] = size, gap = 8, edge = 12 * z, foot = y + dy, head = foot - (HEAD + 1) * u, across = v => Math.max(edge, Math.min(W - edge - w, v));
      let bx = 0, by = 0, tail = 0;
      const over = () => { bx = across(geo.rtl ? x - 34 * u : x + 34 * u - w); tail = Math.max(14 * z, Math.min(w - 14 * z, x - bx)); };
      if (head - gap - h >= geo.log + 4) { side = "over"; over(); by = head - gap - h; }
      else if (grab && foot + gap + h < geo.y - 8) { side = "under"; over(); by = foot + gap; }
      else {
        const left = x - 27 * u - gap - w, right = x + 27 * u + gap, high = Math.min(geo.y - 6 - h, Math.max(geo.log + 4, foot - 34 * u - h / 2));
        side = left >= 8 * z ? "before" : right + w <= W - 8 * z ? "after" : "";
        if (high < geo.log) side = "";
        bx = side === "before" ? left : right; by = high; tail = Math.max(12 * z, Math.min(h - 12 * z, foot - 24 * u - by));
      }
      if (side) {
        const move = `translate(${snap(bx, geo.left) / z}px,${snap(by, geo.top) / z}px)`, at = `${Math.round(tail / z)}px`;
        if (bub._m !== move) bub.style.transform = bub._m = move;
        if (bub._t !== at) { bub._t = at; bub.style.setProperty("--tail", at); }
        if (bub.dataset.side !== side) bub.dataset.side = side;
      }
    }
    if (bub.classList.contains("on") !== !!side) bub.classList.toggle("on", !!side);
  }

  /* ---- the dust and the shake after a drop, a frame at a time while anything moves; in screen pixels ---- */
  let bits = [], raf = 0, last = 0, fxTop = 0, shake = null;
  // the canvas for it: a strip over the field, there only while something moves
  function strip() {
    const { d, u } = geo, w = Math.round(geo.w * d);
    fxTop = Math.max(0, Math.round((geo.y - 125 * u) * d));
    const h = Math.max(1, Math.round((geo.y + 12 * u) * d) - fxTop);
    if (fx.width !== w || fx.height !== h) { fx.width = w; fx.height = h; }
    fx.style.width = `${w / d}px`; fx.style.height = `${h / d}px`;
    fx.style.transform = `translate(${snap(0, geo.left)}px,${snap(0, geo.top) + fxTop / d}px)`;
  }
  function effects(dt) {
    for (const b of bits) {
      b.age += dt; b.vy += 420 * k * dt; b.x += b.vx * dt; b.y += b.vy * dt;
      if (b.y > b.floor - k) { b.y = b.floor - k; b.vy = 0; b.vx *= .8; }
    }
    bits = bits.filter(b => b.age < b.life);
  }
  function paint() {
    X.clearRect(0, 0, fx.width, fx.height);
    for (const b of bits) {
      const a = b.age / b.life;
      X.fillStyle = b.dust ? DUST[Math.min(2, a * 3 | 0)] : SPARK[Math.min(5, a * 6 | 0)];
      X.fillRect(Math.round(b.x / k) * k, Math.round(b.y / k) * k - fxTop, k, k);
    }
  }
  function run() {
    if (raf) return;
    strip(); last = now(); paint();
    const tick = () => {
      let dt = Math.min(.05, (now() - last) / 1000);
      last = now(); raf = 0;
      if (shake) shakeStep();
      for (; dt > 0; dt -= 1 / 240) effects(Math.min(dt, 1 / 240));
      paint();
      if (bits.length || shake) raf = requestAnimationFrame(tick);
      else fx.width = fx.height = 0;                                           // its memory goes too
    };
    raf = requestAnimationFrame(tick);
  }
  // only the drawing moves, by whole pixels: the caret, the focus and the layout stay
  function shakeStep() {
    const t = (now() - shake.t0) / 1000;
    if (t >= shake.time || still()) return shakeStop();
    const v = shake.high * 1.32 * Math.exp(-4.2 * t / shake.time) * Math.sin(2 * Math.PI * t / .12);
    shake.y = Math.round(Math.max(-shake.high, Math.min(shake.high, v)) * geo.d) / geo.d;
    for (const el of [box, send]) el.style.transform = `translateY(${shake.y / geo.z}px)`;
    if (here && grab !== "hand") place();
  }
  function shakeStop() {
    if (!shake) return;
    shake = null;
    for (const el of [box, send]) el.style.transform = "";
    if (here && grab !== "hand") place();
  }
  // nothing under 40 px, all of it from the drawer's top
  const force = h => h < 40 ? 0 : Math.min(1, .12 + .88 * (h - 40) / Math.max(200, geo.y - 110));
  function thud(p) {
    if (!p) return;
    const fx0 = Math.round(x * geo.d), floor = Math.round(geo.y * geo.d);
    for (let i = 0; i < 4 + 22 * p; i++) {
      const a = i % 2 ? 1 : -1;
      bits.push({ x: fx0 + a * rand(8, 18) * k, y: floor - k, vx: a * rand(30, 60 + 130 * p) * k, vy: -rand(10, 40 + 110 * p) * k, age: 0, life: rand(.2, .35 + .35 * p), floor, dust: i % 5 < 3 });
    }
    shake = { t0: now(), high: 1 + 7 * p, time: .15 + .3 * p, y: 0 };
    run();
  }

  /* ---- playing: every wait can be cut short, and an animation is left through its own few frames back to standing ---- */
  const wait = (ms, t) => new Promise((ok, no) => {
    if (t.hard) return no(STOP);
    const stop = () => { clearTimeout(id); t.wakers.delete(stop); t.hard ? no(STOP) : ok(); };
    const id = ms < Infinity ? setTimeout(stop, ms) : 0;
    t.wakers.add(stop);
  });
  const tick = (fps, t) => new Promise((ok, no) => { if (t.hard) no(STOP); else setTimeout(() => t.hard ? no(STOP) : ok(), 1000 / fps); });
  const rest = async (ms, t) => { if (t.dead) throw STOP; await wait(ms, t); if (t.dead) throw STOP; };
  async function glide(c, i, t) { for (const n of c.outs[i] || []) { show(n); await tick(16, t); } show(CLIP.idle.body[0]); }
  async function play(name, t, { cycles = 1, frames, each, rigid } = {}) {
    const c = CLIP[name], L = c.body.length;
    let n = 0;
    for (const f of c.pre) { show(f); if (each) each(); await tick(c.fps, t); n++; }
    const total = frames ?? (c.once ? L : cycles * L);
    let i = c.once ? 0 : c.start || 0, done = c.once || !frames ? 0 : n;
    for (;;) {
      const at = i % L;
      if (c.exit && at % c.exit === 0 && (c.outs[at] || at === 0) && !(rigid && done < total)) {
        if (t.dead && (!c.once || at > 0) || done >= total && !c.once) { await glide(c, at, t); if (t.dead) throw STOP; return; }
      }
      if ((c.once || !c.exit) && done >= total) break;
      show(c.body[at]); if (each) each();
      await tick(c.fps, t); i++; done++;
    }
    if (t.dead && !rigid) throw STOP;
  }
  async function walk(t) {
    const u = geo.u, far = Math.min(27 * u, (geo.hi - geo.lo) * .4), fits = d => x + d * far >= geo.lo && x + d * far <= geo.hi;
    // he strolls about the far end of the field, away from where the text starts
    const out = geo.rtl ? -1 : 1, mid = geo.rtl ? geo.lo + .4 * (geo.hi - geo.lo) : geo.lo + .6 * (geo.hi - geo.lo);
    let dir = Math.random() < .5 ? -1 : 1;
    if ((x + dir * far - mid) * out < 0) dir = out;
    if (!fits(dir)) dir = -dir;
    await play(dir < 0 ? "walkL" : "walkR", t, { frames: Math.round(far / (9 * u)) * 6, each: () => { x = Math.max(geo.lo, Math.min(geo.hi, x + dir * 1.5 * u)); keep(x); place(); } });
  }
  async function sinkTo(to, t, n) { const from = sink; for (let i = 1; i <= n; i++) { sink = from + (to - from) * i / n; place(); await tick(24, t); } }
  async function climb(t) { show(CLIP.idle.body[0]); await sinkTo(15, t, 5); await tick(3, t); await sinkTo(0, t, 5); }       // from behind the field
  async function peek(t) {
    peeking = true;
    try {
      await sinkTo(HEAD + 2, t, 6); await tick(2, t); await sinkTo(15, t, 6);
      const c = CLIP.peek;
      for (let i = 0; i < 96 && !(t.dead && i % 12 === 0); i++) { show(c.body[i % 48]); await tick(c.fps, t); }
      show(CLIP.idle.body[0]); await sinkTo(0, t, 6);
    } finally { peeking = false; if (!t.hard && here && !away()) { sink = 0; place(); } }
    if (t.dead) throw STOP;
  }
  // where he looks: the caret while the person types, else a mouse close by
  function gaze() {
    const side = (v, near) => Math.abs(v) < near ? 0 : Math.sign(v), at = now(), mid = y - 22 * geo.u;
    if (caret && at - caret.t < 2500) return [side(caret.x - x, 18), 1];
    if (mouse && at - mouse.t < 4000 && Math.hypot(mouse.x - x, mouse.y - mid) < 200) return [side(mouse.x - x, 22), side(mouse.y - mid, 22)];
    return [0, 0];
  }
  // standing: a still picture, eyes that follow, a blink now and then
  async function stand(ms, t) {
    const stop = typeof ms === "function" ? ms : (e => () => e)(now() + ms);
    let was = "0,0", blink = now() + rand(2500, 6000);
    show(CLIP.idle.body[0]);
    while (now() < stop() && !t.dead) {
      const g = gaze(), is = g.join(), c = CLIP["look" + g.join("")];
      if (is !== was) {
        if (was !== "0,0") { show(CLIP["look" + was.replace(",", "")].pre[1]); await tick(16, t); }
        if (c) for (const f of [...c.pre, ...c.body]) { show(f); await tick(c.fps, t); } else show(CLIP.idle.body[0]);
        was = is;
      } else if (now() >= blink) {
        show(c ? c.blink : CLIP.blink.body[0]); await tick(8, t);
        show(c ? c.body[0] : CLIP.idle.body[0]); blink = now() + rand(3000, 7000);
      }
      const back0 = was === "0,0" ? Infinity : Math.max(caret ? caret.t + 2500 : 0, mouse ? mouse.t + 4000 : 0) + 20;      // when to look ahead again
      watching = true; await wait(Math.max(1, Math.min(stop(), blink, back0) - now()), t); watching = false;
    }
    if (was !== "0,0") { show(CLIP["look" + was.replace(",", "")].pre[0]); await tick(16, t); }
    show(CLIP.idle.body[0]);
    if (t.dead) throw STOP;
  }

  /* ---- what he does in each state ---- */
  const loop = async (t, ...parts) => { for (;;) for (const [name, cycles] of parts) await play(name, t, { cycles }); };
  const DOES = {
    async idle(t) {
      const born = now(); let was = "";
      for (;;) {
        await stand(rand(7000, 14000), t); await play("idle", t);
        if (now() - born > 18e4) { state = "sleep"; return DOES.sleep(t); }
        if (Math.random() < .3) {
          // where the bubble hangs at his side there is no room to take it along
          was = any(["walk", "walk", "peek", "sway", "relight", "firefly"].filter(m => m !== was && !(m === "walk" && want.talk && bub.dataset.side !== "over")));
          await move(was, t);
        }
      }
    },
    async typing(t) { await stand(() => caret.t + 2600, t); back(); },
    async send(t) { await play("cast", t); await loop(t, ["think", 2], ["ponder", 2]); },
    async load(t) { await play("charge", t); await loop(t, ["load", 4], ["charge", 1]); },
    think: t => loop(t, ["think", 2], ["ponder", 2]), look: t => loop(t, ["cast", 9]), read: t => loop(t, ["read", 9]), search: t => loop(t, ["search", 9]), write: t => loop(t, ["scribe", 9]),
    async waiting(t) {
      await play("wave", t); await play("ask", t, { cycles: 2 });
      for (let gap = 6000, i = 0; ; gap = Math.min(48000, gap * 2), i++) { await stand(gap, t); await play(i % 2 ? "wave" : "ask", t); }
    },
    async done(t) { await play("hattoss", t); back(); },
    async failed(t) { await play("cold", t, { cycles: 3 }); await stand(20000, t); back(); },
    async hello(t) { await stand(250, t); await play(want.talk ? "wave" : "hello", t); back(); },
    async sleep(t) {
      await play("yawn", t);
      const c = CLIP.sleep;
      for (const f of c.pre) { show(f); await tick(c.fps, t); }
      for (let i = 6; i < 68 && !t.dead; i++) { show(c.body[i % 48]); await tick(c.fps, t); }
      while (!t.dead) await wait(Infinity, t);                                 // asleep he is one still picture
      await play("stretch", t, { rigid: true }); show(CLIP.idle.body[0]);
      throw STOP;
    },
  };
  const move = (m, t) => m === "walk" ? walk(t) : m === "peek" ? peek(t) : play(m, t, m === "dizzy" ? { frames: 24 } : {});
  const act = m => { if (here && !grab && !still()) { next = m; wake(); } };
  // his one picture for each state while nothing may move
  const POSE = { send: ["cast", 20], load: ["load", 40], think: ["think", 12], look: ["cast", 20], read: ["read", 10], search: ["search", 10], write: ["scribe", 40], waiting: ["ask", 10], done: ["bow", 18], failed: ["cold", 10], sleep: ["sleep", 10] };
  const pose = () => { const [name, i] = POSE[state] || ["idle", 0]; return CLIP[name].body[i]; };

  const CALM = ["idle", "sleep", "hello", "done", "failed"];                   // typing shows over these
  function settle() {
    clearTimeout(due);
    if (asking === state) return;
    const left = buddyWait(state, asking, now() - since);
    if (left > 0 && here) { due = setTimeout(settle, left); return; }
    state = asking; since = now(); wake();
  }
  const ask = s => { asking = s; settle(); };
  function back() { asking = state = mood === "sleep" || mood === "load" ? mood : "idle"; since = now(); }

  function wake(how) {
    tok.dead = true; if (how === "hard") tok.hard = true;
    for (const w of [...tok.wakers]) w();
    if (kick) kick();
  }
  const nudge = () => { if (watching) for (const w of [...tok.wakers]) w(); };
  async function live() {
    for (;;) {
      const t = tok = { dead: false, hard: false, wakers: new Set() };
      watching = false;
      try {
        if (!here || grab) { await new Promise(ok => { kick = ok; }); kick = null; continue; }
        if (still()) {
          sink = away() ? HEAD + 2 : 0; show(pose()); place();
          const passing = !document.hidden && ["done", "hello", "typing"].includes(state);
          await rest(passing ? 3000 : Infinity, t); back(); continue;
        }
        if (away()) { if (sink < HEAD + 2) await sinkTo(HEAD + 2, t, 4); await rest(Infinity, t); continue; }
        if (sink > 0) await climb(t);
        if (t.dead) continue;
        if (next) { const m = next; next = ""; await move(m, t); continue; }
        await DOES[state](t);
      } catch (e) { if (e !== STOP) { console.error(e); await new Promise(ok => setTimeout(ok, 1000)); } }
    }
  }

  /* ---- by hand: click for a bow, rub to pet him, drag to pick him up, right click or hold for his menu ---- */
  let down = null, held = 0;
  const point = e => ({ x: e.clientX - geo.left, y: e.clientY - geo.top, t: now() });
  function lift(e) {
    const m = point(e), u = geo.u;
    x = Math.max(24 * u, Math.min(geo.w - 24 * u, m.x)); y = Math.max(geo.log + 52 * u, Math.min(geo.h - 4, m.y + (e.pointerType === "mouse" ? 26 * u : -14)));
    place();
  }
  function onDown(e) {
    if (e.button || !e.isPrimary || !here || grab) return;
    e.preventDefault();                                                        // the message field keeps the focus
    down = { x: e.clientX, y: e.clientY, t: now(), far: 0, rub: false, mouse: e.pointerType === "mouse" };
    e.currentTarget.setPointerCapture(e.pointerId);
    clearTimeout(held);
    if (!down.mouse) held = setTimeout(() => { if (down && down.far <= 8 && !grab) { down = null; openMenu(); } }, 480);
  }
  function onMove(e) {
    if (!down || !e.isPrimary) return;
    const dx = e.clientX - down.x, dy = e.clientY - down.y;
    down.far = Math.max(down.far, Math.hypot(dx, dy));
    if (grab === "hand") return lift(e);
    if (grab || down.far <= (down.mouse ? 5 : 8)) return;
    clearTimeout(held);
    if (!down.rub && now() - down.t < 220 && Math.abs(dx) > 1.5 * Math.abs(dy)) down.rub = true;
    if (down.rub && Math.abs(dy) < 26 && Math.abs(dx) < 60) return;
    grab = "hand"; sink = 0; shakeStop(); hit.classList.add("held"); wake("hard"); carry(); lift(e);
  }
  function onUp(e) {
    clearTimeout(held);
    const was = down;
    down = null;
    if (grab === "hand") fall();
    else if (was && e.type === "pointerup") was.rub ? act("hearts") : was.far <= 8 && click();
  }
  function click() { if (want.talk) tip(); act("bow"); }                        // the next tip, as long as he gives them
  async function carry() { const c = CLIP.drag; for (let i = 0; grab === "hand"; i++) { show(still() ? c.body[0] : c.body[i % 48]); await new Promise(ok => setTimeout(ok, 1000 / c.fps)); } }
  // he is a lump of basalt: slow at first, then faster and faster
  async function fall() {
    const t = { wakers: new Set() }, x0 = x, y0 = y, x1 = Math.max(geo.lo, Math.min(geo.hi, x)), high = geo.y - y0;
    grab = "fall"; hit.classList.remove("held");
    const mine = () => grab === "fall";
    if (!still() && high > 0) {
      const t0 = now(), time = Math.sqrt(2 * high / 4300) * 1000, c = CLIP.fall;
      for (let q = 0; q < 1;) {
        await new Promise(ok => requestAnimationFrame(ok));
        if (!mine()) return;
        q = Math.min(1, (now() - t0) / time); x = x0 + (x1 - x0) * q; y = y0 + (geo.y - y0) * q * q;
        shown = c.body[Math.min(23, (now() - t0) / 50 | 0)]; place();
      }
    }
    const hard = still() ? 0 : force(high);
    keep(x1); x = onField(spot); y = geo.y; place();
    if (!still()) {
      thud(hard);
      for (let i = 0; i < 20 && mine(); i++) { show(CLIP.land.body[i]); await tick(i < 3 && hard > .3 ? 20 - 11 * hard : 20, t); }
      if (!mine()) return;
    }
    grab = ""; show(CLIP.idle.body[0]); stand0();
    if (hard > .7) next = "dizzy";
    wake();
  }
  function openMenu(e) {
    if (e) e.preventDefault();
    if (menu || !here) return;
    menu = document.createElement("div");
    menu.className = "pp"; menu.setAttribute("role", "menu");
    menu.innerHTML = `<button type="button" class="mi" role="menuitem"></button>`;
    menu.firstChild.textContent = BTI18N.t("chat.buddyHide");
    menu.firstChild.onclick = () => { closeMenu(); hide(true); };
    menu.firstChild.onpointerdown = ev => ev.preventDefault();                 // the message field keeps the focus
    layer.append(menu);
    const u = geo.u, w = menu.offsetWidth;
    menu.style.transform = `translate(${Math.round(Math.max(8, Math.min(geo.w - w - 8, x - w / 2)))}px,${Math.round(y - (HEAD + 4) * u - menu.offsetHeight)}px)`;
    document.addEventListener("pointerdown", closeMenu, true); document.addEventListener("keydown", closeMenu, true);
  }
  function closeMenu(e) {
    if (!menu || e && e.type === "pointerdown" && menu.contains(e.target)) return;
    if (e && e.key === "Escape") { e.stopPropagation(); e.preventDefault(); }                 // his menu shuts first, then the drawer
    menu.remove(); menu = null;
    document.removeEventListener("pointerdown", closeMenu, true); document.removeEventListener("keydown", closeMenu, true);
  }
  function hide(v) {
    off = v;
    try { v ? localStorage.setItem(KEY, "off") : localStorage.removeItem(KEY); } catch (_) { /* private mode: for this page */ }
    if (!root) return;
    measure(); changed();
  }

  /* ---- what chat.js calls ---- */
  // once the drawer is built: its parts, `tip` (the next one) and `changed` (hidden or shown again: the chat draws its empty state anew)
  function attach(el, parts) {
    root = el; ({ log, box, send, bub, tip, changed } = parts);
    layer = document.createElement("div");
    layer.className = "sal"; layer.setAttribute("aria-hidden", "true");
    layer.innerHTML = `<canvas hidden></canvas><canvas width="0" height="0"></canvas><div class="hit" hidden></div>`;
    [cv, fx, hit] = layer.children; pen = cv.getContext("2d"); X = fx.getContext("2d");
    root.append(layer);
    hit.addEventListener("pointerdown", onDown); hit.addEventListener("pointermove", onMove);
    hit.addEventListener("pointerup", onUp); hit.addEventListener("pointercancel", onUp); hit.addEventListener("contextmenu", openMenu);
    bub.addEventListener("mousedown", e => e.preventDefault());               // the message field keeps the focus
    root.addEventListener("pointermove", e => {
      if (e.pointerType !== "mouse" || !here || still()) return;
      const m = point(e), near = p => p && Math.hypot(p.x - x, p.y - y) < 240, was = mouse;
      mouse = m; if (near(m) || near(was)) nudge();
    }, { passive: true });
    log.addEventListener("scroll", scrolled, { passive: true });
    const seen = new ResizeObserver(() => { measure(); scrolled(); });
    [root, box].forEach(b => seen.observe(b));
    new ResizeObserver(() => { const z = root.currentCSSZoom || 1; size = [bub.offsetWidth * z, bub.offsetHeight * z]; if (here) talk(shake ? shake.y : 0); }).observe(bub);
    root.addEventListener("transitionend", e => { if (e.target === root) measure(); });
    const calm = () => wake(still() ? "hard" : "");
    document.addEventListener("visibilitychange", calm); reduced.addEventListener("change", calm);
  }
  // the text above comes down over his place: it pushes him behind the field
  let covered = false;
  function scrolled() {
    if (!here || grab) return;
    const p = push(), a = p > 0;
    if (a && !still() && sink < HEAD + 2) { sink = Math.max(sink, Math.min(HEAD + 2, Math.ceil(p))); closeMenu(); place(); }
    if (a !== covered) { covered = a; wake(a ? "hard" : ""); }
  }
  // open: the drawer is; empty: no messages; talk: his tip is up; mood: a state of DOES
  function update(v) {
    const was = want;
    want = v;
    if (!v.open) { if (was.open) { clearTimeout(due); leave(); wake("hard"); } return; }
    if (!was.open) load();
    if (!was.open || geo && geo.rtl !== rtl()) measure();
    else if (v.talk !== was.talk && here) talk(shake ? shake.y : 0);
    if (v.mood !== mood) { mood = v.mood; ask(mood); }
    if (v.empty && (!was.empty || !was.open) && mood === "idle") ask("hello");
    scrolled();
  }
  // the person types: he looks at the text (the width of its line, not a look into the page's layout)
  function typed(ta) {
    if (!here || !geo) return;
    const at = ta.selectionStart, line = ta.value.slice(Math.max(0, at - 200), at).split("\n").pop(), w = geo.hi - geo.lo;
    pen.font = "14px Geist";
    const cx = 12 + pen.measureText(line).width * geo.z % w;
    caret = { t: now(), x: geo.rtl ? geo.hi - cx : geo.lo + cx - 24 };
    if (CALM.includes(asking)) ask("typing");
    nudge();
  }
  return { attach, update, typed, hide, hidden: () => off };
})();
