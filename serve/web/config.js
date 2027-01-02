"use strict";
/* The config editor, a dialog over the console: the server's own config file as text. What an edit changes is marked in place,
   the old line dim above the new one, and so is a change Salty suggests in the chat; Save writes what is marked. The server
   reads, checks, merges and writes (POST api/config/read, check, merge, save). A transparent textarea of the same letters lies
   over the drawn lines; an old line that is only shown has a line of its own in it, holding one invisible mark. Everything but
   the textarea counts in the draft, the text without those. Apply on Salty's card in the chat opens his change here, and Save writes it (BTChat.apply); put on an
   unsaved edit, it is saved with that. */

/* ---- lines in, markup out ---- */
const CFG_ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const cfgEsc = s => String(s ?? "").replace(/[&<>"']/g, c => CFG_ESC[c]);
const CFG_OLD = "⁣";                                   // the one letter of an old line in the textarea
// one line of JSON with comments: keys, text, numbers and words, comments
function cfgPaint(line) {
  return line.replace(/("(?:[^"\\]|\\.)*"?)(\s*:)?|(\/\/.*)|(-?\d[\w.+-]*|\b(?:true|false|null)\b)|[^"/\d\-tfn]+|./g, (all, str, colon, note, word) => {
    const cls = str ? (colon ? "jk" : "js") : note ? "jc" : word ? "jn" : "";
    return cls === "jk" ? `<b class="jk">${cfgEsc(str)}</b>${cfgEsc(colon)}` : cls ? `<b class="${cls}">${cfgEsc(all)}</b>` : cfgEsc(all);
  });
}
// the lines of two texts in order: [" ", "-" or "+", line]. A line that only gains or loses the comma after it, as the last of
// a block does when one is added below, is not a change, unless there is no other
function cfgDiff(old, now) {
  const a = old.split("\n"), b = now.split("\n");
  for (const key of [x => x.replace(/,(\s*(?:\/\/.*)?)$/, "$1"), x => x]) {
    const A = a.map(key), B = b.map(key);
    let head = 0, tail = 0;
    while (head < A.length && head < B.length && A[head] === B[head]) head++;
    while (tail < A.length - head && tail < B.length - head && A[A.length - 1 - tail] === B[B.length - 1 - tail]) tail++;
    const n = A.length - head - tail, m = B.length - head - tail, L = Array.from({ length: n + 1 }, () => new Uint32Array(m + 1));
    for (let i = n - 1; i >= 0; i--) for (let j = m - 1; j >= 0; j--) L[i][j] = A[head + i] === B[head + j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
    const out = b.slice(0, head).map(x => [" ", x]);
    for (let i = 0, j = 0; i < n || j < m;) {
      if (i < n && j < m && A[head + i] === B[head + j]) { out.push([" ", b[head + j]]); i++; j++; }
      else if (i < n && (j >= m || L[i + 1][j] >= L[i][j + 1])) out.push(["-", a[head + i++]]);
      else out.push(["+", b[head + j++]]);
    }
    out.push(...b.slice(b.length - tail).map(x => [" ", x]));
    if (old === now || out.some(r => r[0] !== " ")) return cfgSlide(out, key);
  }
}
// a block that comes or goes among others like it can be drawn from any of its lines on: from the one that opens it
function cfgSlide(rows, key) {
  for (let i = 0; i < rows.length; i++) {
    const op = rows[i][0]; let end = i;
    if (op === " ") continue;
    while (end + 1 < rows.length && rows[end + 1][0] === op) end++;
    const alone = (rows[end + 1] || " ")[0] === " " && (rows[i - 1] || " ")[0] === " ", run = rows.slice(i, end + 1).map(r => r[1]);
    for (let up = 0; alone && up < run.length && i - up >= 0; up++) {
      if (up && (rows[i - up][0] !== " " || key(rows[i - up][1]) !== key(run[run.length - up]))) break;
      if (!/^\s*\{/.test(up ? run[run.length - up] : run[0])) continue;
      const kept = rows.slice(i - up, i).map(r => r[1]), all = kept.concat(run);
      const moved = op === "+" ? all.slice(0, run.length).map(x => [op, x]).concat(all.slice(run.length).map(x => [" ", x]))
        : run.slice(run.length - up).concat(run.slice(0, run.length - up)).map(x => [op, x]).concat(kept.map(x => [" ", x]));
      rows.splice(i - up, all.length, ...moved);
      break;
    }
    i = end;
  }
  return rows;
}
// The gutter is right-aligned: a line's number, then its sign in a column of its own (a blank where it has none).
// rows of cfgDiff, and ["?", place] after two versions of the same lines. `opt`: bad and done (Sets of line numbers), pick (the buttons' words)
function cfgLines(rows, opt = {}) {
  let n = 0;
  return rows.map(([op, text]) => {
    if (op === "?") return text === "0" && opt.pick ? `<div class="cl pick"><i></i><span>${opt.pick.map(([a, word]) => `<button type="button" class="btn sm q" data-a="${a}">${cfgEsc(word)}</button>`).join("")}</span></div>` : "";
    if (op !== "-") n++;
    const cls = [op === "-" ? "rm" : op === "+" ? "ad" : "", op !== "-" && opt.bad && opt.bad.has(n) ? "bad" : "", op === " " && opt.done && opt.done.has(n) ? "ad done" : ""].filter(Boolean).join(" ");
    return `<div class="cl${cls ? ` ${cls}` : ""}"><i>${op === "-" ? "-" : `${n} ${op}`}</i><span>${cfgPaint(text) || " "}</span></div>`;
  }).join("");
}
const cfgAdded = rows => { const at = new Set(); let n = 0; for (const [op] of rows) { if (op !== "-") n++; if (op === "+") at.add(n); } return at; };
// what the textarea holds for `rows`, and a place in it from one in the draft (cfgIn) and back (cfgOut)
const cfgField = rows => rows.map(([op, text]) => op === "-" ? CFG_OLD : text).join("\n");
function cfgIn(rows, at) {
  let f = 0;
  for (const [op, text] of rows) {
    if (op !== "-") { if (at <= text.length) return f + at; at -= text.length + 1; }
    f += (op === "-" ? 1 : text.length) + 1;
  }
  return Math.max(0, f - 1);
}
function cfgOut(field, at) {
  let d = 0, f = 0;
  for (const line of field.split("\n")) {
    if (at <= f + line.length) return line === CFG_OLD ? Math.min(d, cfgDraft(field).length) : d + line.slice(0, at - f).replaceAll(CFG_OLD, "").length;
    f += line.length + 1;
    if (line !== CFG_OLD) d += line.replaceAll(CFG_OLD, "").length + 1;
  }
  return Math.max(0, d - 1);
}
// the draft of a field: without its old lines; a mark that text has run into goes, the text stays
const cfgDraft = field => field.split("\n").filter(x => x !== CFG_OLD).join("\n").replaceAll(CFG_OLD, "");
// whether `text` still holds the change that made `after`, given its rows: no new line fewer, no old line more
function cfgHolds(rows, after, text) {
  const key = x => x.replace(/,(\s*(?:\/\/.*)?)$/, "$1").trim(), a = after.split("\n").map(key), b = text.split("\n").map(key), n = (list, x) => list.filter(y => y === x).length;
  return rows.every(([op, line]) => op === " " || (op === "+" ? n(b, key(line)) >= n(a, key(line)) : n(b, key(line)) <= n(a, key(line))));
}
// where the caret stands while a key is typed: { block: "server", "engine" or "entry", word }, else null
function cfgKeyAt(text, caret) {
  const m = /(?:^|[{,])[ \t]*"([\w-]*)$/.exec(text.slice(text.lastIndexOf("\n", caret - 1) + 1, caret));
  if (!m) return null;
  const stack = []; let last = "";
  for (const x of text.slice(0, caret - m[1].length - 1).matchAll(/"((?:[^"\\\n]|\\.)*)"|\/\/[^\n]*|[{}[\]]/g)) {
    if (x[1] !== undefined) last = x[1];
    else if (x[0] === "{" || x[0] === "[") stack.push(x[0] + last);
    else if (x[0] === "}" || x[0] === "]") stack.pop();
  }
  const at = stack.join(" "), block = at === "{ {server" ? "server" : at === "{ {engine" ? "engine" : /^\{ \[models \{/.test(at) && stack.length === 3 ? "entry" : "";
  return block ? { block, word: m[1] } : null;
}
if (typeof module !== "undefined") module.exports = { CFG_OLD, cfgPaint, cfgDiff, cfgLines, cfgAdded, cfgField, cfgIn, cfgOut, cfgDraft, cfgHolds, cfgKeyAt };

const BTConfig = typeof document === "undefined" ? null : (function () {
  const t = (k, p) => BTI18N.t(k, p), $ = s => pane.querySelector(s);
  const phone = matchMedia("(max-width: 760px)");         // a phone reads and applies; typing JSON is for a keyboard
  let host = null, pane = null, shown = false, timer = 0, reopen = false;     // reopen: the chat was shut to make room
  let file = null;          // the server's answer: { file, text, revision, why, keys, restart }
  let draft = "";           // the text Save writes
  let check = null;         // the last answer about the draft: { problems }
  let moved = false;        // the file on disk is no longer the one the draft was made from, and they are not merged yet
  let over = null, picks = [];     // the lines both changed, as rows, and which were kept so far
  let salty = null;         // { m, card, text }: the chat message whose change is drawn here
  let want = null;          // the card whose Apply was pressed; `seen`: cards that do not come up here by themselves
  const seen = new WeakSet();
  let adding = null, carried = null;       // the card whose change goes on an unsaved edit, and the one that is in it: { m, rows, text }
  let from = null;          // the card the dialog was opened from: focus goes back there
  let asking = false, busy = false, lost = false, note = "", bad = false, checking = 0, fade = 0, done = new Set();
  let rows = [], past = [], ahead = [], lastTyped = 0, column = 0;
  const dirty = () => !!file && file.text !== undefined && draft !== file.text;
  const canEdit = () => !!file && file.why === "" && !phone.matches;
  const drawn = () => !!salty && salty.text !== undefined;            // his change is on screen
  const editing = () => canEdit() && !drawn() && !over && !busy;
  const wrong = () => !!check && check.problems.length > 0;
  const say = (text, isBad = false) => { note = text; bad = isBad; };

  async function post(what, body) {
    const r = await fetch(`api/config/${what}`, { method: "POST", headers: { "Content-Type": "application/json", ...BTChat.auth() }, body: JSON.stringify(body) });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw Object.assign(new Error((j.error || {}).message || `HTTP ${r.status}`), { status: r.status });
    return j;
  }
  // read the file; an edit under way is never replaced: it is put on the new file
  async function read(force) {
    const was = draft;
    try {
      const got = await post("read", { revision: force || !file ? null : file.revision });
      if (lost) { lost = false; say(""); }
      if (got.text === undefined && got.why !== "no-file") file.restart = got.restart;
      else if (draft !== was || dirty()) return merge();
      else { file = got; draft = got.text || ""; check = null; past = []; ahead = []; }
    } catch (e) { if (!file || force) { lost = true; say(e.message, true); } }
    draw();
  }
  // the edit on the file as it is now; where both changed the same lines the person picks. True when the draft took the change
  let merging = null, validating = null;
  async function merge(side) {
    if (busy || (side ? !over || merging : over)) return false;
    const request = {};
    validating = null; merging = request;
    const text = draft, card = adding, p = card && card.card.p;
    const current = () => merging === request && shown && text === draft;
    let answers = side ? [...picks, side] : [];
    const ask = () => post("merge", { base: file.text, text, picks: answers, ...(p ? { target: p.target, ...BTChat.change(p) } : {}) });
    try {
      let got = await ask();
      if (!current()) return false;
      if (over && answers.length && got.revision !== over.revision) {
        answers = []; got = await ask();
        if (!current()) return false;
      }
      moved = !got.base && !card;
      if (got.wait) { adding = null; if (card) say(t("cfg.waits")); draw(); return false; }
      if (got.rows) {
        say("");
        picks = answers;
        const first = !over || picks.length > over.picks;
        over = { ...got, picks: picks.length }; draw(); if (first) reveal(".cl.pick");
        return false;
      }
      const lines = cfgAdded(cfgDiff(text, got.text)), at = place();
      file = { ...file, text: got.base, revision: got.revision };
      if (card && !answers.includes("mine")) carried = { m: card, rows: cfgDiff(text, got.text), text: got.text };
      over = adding = null; picks = []; check = null; keep(text, at); draft = got.text;
      say(!dirty() ? "" : t(card ? "cfg.suggests" : "cfg.merged"));
      mark(lines, false); if (at !== null) caret(got.text.startsWith(text.slice(0, at)) ? at : got.text.endsWith(text.slice(at)) ? got.text.length - text.length + at : Math.min(at, draft.length));
      later();
      return true;
    } catch (e) {
      if (current()) { if (!side) adding = null; say(e.message, true); draw(); }
      return false;
    } finally { if (merging === request) merging = null; }
  }

  /* ---- Salty ---- */
  // the chat changed: a new card comes up here while the dialog is open, and once one is applied its lines stay marked a moment
  async function cards() {
    const was = salty, m = want && want.card.state !== "saved" ? want : BTChat.card();
    if (was && was.m.card.state === "saved") {
      salty = null; want = null;
      if (!shown) return;
      const old = file.text, clean = !dirty();
      await read(true);
      if (clean && !dirty()) mark(cfgAdded(cfgDiff(old, file.text)));
      return;
    }
    if (!shown || !m || seen.has(m) || was && m === was.m && m.card === was.card) return;
    salty = { m, card: m.card, text: was && was.m === m ? was.text : undefined };
    return preview();
  }
  async function preview() {
    const s = salty;
    if (!s || !file || file.why === "no-file" || dirty() || s.card.state === "saving") return draw();
    try {
      const p = s.card.p, got = await post("check", { target: p.target, ...BTChat.change(p) });
      if (salty !== s || dirty()) return draw();
      if (got.revision !== file.revision) await read(true);
      const first = s.text === undefined;
      s.text = got.text; say(s.card.error || "", true);
      draw(); if (first) reveal(".cl.ad, .cl.rm");
    } catch (e) { if (salty === s) { salty = null; seen.add(s.m); say(e.message, true); draw(); } }
  }
  function mark(lines, show = true) {
    done = lines; clearTimeout(fade);
    fade = setTimeout(() => { done = new Set(); draw(); }, 6000);
    draw(); if (show) reveal(".cl.done");
  }
  function reveal(sel) {
    const el = pane && $(sel), box = pane && $(".cec");
    if (el && box && (el.offsetTop < box.scrollTop || el.offsetTop + 60 > box.scrollTop + box.clientHeight)) box.scrollTop = Math.max(0, el.offsetTop - box.clientHeight / 3);
  }

  /* ---- typing ---- */
  const place = () => { const ta = $("textarea"); return document.activeElement === ta ? cfgOut(ta.value, ta.selectionStart) : null; };
  const caret = at => { const f = cfgIn(rows, at); $("textarea").setSelectionRange(f, f); };
  const keep = (text, at) => { past.push([text, at || 0]); if (past.length > 200) past.shift(); ahead = []; };     // for undo: the field is written to, which ends the browser's own
  function typed(e) {
    const ta = $("textarea"), at = cfgOut(ta.value, ta.selectionStart), now = Date.now();
    if (now - lastTyped > 500) keep(draft, at);
    lastTyped = now;
    draft = cfgDraft(ta.value);
    changed(at, e.isComposing);
  }
  function changed(at, composing) {
    validating = null;
    if (!over) merging = adding = null;
    done = new Set(); say("");
    if (composing) {                                        // an input method is at work in the field: its lines as they stand
      const old = rows.filter(r => r[0] === "-"); let k = 0;
      rows = $("textarea").value.split("\n").map(x => x === CFG_OLD ? old[k++] || ["-", ""] : [" ", x]);
      paint();
    } else { draw(); caret(at); suggest(); }
    later();
  }
  function edit(start, stop, text) { keep(draft, stop); lastTyped = 0; draft = draft.slice(0, start) + text + draft.slice(stop); changed(start + text.length); }
  function undo(from, to) {
    const last = from.pop(); if (!last) return;
    to.push([draft, place() || 0]); lastTyped = 0;
    draft = last[0]; changed(Math.min(last[1], draft.length));
  }
  const later = () => { clearTimeout(checking); checking = setTimeout(ask, 250); };
  // what the server says about the draft; true while nothing is wrong and it is still the text that was asked about
  async function ask() {
    clearTimeout(checking);
    const text = draft, request = {};
    validating = request;
    const current = () => validating === request && shown && text === draft;
    if (!dirty()) { check = null; moved = false; draw(); return false; }
    try {
      const got = await post("check", { text });
      if (!current()) return false;
      check = got;
      if (got.revision !== file.revision) { await merge(); return false; }
      draw();
      return !wrong();
    } catch (e) { if (current()) { say(e.message, true); draw(); } return false; }
  }
  async function save() {
    if (busy || over) return;
    if (drawn()) return BTChat.apply(salty.m);
    merging = adding = null;                               // save the visible draft, abandon an earlier card request
    if (!dirty() || !await ask()) return;                   // a change on disk stops here too: its lines are seen first
    if (!shown || busy || over || merging || !dirty()) return;
    const text = draft;
    busy = true; draw();
    try {
      const lines = cfgAdded(cfgDiff(file.text, text)), got = await post("save", { text, revision: file.revision });
      busy = false; file.text = text;
      if (carried && carried.m.card.state === "open" && cfgHolds(carried.rows, carried.text, text)) BTChat.applied(carried.m, got.backup);
      carried = null;
      await read(true);
      say(t("cfg.saved"));
      mark(lines); if (salty) preview();
    } catch (e) {
      busy = false;
      if (e.status === 409) { await merge(); return; }
      say(t("cfg.notSaved", { error: e.message }), true); draw();
    }
  }
  function jump(n) {
    const lines = draft.split("\n"), at = lines.slice(0, n - 1).join("\n").length + (n > 1 ? 1 : 0), ta = $("textarea");
    if (editing()) { ta.focus({ preventScroll: true }); ta.setSelectionRange(cfgIn(rows, at), cfgIn(rows, at + (lines[n - 1] || "").length)); }
    reveal(`.cl:nth-child(${row(n) + 1})`);
  }
  const row = n => { let k = 0; return rows.findIndex(r => r[0] !== "-" && ++k === n); };       // where line n of the draft is drawn
  const ACTIONS = { save, close: () => close(), mine: () => merge("mine"), theirs: () => merge("file"), go: b => jump(+b.dataset.n) };

  /* ---- the names of the keys, while one is typed ---- */
  let names = [], chosen = 0;
  function suggest() {
    const at = place(), key = at === null ? null : cfgKeyAt(draft, at);
    const all = key && key.word ? file.keys[key.block].filter(k => k !== key.word && k.includes(key.word)) : [], begin = all.filter(k => k.startsWith(key.word));
    names = (begin.length ? begin : all).slice(0, 6); chosen = 0;
    menu();
  }
  function menu() {
    const el = $(".cem"), at = place(), key = at === null ? null : cfgKeyAt(draft, at);
    if (!key) names = [];
    el.hidden = !names.length;
    if (!names.length) return;
    el.innerHTML = names.map((k, i) => `<div class="mi" role="option" aria-selected="${i === chosen}" data-k="${cfgEsc(k)}">${cfgEsc(k)}</div>`).join("");
    const before = draft.slice(0, at).split("\n"), box = $(".cec"), top = (row(before.length) + 1) * 20 + 14;
    el.style.left = `calc(var(--gw) + ${before.pop().length - key.word.length}ch)`;
    el.style.top = `${top + el.offsetHeight > box.scrollTop + box.clientHeight && top > el.offsetHeight + 26 ? top - 26 - el.offsetHeight : top}px`;
  }
  function take(k) {
    const at = place(), key = at === null ? null : cfgKeyAt(draft, at), rest = draft.slice(at);
    if (!key) return;
    const tail = /^[\w-]*"/.exec(rest);                     // the key's own end, when it is there already
    edit(at - key.word.length, at + (tail ? tail[0].length : 0), `${k}"${/^[\w-]*"?\s*:/.test(rest) ? "" : ": "}`);
    names = []; menu();
  }
  function keydown(e) {
    if (e.isComposing) return;
    const stop = () => { e.preventDefault(); return true; }, ctrl = e.ctrlKey || e.metaKey, k = e.key.toLowerCase();
    if (names.length) {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") { stop(); chosen = (chosen + (e.key === "ArrowDown" ? 1 : names.length - 1)) % names.length; return menu(); }
      if (e.key === "Enter" || e.key === "Tab") { stop(); return take(names[chosen]); }
      if (e.key === "Escape") { stop(); e.stopPropagation(); names = []; return menu(); }
    }
    if (ctrl && !e.altKey && k === "z") { stop(); return e.shiftKey ? undo(ahead, past) : undo(past, ahead); }
    if (ctrl && !e.altKey && k === "y") { stop(); return undo(ahead, past); }
    if (ctrl && k === "s") { stop(); return save(); }
    if (e.key === "Enter" && !ctrl) {                       // the next line starts under this one
      const ta = e.target, from = cfgOut(ta.value, ta.selectionStart), line = draft.slice(draft.lastIndexOf("\n", from - 1) + 1, from);
      stop(); edit(from, cfgOut(ta.value, ta.selectionEnd), `\n${/^[ \t]*/.exec(line)[0]}${/[{[]\s*$/.test(line) ? "  " : ""}`);
    }
  }
  // deleting over an old line joins the draft's lines on both sides of it; the browser's own undo knows nothing of the marks
  function beforeInput(e) {
    if (e.inputType === "historyUndo" || e.inputType === "historyRedo") { e.preventDefault(); return e.inputType === "historyUndo" ? undo(past, ahead) : undo(ahead, past); }
    const ta = e.target, f = ta.selectionStart;
    if (!e.inputType.startsWith("delete") || f !== ta.selectionEnd) return;
    const at = cfgOut(ta.value, f), back = e.inputType.endsWith("Backward");
    if (back && ta.value.slice(0, f).endsWith(`${CFG_OLD}\n`)) { e.preventDefault(); if (at) edit(at - 1, at, ""); }
    else if (!back && ta.value.startsWith(`\n${CFG_OLD}`, f)) { e.preventDefault(); edit(at, at + 1, ""); }
  }
  // the caret has no business on an old line: it goes on to the next line of the draft, the way it was heading
  let lastAt = 0;
  function settle() {
    const ta = $("textarea");
    if (document.activeElement !== ta || !shown) return;
    let f = ta.selectionStart;
    if (f === ta.selectionEnd) {
      const v = ta.value, start = i => v.lastIndexOf("\n", i - 1) + 1, end = i => { const x = v.indexOf("\n", i); return x < 0 ? v.length : x; };
      let from = start(f), to = end(f); const down = f >= lastAt, on = v.slice(from, to) === CFG_OLD;
      while (v.slice(from, to) === CFG_OLD) {
        if (down ? to >= v.length : !from) break;
        if (down) { from = to + 1; to = end(from); } else { to = from - 1; from = start(to); }
      }
      if (on) { f = Math.min(from + column, to); ta.setSelectionRange(f, f); } else column = f - from;
    }
    lastAt = f;
    if (names.length) menu();
  }
  function copy(e) {
    const ta = e.target, from = cfgOut(ta.value, ta.selectionStart), to = cfgOut(ta.value, ta.selectionEnd);
    if (from === to) return;
    e.preventDefault(); e.clipboardData.setData("text/plain", draft.slice(from, to));
    if (e.type === "cut") edit(from, to, "");
  }

  /* ---- drawing ---- */
  const put = (el, h) => { if (el._h !== h) { el.innerHTML = h; el._h = h; } };
  function build() {
    host = document.createElement("div"); host.className = "scrim cfgm"; host.hidden = true;
    host.innerHTML = `<section id="p-cfg" role="dialog" tabindex="-1"><div class="ceh"></div><div class="cec"><div class="cet"><pre class="cel" dir="ltr"></pre>`
      + `<textarea dir="ltr" wrap="off" spellcheck="false" autocomplete="off" autocapitalize="off" autocorrect="off"></textarea>`
      + `<div class="cem pp" role="listbox" hidden></div></div></div><div class="cfo"><div class="cst" role="status"></div><div class="csv"></div></div></section>`;
    document.body.append(host); pane = host.firstElementChild;
    host.addEventListener("mousedown", e => { if (e.target === host) { e.preventDefault(); close(); } });
    host.addEventListener("keydown", e => { if (e.key !== "Escape") e.stopPropagation(); });     // the page's own keys rest
    // before the chat's own Escape: the dialog is on top of it
    document.addEventListener("keydown", e => {
      if (e.key !== "Escape" || !shown || asking || names.length || e.isComposing || e.target.closest?.("#chat .pk")) return;
      e.preventDefault(); e.stopPropagation(); close();
    }, true);
    pane.addEventListener("click", e => {
      const b = e.target.closest("[data-a]");
      if (!b || b.getAttribute("aria-disabled") === "true") return;
      if (e.detail > 1 && ["mine", "theirs"].includes(b.dataset.a)) return;
      ACTIONS[b.dataset.a](b);
    });
    const ta = $("textarea");
    ta.addEventListener("input", typed); ta.addEventListener("keydown", keydown); ta.addEventListener("beforeinput", beforeInput);
    ta.addEventListener("compositionend", () => { draft = cfgDraft(ta.value); changed(cfgOut(ta.value, ta.selectionStart)); });
    ta.addEventListener("copy", copy); ta.addEventListener("cut", copy);
    ta.addEventListener("blur", () => { names = []; menu(); });
    document.addEventListener("selectionchange", settle);
    $(".cem").addEventListener("mousedown", e => { e.preventDefault(); const k = e.target.closest("[data-k]"); if (k) take(k.dataset.k); });
    phone.addEventListener("change", draw);
    BTI18N.onChange(draw);
    addEventListener("beforeunload", e => { if (dirty()) e.preventDefault(); });
  }
  // the footer's status: [the hexagon's state, the words, the line they are about]
  function status() {
    if (over && !(bad && note)) return ["warn", t("cfg.against")];
    if (note) return [bad ? "bad" : "ok", note];
    if (drawn()) return ["ok", t("cfg.suggests")];
    const p = wrong() ? check.problems[0] : null;
    if (p) return ["bad", p.by_hand ? t("cfg.byHand", { key: p.by_hand }) : p.message, p.line];
    if (moved) return ["warn", t("cfg.moved")];
    if (file.why) return ["idle", t({ "read-only": "cfg.readOnly" }[file.why] || "cfg.remote")];
    if (salty && dirty()) return ["warn", t("cfg.waits")];
    if (dirty()) return [check ? "ok" : "busy", t("cfg.unsaved")];
    if (file.restart) return ["warn", t("chat.cfgRestart")];
    return phone.matches ? ["idle", t("cfg.phone")] : null;
  }
  function draw() {
    if (!pane || !shown) return;
    const none = !file || file.why === "no-file", label = cfgEsc(t("cfg.close"));
    const x = `<button type="button" class="ceb" data-a="close" title="${label}" aria-label="${label}"><svg class="ic" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 4l8 8M12 4l-8 8"/></svg></button>`;
    pane.classList.toggle("none", none); pane.setAttribute("aria-label", t("cfg.title"));
    if (none) { put($(".ceh"), `<p class="cew">${cfgEsc(file ? t("cfg.noFile") : note)}</p>${x}`); return; }
    put($(".ceh"), `<span class="cef" title="${cfgEsc(file.file)}">${cfgEsc(file.file.split(/[/\\]/).pop())}</span>${x}`);
    const st = status(), more = st && st[2] !== undefined ? check.problems.length - 1 : 0, line = st && st[2] ? `<b>${cfgEsc(t("cfg.line", { n: st[2] }))}</b> ` : "";
    const words = st && `<svg class="chx ${st[0]}" viewBox="0 0 10 11" aria-hidden="true"><path d="M5 .3l4.5 2.6v5.2L5 10.7.5 8.1V2.9z"/></svg><span class="cwd" title="${cfgEsc(st[1])}">${line}<bdi>${cfgEsc(st[1])}</bdi></span>`
      + (more ? `<span class="cmo">${cfgEsc(t("cfg.more", { n: more }))}</span>` : "");
    put($(".cst"), !st ? "" : st[2] ? `<button type="button" data-a="go" data-n="${st[2]}">${words}</button>` : words);
    const can = drawn() ? !salty.card.p.paste && salty.card.state === "open" : dirty() && !wrong() && !over && !busy;
    put($(".csv"), canEdit() || drawn() ? `<button type="button" class="btn sm" data-a="save"${can ? "" : ' aria-disabled="true"'}>${cfgEsc(t("cfg.save"))}</button>` : "");
    rows = over ? over.rows : cfgDiff(file.text, drawn() ? salty.text : draft);
    paint();
    const ta = $("textarea"), field = cfgField(rows), focused = document.activeElement === ta, at = place();
    ta.hidden = !editing(); ta.setAttribute("aria-label", file.file);
    if (editing()) {
      if (ta.value !== field) { ta.value = field; if (focused && at !== null) caret(Math.min(at, draft.length)); }
    } else { names = []; $(".cem").hidden = true; if (focused) pane.focus({ preventScroll: true }); }
  }
  function paint() {
    const probs = !drawn() && !over && check ? check.problems : [];
    pane.style.setProperty("--gw", `calc(${String(rows.length).length + 5}ch)`);
    put($(".cel"), cfgLines(rows, { bad: new Set(probs.map(p => p.line)), done, pick: [["mine", t("cfg.mine")], ["theirs", t("cfg.theirs")]] }));
  }

  /* ---- the dialog: over the console, and beside the chat where the window has room for both ---- */
  const page = () => document.querySelectorAll("#top, main, .tail");
  // from the top bar, or with `m` from Apply on a card: its lines are shown, and on an unsaved edit its change is put on that
  function open(m) {
    if (m && dirty()) { if (over || busy) return; adding = m; want = salty = null; seen.add(m); merge().then(() => reveal(".cl.pick, .cl.ad, .cl.rm")); return; }
    if (!shown) from = m || null;
    if (m) { want = m; seen.delete(m); if (!salty || salty.m !== m) salty = null; }
    else if (!shown) { want = null; salty = null; if (BTChat.card()) seen.add(BTChat.card()); }
    if (shown) { cards().then(() => reveal(".cl.ad, .cl.rm")); return; }
    if (!pane) build();
    reopen = innerWidth < 1100 && BTChat.isOpen();
    if (reopen) BTChat.toggle();
    shown = true; host.hidden = false;
    document.body.classList.add("cfg-on"); page().forEach(el => { el.inert = true; });
    draw(); pane.focus({ preventScroll: true });
    read().then(cards);
    timer = setInterval(async () => {                       // a slow look at the file finds edits made elsewhere
      if (document.hidden || busy || over || moved) return;
      const was = file && file.revision;
      await read();
      if (salty && file && file.revision !== was) preview();
    }, 4000);
  }
  // an unsaved edit is asked about first
  async function close() {
    if (busy || asking) return;
    if (dirty()) {
      asking = true;
      const go = await BTViews.console.confirm({ title: "cfg.leave", yes: "cfg.discard", no: "cfg.edit" });
      asking = false;
      if (!go) return;
    }
    if (salty) seen.add(salty.m);
    if (dirty()) { draft = file.text; file.revision = null; }
    moved = false; over = check = salty = want = adding = carried = null; picks = []; past = []; ahead = []; done = new Set(); say("");
    clearInterval(timer); clearTimeout(checking);
    validating = merging = null; shown = false; host.hidden = true;
    document.body.classList.remove("cfg-on"); page().forEach(el => { el.inert = false; });
    if (reopen) BTChat.toggle(); else if (from) BTChat.focus(from); else document.querySelector('#top [data-k="config"]')?.focus();
  }
  return { cards, open };
})();
