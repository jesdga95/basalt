"use strict";
const assert = require("node:assert/strict");
const { CFG_OLD, cfgPaint, cfgDiff, cfgLines, cfgAdded, cfgField, cfgIn, cfgOut, cfgDraft, cfgHolds, cfgKeyAt } = require("../web/config.js");

// every line keeps its letters: the field lies over them
const plain = h => h.replace(/<[^>]+>/g, "").replace(/&quot;/g, '"').replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&#39;/g, "'").replace(/&amp;/g, "&");
for (const line of ['  "kv": "int8", // "a": 1 <b>', '"open', 'true, -1.5e3 tfn / x', '"a\\"b": [0, 1],', "\t}", "é // ü", "gpu0 'x' &amp;"]) assert.equal(plain(cfgPaint(line)), line);
assert.equal(cfgPaint('"kv": 1 // x'), '<b class="jk">&quot;kv&quot;</b>: <b class="jn">1</b> <b class="jc">// x</b>');
assert.match(cfgPaint('"http://x"'), /^<b class="js">/, "slashes in a text are no comment");
assert.ok(!cfgPaint('"<img>"').includes("<img"));

// numbers follow the new file; an old line has none
const rows = [[" ", "{"], ["-", "a"], ["+", "b"], ["+", "c"], [" ", "}"]];
assert.deepEqual([...cfgLines(rows).matchAll(/<i>(.*?)<\/i>/g)].map(m => m[1]), ["1  ", "-", "2 +", "3 +", "4  "]);
assert.deepEqual([...cfgAdded(rows)], [2, 3]);
assert.match(cfgLines([["-", "a"], ["+", "b"], ["?", "0"], ["-", "c"], ["?", "1"]], { pick: [["mine", "M"], ["theirs", "T"]] }), /data-a="mine">M<.*data-a="theirs">T<\/button><\/span><\/div><div class="cl rm">/);
assert.ok(!cfgLines([["?", "1"]], { pick: [["mine", "M"]] }), "one place is asked about at a time");
assert.match(cfgLines([[" ", "a"], ["+", "b"]], { bad: new Set([2]), done: new Set([1]) }), /class="cl ad done".*class="cl ad bad"/);

// the lines of a change: a comma that comes with the line below is none
assert.deepEqual(cfgDiff("a\nb\nc", "a\nx\nc"), [[" ", "a"], ["-", "b"], ["+", "x"], [" ", "c"]]);
assert.deepEqual(cfgDiff("{\n1 // n\n}", "{\n1, // n\n2\n}"), [[" ", "{"], [" ", "1, // n"], ["+", "2"], [" ", "}"]]);
assert.deepEqual(cfgDiff("a", "a,"), [["-", "a"], ["+", "a,"]]);
assert.deepEqual(cfgDiff("a\nb", "a\nb"), [[" ", "a"], [" ", "b"]]);

// an entry that goes or comes is drawn from its own opening line
const entry = x => `  {\n    "m": ${x}\n  }`, list = (...xs) => `[\n${xs.map(entry).join(",\n")}\n]`;
for (const [old, now, op] of [[list(1, 2, 3), list(1, 3), "-"], [list(1, 3), list(1, 2, 3), "+"], [list(1, 2), list(1), "-"], [list(1), list(1, 2), "+"]]) {
  const r = cfgDiff(old, now), run = r.filter(x => x[0] !== " ");
  assert.deepEqual(run.map(x => x[0] + x[1].replace(",", "")), [`${op}  {`, `${op}    "m": 2`, `${op}  }`]);
  assert.equal(r.filter(x => x[0] !== "-").map(x => x[1]).join("\n"), now);
}

// the field holds a mark for each old line; places in it and in the draft lead to each other
for (const [old, now] of [["a\nbb\nc", "a\nxyz\nc"], ["a\nb\nc", "c"], ["a\nb", "a"], ["", "x\n"], ["q\nw", ""]]) {
  const r = cfgDiff(old, now), field = cfgField(r);
  assert.equal(cfgDraft(field), now);
  for (let i = 0; i <= now.length; i++) assert.equal(cfgOut(field, cfgIn(r, i)), i, JSON.stringify([old, now, i]));
}
assert.equal(cfgDraft(`a\n${CFG_OLD}typed\nb`), "a\ntyped\nb");
assert.equal(cfgOut(`a\n${CFG_OLD}\nb`, 3), 2, "an old line stands for the start of the next");

// Salty's change put on an edit is in the saved text, or is not any more
{
  const mine = '{\n"a": 1,\n"b": 2\n}', both = '{\n"a": 1,\n"b": 3,\n"kv": 4\n}', r = cfgDiff(mine, both);
  assert.ok(cfgHolds(r, both, both) && cfgHolds(r, both, '{\n"a": 9,\n"kv": 4,\n"b": 3\n}'));
  for (const text of [mine, both.replace('"kv": 4', '"kv": 5'), both.replace("3", "2")]) assert.ok(!cfgHolds(r, both, text), text);
}

// which block a key is typed in
const at = s => cfgKeyAt(s.replace("|", ""), s.indexOf("|"));
assert.deepEqual(at('{ "server": {\n  "po|"'), { block: "server", word: "po" });
assert.deepEqual(at('{ "models": [ { "model": "a{" }, // {\n { "gpu|'), { block: "entry", word: "gpu" });
assert.deepEqual(at('{ "server": { "port": 1 }, "engine": {\n "kv": 1, "max|'), { block: "engine", word: "max" });
assert.equal(at('{ "engine": { "kv": "in|'), null); assert.equal(at('{ "ser|'), null);

// Drive the dialog with a local copy of the file. Its old lines belong to the display only.
(async () => {
  const vm = require("node:vm"), fs = require("node:fs");
  const el = () => ({
    style: { setProperty() {} }, classList: { toggle() {}, add() {}, remove() {} },
    addEventListener(k, fn) { this[k] = fn; }, setAttribute() {}, focus() { document.activeElement = this; },
    setSelectionRange(a, b) { this.selectionStart = a; this.selectionEnd = b; },
  });
  const field = el(), nodes = { textarea: field, ".cem": el(), ".cec": el(), ".cel": el(), ".ceh": el(), ".csv": el(), ".cst": el() };
  const pane = { ...el(), querySelector: s => nodes[s] }, host = { ...el(), firstElementChild: pane }, main = {};
  const document = { ...el(), body: { ...el(), append() {} }, createElement: () => host, querySelectorAll: () => [main], querySelector: () => null };
  const original = '{\n  "engine": {\n    "kv": "fp16"\n  }\n}', edit = original.replace("fp16", "int8");
  const file = { file: "/models/config.json", text: original, revision: "v1", why: "", keys: { engine: ["kv", "kv_cache"] } };
  const calls = [], applied = [];
  let problems = [], discard = false, card = null;
  const ctx = { document, innerWidth: 1200, addEventListener() {}, setTimeout() {}, clearTimeout() {}, setInterval() {}, clearInterval() {},
    matchMedia: () => ({ matches: false, addEventListener() {} }), BTI18N: { t: k => k, onChange() {} },
    BTViews: { console: { confirm: () => discard } },
    BTChat: { auth: () => ({}), card: () => card, change: p => ({ changes: p.changes }), apply: m => applied.push(m) },
    fetch: async (url, opts) => {
      const body = JSON.parse(opts.body);
      calls.push([url, body]);
      if (url === "api/config/save") { file.text = body.text; file.revision = "v2"; }
      const result = url === "api/config/check" ? { revision: file.revision, problems, text: body.target ? original : body.text } : { ...file };
      return { ok: true, json: async () => result };
    },
  };
  vm.runInNewContext(fs.readFileSync(require.resolve("../web/config.js"), "utf8") + "\nglobalThis.BTConfig = BTConfig;", ctx);
  const settle = () => new Promise(resolve => setImmediate(resolve));
  const key = (key, extra) => field.keydown({ key, target: field, preventDefault() {}, ...extra });
  const type = (value, at = value.length) => {
    field.focus(); field.value = value; field.setSelectionRange(at, at); field.input({});
  };
  const click = (a, n, detail = 1) => pane.click({ detail, target: { closest: () => ({ dataset: { a, n }, getAttribute: () => null }) } });
  ctx.BTConfig.open(); await settle();
  assert.deepEqual(calls, [["api/config/read", { revision: null }]]);
  assert.ok(main.inert && !field.hidden && !host.hidden);
  assert.equal(field.value, original);

  // Completing a key in place keeps its colon and value. Undo and redo step through just that change.
  const partial = original.replace('"kv"', '"k"');
  type(partial, partial.indexOf('"k"') + 2);
  assert.ok(!nodes[".cem"].hidden);
  key("ArrowDown"); key("Tab");
  assert.equal(cfgDraft(field.value), original.replace('"kv"', '"kv_cache"'));
  key("z", { ctrlKey: true }); assert.equal(cfgDraft(field.value), partial);
  key("y", { ctrlKey: true }); assert.equal(cfgDraft(field.value), original.replace('"kv"', '"kv_cache"'));

  type(edit);
  assert.ok(field.value.includes(CFG_OLD));
  field.setSelectionRange(0, field.value.length);
  const copied = [];
  field.copy({ target: field, type: "copy", preventDefault() {}, clipboardData: { setData: (...args) => copied.push(args) } });
  assert.deepEqual(copied, [["text/plain", edit]]);
  click("close"); await settle();
  assert.ok(!host.hidden && main.inert, "keep editing after cancelling discard");

  problems = [{ message: "Check the cache type", line: 3 }];
  await key("s", { ctrlKey: true });
  assert.deepEqual(calls.at(-1), ["api/config/check", { text: edit }]);
  assert.match(nodes[".csv"].innerHTML, /aria-disabled="true"/);
  click("go", 3);
  assert.equal(field.value.slice(field.selectionStart, field.selectionEnd), '    "kv": "int8"');
  problems = [];
  await key("s", { ctrlKey: true });
  assert.deepEqual(calls.slice(1), [
    ["api/config/check", { text: edit }], ["api/config/check", { text: edit }],
    ["api/config/save", { text: edit, revision: "v1" }], ["api/config/read", { revision: null }],
  ]);
  assert.equal(field.value, edit);
  assert.match(nodes[".cst"].innerHTML, /cfg.saved/);

  // The server returns a preview for a chat change. Save is delegated to the card.
  card = { card: { state: "open", p: { target: "engine", changes: { kv: "fp16" } } } };
  await ctx.BTConfig.cards();
  assert.deepEqual(calls.at(-1), ["api/config/check", { target: "engine", changes: { kv: "fp16" } }]);
  assert.ok(field.hidden && nodes[".cel"].innerHTML.includes("fp16"));
  click("save"); assert.deepEqual(applied, [card]);
  click("close"); assert.ok(host.hidden && !main.inert);
  card = null;
  ctx.BTConfig.open(); await settle();
  type(original); discard = true; click("close"); await settle();
  assert.ok(host.hidden && !main.inert);
  assert.equal(calls.filter(([url]) => url === "api/config/save").length, 1, "discard leaves the file alone");
  ctx.BTConfig.open(); await settle();
  type(original);
  file.revision = "v3";
  const fetch = ctx.fetch, choices = [];
  let reply, pauseCard = false, merged = null;
  const requests = [];
  ctx.fetch = async (url, opts) => {
    if (url !== "api/config/merge") return fetch(url, opts);
    const body = JSON.parse(opts.body), { picks } = body;
    requests.push(body);
    choices.push(picks);
    if (picks.length || pauseCard) await new Promise(resolve => { reply = resolve; });
    if (merged) return { ok: true, json: async () => ({ revision: file.revision, base: file.text, text: merged }) };
    return { ok: true, json: async () => ({ revision: file.revision, rows: [["?", "0"], ["?", "1"]] }) };
  };
  await key("s", { ctrlKey: true });
  click("mine"); click("mine");
  assert.deepEqual(choices, [[], ["mine"]], "a double click answers only the visible decision");
  reply(Promise.reject(new Error("offline"))); await settle();
  assert.match(nodes[".cst"].innerHTML, /offline/);
  click("theirs");
  assert.deepEqual(choices.at(-1), ["file"], "a failed submission consumes no decision");
  reply(); await settle();
  assert.match(nodes[".cst"].innerHTML, /cfg.against/);
  click("theirs", undefined, 2);
  assert.equal(choices.length, 3, "a fast reply cannot turn a double click into two picks");
  click("mine");
  assert.deepEqual(choices.at(-1), ["file", "mine"]);
  click("close"); await settle();
  ctx.BTConfig.open(); await settle();
  type(original);
  reply(); await settle();
  assert.ok(!field.hidden, "late merge cannot reopen a discarded conflict");

  const suggestion = applied[0];
  pauseCard = true;
  ctx.BTConfig.open(suggestion);
  type(original + "\n");
  pauseCard = false;
  reply(); await settle();
  file.revision = "v4";
  await key("s", { ctrlKey: true });
  assert.equal(requests.at(-1).target, undefined, "editing abandons the card before the next disk merge");
  click("theirs"); reply(); await settle();
  click("mine");
  file.revision = "v5";
  reply(); await settle();
  assert.deepEqual(choices.slice(-2), [["file", "mine"], []], "a new revision resets previous choices");

  click("close"); await settle();
  ctx.BTConfig.open(); await settle();
  type(original);
  ctx.BTConfig.open(suggestion); await settle();
  click("theirs");
  reply(Promise.reject(new Error("offline"))); await settle();
  click("mine");
  assert.deepEqual(requests.at(-1), { base: edit, text: original, picks: ["mine"], ...suggestion.card.p });
  merged = original;
  reply(); await settle();
  ctx.BTChat.applied = m => applied.push(m);
  await key("s", { ctrlKey: true });
  assert.equal(file.text, original);
  assert.equal(applied.length, 1, "keeping my draft does not apply the card");

  merged = null;
  type(edit);
  pauseCard = true;
  ctx.BTConfig.open(suggestion);
  await key("s", { ctrlKey: true });
  assert.equal(file.text, edit);
  reply(); await settle();
  assert.ok(!field.hidden, "a late card conflict cannot replace the saved draft");
  assert.equal(field.value, edit);

  // The validation for Save belongs to the draft that requested it, even if its text is entered again.
  const priorFetch = ctx.fetch;
  let resumeCheck;
  ctx.fetch = async (url, opts) => {
    const response = await priorFetch(url, opts);
    if (url === "api/config/check") await new Promise(resolve => { resumeCheck = resolve; });
    return response;
  };
  type(original);
  const oldSave = key("s", { ctrlKey: true }); await settle();
  click("close"); await settle();
  ctx.BTConfig.open(); await settle();
  type(original);
  resumeCheck(); await oldSave; await settle();
  assert.equal(file.text, edit, "a discarded Save cannot write the next draft");
  console.log("ok");
})().catch(e => { console.error(e); process.exit(1); });
