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
console.log("ok");
