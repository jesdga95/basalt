"use strict";
(async () => {
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const { chatRender, chatSplit, chatFrames, chatSnapshotInput, chatSnapshot, chatMessages, chatTokens,
  chatTools, chatToolDeltas, chatCalls, chatRun, chatLiveState, chatSearchText, chatToolArgs, chatClip, SALTY_PROMPT, SALTY_TOOLS, SALTY_MAX_ROUNDS, SALTY_LAST_ROUND } = require("../web/chat.js");

const tight = s => s.replace(/>\s+</g, "><");
const h = tight(chatRender("hi <img src=x onerror=1> `a<b`\n\n- one\n- two\n\n1. x\n\n```js\nif (a<b) { \"q\" }\n```"));
assert.ok(!/<img/.test(h) && h.includes("&lt;img"));
assert.ok(h.includes("<code>a&lt;b</code>"));
assert.ok(h.includes("<ul><li>one</li><li>two</li></ul>") && h.includes("<ol><li>x</li></ol>"));
assert.ok(h.includes("<pre><code>if (a&lt;b) { &quot;q&quot; }</code></pre>") && h.includes("data-copy"));
assert.ok(!/<script/.test(chatRender("```\n<script>x</script>")), "an unclosed fence is escaped too");
assert.ok(chatRender("```\nopen").includes("<pre>"));
assert.deepEqual(chatSplit({ content: "<think>a</think>b" }), { think: "a", body: "b", closed: true });
assert.equal(chatSplit({ content: "<think>par" }).closed, false);
assert.equal(chatSplit({ reasoning: "r", content: "" }).closed, false);
const got = []; const feed = chatFrames(d => got.push(d));
feed('data: {"a":1}\n\ndata: {"b"'); feed(':2}\n\ndata: [DONE]\n\n');
assert.deepEqual(got, [{ a: 1 }, { b: 2 }, null]);
const r = s => tight(chatRender(s));
assert.ok(r("a **bold** b").includes("<strong>bold</strong>"));
assert.ok(r("*it* and _it2_ and snake_case_name and 2*3*4").includes("<em>it</em>") && r("_it2_").includes("<em>it2</em>"));
assert.ok(!r("snake_case_name").includes("<em>") && !r("2 * 3 * 4").includes("<em>"));
assert.ok(r("# T\n## U\n### V").split('<p class="hd"><strong>').length === 4 && r("#### four").includes("hd"), "every heading level is one bold line");
const tb = r("| a | b |\n|---|---|\n| 1 | <b>2</b> |");
assert.ok(tb.includes('<div class="tw"><table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td>&lt;b&gt;2&lt;/b&gt;</td></tr></tbody></table></div>'), "tables render, HTML in cells is text");
assert.ok(!/<script|<img/.test(r("<script>x</script>\n\n![a](https://x.io/i.png)")), "raw HTML and images stay text");
assert.ok(r("# <b>x</b>").includes("&lt;b&gt;"));
const lk = r("see [docs](https://a.io/x_y_z?q=1&r=2) now");
assert.ok(lk.includes('<a href="https://a.io/x_y_z?q=1&amp;r=2" target="_blank" rel="noopener noreferrer">docs</a>') && !lk.includes("<em>"));
for (const bad of ["[x](javascript:alert(1))", "[x](data:text/html,1)", "[x](//evil.io)", "[x](HTTP-no)"]) assert.ok(!r(bad).includes("<a "), bad);
assert.ok(!r('[x](https://a.io/"onmouseover="1)').includes('onmouseover="1'), "quotes are escaped");
const cd = r("`**x** [a](https://b.io) _y_`\n```\n**z**\n```");
assert.ok(cd.includes("<code>**x** [a](https://b.io) _y_</code>") && cd.includes("<code>**z**</code>") && !cd.includes("<strong>") && !cd.includes("<a "));
assert.ok(r("- **b** item").includes("<li><strong>b</strong> item</li>"));

/* ---- Salty: the system prompt, the tools and the loop ---- */
const root = path.join(__dirname, "..", "..");
assert.ok(!fs.existsSync(path.join(root, "serve", "web", "chat-primer.md")), "the static primer is gone");
assert.ok(SALTY_PROMPT.length <= 1500 && /^You are Salty/.test(SALTY_PROMPT) && !/short for|Basalty/i.test(SALTY_PROMPT), `prompt is ${SALTY_PROMPT.length} chars`);
assert.deepEqual(SALTY_TOOLS.map(t => t.function.name), ["live_state", "search_docs", "read_doc"]);
assert.ok(SALTY_TOOLS.every(t => t.type === "function" && t.function.parameters.type === "object"));
assert.deepEqual(SALTY_TOOLS[2].function.parameters.required, ["path"]);
const conv = [{ role: "user", content: "hi", extra: 1 }, { role: "assistant", content: "yo", reasoning: "r" }, { role: "user", content: "q" }];
const call = (id, name, args) => ({ id, type: "function", function: { name, arguments: JSON.stringify(args) } });
const withTools = [{ role: "user", content: "speed?" },
  { role: "assistant", content: "", tool_calls: [call("c1", "live_state", {}), call("c2", "read_doc", { path: "running.md" })], stats: { tokens: 3 } },
  { role: "tool", tool_call_id: "c1", content: "state" }, { role: "tool", tool_call_id: "c2", content: "doc" },
  { role: "assistant", content: "It is fast." }, { role: "user", content: "and kv?" }];
// off: no tools field, no system message, user and assistant text only
assert.equal(chatTools(false), undefined);
const off = chatMessages(conv, false);
assert.deepEqual(off, [{ role: "user", content: "hi" }, { role: "assistant", content: "yo" }, { role: "user", content: "q" }]);
const offTools = chatMessages(withTools, false);
assert.deepEqual(offTools.map(m => m.role), ["user", "assistant", "user"], "tool turns are stripped when Salty is off");
assert.ok(offTools.every(m => !m.tool_calls && !m.tool_call_id) && offTools[1].content === "It is fast.");
// on: the tools, and exactly one system message, first
assert.equal(chatTools(true), SALTY_TOOLS);
const on = chatMessages(withTools, true);
assert.equal(on.filter(m => m.role === "system").length, 1);
assert.deepEqual(on[0], { role: "system", content: SALTY_PROMPT });
assert.deepEqual(on.slice(1).map(m => m.role), ["user", "assistant", "tool", "tool", "assistant", "user"]);
assert.deepEqual(on[2].tool_calls.map(c => c.id), ["c1", "c2"]);
assert.deepEqual(on[3], { role: "tool", tool_call_id: "c1", content: "state" });
assert.ok(!("stats" in on[2]) && on[2].content === "");
// a round that lost a result is sent as text, never as an orphan
const half = chatMessages(withTools.slice(0, 3).concat({ role: "user", content: "next" }), true);
assert.deepEqual(half.map(m => m.role), ["system", "user", "user"]);
assert.deepEqual(chatMessages([{ role: "tool", tool_call_id: "x", content: "o" }, { role: "assistant", content: "a" }], true).map(m => m.role), ["system", "assistant"]);
assert.equal(chatTokens("abcdefgh"), 2);
assert.equal(chatClip("x".repeat(30), 10), "x".repeat(10) + "...");

// streamed tool_calls arrive by index in fragments
const acc = [];
chatToolDeltas(acc, [{ index: 0, id: "a", type: "function", function: { name: "read_doc", arguments: "" } }]);
chatToolDeltas(acc, [{ index: 0, function: { arguments: '{"path":"run' } }, { index: 1, id: "b", function: { name: "live_state", arguments: "" } }]);
chatToolDeltas(acc, [{ index: 0, function: { arguments: 'ning.md"}' } }, { index: 1, function: { arguments: "{}" } }]);
const calls = chatCalls(acc);
assert.deepEqual(calls.map(c => [c.id, c.function.name, c.function.arguments]), [["a", "read_doc", '{"path":"running.md"}'], ["b", "live_state", "{}"]]);
assert.deepEqual(chatToolArgs(calls[0]), { path: "running.md" });
assert.equal(chatToolArgs({ function: { arguments: "{bad" } }), null);
assert.equal(chatCalls([{ function: { name: "n", arguments: "" } }])[0].id, "call_0", "a call without an id gets one");

// the loop
const run = async (script, opts = {}) => {
  const msgs = [{ role: "user", content: "q" }], sent = [], ran = [], lasts = [];
  const out = await chatRun({ msgs, on: opts.on !== false, capText: "CAP", max: opts.max,
    stream: async (m, messages, last) => { sent.push(messages); lasts.push(!!last); const r = script(sent.length - 1, m); if (r.throw) throw r.throw; m.content += r.text || ""; return r; },
    exec: async c => { ran.push(c.function.name); if (opts.abortIn) throw Object.assign(new Error("x"), { name: "AbortError" }); return `result of ${c.function.name}`; } });
  return { out, msgs, sent, ran, lasts };
};
let lp = await run(i => i === 0 ? { finish: "tool_calls", calls: [call("c1", "live_state", {}), call("c2", "search_docs", { query: "peer" })] } : { finish: "stop", text: "done" });
assert.equal(lp.out, "done");
assert.deepEqual(lp.msgs.map(m => m.role), ["user", "assistant", "tool", "tool", "assistant"]);
assert.deepEqual(lp.msgs.slice(2, 4).map(m => [m.tool_call_id, m.content]), [["c1", "result of live_state"], ["c2", "result of search_docs"]]);
assert.deepEqual(lp.sent[1].map(m => m.role), ["system", "user", "assistant", "tool", "tool"], "round two carries the call and its results");
assert.equal(lp.msgs[4].content, "done");
// the cap: six rounds of tools are run, the seventh request that asks for more stops
lp = await run(i => ({ finish: "tool_calls", calls: [call(`c${i}`, "live_state", {})] }));
assert.equal(lp.out, "capped");
assert.equal(lp.ran.length, SALTY_MAX_ROUNDS);
assert.equal(lp.sent.length, SALTY_MAX_ROUNDS + 1);
// the request after the last tool round offers no tools and tells the model so; it then answers
assert.equal(lp.lasts[SALTY_MAX_ROUNDS], true, "the final request is marked as offering no tools");
assert.ok(lp.lasts.slice(0, SALTY_MAX_ROUNDS).every(x => !x), "earlier requests offer tools");
assert.equal(lp.sent[SALTY_MAX_ROUNDS].at(-1).content, SALTY_LAST_ROUND, "the final request ends with the budget note");
assert.equal(lp.msgs[lp.msgs.length - 1].error, "CAP");
assert.ok(!lp.msgs[lp.msgs.length - 1].tool_calls, "the refused round is not kept as a call");
lp = await run(i => i < SALTY_MAX_ROUNDS ? { finish: "tool_calls", calls: [call(`c${i}`, "live_state", {})] } : { finish: "stop", text: "answer" });
assert.equal(lp.out, "done", "after the budget note the model answers");
assert.equal(lp.msgs.at(-1).content, "answer");
// Salty off never loops, even if a model emits calls
lp = await run(() => ({ finish: "tool_calls", calls: [call("z", "live_state", {})], text: "t" }), { on: false });
assert.equal(lp.out, "done"); assert.equal(lp.ran.length, 0); assert.ok(lp.sent[0].every(m => m.role !== "system"));
// stop aborts the whole loop: in a stream, and while tools run (the rest get a result so the history stays valid)
lp = await run(() => ({ throw: Object.assign(new Error("a"), { name: "AbortError" }) }));
assert.equal(lp.out, "stopped"); assert.equal(lp.msgs[1].stopped, true); assert.equal(lp.sent.length, 1);
lp = await run(() => ({ finish: "tool_calls", calls: [call("c1", "live_state", {}), call("c2", "read_doc", {})] }), { abortIn: true });
assert.equal(lp.out, "stopped"); assert.equal(lp.sent.length, 1); assert.equal(lp.msgs[1].stopped, true);
assert.deepEqual(lp.msgs.slice(2).map(m => [m.tool_call_id, m.content]), [["c1", "Stopped."], ["c2", "Stopped."]]);
lp = await run(() => ({ throw: new Error("boom") }));
assert.equal(lp.msgs[1].error, "boom");

// the tool results as text
assert.equal(chatSearchText({ results: [{ path: "a.md", heading: "H", snippet: "s" }] }), "a.md#H\ns");
assert.match(chatSearchText({ results: [] }), /No matching/);
assert.match(chatLiveState("Live server state", { entry: { kv: "fp8" } }), /Live server state\n\nConfig entry of the loaded model:\n\{\n  "kv": "fp8"/);
assert.match(chatLiveState("S", { error: "no model is loaded" }), /not available \(no model is loaded\)/);

const BAD = /undefined|null|NaN|Infinity|\[object/;
const state = { engine: { model: "qwen4", version: "0.7.2", commit: "abc1234", quant: "NVFP4", max_context: 8192, cards: "x/1/-/2/-;y/1/-/2/-" },
  live: { state: "idle", slots: { total: 2, active: 1 }, tok_s: null },
  slots: [{ is_processing: true }, { is_processing: false }],
  hardware: { gpus: [{ mem_used: 10 * 1073741824, mem_total: 32 * 1073741824 }, { mem_used: 1073741824, mem_total: 16 * 1073741824 }] },
  hardware_static: { gpus: [{ name: "NVIDIA GeForce RTX 5090" }, { name: "NVIDIA GeForce RTX 5060 Ti" }] },
  requests: [{ prompt_tokens: 2000, reused: 500, prompt_ms: 1000, decode_tok_s: 143.2, hit_rate: 0.8, pcie_share: 0.25 }],
  best: { decode: { tok_s: 160.5 }, prefill: { tok_s: 4100 } } };
const bench = JSON.stringify({ model: "qwen4", rows: { conv: { tps: 150.2 }, struct: { tps: 170.4 }, prose: { tps: 140 }, prefill: { tps: 4000 } }, at: 1 });
const full = chatSnapshot(chatSnapshotInput(state, bench, "12:00:00"));
for (const want of ["Live server state (as of 12:00:00)", "v0.7.2, commit abc1234", "qwen4 (NVFP4)", "RTX 5090 (10.0 of 32.0 GiB VRAM used)", "RTX 5060 Ti",
  "context 8192 tokens, 2 slots (1 busy)", "Decode: recent 143.2 tok/s, best 160.5 tok/s", "Prefill: recent 1500 tok/s, best 4100 tok/s",
  "Last prompt: 2000 tokens, 25% cached", "VRAM 60%, peer card 25%, CPU/RAM 15%", "Last Bench (thinking off, qwen4): conv 150.2 tok/s, struct 170.4 tok/s, prose 140.0 tok/s, prefill 4000 tok/s"])
  assert.ok(full.includes(want), `${want}\n---\n${full}`);
assert.ok(!BAD.test(full), full);
for (const empty of [null, undefined, {}, { engine: {} }, { engine: { model: "m", version: null, commit: "unknown", max_context: NaN }, live: { slots: {} }, hardware: { gpus: [{}] },
    requests: [{ prompt_tokens: 0 }, null].slice(0, 1), best: { decode: { tok_s: NaN } } }]) {
  const txt = chatSnapshot(chatSnapshotInput(empty, "{not json", "12:00"));
  assert.ok(txt.startsWith("Live server state") && !BAD.test(txt) && !/: -|\bnull\b/.test(txt), txt);
}
assert.ok(!chatSnapshotInput(state, "{not json", "t").bench && !chatSnapshotInput(state, null, "t").bench);
assert.equal(chatSnapshot({}), "Live server state");
assert.ok(!BAD.test(chatSnapshot({ model: undefined, gpus: [{ name: undefined, usedMib: NaN }], tiers: { vram: NaN, peer: null }, lastPrompt: {}, bench: { rows: { conv: null } } })));

console.log("ok");
})().catch(e => { console.error(e); process.exit(1); });
