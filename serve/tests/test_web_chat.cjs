"use strict";
(async () => {
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path");
const { chatEsc, chatRender, chatSplit, chatFrames, chatSnapshotInput, chatSnapshot, chatMessages, chatTokens,
  chatTools, chatToolDeltas, chatCalls, chatRun, chatLiveState, chatProposalText, chatCard, chatSearchText, chatToolArgs, chatClip, SALTY_PROMPT, SALTY_TOOLS, SALTY_MAX_ROUNDS, SALTY_LAST_ROUND } = require("../web/chat.js");

assert.equal(chatEsc('A & B < C'), "A &amp; B &lt; C");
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
assert.deepEqual(SALTY_TOOLS.map(t => t.function.name), ["live_state", "search_docs", "read_doc", "suggest_config"]);
assert.ok(SALTY_TOOLS.every(t => t.type === "function" && t.function.parameters.type === "object"));
assert.deepEqual(SALTY_TOOLS[2].function.parameters.required, ["path"]);
const conv = [{ role: "user", content: "hi", extra: 1 }, { role: "assistant", content: "yo", reasoning: "r" }, { role: "user", content: "q" }];
const call = (id, name, args) => ({ id, type: "function", function: { name, arguments: JSON.stringify(args) } });
const withTools = [{ role: "user", content: "speed?" },
  { role: "assistant", content: "", tool_calls: [call("c1", "live_state", {}), call("c2", "read_doc", { path: "running.md" })], stats: { tokens: 3 } },
  { role: "tool", tool_call_id: "c1", content: "state" }, { role: "tool", tool_call_id: "c2", content: "doc" },
  { role: "assistant", content: "It is fast." }, { role: "user", content: "and kv?" }];
// off: no tools field, no system message; captured reasoning is replayed as reasoning_content, UI fields stay out
assert.equal(chatTools(false), undefined);
const off = chatMessages(conv, false);
assert.deepEqual(off, [{ role: "user", content: "hi" }, { role: "assistant", content: "yo", reasoning_content: "r" }, { role: "user", content: "q" }]);
assert.deepEqual(chatMessages([{ role: "user", content: "hi" }, { role: "assistant", content: "yo", reasoning: "" }], false),
  [{ role: "user", content: "hi" }, { role: "assistant", content: "yo" }], "empty reasoning is omitted");
const offTools = chatMessages(withTools, false);
assert.deepEqual(offTools.map(m => m.role), ["user", "assistant", "user"], "tool turns are stripped when Salty is off");
assert.ok(offTools.every(m => !m.tool_calls && !m.tool_call_id) && offTools[1].content === "It is fast.");
// a stripped tool-only turn with reasoning must not turn into a dangling empty-content message
assert.deepEqual(chatMessages([
  { role: "user", content: "q" },
  { role: "assistant", content: "", reasoning: "check state", tool_calls: [call("c1", "live_state", {})] },
  { role: "tool", tool_call_id: "c1", content: "ok" },
  { role: "assistant", content: "done", reasoning: "summarize" },
], false), [
  { role: "user", content: "q" },
  { role: "assistant", content: "done", reasoning_content: "summarize" },
]);
// on: the tools, and exactly one system message, first; tool rounds keep their reasoning_content too
assert.equal(chatTools(true), SALTY_TOOLS);
const on = chatMessages(withTools, true);
assert.equal(on.filter(m => m.role === "system").length, 1);
assert.deepEqual(on[0], { role: "system", content: SALTY_PROMPT });
assert.deepEqual(on.slice(1).map(m => m.role), ["user", "assistant", "tool", "tool", "assistant", "user"]);
assert.deepEqual(on[2].tool_calls.map(c => c.id), ["c1", "c2"]);
assert.deepEqual(on[3], { role: "tool", tool_call_id: "c1", content: "state" });
assert.ok(!("stats" in on[2]) && !("reasoning_content" in on[2]) && on[2].content === "");
const onThink = chatMessages([
  { role: "user", content: "speed?" },
  { role: "assistant", content: "", reasoning: "inspect live state", tool_calls: [call("c1", "live_state", {})] },
  { role: "tool", tool_call_id: "c1", content: "state" },
  { role: "assistant", content: "It is fast.", reasoning: "report speed" },
], true);
assert.equal(onThink[2].reasoning_content, "inspect live state");
assert.equal(onThink[4].reasoning_content, "report speed");
// a round that lost a result is sent as text, never as an orphan
const half = chatMessages(withTools.slice(0, 3).concat({ role: "user", content: "next" }), true);
assert.deepEqual(half.map(m => m.role), ["system", "user", "user"]);
assert.deepEqual(chatMessages([{ role: "tool", tool_call_id: "x", content: "o" }, { role: "assistant", content: "a" }], true).map(m => m.role), ["system", "assistant"]);
// Bug 4: multi-round history where round 1 succeeded and round 2 was stopped mid-tool must NOT emit orphaned tool results
{
  const twoRoundPartial = [
    { role: "user", content: "diagnose" },
    { role: "assistant", content: "", tool_calls: [call("c1", "live_state", {})] },
    { role: "tool", tool_call_id: "c1", content: "state" },
    { role: "assistant", content: "", tool_calls: [call("c2", "search_docs", { query: "kv" }), call("c3", "read_doc", { path: "kv.md" })] },
    { role: "tool", tool_call_id: "c2", content: "hits" },
    { role: "user", content: "try again" },
  ];
  const sent = chatMessages(twoRoundPartial, true);
  assert.deepEqual(sent.map(m => m.role), ["system", "user", "assistant", "tool", "user"], "partial round 2 tool result is not orphaned onto round 1");
  assert.equal(sent[3].tool_call_id, "c1");

  const twoRoundPartialWithText = [
    ...twoRoundPartial.slice(0, 3),
    { role: "assistant", content: "Checking docs...", tool_calls: [call("c2", "search_docs", {}), call("c3", "read_doc", {})] },
    { role: "tool", tool_call_id: "c2", content: "hits" },
    { role: "user", content: "next" },
  ];
  const sentText = chatMessages(twoRoundPartialWithText, true);
  assert.deepEqual(sentText.map(m => m.role), ["system", "user", "assistant", "tool", "assistant", "user"]);
  assert.equal(sentText[4].content, "Checking docs...");

  const threeRoundRecovery = [
    ...twoRoundPartial.slice(0, 5),
    { role: "assistant", content: "", tool_calls: [call("c4", "live_state", {})] },
    { role: "tool", tool_call_id: "c4", content: "state2" },
    { role: "assistant", content: "all set" },
  ];
  const sentRec = chatMessages(threeRoundRecovery, true);
  assert.deepEqual(sentRec.map(m => [m.role, m.tool_call_id || null]), [
    ["system", null], ["user", null], ["assistant", null], ["tool", "c1"], ["assistant", null], ["tool", "c4"], ["assistant", null],
  ]);

  // duplicate tool result for the same tool_call_id is dropped
  const dup = [
    { role: "user", content: "q" },
    { role: "assistant", content: "", tool_calls: [call("c1", "live_state", {})] },
    { role: "tool", tool_call_id: "c1", content: "first" },
    { role: "tool", tool_call_id: "c1", content: "dup" },
  ];
  const sentDup = chatMessages(dup, true);
  assert.deepEqual(sentDup.map(m => m.role), ["system", "user", "assistant", "tool"]);
  assert.equal(sentDup[3].content, "first");
}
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
    stream: async (m, messages, last) => { sent.push(messages); lasts.push(!!last); const r = script(sent.length - 1, m); if (r.throw) throw r.throw; m.reasoning += r.reasoning || ""; m.content += r.text || ""; return r; },
    exec: async c => { ran.push(c.function.name); if (opts.abortIn) throw Object.assign(new Error("x"), { name: "AbortError" }); return opts.result || `result of ${c.function.name}`; } });
  return { out, msgs, sent, ran, lasts };
};
let lp = await run(i => i === 0 ? { finish: "tool_calls", reasoning: "check first", calls: [call("c1", "live_state", {}), call("c2", "search_docs", { query: "peer" })] } : { finish: "stop", text: "done" });
assert.equal(lp.out, "done");
assert.deepEqual(lp.msgs.map(m => m.role), ["user", "assistant", "tool", "tool", "assistant"]);
assert.deepEqual(lp.msgs.slice(2, 4).map(m => [m.tool_call_id, m.content]), [["c1", "result of live_state"], ["c2", "result of search_docs"]]);
assert.deepEqual(lp.sent[1].map(m => m.role), ["system", "user", "assistant", "tool", "tool"], "round two carries the call and its results");
assert.equal(lp.sent[1][2].reasoning_content, "check first", "round two replays round one's reasoning_content");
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
assert.match(chatLiveState("Live server state", { config_path: "/c/basalt.json", config: { version: 2, models: [{ model: "m", kv: "fp8" }] }, command_line: ["--config", "/c/basalt.json"] }),
  /^Live server state\n\nConfig file \/c\/basalt.json, as written:\n\{"version":2,"models":\[\{"model":"m","kv":"fp8"\}\]\}\n\nCommand line: --config \/c\/basalt.json$/);
assert.equal(chatLiveState("S", { command_line: ["--model", "/m/a b.gguf", "--kv", "int8"] }), 'S\n\nStarted without a config file.\n\nCommand line: --model "/m/a b.gguf" --kv int8');
assert.match(chatLiveState("S", { error: "HTTP 401" }), /not available \(HTTP 401\)/);

// a saved change is told apart from what the server runs with, and the model reads which keys it may suggest
const edited = chatLiveState("S", { config: { models: [] }, config_on_disk: { models: [{ kv: "int8" }] }, command_line: [], packs: ["/m/A.basalt", "/m/B.basalt"] });
assert.match(edited, /newer than the settings the server runs with\. After a restart it runs with:\n\{"models":\[\{"kv":"int8"\}\]\}/);
assert.match(edited, /that the config does not use:\n\/m\/A\.basalt\n\/m\/B\.basalt$/);

/* ---- a config change: what the model is told, and the card ---- */
const prop = { target: "models[0]", block: "entry", name: "q<b>", file: "basalt_config.json", revision: "r1",
  changes: [{ key: "gpu", from: 0, to: [0, 1] }, { key: "gpu-mode", from: null, to: "peer" }, { key: "spec", from: 4, to: null }], notes: [] };
const told = chatProposalText(prop);
assert.match(told, /^Not applied yet\. .*the entry of q<b>: gpu from 0 to \[0,1\], gpu-mode to "peer", remove spec\. Apply there opens it in the config editor, and nothing is written until they press Save/);
assert.match(chatProposalText({ ...prop, paste: "remote", notes: [{ kind: "own", key: "kv", names: ["a", "b"] }, { kind: "command-line", key: "gpu" }] }),
  /can't be applied from here \(this browser may not save\).*a, b set kv in their own entry.*--gpu on the server's command line wins/);
const T = (k, p) => k.replace("chat.", "") + (p ? JSON.stringify(p) : "");
const bar = html => html.slice(html.indexOf('class="cfb"')), code = html => (/<code>(.*?)<\/code>/s.exec(html) || [])[1];
let cardHtml = chatCard({ p: prop, state: "open" }, 7, T);
assert.equal(code(cardHtml), '<span class="rm">- &quot;gpu&quot;: 0</span><span class="ad">+ &quot;gpu&quot;: [0, 1]</span>'
  + '<span class="ad">+ &quot;gpu-mode&quot;: &quot;peer&quot;</span><span class="rm">- &quot;spec&quot;: 4</span>', "one line for each value: old, new, added, removed");
assert.match(cardHtml, /^<div class="cfg" role="group" title="cfgEntry[^"]*q&lt;b&gt;[^"]*" aria-label="cfgEntry[^"]*q&lt;b&gt;/, "the target is the card's name");
assert.equal(bar(cardHtml).match(/<button/g).length, 1);
assert.match(bar(cardHtml), /data-cs="7".*>cfgApply<\/button>/);
assert.ok(!cardHtml.replace(/<div class="cfg"[^>]*>/, "").includes("q&lt;b&gt;") && !cardHtml.includes("cft"));
assert.match(chatCard({ p: { ...prop, block: "engine" }, state: "open" }, 7, T), /aria-label="cfgEngine"/);
assert.ok(code(chatCard({ p: { ...prop, changes: [{ key: "kv", from: "<i>", to: false }] }, state: "open" }, 7, T)).includes("&quot;&lt;i&gt;&quot;</span><span class=\"ad\">+ &quot;kv&quot;: false"));
assert.match(bar(chatCard({ p: prop, state: "saving" }, 7, T)), /data-cs="7"[^>]* aria-disabled="true">/);
const noted = { ...prop, notes: [{ kind: "own", key: "kv", names: ["a"] }, { kind: "command-line", key: "gpu" }] };
const between = html => /<div class="cft">(.*?)<\/div>/.exec(html)[1];
assert.match(between(chatCard({ p: noted, state: "open", changed: true, error: "<x>" }, 7, T)), /cfgOwn.*cfgCliWins.*cfgChanged.*class="er">cfgNotApplied.*&lt;x&gt;/);
cardHtml = chatCard({ p: prop, state: "saved" }, 7, T);
assert.ok(/cfgRestart<.*<svg.*<\/svg>cfgApplied</.test(bar(cardHtml)) && !/<button|cft/.test(cardHtml), cardHtml);
assert.match(between(chatCard({ p: noted, state: "saved" }, 7, T)), /cfgOwn.*cfgCliWins/, "what keeps an applied change from working is still said");
for (const [paste, key] of [["no-file", "cfgNoFile"], ["read-only", "cfgReadOnly"], ["remote", "cfgRemote"]]) {
  cardHtml = chatCard({ p: { ...prop, paste, add: "A,\n<B>" }, state: "open" }, 7, T);
  assert.ok(code(cardHtml) === "A,\n&lt;B&gt;" && between(cardHtml).includes(key) && between(cardHtml).includes("cfgRemove{&quot;keys&quot;:&quot;spec&quot;}"), cardHtml);
  assert.ok(/data-copy.*monitor\.copy/.test(bar(cardHtml)) && !cardHtml.includes("data-cs"), "Copy in place of Apply");
}
assert.ok(!/<pre|<button|cfb/.test(chatCard({ p: { ...prop, paste: "read-only", add: "" }, state: "open" }, 7, T)), "only a key to remove: nothing to copy");
// a model added or removed: its whole entry as new or old lines
const entry = (op, a, b) => ({ ...prop, op, changes: [["model", "n.basalt"], ["alias", "<n>"]].map(([key, v]) => ({ key, from: a ? v : null, to: b ? v : null })) });
cardHtml = chatCard({ p: entry("add", false, true), state: "open" }, 7, T);
assert.equal(code(cardHtml), '<span class="ad">+ &quot;model&quot;: &quot;n.basalt&quot;</span><span class="ad">+ &quot;alias&quot;: &quot;&lt;n&gt;&quot;</span>');
assert.match(cardHtml, /title="cfgAdd/);
cardHtml = chatCard({ p: entry("remove", true, false), state: "open" }, 7, T);
assert.ok(cardHtml.includes('title="cfgDrop') && code(cardHtml).startsWith('<span class="rm">- &quot;model&quot;') && !cardHtml.includes('"ad"'));
cardHtml = chatCard({ p: { ...entry("remove", true, false), paste: "read-only", add: "" }, state: "open" }, 7, T);
assert.ok(code(cardHtml).startsWith('<span class="rm">') && between(cardHtml).includes("cfgReadOnly") && !/cfgRemove|<button/.test(cardHtml), "by hand: the entry to take out");
assert.match(chatProposalText(entry("add", false, true)), /in a card: a new entry for q<b>: model to "n\.basalt", alias to "<n>"\./);
assert.match(chatProposalText(entry("remove", true, false)), /in a card: remove the entry of q<b>\./);
// text in a page or a model's name can make the model call a tool, and no tool saves: only a press on the card does
assert.deepEqual(SALTY_TOOLS.map(t => t.function.name).filter(n => /save|apply|write/.test(n)), []);
assert.match(chatProposalText({ ...entry("add", false, true), pack: { gib: 180.5, cards: [{ index: 0, name: "RTX 5090", gib: 32 }] } }),
  /The model file is 180\.5 GiB; the cards: 0 RTX 5090 \(32 GiB\)\. Warn the user if it is much larger/);
assert.match(chatProposalText({ ...prop, pack: { gib: 3, cards: [] } }), /The model file is 3 GiB\. It takes/);
assert.match(chatLiveState("S", { command_line: [], cards: [{ index: 0, name: "RTX 5090", gib: 32 }, { index: 1, name: "RTX 5060 Ti", gib: null }] }),
  /^S\n\nCards a gpu setting can name, used or not: 0 RTX 5090 \(32 GiB\), 1 RTX 5060 Ti\n/);
assert.match(SALTY_PROMPT, /API key: only on the command line, with --api-key or --api-key-file, never in the config file\. host, .* in the config file under "server", or on the command line/);
// the loop keeps the card beside the tool's text, and only the text is sent
lp = await run(i => i ? { finish: "stop", text: "ok" } : { finish: "tool_calls", calls: [call("c1", "suggest_config", {})] }, { result: { content: "told", card: { p: prop, state: "open" } } });
assert.equal(lp.msgs[2].content, "told"); assert.equal(lp.msgs[2].card.state, "open");
assert.deepEqual(lp.sent[1].at(-1), { role: "tool", tool_call_id: "c1", content: "told" });

const BAD = /undefined|null|NaN|Infinity|\[object/;
const state = { build: { version: "0.7.2", commit: "abc1234" }, engine: { model: "qwen4", quant: "NVFP4", max_context: 8192, cards: "x/1/-/2/-;y/1/-/2/-" },
  live: { state: "idle", slots: { total: 2, active: 1 }, tok_s: null },
  slots: [{ is_processing: true }, { is_processing: false }],
  hardware: { gpus: [{ index: 0, mem_used: 10 * 1073741824, mem_total: 32 * 1073741824, vram_parts: { experts: 3 * 1073741824, kv: 2 * 1073741824, other: 0 } },
    { index: 1, mem_used: 1073741824, mem_total: 16 * 1073741824 }] },
  hardware_static: { gpus: [{ name: "NVIDIA GeForce RTX 5090" }, { name: "NVIDIA GeForce RTX 5060 Ti" }] },
  requests: [{ prompt_tokens: 2000, reused: 500, prompt_ms: 1000, decode_tok_s: 143.2, hit_rate: 0.8, pcie_share: 0.25 }],
  best: { decode: { tok_s: 160.5 }, prefill: { tok_s: 4100 } } };
const bench = JSON.stringify({ model: "qwen4", rows: { conv: { tps: 150.2 }, struct: { tps: 170.4 }, prose: { tps: 140 }, prefill: { tps: 4000 } }, at: 1 });
const full = chatSnapshot(chatSnapshotInput(state, bench, "12:00:00"));
for (const want of ["Live server state (as of 12:00:00)", "v0.7.2, commit abc1234", "Loaded model: qwen4 (NVFP4)", "GPU 0 RTX 5090 (10.0 of 32.0 GiB VRAM used, of which experts 3.0, KV cache 2.0 GiB)", "GPU 1 RTX 5060 Ti (1.0 of 16.0 GiB VRAM used)",
  "context 8192 tokens, 2 slots (1 busy)", "Decode: recent 143.2 tok/s, best 160.5 tok/s", "Prefill: recent 1500 tok/s, best 4100 tok/s",
  "Last prompt: 2000 tokens, 25% cached", "VRAM 60%, peer card 25%, CPU/RAM 15%", "Last Bench (thinking off, qwen4): conv 150.2 tok/s, struct 170.4 tok/s, prose 140.0 tok/s, prefill 4000 tok/s"])
  assert.ok(full.includes(want), `${want}\n---\n${full}`);
assert.ok(!BAD.test(full), full);
const pooled = chatSnapshot(chatSnapshotInput({ ...state, replicas: [{ gpu: 0 }, { gpu: 1 }] }, null, "12:00:00"));
assert.doesNotMatch(pooled, /peer card/i);
assert.match(pooled, /VRAM 60%, over PCIe 25%, CPU\/RAM 15%/);
for (const empty of [null, undefined, {}, { engine: {} }, { build: { version: null, commit: null }, engine: { model: "m", max_context: NaN }, live: { slots: {} }, hardware: { gpus: [{}] },
    requests: [{ prompt_tokens: 0 }, null].slice(0, 1), best: { decode: { tok_s: NaN } } }]) {
  const txt = chatSnapshot(chatSnapshotInput(empty, "{not json", "12:00"));
  assert.ok(txt.startsWith("Live server state") && !BAD.test(txt) && !/: -|\bnull\b/.test(txt), txt);
}
assert.ok(!chatSnapshotInput(state, "{not json", "t").bench && !chatSnapshotInput(state, null, "t").bench);
assert.equal(chatSnapshot({}), "Live server state");
// one model loaded: today's lines plus the other configured models' status, and the model the chat talks to
const one = { ...state, models: [{ id: "qwen4", status: { value: "loaded" }, context_length: 8192, basalt: { gpus: 1, gpu_ids: [0] } },
  { id: "gemma", status: { value: "unloaded" } }, { id: "big", status: { value: "unloaded" }, parked_mib: 12288 }, { id: "bad", status: { value: "failed", error: "KV does not fit" } }] };
const single = chatSnapshot(chatSnapshotInput(one, null, "12:00", "qwen4"));
for (const want of ["The chat talks to: qwen4", "Other configured models:\n- gemma: unloaded\n- big: parked in RAM (12.0 GiB)\n- bad: failed (KV does not fit)\nLoaded model: qwen4 (NVFP4)",
  "Decode: recent 143.2 tok/s, best 160.5 tok/s", "context 8192 tokens, 2 slots (1 busy)"])
  assert.ok(single.includes(want), `${want}\n---\n${single}`);
assert.ok(!/- qwen4|Combined|Recent requests/.test(single) && !BAD.test(single), single);
// two loaded: every model listed with its own status, cards, slots and rate; the sum on its own line; the shown model's details
const two = { ...state, live: { state: "generating", tok_s: 120.5, slots: { total: 2, active: 1 },
    models: [{ model: "qwen4", state: "generating", tok_s: 80.2, generated: 50, elapsed_s: 1 }, { model: "gemma", state: "generating", tok_s: 40.3 }] },
  models: [{ id: "qwen4", status: { value: "loaded" }, context_length: 8192, running: 1, queued: 0, basalt: { gpus: 1, gpu_ids: [0], slots: 2 } },
    { id: "gemma", status: { value: "loaded" }, context_length: 4096, running: 1, queued: 2, basalt: { gpus: 2, gpu_ids: [1, 0] } },
    { id: "nap", status: { value: "loaded" }, asleep: true, running: 0, queued: 0 }, { id: "off", status: { value: "unloaded" } }, { id: "up", status: { value: "loading" } }],
  loaded_requests: [{ model: "gemma", output_tokens: 300, decode_tok_s: 41.04, prompt_tokens: 1000, reused: 250 }, { model: "qwen4", output_tokens: 20 },
    { model: "gemma", output_tokens: 5 }, { model: "gemma", output_tokens: 6 }] };
const multi = chatSnapshot(chatSnapshotInput(two, null, "12:00", "gemma"));
for (const want of ["The chat talks to: gemma\nModels (5 configured):",
  "- qwen4: loaded, generating, GPU 0 RTX 5090, context 8192, 2 slots: 1 running, 0 queued, decode 80.2 tok/s",
  "- gemma: loaded, generating, GPUs 1 RTX 5060 Ti + 0 RTX 5090, context 4096, 1 running, 2 queued, decode 40.3 tok/s",
  "- nap: asleep, 0 running, 0 queued\n- off: unloaded\n- up: loading\nCombined decode of all loaded models: 120.5 tok/s",
  "Details of the model the console shows, qwen4 (NVFP4):\nContext and slots: context 8192 tokens, 2 slots (1 busy)\nDecode: recent 80.2 tok/s, best 160.5 tok/s",
  "Recent requests of the loaded models, newest first:\n- gemma: 300 tokens out at 41.0 tok/s, prompt 1000 tokens (25% cached)\n- qwen4: 20 tokens out\n- gemma: 5 tokens out"])
  assert.ok(multi.includes(want), `${want}\n---\n${multi}`);
assert.ok(!multi.includes("6 tokens out") && !/Decode: recent 120/.test(multi) && !BAD.test(multi), multi);
assert.ok(!BAD.test(chatSnapshot({ model: undefined, gpus: [{ name: undefined, usedMib: NaN }], tiers: { vram: NaN, peer: null }, lastPrompt: {}, bench: { rows: { conv: null } } })));

/* ---- Bug 5 (BTLock.key() in private mode) & Perf 6 (completed-turn Markdown cache) ---- */
{
  const vm = require("node:vm");
  const webDir = path.join(__dirname, "../web");
  const chatSrc = fs.readFileSync(path.join(webDir, "chat.js"), "utf8");
  const markedSrc = fs.readFileSync(path.join(webDir, "marked.js"), "utf8");
  const enSrc = fs.readFileSync(path.join(webDir, "i18n-en.js"), "utf8");
  const enCtx = { window: {} };
  vm.runInNewContext(enSrc, enCtx);
  const enDict = enCtx.window.BASALT_LOCALES.en;

  const makeI18n = (lang = "en", tag = "en-US", suffix = "") => ({
    lang,
    tag,
    onChange() {}, apply() {},
    t: (k, p) => {
      let s = (enDict.strings[k] || k) + suffix;
      if (p) s = s.replace(/\{(\w+)\}/g, (m, x) => (p[x] != null ? p[x] : m));
      return s;
    },
    num: (v, d) => v.toLocaleString(tag, { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
  });

  function bootChat({ initialMsgs = [], btLock, sessionStorage, onFetch } = {}) {
    const makeNode = (tag = "div") => {
      const classes = new Set(), attrs = {}, listeners = {};
      return {
        tagName: tag.toUpperCase(), id: "", children: [], dataset: {}, style: {}, value: "", textContent: "",
        title: "", hidden: false, inert: false, disabled: false, scrollTop: 0, scrollHeight: 500, clientHeight: 500,
        parentElement: null, _innerHTML: "",
        get innerHTML() { return this._innerHTML; },
        set innerHTML(v) {
          this._innerHTML = String(v);
          if (this.tagName === "TEMPLATE") {
            const c = makeNode("div"); c._outerHTML = this._innerHTML;
            this.content = { firstElementChild: c };
          }
        },
        classList: {
          add: (...cs) => cs.forEach(c => classes.add(c)),
          remove: (...cs) => cs.forEach(c => classes.delete(c)),
          contains: c => classes.has(c),
          toggle: (c, f) => { const on = f === undefined ? !classes.has(c) : !!f; on ? classes.add(c) : classes.delete(c); return on; },
        },
        setAttribute(k, v) { attrs[k] = String(v); },
        getAttribute(k) { return attrs[k] ?? null; },
        hasAttribute(k) { return Object.prototype.hasOwnProperty.call(attrs, k); },
        addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
        dispatch(type, e) { for (const fn of listeners[type] || []) fn(e); },
        focus() {},
        append(...xs) { xs.forEach(x => this.appendChild(x)); },
        appendChild(x) { x.parentElement = this; this.children.push(x); return x; },
        get lastElementChild() { return this.children[this.children.length - 1] || null; },
        replaceWith(x) {
          if (!this.parentElement) return;
          const a = this.parentElement.children, idx = a.indexOf(this);
          if (idx >= 0) { x.parentElement = this.parentElement; a[idx] = x; this.parentElement = null; }
        },
        remove() {
          if (!this.parentElement) return;
          const a = this.parentElement.children, idx = a.indexOf(this);
          if (idx >= 0) a.splice(idx, 1);
          this.parentElement = null;
        },
        querySelector(sel) { return this._sub && this._sub[sel] ? this._sub[sel] : null; },
      };
    };
    let aside = null;
    const body = makeNode("body");
    const document = {
      readyState: "complete",
      body,
      createElement(tag) {
        const n = makeNode(tag);
        if (tag === "aside") {
          aside = n;
          n._sub = {
            ".clog": makeNode("div"),
            "textarea": makeNode("textarea"),
            "[data-think]": makeNode("button"),
            "[data-send]": makeNode("button"),
            "[data-ctx]": makeNode("button"),
            ".cx": makeNode("span"),
            ".mdl": makeNode("span"),
            ".pk": makeNode("span"),
            ".cu": makeNode("span"),
            ".bub": makeNode("button"),
          };
        }
        return n;
      },
      addEventListener() {},
    };
    const store = new Map([["basalt.chat", JSON.stringify({ msgs: initialMsgs, think: true, ctx: false, open: false, draft: "" })]]);
    const rafs = [];
    let rafId = 0, parseCount = 0;
    const ctx = {
      document, console, TextDecoder, TextEncoder, AbortController,
      performance: { now: () => 50 },
      setTimeout: () => 1, clearTimeout() {},
      requestAnimationFrame(fn) { const id = ++rafId; rafs.push({ id, fn }); return id; },
      cancelAnimationFrame(id) { for (let i = rafs.length - 1; i >= 0; i--) if (rafs[i].id === id) rafs.splice(i, 1); },
      sessionStorage: sessionStorage || { getItem: k => (store.has(k) ? store.get(k) : null), setItem: (k, v) => store.set(k, String(v)) },
      BTI18N: makeI18n(),
      BTBar: { model: () => "qwen", snapshot: () => ({ engine: { max_context: 8192 } }), refresh() {}, copy: async () => true },
      BTBuddy: { attach(el, parts) { this.parts = parts; }, update(v) { this.last = v; this.moods.push(v.mood); }, typed() {}, hidden: () => false, moods: [], last: null },   // Salty: what the chat tells him
      fetch: onFetch || (async () => ({ ok: true, status: 200, json: async () => ({ results: [] }) })),
    };
    if (btLock !== undefined) ctx.BTLock = btLock;
    vm.runInNewContext(markedSrc, ctx);
    const OrigMarked = ctx.marked.Marked;
    ctx.marked = {
      ...ctx.marked,
      Marked: class extends OrigMarked {
        constructor(...args) {
          super(...args);
          const origParse = this.parse.bind(this);
          this.parse = (...pArgs) => { parseCount++; return origParse(...pArgs); };
        }
      },
    };
    vm.runInNewContext(chatSrc + "\nglobalThis.BTChat = BTChat;", ctx);
    const flushRaf = () => { while (rafs.length) rafs.shift().fn(); };
    const click = (attrs, dataset = {}) => {
      const btn = { dataset, hasAttribute: k => attrs.includes(k), closest: () => btn };
      aside.dispatch("click", { target: btn });
    };
    return {
      ctx, aside, log: aside.querySelector(".clog"), ta: aside.querySelector("textarea"),
      flushRaf, click,
      getParseCount: () => parseCount, resetParseCount: () => { parseCount = 0; },
      html: () => aside.querySelector(".clog").children.map(c => c._outerHTML),
    };
  }

  // a suggested change in the drawer: Apply opens it in the config editor and posts nothing; the editor's Save (BTChat.apply)
  // sends the change and the revision, never text; a conflict shows the new lines and waits
  {
    const msgs = () => [{ role: "user", content: "use both" }, { role: "assistant", content: "", tool_calls: [call("c1", "suggest_config", { target: "q" })] },
      { role: "tool", tool_call_id: "c1", content: "told", card: { p: prop, state: "open" } }, { role: "assistant", content: "Here." }];
    const settle = async h => { for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); h.flushRaf(); return h.html().join(""); };
    const boot = (answer, initialMsgs = msgs()) => {
      const posts = [];
      const h = bootChat({ initialMsgs, onFetch: async (url, o) => {
        if (!o || o.method !== "POST") return { ok: true, status: 200, json: async () => ({ results: [] }) };
        posts.push([url, JSON.parse(o.body), o.headers["Content-Type"]]);
        const [status, body] = answer(posts.length);
        return { ok: status < 400, status, json: async () => body };
      } });
      const opened = [], msg = i => h.ctx.BTChat.state().msgs[i];
      h.ctx.BTConfig = { open: m => opened.push(m), cards() {} };
      h.ctx.BTChat.toggle(); h.flushRaf();
      return { ...h, posts, opened, msg, saveIn: i => h.ctx.BTChat.apply(msg(i)) };
    };
    let h = boot(() => [200, { status: "saved", backup: "b.prev.json" }]), html = await settle(h);
    assert.ok(h.ctx.BTChat.isOpen());
    assert.equal(h.ctx.BTChat.card(), h.msg(2));
    assert.deepEqual({ ...h.ctx.BTChat.change({ op: "remove" }) }, { remove: true });
    let focused;
    h.log._sub = { '[data-cf="2"]': { focus: opts => { focused = opts.preventScroll; } } };
    h.ctx.BTChat.focus(h.msg(2));
    assert.equal(focused, true, "focus returns to the proposal without scrolling the log");
    assert.match(html, /<div class="cm a wc"><div class="bb">.*Here\.<\/p>\s*<div class="cfg"[^>]*title="Model: q&lt;b&gt;".*data-cs="2".*<\/div><\/div><\/div><\/div>$/s, "in the bubble, under the words");
    assert.deepEqual([h.ctx.BTBuddy.last.open, h.ctx.BTBuddy.last.empty, h.ctx.BTBuddy.last.talk, h.ctx.BTBuddy.last.mood], [true, false, false, "waiting"], "Salty waits with an open card, without a tip");
    h.click(["data-cs"], { cs: "2" }); await settle(h);
    assert.deepEqual([h.opened.length, h.opened[0] === h.msg(2), h.posts.length, h.msg(2).card.state], [1, true, 0, "open"], "Apply opens the editor and writes nothing");
    h.saveIn(2); h.saveIn(2);
    html = await settle(h);
    assert.deepEqual(h.posts, [["api/salty/save", { target: "models[0]", changes: { gpu: [0, 1], "gpu-mode": "peer", spec: null }, revision: "r1" }, "application/json"]], "two presses save once");
    assert.equal(h.ctx.BTChat.card(), null, "a saved change no longer awaits approval");
    assert.equal(h.ctx.BTBuddy.last.mood, "idle", "nothing to wait for once it is applied");
    assert.ok(html.includes("Restart the server to use it.<") && html.includes("</svg>Applied<") && !html.includes("data-cs"), html);
    assert.match(JSON.parse(h.ctx.sessionStorage.getItem("basalt.chat")).msgs[2].content, /^The user applied this change: .*after a restart.*b\.prev\.json/);

    const newer = { ...prop, revision: "r2", changes: [{ key: "gpu", from: 1, to: [0, 1] }] };
    h = boot(n => n === 1 ? [409, { error: { message: "changed" }, proposal: newer }] : [200, { backup: "b" }]);
    h.saveIn(2); html = await settle(h);
    assert.ok(html.includes("The file changed in the meantime") && html.includes("- &quot;gpu&quot;: 1<") && html.includes("data-cs"));
    assert.equal(h.posts.length, 1, "a conflict never saves by itself");
    h.saveIn(2); html = await settle(h);
    assert.equal(h.posts[1][1].revision, "r2"); assert.ok(html.includes("</svg>Applied<") && !html.includes("in the meantime"));

    // removing a model sends the removal, not its keys
    const gone = msgs();
    gone[2].card.p = entry("remove", true, false);
    h = boot(() => [200, { backup: "b" }], gone);
    h.saveIn(2); await settle(h);
    assert.deepEqual(h.posts[0][1], { target: "models[0]", revision: "r1", remove: true });

    // two changes in one reply: a card each, then the stats under the bubble; pressing one leaves the other
    const twoMsgs = msgs();
    twoMsgs[1].tool_calls.push(call("c2", "suggest_config", { target: "engine" }));
    twoMsgs.splice(3, 0, { role: "tool", tool_call_id: "c2", content: "told", card: { p: { ...prop, block: "engine", target: "engine" }, state: "open" } });
    twoMsgs[4].stats = { tokens: 5 };
    h = boot(() => [200, { backup: "b" }], twoMsgs); html = await settle(h);
    assert.match(html, /<div class="bb">.*data-cs="2".*data-cs="3".*<\/div><\/div><\/div><div class="st">5 tok/s);
    h.saveIn(2); html = await settle(h);
    assert.ok(!html.includes('data-cs="2"') && html.includes('data-cs="3"'));

    h = boot(n => n === 1 ? [403, { error: { message: "no <key>" } }] : [200, { backup: "b" }]);
    h.saveIn(2); html = await settle(h);
    assert.ok(html.includes("Not applied: no &lt;key&gt;") && html.includes("data-cs"));
    h.saveIn(2); html = await settle(h);
    assert.ok(html.includes("</svg>Applied<") && !html.includes("Not applied"), "an error can be tried again");
    h.click(["data-cs"], { cs: "2" }); assert.equal(h.opened.length, 0, "an applied card opens nothing");
    // saved with an edit of the person's own
    h = boot(() => [500, {}]); h.ctx.BTChat.applied(h.msg(2), "b"); html = await settle(h);
    assert.ok(html.includes("</svg>Applied<") && !h.posts.length);
  }

  // Bug 5a: private browsing (sessionStorage throws) reads API key from BTLock.key()
  {
    const seenAuth = [];
    const throwingStorage = { getItem() { throw new Error("SecurityError"); }, setItem() { throw new Error("SecurityError"); } };
    const enc = new TextEncoder();
    const h = bootChat({
      btLock: { key: () => "private-chat-key" },
      sessionStorage: throwingStorage,
      onFetch: async (url, opts) => {
        seenAuth.push([url, opts.headers.Authorization || null]);
        if (url.startsWith("api/docs/search")) return { ok: true, status: 200, json: async () => ({ results: [] }) };
        let sent = false;
        return {
          ok: true, status: 200,
          body: {
            getReader: () => ({
              async read() {
                if (sent) return { value: undefined, done: true };
                sent = true;
                return { value: enc.encode('data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'), done: false };
              },
            }),
          },
        };
      },
    });
    h.ctx.BTChat.toggle();
    h.ta.value = "hello";
    h.click(["data-send"]);
    await new Promise(r => setImmediate(r));
    assert.equal(h.ctx.BTChat.auth().Authorization, "Bearer private-chat-key");
    assert.ok(seenAuth.some(([u, a]) => u.startsWith("api/docs/search") && a === "Bearer private-chat-key"), "probeDocs sends BTLock key");
    assert.ok(seenAuth.some(([u, a]) => u === "v1/chat/completions" && a === "Bearer private-chat-key"), "chat completion sends BTLock key");
  }

  // split ports: when the server gives the page an API origin (--web-port), the chat call goes there, not to this port
  {
    const seenUrls = [];
    const enc = new TextEncoder();
    const h = bootChat({
      btLock: { key: () => "k" },
      onFetch: async (url) => {
        seenUrls.push(url);
        if (url.startsWith("api/docs/search")) return { ok: true, status: 200, json: async () => ({ results: [] }) };
        let sent = false;
        return { ok: true, status: 200, body: { getReader: () => ({ async read() {
          if (sent) return { value: undefined, done: true };
          sent = true;
          return { value: enc.encode('data: {"choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'), done: false };
        } }) } };
      },
    });
    h.ctx.window = { BT_API_ORIGIN: "http://127.0.0.1:9080/" };
    h.ctx.BTChat.toggle();
    h.ta.value = "hello";
    h.click(["data-send"]);
    await new Promise(r => setImmediate(r));
    assert.ok(seenUrls.some(u => u === "http://127.0.0.1:9080/v1/chat/completions"), seenUrls.join(","));
  }

  // an error sent inside the stream (its headers were already out) ends the reply with the failure line, after the text that came
  for (const text of ["Paris is the", ""]) {
    const frames = [...(text ? [{ choices: [{ delta: { content: text } }] }] : []), { error: { type: "server_error", message: "not enough <VRAM>" } }];
    const chunks = [": keep-alive\n\n", ...frames.map(f => `data: ${JSON.stringify(f)}\n\n`), "data: [DONE]\n\n"].map(s => new TextEncoder().encode(s));
    const h = bootChat({
      onFetch: async url => url.startsWith("api/docs/search") ? { ok: true, status: 200, json: async () => ({ results: [] }) }
        : { ok: true, status: 200, body: { getReader: () => ({ read: async () => chunks.length ? { value: chunks.shift(), done: false } : { value: undefined, done: true } }) } },
    });
    h.ctx.BTChat.toggle();
    h.ta.value = "hello";
    h.click(["data-send"]);
    for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r));
    h.flushRaf();
    const html = h.html()[1];
    assert.ok(html.includes('<p class="er">Request failed: not enough &lt;VRAM&gt;</p>'), html);
    assert.ok(html.includes(text), "the text that came stays");
    assert.equal(h.ctx.BTChat.state().msgs[1].content, text);
  }

  // Bug 5b: minimal harness without BTLock falls back to sessionStorage.getItem("basalt.key")
  {
    const seenAuth = [];
    const h = bootChat({
      btLock: undefined,
      sessionStorage: { getItem: k => (k === "basalt.key" ? "stored-chat-key" : null), setItem() {} },
      onFetch: async (url, opts) => {
        seenAuth.push([url, opts.headers.Authorization || null]);
        return { ok: true, status: 200, json: async () => ({ results: [] }) };
      },
    });
    await new Promise(r => setImmediate(r));
    assert.ok(seenAuth.some(([u, a]) => u.startsWith("api/docs/search") && a === "Bearer stored-chat-key"), "fallback reads sessionStorage key");
  }

  // Perf 6: completed turns are cached across streaming frames and invalidated on toggles, edits, retries, locale changes, and clears
  {
    const enc = new TextEncoder();
    const queue = [];
    let waiter = null, closed = false;
    const pushSSE = s => {
      const item = { value: enc.encode(s), done: false };
      if (waiter) { const w = waiter; waiter = null; w(item); } else queue.push(item);
    };
    const closeSSE = () => {
      closed = true;
      if (waiter) { const w = waiter; waiter = null; w({ value: undefined, done: true }); }
    };
    const history = [
      { role: "user", content: "Question **1**" },
      { role: "assistant", content: "Answer **1**", reasoning: "Think *1*", open: false, stats: { tokens: 10, rate: 100, ttft: 20 } },
      { role: "user", content: "Question **2**" },
      { role: "assistant", content: "", wopen: false, tool_calls: [call("c1", "live_state", {})] },
      { role: "tool", tool_call_id: "c1", content: "Live state ok", open: false },
      { role: "assistant", content: "Answer **2**", stats: { tokens: 15, rate: 110, ttft: 25 } },
    ];
    const h = bootChat({
      initialMsgs: history,
      btLock: { key: () => "" },
      onFetch: async url => {
        if (url.startsWith("api/docs/search")) return { ok: true, status: 200, json: async () => ({ results: [] }) };
        return {
          ok: true, status: 200,
          body: {
            getReader: () => ({
              read() {
                if (queue.length) return Promise.resolve(queue.shift());
                if (closed) return Promise.resolve({ value: undefined, done: true });
                return new Promise(res => { waiter = res; });
              },
            }),
          },
        };
      },
    });

    // Initial open renders all 4 completed turns
    h.ctx.BTChat.toggle();
    h.flushRaf();
    assert.equal(h.html().length, 4);
    assert.equal(h.getParseCount(), 4, "initial render parses 4 markdown bodies (2 user + 2 assistant)");

    // Start streaming turn 5+6 (new user + live assistant)
    h.ta.value = "Question **3**";
    h.click(["data-send"]);
    for (let i = 0; i < 6; i++) await Promise.resolve();
    h.flushRaf();

    // Stream 5 chunks: only the 1 live turn should call marked.parse on each frame!
    h.resetParseCount();
    for (let c = 0; c < 5; c++) {
      pushSSE(`data: ${JSON.stringify({ choices: [{ delta: { content: `chunk_${c} ` } }] })}\n\n`);
      for (let i = 0; i < 6; i++) await Promise.resolve();
      h.flushRaf();
    }
    assert.equal(h.getParseCount(), 5, "streaming 5 frames parses ONLY the live turn (5 calls, 0 historical re-parses)");
    assert.ok(h.html()[5].includes("chunk_4"), "live turn updated");

    // Finish stream
    pushSSE('data: {"timings":{"predicted_per_second":120,"prompt_ms":30},"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n');
    pushSSE('data: {"usage":{"prompt_tokens":1006,"completion_tokens":5},"choices":[]}\n\n');
    pushSSE("data: [DONE]\n\n");
    closeSSE();
    await new Promise(r => setImmediate(r));
    h.flushRaf();
    assert.ok(h.html()[5].includes("1,006 in · 5 out · 120.0 tok/s · TTFT 30 ms"), "the usage frame labels both counts");
    assert.ok(h.html()[1].includes("10 tok · "), "saved turns without input counts keep their stats");

    // Toggle thinking open on turn 1 -> ONLY turn 1 re-parses (body + think = 2 calls), other 5 turns hit cache
    h.resetParseCount();
    h.click([], { th: "1" });
    h.flushRaf();
    assert.equal(h.getParseCount(), 2, "toggling thinking re-parses only the toggled turn");
    assert.ok(h.html()[1].includes("<em>1</em>"), "thinking markdown rendered when opened");

    // Toggle working and tool disclosure on turn 3 -> updates DOM cleanly
    h.resetParseCount();
    h.click([], { wk: "3" });
    h.flushRaf();
    assert.equal(h.getParseCount(), 1, "toggling working re-parses only the toggled turn");
    assert.ok(h.html()[3].includes('class="wk open"'));
    h.click([], { tl: "4" });
    h.flushRaf();
    assert.ok(h.html()[3].includes("Live state ok"));

    // In-place content edit invalidates cached turn
    h.ctx.BTChat.state().msgs[0].content = "Edited **prompt**";
    h.click([], { th: "1" }); // trigger draw(false)
    h.flushRaf();
    assert.ok(h.html()[0].includes("Edited <strong>prompt</strong>"), "edited user turn invalidates cache");

    // A changed input count alone invalidates the cached footer.
    const last = h.ctx.BTChat.state().msgs.at(-1);
    last.stats.prompt = 0;
    h.click([], { th: "1" });
    h.flushRaf();
    assert.ok(h.html()[5].includes("0 in · 5 out"), "zero input is different from an absent count");

    // Retry (replacing last assistant turn) invalidates cached turn
    const msgs = h.ctx.BTChat.state().msgs;
    msgs[msgs.length - 1] = { role: "assistant", content: "Retried **answer**", stats: { tokens: 2, rate: 50, ttft: 10 } };
    h.click([], { th: "1" });
    h.flushRaf();
    assert.ok(h.html()[5].includes("Retried <strong>answer</strong>"), "retried turn renders fresh HTML");

    // Locale change invalidates all cached turns
    h.ctx.BTI18N = makeI18n("es", "es-ES", " [ES]");
    h.click([], { th: "1" });
    h.flushRaf();
    assert.ok(h.html()[1].includes("[ES]"), "locale change invalidates cached turns");

    // Clear chat resets log to empty placeholder
    h.click(["data-new"]);
    h.flushRaf();
    assert.equal(h.html().length, 1);
    assert.ok(h.html()[0].includes('class="nil"'), "newChat renders empty state");
  }

  // the header names the model the chat sends to, kept current by the state stream; a reply under way stays with its model
  {
    const enc = new TextEncoder();
    let finish, target = "Alpha";
    const bodies = [];
    const h = bootChat({
      btLock: { key: () => "" },
      onFetch: async (url, opts) => {
        if (url.startsWith("api/docs/search")) return { ok: true, status: 200, json: async () => ({ results: [] }) };
        bodies.push(JSON.parse(opts.body));
        let n = 0;
        return { ok: true, status: 200, body: { getReader: () => ({
          read: () => n++ === 0 ? Promise.resolve({ value: enc.encode('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'), done: false })
            : new Promise(res => { finish = () => res({ value: undefined, done: true }); }) }) } };
      },
    });
    h.ctx.BTBar.model = () => target;
    const name = () => h.aside.querySelector(".mdl").textContent;
    h.ctx.BTChat.toggle();
    assert.equal(name(), "Alpha");
    target = "Beta";
    h.ctx.BTChat.sync();                                       // a state frame: the first loaded and awake changed
    assert.equal(name(), "Beta");
    h.ta.value = "hello";
    h.click(["data-send"]);
    for (let i = 0; i < 5 && !finish; i++) await new Promise(r => setImmediate(r));
    assert.equal(bodies[0].model, "Beta", "the request names the model explicitly");
    target = "Alpha";
    h.ctx.BTChat.sync();
    assert.equal(name(), "Beta", "while the reply streams, the header keeps the model it goes to");
    finish();
    for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r));
    assert.equal(name(), "Alpha", "the next message goes to the model now first");
  }

  // with two or more loaded the header is a menu of the loaded models (asleep ones marked, parked and unloaded ones left out);
  // the pick is kept, names the request, is shut while a reply streams and gives way to the default when its model unloads
  {
    const enc = new TextEncoder();
    let finish = null;
    const bodies = [];
    const h = bootChat({
      btLock: { key: () => "" },
      onFetch: async (url, opts) => {
        if (url.startsWith("api/docs/search")) return { ok: true, status: 200, json: async () => ({ results: [] }) };
        bodies.push(JSON.parse(opts.body));
        let n = 0;
        return { ok: true, status: 200, body: { getReader: () => ({
          read: () => n++ === 0 ? Promise.resolve({ value: enc.encode('data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'), done: false })
            : new Promise(res => { finish = () => res({ value: undefined, done: true }); }) }) } };
      },
    });
    const row = (id, value, extra = {}) => ({ id, status: { value }, asleep: false, parked_mib: null, ...extra });
    let models = [row("Alpha", "loaded"), row("Gamma", "loaded", { asleep: true, parked_mib: 900 }), row("Delta", "unloaded")];
    h.ctx.BTBar.snapshot = () => ({ engine: { max_context: 8192 }, models });
    h.ctx.BTBar.model = () => (models.find(m => m.status.value === "loaded" && !m.asleep) || {}).id || "";
    const mdl = h.aside.querySelector(".mdl"), pk = h.aside.querySelector(".pk");
    const stored = () => JSON.parse(h.ctx.sessionStorage.getItem("basalt.chat")).pick;
    const settle = async () => { for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); };
    h.ctx.BTChat.toggle();
    assert.equal(pk.hidden, true, "one loaded (a parked one does not count): no menu");
    assert.equal(pk.innerHTML, "");
    assert.deepEqual([mdl.hidden, mdl.textContent], [false, "Alpha"], "the header stays the plain name");

    models = [row("Alpha", "loaded"), row("Beta", "loaded", { asleep: true }), ...models.slice(1)];
    h.ctx.BTChat.sync();
    assert.equal(mdl.hidden, true);
    assert.equal(pk.hidden, false, "two loaded: the menu");
    assert.match(pk.innerHTML, /<button type="button" class="pkb" data-pick aria-haspopup="menu" aria-expanded="false" aria-label="Model to chat with"/);
    assert.match(pk.innerHTML, /<span>Alpha<\/span>/, "the default: the first loaded and awake");
    assert.doesNotMatch(pk.innerHTML, /role="menu"/, "shut until clicked");
    h.click(["data-pick"]);
    const items = [...pk.innerHTML.matchAll(/data-pm="([^"]*)"( aria-label="[^"]*")?><span class="tx"><span>[^<]*<\/span><\/span>(<svg class="ic zz")?/g)].map(m => [m[1], m[2] || "", !!m[3]]);
    assert.deepEqual(items, [["Alpha", "", false], ["Beta", ' aria-label="Beta, Asleep"', true]],
      "the loaded models, the asleep one marked by the sleep icon and named asleep; not parked or unloaded");
    assert.doesNotMatch(pk.innerHTML, />Asleep</, "no asleep text under the name");
    assert.match(pk.innerHTML, /title="Alpha" aria-checked="true" data-pm="Alpha"/);
    assert.match(pk.innerHTML, /title="Beta" aria-checked="false" data-pm="Beta"/);
    h.click([], { pm: "Beta" });
    assert.equal(stored(), "Beta", "the pick is kept with the chat");
    assert.doesNotMatch(pk.innerHTML, /role="menu"/, "a pick shuts the menu");
    assert.match(pk.innerHTML, /<span>Beta<\/span>/);

    h.ta.value = "hello";
    h.click(["data-send"]);
    for (let i = 0; i < 5 && !finish; i++) await new Promise(r => setImmediate(r));
    assert.equal(bodies[0].model, "Beta", "the request names the pick (asleep: the request wakes it)");
    assert.match(pk.innerHTML, /aria-label="Model to chat with" title="Model to chat with" disabled>/, "shut while a reply streams");
    h.click(["data-pick"]);
    assert.doesNotMatch(pk.innerHTML, /role="menu"/, "a click does not open it while streaming");
    h.click([], { pm: "Alpha" });
    assert.equal(stored(), "Beta", "nor does a pick change while streaming");
    finish(); finish = null;
    await settle();
    assert.doesNotMatch(pk.innerHTML, /disabled>/, "open again once the reply ends");

    h.click(["data-pick"]);
    h.click([], { pm: "Alpha" });                          // switching between replies: the conversation goes on with Alpha
    h.ta.value = "again";
    h.click(["data-send"]);
    for (let i = 0; i < 5 && !finish; i++) await new Promise(r => setImmediate(r));
    assert.equal(bodies[1].model, "Alpha");
    assert.equal(bodies[1].messages.filter(m => m.role === "user").length, 2, "the same conversation");
    finish(); finish = null;
    await settle();

    h.click(["data-pick"]);
    h.click([], { pm: "Beta" });
    models = [row("Alpha", "loaded"), row("Epsilon", "loaded"), row("Beta", "unloaded")];
    h.ctx.BTChat.sync();                                   // the picked model unloaded
    assert.equal(stored(), "", "the pick gives way to the default");
    assert.match(pk.innerHTML, /<span>Alpha<\/span>/, "and the header follows");
  }

  // a reply grows: the log stays at its end until the reader scrolls up, by however little; back near the end it follows again
  {
    const enc = new TextEncoder();
    let step = null, top = 0;
    const h = bootChat({ btLock: { key: () => "" }, onFetch: async url => url.startsWith("api/docs/search") ? { ok: true, status: 200, json: async () => ({ results: [] }) }
      : { ok: true, status: 200, body: { getReader: () => ({ read: () => new Promise(res => { step = () => res({ value: enc.encode('data: {"choices":[{"delta":{"content":"more "}}]}\n\n'), done: false }); }) }) } } });
    const told = async () => { for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); };
    Object.defineProperty(h.log, "scrollTop", { get: () => top, set(v) { const was = top; top = Math.max(0, Math.min(v, h.log.scrollHeight - h.log.clientHeight)); if (top !== was) this.dispatch("scroll"); } });
    h.ctx.BTChat.toggle(); h.ta.value = "q"; h.click(["data-send"]); await told(); h.flushRaf();
    const grow = async () => { step(); await told(); h.log.scrollHeight += 20; h.flushRaf(); return top; };      // the text of one frame, 20 px of it
    assert.equal(await grow(), 20, "follows");
    h.log.scrollTop = 15; assert.equal(await grow(), 15, "5 px up is enough to stay there");
    h.log.scrollTop = 10; assert.equal(await grow(), 10, "slowly further up");
    h.log.scrollTop = 30; assert.equal(await grow(), 80, "down near the end: it follows again");
  }

  // streamed reasoning_content from turn 1 is replayed on turn 2's request
  {
    const enc = new TextEncoder();
    const bodies = [];
    const h = bootChat({
      btLock: { key: () => "" },
      onFetch: async (url, opts) => {
        if (url.startsWith("api/docs/search")) return { ok: true, status: 200, json: async () => ({ results: [] }) };
        bodies.push(JSON.parse(opts.body));
        const chunks = bodies.length === 1
          ? ['data: {"choices":[{"delta":{"reasoning_content":"step 1"}}]}\n\n',
             'data: {"choices":[{"delta":{"content":"ans 1"},"finish_reason":"stop"}]}\n\n',
             'data: [DONE]\n\n']
          : ['data: {"choices":[{"delta":{"content":"ans 2"},"finish_reason":"stop"}]}\n\n',
             'data: [DONE]\n\n'];
        return { ok: true, status: 200, body: { getReader: () => ({ read: async () => chunks.length ? { value: enc.encode(chunks.shift()), done: false } : { value: undefined, done: true } }) } };
      },
    });
    const settle = async () => { for (let i = 0; i < 6; i++) await new Promise(r => setImmediate(r)); h.flushRaf(); };
    h.ctx.BTChat.toggle();
    h.ta.value = "first"; h.click(["data-send"]); await settle();
    h.ta.value = "second"; h.click(["data-send"]); await settle();
    assert.equal(bodies.length, 2);
    assert.deepEqual(bodies[1].messages, [
      { role: "user", content: "first" },
      { role: "assistant", content: "ans 1", reasoning_content: "step 1" },
      { role: "user", content: "second" },
    ]);
  }

  // what Salty is told to show: the reply from the first wait to its end, then what outweighs a finished one
  {
    const enc = new TextEncoder(), parts = ['{"reasoning_content":"hm"}', '{"content":"hi"}'];
    let step = null, live = {};
    const h = bootChat({ btLock: { key: () => "" }, onFetch: async url => url.startsWith("api/docs/search") ? { ok: true, status: 200, json: async () => ({ results: [] }) }
      : { ok: true, status: 200, body: { getReader: () => ({ read: () => new Promise(res => { step = () => { const d = parts.shift(); res(d ? { value: enc.encode(`data: {"choices":[{"delta":${d}}]}\n\n`), done: false } : { value: undefined, done: true }); }; }) }) } } });
    h.ctx.BTBar.snapshot = () => ({ engine: { max_context: 8192 }, live });
    const told = async () => { for (let i = 0; i < 5; i++) await new Promise(r => setImmediate(r)); h.flushRaf(); return h.ctx.BTBuddy.last.mood; };
    h.ctx.BTChat.toggle(); assert.equal(await told(), "idle");
    live = { state: "asleep" }; h.ctx.BTChat.sync(); assert.equal(await told(), "sleep");
    h.ta.value = "hello"; h.click(["data-send"]);
    assert.equal(await told(), "send");
    step(); assert.equal(await told(), "think");
    live = { state: "loading" }; h.ctx.BTChat.sync(); assert.equal(await told(), "load", "a load goes before the reply that waits for it");
    live = {}; step(); assert.equal(await told(), "write");
    step(); assert.equal(await told(), "done");
    h.click(["data-new"]); assert.equal(await told(), "idle");
    assert.equal(h.ctx.BTBuddy.last.empty, true);
  }
}

console.log("ok");
})().catch(e => { console.error(e); process.exit(1); });
