"use strict";
// The request monitor's reader: what monitor.js makes of the two APIs' payloads, and what the panes draw.
// monitor.js is a browser script with no exports, so it runs in a vm over a stub DOM with the English
// dictionary, as test_console_page.py does for app.js; the pieces under test are read off that context.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const webDir = path.join(__dirname, "../web");
const read = f => fs.readFileSync(path.join(webDir, f), "utf8");

// any element: every property is another stub, every assignment is accepted, every call returns a stub
const el = () => new Proxy(function () {}, {
  get: (t, k) => k === "classList" ? { toggle() {}, add() {}, remove() {}, contains: () => false }
    : ["style", "dataset"].includes(k) ? {}
    : k === "querySelectorAll" ? () => [] : k === "querySelector" ? () => null
    : typeof k === "symbol" ? undefined : el(),
  set: () => true, apply: () => el() });

const ctx = {
  document: { querySelector: () => el(), querySelectorAll: () => [], addEventListener() {},
    createElement: () => el(), body: { append() {} }, execCommand: () => true },
  sessionStorage: { getItem: () => null, setItem() {} },
  location: { host: "", hash: "" },
  fetch: () => new Promise(() => {}),   // refresh() waits on the feed, so nothing polls while the test runs
  matchMedia: () => ({ matches: false }),
  navigator: {}, isSecureContext: false,
  setTimeout() {}, clearTimeout() {},
  window: { addEventListener() {} }, console,
};

const enCtx = { window: {} };
vm.runInNewContext(read("i18n-en.js"), enCtx);
const en = enCtx.window.BASALT_LOCALES.en;
ctx.BTI18N = {
  t: (key, params) => {
    let s = en.strings[key] || key;
    if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => params[k] != null ? params[k] : m);
    return s;
  },
  stateLabel: s => en.states[s] || ((s || "idle").charAt(0).toUpperCase() + (s || "idle").slice(1)),
  num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
  date: (ts, opts) => new Date(ts).toLocaleDateString("en-US", opts),
  tag: "en-US", lang: "en",
};

vm.runInNewContext(read("monitor.js") + `
  globalThis.api = {
    turns, counts, plain, call, turn, readView, toolsView, rawView, colophon, side,
    unfolded, setView: v => { view = v; },
  };`, ctx);
const api = ctx.api;

// ---- a conversation is read as the turns the client sent ----
const openai = { input: JSON.stringify({ model: "m", messages: [
  { role: "system", content: "Be brief." },
  { role: "user", content: "Hi" },
  { role: "assistant", content: "Hello" },
  { role: "tool", content: "42" },
] }) };
const oa = api.turns(openai);
assert.deepEqual([...oa.map(t => t[0])], ["system", "user", "assistant", "Tool result"]);
assert.deepEqual([...oa.map(t => t[1])], ["Be brief.", "Hi", "Hello", "42"]);
assert.deepEqual([...oa.map(t => !!t[2])], [false, true, false, false], "only the user's own text is a question");
assert.equal(oa[3][3], "tool", "a tool message is a tool turn");

// top-level system and instructions both read as the system turn
assert.deepEqual([...api.turns({ input: JSON.stringify({ system: "S", instructions: "I" }) }).map(t => [t[0], t[1]])],
  [["system", "S"], ["system", "I"]]);

// a plain completion's prompt is the question
const completion = api.turns({ input: JSON.stringify({ prompt: "Once upon" }) });
assert.deepEqual([...completion.map(t => [t[0], t[1], !!t[2]])], [["prompt", "Once upon", true]]);

// the Responses API: function calls and their outputs become tool turns, arguments laid out as JSON
const responses = api.turns({ input: JSON.stringify({ input: [
  { type: "function_call", name: "lookup", arguments: '{"q":1}' },
  { type: "function_call_output", output: "found" },
] }) });
assert.deepEqual([...responses.map(t => [t[0], t[3]])], [["Tool call", "tool"], ["Tool result", "tool"]]);
assert.equal(responses[0][1], `lookup\n${JSON.stringify({ q: 1 }, null, 2)}`);

// a string input is one user turn
assert.deepEqual([...api.turns({ input: JSON.stringify({ input: "Just this" }) }).map(t => [t[0], t[1]])], [["user", "Just this"]]);

// Anthropic blocks: text stays one turn, each tool block its own, and the turn after a tool starts a new one
const anthropic = api.turns({ input: JSON.stringify({ messages: [{ role: "user", content: [
  { type: "text", text: "Read it" },
  { type: "tool_use", name: "f", input: { a: 1 } },
  { type: "tool_result", content: "ok" },
  { type: "text", text: "Then this" },
] }] }) });
assert.deepEqual([...anthropic.map(t => [t[0], t[1]])],
  [["user", "Read it"], ["Tool call", `f\n${JSON.stringify({ a: 1 }, null, 2)}`], ["Tool result", "ok"], ["user", "Then this"]]);

// a body that is not the JSON the monitor wrote reads as no conversation at all
assert.equal(api.turns({ input: "{cut" }), null);

// images keep a marker; a cut-off call keeps the text as sent rather than pretending to be JSON
assert.equal(api.plain([{ type: "image_url", image_url: { url: "x" } }]), "[image]");
assert.equal(api.call("f", '{"a":'), 'f\n{"a":', "a cut-off call keeps its text instead of pretending to be JSON");

// ---- the counts, under either API's names ----
const openaiCounts = api.counts({ usage: { prompt_tokens: 100, completion_tokens: 20,
  completion_tokens_details: { reasoning_tokens: 7 }, prompt_tokens_details: { cached_tokens: 60 } },
  timings: { predicted_per_second: 200, cache_n: 60 } });
assert.deepEqual({ ...openaiCounts }, { prompt: 100, cached: 60, out: 20, thinking: 7, rate: 200, read: null });
const anthropicCounts = api.counts({ usage: { input_tokens: 50, output_tokens: 10, cache_read_input_tokens: 20 } });
assert.deepEqual({ ...anthropicCounts }, { prompt: 50, cached: 20, out: 10, thinking: undefined, rate: undefined, read: null });
// the prompt read the engine timed, in seconds
assert.equal(api.counts({ timings: { prompt_ms: 300 } }).read, 0.3);

// ---- what a turn draws ----
const plainTurn = api.turn("user", "<img src=x onerror=alert(1)>", "k1");
assert.ok(plainTurn.includes("&lt;img"), "the text is escaped");
assert.ok(!plainTurn.includes("<img"), "no markup from the payload reaches the page");
assert.ok(plainTurn.includes('class="txt"'), "a short turn is not folded");

// a long turn folds, says how much there is, and stays open once the reader opens it
const long = "x".repeat(1000);
const folded = api.turn("user", long, "k2");
assert.ok(folded.includes('class="txt fold"'), "a long turn folds");
assert.ok(folded.includes("Show all 1,000 characters"), folded);
api.unfolded.add("k2");
assert.ok(!api.turn("user", long, "k2").includes("fold"), "an opened turn stays open");
api.unfolded.delete("k2");

// ---- the panes ----
const request = { id: "r1", path: "/v1/chat/completions", model: "m", started_at: 0, state: "completed",
  input: JSON.stringify({ messages: [{ role: "user", content: "Hi" }] }), output: "Hello", stream: true, http_status: 200 };

api.setView("input");
assert.ok(api.rawView({ ...request, input_truncated: true }).includes("The body as it arrived, cut short in this view."));
api.setView("response");
assert.ok(api.rawView({ ...request, response: null }).includes("Streamed:"), "a streamed reply has no single body to show");
assert.ok(api.rawView({ ...request, response: '{"ok":true}' }).includes("&quot;ok&quot;"), "the response body is escaped JSON");
api.setView("read");

const readHtml = api.readView(request);
assert.ok(readHtml.includes(">Hello<"), "the answer is drawn");
assert.ok(readHtml.includes('class="mon-tx"'));
assert.ok(api.readView({ ...request, input_truncated: true, output_truncated: true }).includes("Cut short in this view"));

// a request that has not answered yet says what it is waiting for
const waiting = api.readView({ ...request, state: "generating", output: null });
assert.ok(waiting.includes("Waiting for the first token."), waiting);
const empty = api.readView({ ...request, state: "completed", output: null });
assert.ok(empty.includes("No text recorded."), empty);

// the tools the request offered
assert.ok(api.toolsView({}).includes("This request offered no tools."));
const tools = api.toolsView({ tools: [
  { name: "read", description: "Reads a file", params: [{ name: "path", type: "string", required: true, description: "Where" }] },
  { name: "now", params: [] },
] });
assert.ok(tools.includes("read") && tools.includes("Reads a file"));
assert.ok(tools.includes("string \u00b7 required"), tools);
assert.ok(tools.includes("No parameters."));

// the colophon says how the request went, in the order the header reads
const said = api.colophon({ state: "completed", stream: true, http_status: 200, wallclock_s: 1.5, first_token_s: 0.02,
  usage: { completion_tokens: 20 }, timings: { predicted_per_second: 200 } });
assert.equal(said, "Answered in 1.50 s. The first token came after 20 ms. Then 20 tokens at 200 tok/s. Streamed, HTTP 200.");
assert.equal(api.colophon({ state: "error", http_status: 500, wallclock_s: 0.1 }), "Refused with HTTP 500 after 100 ms.");

// the side figures read the same counts
const figures = api.side({ ...request, first_token_s: 0.02, wallclock_s: 1.5,
  usage: { prompt_tokens: 100, completion_tokens: 20 }, timings: { predicted_per_second: 200 } });
assert.ok(figures.includes("200<small>tok/s</small>"), figures);
assert.ok(figures.includes("<dd class=\"\">100</dd>"), figures);
assert.ok(figures.includes("/v1/chat/completions") || figures.includes('class="">r1</dd>'), figures);

console.log("Web monitor reader: passed");
