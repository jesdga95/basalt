"use strict";
/* Requests view (monitor.js): keyboard shortcut guards, stale async pull races, and toolsView escaping. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");

function makeEl(id = "") {
  const classes = new Set();
  const listeners = {};
  const attrs = {};
  return {
    id,
    value: "",
    textContent: "",
    innerHTML: "",
    hidden: false,
    scrollTop: 0,
    focused: 0,
    blurred: 0,
    dataset: {},
    style: {},
    classList: {
      add: (...cs) => cs.forEach(c => classes.add(c)),
      remove: (...cs) => cs.forEach(c => classes.delete(c)),
      contains: c => classes.has(c),
      toggle: (c, f) => { const on = f === undefined ? !classes.has(c) : !!f; on ? classes.add(c) : classes.delete(c); return on; },
    },
    addEventListener(type, fn) { (listeners[type] ||= []).push(fn); },
    dispatch(type, e) { for (const fn of listeners[type] || []) fn(e); },
    setAttribute(k, v) { attrs[k] = String(v); },
    getAttribute(k) { return attrs[k] ?? null; },
    focus() { this.focused++; },
    blur() { this.blurred++; },
    scrollIntoView() {},
    remove() {},
    select() {},
  };
}

function bootMonitor({ fetchImpl, i18nOverride, bar } = {}) {
  const els = new Map();
  const getEl = sel => {
    if (!els.has(sel)) els.set(sel, makeEl(sel.startsWith("#") ? sel.slice(1) : ""));
    return els.get(sel);
  };
  const docListeners = {};
  const enCtx = { window: {} };
  vm.runInNewContext(web("i18n-en.js"), enCtx);
  const en = enCtx.window.BASALT_LOCALES.en;
  const baseI18n = {
    onChange() {}, apply() {},
    t: (key, params) => {
      let s = en.strings[key] || key;
      if (params) s = s.replace(/\{(\w+)\}/g, (m, k) => (params[k] != null ? params[k] : m));
      return s;
    },
    stateLabel: s => en.states[s] || ((s || "idle").charAt(0).toUpperCase() + (s || "idle").slice(1)),
    num: (v, d) => v.toLocaleString("en-US", { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }),
    tag: "en-US",
    lang: "en",
  };
  let copiedText = null;
  const ctx = {
    console,
    Date,
    encodeURIComponent,
    isSecureContext: true,
    navigator: { clipboard: { writeText: async txt => { copiedText = txt; } } },
    matchMedia: () => ({ matches: false }),
    setTimeout: () => 1,
    clearTimeout() {},
    fetch: fetchImpl || (() => new Promise(() => {})),
    BTLock: { key: () => "k", show() {}, hide() {} },
    ...(bar ? { BTBar: bar } : {}),
    BTI18N: i18nOverride ? { ...baseI18n, ...i18nOverride } : baseI18n,
    document: {
      body: { append() {} },
      querySelector: sel => (sel.startsWith(".mon-row") ? null : getEl(sel)),
      querySelectorAll: () => [],
      createElement: tag => makeEl(tag),
      addEventListener(type, fn) { (docListeners[type] ||= []).push(fn); },
      removeEventListener(type, fn) {
        if (!docListeners[type]) return;
        docListeners[type] = docListeners[type].filter(x => x !== fn);
      },
    },
  };
  // Expose the reader inside its closure only in this test context.
  const source = web("monitor.js").replace("return { start, stop, unlocked, state };", `
    globalThis.reader = { turns, counts, plain, call, turn, readView, toolsView, rawView, colophon, side,
                          unfolded, setView: v => { view = v; } };
    return { start, stop, unlocked, state };`);
  vm.runInNewContext(source, ctx);
  const view = ctx.BTViews.requests;
  const fireKey = (key, target, extra = {}) => {
    let prevented = false;
    const e = { key, target, metaKey: false, ctrlKey: false, altKey: false, preventDefault() { prevented = true; }, ...extra };
    for (const fn of [...(docListeners.keydown || [])]) fn(e);
    return { prevented, e };
  };
  const clickRow = id => {
    const btn = { dataset: { id }, closest: sel => (sel === ".mon-row" ? btn : null) };
    getEl("#rows").dispatch("click", { target: btn });
  };
  const clickTab = tab => {
    const btn = { dataset: { t: tab }, closest: sel => (sel === "button[data-t]" ? btn : null) };
    getEl("#mtabs").dispatch("click", { target: btn });
  };
  return { ctx, view, getEl, fireKey, clickRow, clickTab, getCopied: () => copiedText, resetCopied: () => { copiedText = null; } };
}

function checkPayloads() {
  const api = bootMonitor().ctx.reader;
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
}
checkPayloads();

function deferred() {
  let resolve, reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

const okJson = obj => ({ ok: true, status: 200, json: async () => obj });
const flush = () => new Promise(r => setImmediate(r));

const reqRecord = (id, extra = {}) => ({
  id,
  path: `/v1/chat/completions#${id}`,
  model: `model-${id}`,
  state: "completed",
  started_at: 1700000000,
  wallclock_s: 1.25,
  http_status: 200,
  input: JSON.stringify({ messages: [{ role: "user", content: `prompt ${id}` }] }),
  output: `answer ${id}`,
  tools: [],
  usage: { prompt_tokens: 10, completion_tokens: 20 },
  timings: { predicted_per_second: 100 },
  ...extra,
});

(async () => {
  // A slow poll begun before reconnecting must not displace the newly selected request.
  {
    const old = deferred(), fresh = reqRecord("new");
    let polls = 0;
    const list = record => okJson({ requests: [record], capacity: 10, in_flight: 0 });
    const m = bootMonitor({ fetchImpl: async url => url !== "api/monitor" ? okJson(fresh) : ++polls === 1 ? old.promise : list(fresh) });
    m.view.start();
    m.view.unlocked();
    await flush();
    assert.match(m.getEl("#d-body").innerHTML, /answer new/);
    old.resolve(list(reqRecord("old"))); await flush();
    assert.match(m.getEl("#rows").innerHTML, /data-id="new"/);
    assert.doesNotMatch(m.getEl("#rows").innerHTML, /data-id="old"/);
    m.view.stop();
  }

  {
    let disabled = false;
    const m = bootMonitor({ fetchImpl: async url => {
      if (disabled) return okJson({ enabled: false, requests: [], capacity: 0, in_flight: 1 });
      return okJson(url === "api/monitor" ? { requests: [reqRecord("r1")], capacity: 100, in_flight: 0 } : reqRecord("r1"));
    } });
    m.view.start();
    await flush();
    assert.ok(m.getEl("#d-body").innerHTML.includes("answer r1"));
    disabled = true;
    m.view.unlocked();
    await flush();
    assert.ok(m.getEl("#rows").innerHTML.includes("Request monitoring is off"));
    assert.equal(m.getEl("#clear").disabled, true);
    assert.equal(m.getEl("#d-body").innerHTML, "");
    assert.equal(m.getEl("#sel").hidden, true);
    m.view.stop();
  }
  /* ---- 1. Bug 2: onKey guards inputs, textareas, selects, contenteditable, topbar, chat drawer, dialogs ---- */
  {
    const listData = { requests: [reqRecord("r1"), reqRecord("r2")], capacity: 50, in_flight: 0 };
    const m = bootMonitor({
      fetchImpl: async url => {
        if (url === "api/monitor") return okJson(listData);
        if (url === "api/monitor?id=r1") return okJson(reqRecord("r1"));
        if (url === "api/monitor?id=r2") return okJson(reqRecord("r2"));
        throw new Error(`unexpected url ${url}`);
      },
    });
    m.view.start();
    await flush();
    assert.ok(m.getEl("#d-kick").innerHTML.includes("model-r1"), "initial newest request r1 loaded");
    m.getEl("#read").classList.add("open");

    const guardedTokens = ["textarea", "select", "[contenteditable]", ".top", "#chat", ".chat-drawer", "dialog", "[role=\"dialog\"]", "input"];
    for (const token of guardedTokens) {
      let blurred = 0;
      const target = {
        id: token === "input" ? "key" : "",
        blur() { blurred++; },
        closest(sel) { return sel.includes(token) ? this : null; },
      };
      for (const k of ["j", "k", "ArrowDown", "ArrowUp", "/", "c", "1", "2", "3", "4", "Escape"]) {
        m.resetCopied();
        const beforeFocus = m.getEl("#search").focused;
        const { prevented } = m.fireKey(k, target);
        await flush();
        assert.equal(prevented, false, `${token}: key ${k} must not be prevented`);
        assert.equal(m.getEl("#search").focused, beforeFocus, `${token}: key ${k} must not focus #search`);
        assert.equal(m.getCopied(), null, `${token}: key ${k} must not trigger copy`);
        assert.ok(m.getEl("#read").classList.contains("open"), `${token}: key ${k} must not close #read`);
        assert.ok(m.getEl("#d-kick").innerHTML.includes("model-r1"), `${token}: key ${k} must not change selection`);
        assert.ok(m.getEl("#mtabs").innerHTML.includes('data-t="read" aria-selected="true"'), `${token}: key ${k} must not switch tabs`);
      }
      assert.equal(blurred, 0, `${token}: Escape outside #search must not blur`);
    }

    // #search still blurs on Escape and ignores other shortcuts
    let searchBlurred = 0;
    const searchTarget = {
      id: "search",
      blur() { searchBlurred++; },
      closest(sel) { return sel.includes("input") ? this : null; },
    };
    assert.equal(m.fireKey("j", searchTarget).prevented, false);
    assert.equal(searchBlurred, 0);
    m.fireKey("Escape", searchTarget);
    assert.equal(searchBlurred, 1, "Escape in #search blurs #search");
    assert.ok(m.getEl("#read").classList.contains("open"), "Escape in #search does not close #read");

    // Regular page target still handles j, 2, c, /, Escape
    const bodyTarget = { id: "", closest: () => null };
    assert.equal(m.fireKey("j", bodyTarget).prevented, true);
    await flush();
    assert.ok(m.getEl("#d-kick").innerHTML.includes("model-r2"), "j moves selection to r2");
    m.fireKey("2", bodyTarget);
    assert.ok(m.getEl("#mtabs").innerHTML.includes('data-t="tools" aria-selected="true"'), "2 switches to tools tab");
    m.resetCopied();
    m.fireKey("c", bodyTarget);
    await flush();
    assert.equal(m.getCopied(), "answer r2", "c copies current detail");
    const f0 = m.getEl("#search").focused;
    assert.equal(m.fireKey("/", bodyTarget).prevented, true);
    assert.equal(m.getEl("#search").focused, f0 + 1, "/ focuses #search");
    m.fireKey("Escape", bodyTarget);
    assert.ok(!m.getEl("#read").classList.contains("open"), "Escape on page closes #read");
    m.view.stop();
  }

  /* ---- 2. Bug 3a: pull(id) stale resolve & stale reject must NOT clobber current detail/selection ---- */
  {
    const pulls = {};
    const listData = { requests: [reqRecord("r1"), reqRecord("r2")], capacity: 50, in_flight: 0 };
    const m = bootMonitor({
      fetchImpl: url => {
        if (url === "api/monitor") return Promise.resolve(okJson(listData));
        const d = deferred();
        (pulls[url] ||= []).push(d);
        return d.promise;
      },
    });
    m.view.start();
    await flush();
    // Initial auto-pick starts pull("r1")
    assert.equal(pulls["api/monitor?id=r1"].length, 1);

    // User rapidly clicks r2 before r1 returns
    m.clickRow("r2");
    await flush();
    assert.equal(pulls["api/monitor?id=r2"].length, 1);

    // r2 resolves FIRST
    pulls["api/monitor?id=r2"][0].resolve(okJson(reqRecord("r2", { output: "fresh r2" })));
    await flush();
    assert.ok(m.getEl("#d-kick").innerHTML.includes("model-r2"));
    assert.ok(m.getEl("#d-body").innerHTML.includes("fresh r2"));

    // Stale r1 resolves SECOND -> must NOT overwrite global detail
    pulls["api/monitor?id=r1"][0].resolve(okJson(reqRecord("r1", { output: "stale r1" })));
    await flush();
    // Switch tabs to force drawDetail() to re-render from global `detail`
    m.clickTab("input");
    assert.ok(m.getEl("#d-kick").innerHTML.includes("model-r2"), "stale r1 resolve must not corrupt detail");
    assert.ok(m.getEl("#d-body").innerHTML.includes("prompt r2"), "input tab still renders r2 detail");

    // Stale r1 rejects AFTER moving to r2 -> must NOT clear selected/detail
    m.clickRow("r1");
    await flush();
    m.clickRow("r2");
    await flush();
    pulls["api/monitor?id=r2"][1].resolve(okJson(reqRecord("r2", { output: "second r2" })));
    await flush();
    pulls["api/monitor?id=r1"][1].reject(new Error("HTTP 404"));
    await flush();
    assert.equal(m.getEl("#sel").hidden, false, "stale r1 error must not hide selected r2");
    assert.ok(m.getEl("#d-kick").innerHTML.includes("model-r2"), "stale r1 error must not clear r2");

    // Same-id race: r1 -> r2 -> r1, newer r1 resolves before older r1
    m.clickRow("r1"); // pulls r1 [2]
    m.clickRow("r2"); // pulls r2 [2]
    m.clickRow("r1"); // pulls r1 [3]
    await flush();
    pulls["api/monitor?id=r1"][3].resolve(okJson(reqRecord("r1", { output: "newer r1" })));
    await flush();
    m.clickTab("read");
    assert.ok(m.getEl("#d-body").innerHTML.includes("newer r1"));
    pulls["api/monitor?id=r1"][2].resolve(okJson(reqRecord("r1", { output: "older r1" })));
    await flush();
    m.clickTab("input");
    m.clickTab("read");
    assert.ok(m.getEl("#d-body").innerHTML.includes("newer r1"), "older same-id pull must not overwrite newer detail");

    // stop() while pull is in flight: neither resolve nor reject mutates state
    m.clickRow("r2"); // pulls r2 [3]
    m.view.stop();
    pulls["api/monitor?id=r2"][3].resolve(okJson(reqRecord("r2", { output: "after stop" })));
    await flush();
    assert.ok(!m.getEl("#d-body").innerHTML.includes("after stop"), "pull resolving after stop() is ignored");

    // Active selected pull rejecting DOES clear detail/selected
    m.view.start();
    await flush();
    const latestR2 = pulls["api/monitor?id=r2"].at(-1);
    latestR2.reject(new Error("gone"));
    await flush();
    assert.equal(m.getEl("#sel").hidden, true, "active pull failure clears detail");
    m.view.stop();
  }

  /* ---- 3. Bug 3b: toolsView does NOT double-escape required/optional i18n strings ---- */
  {
    const toolReq = reqRecord("t1", {
      tools: [{
        name: "search_docs",
        description: "Find <docs> & guides",
        params: [
          { name: "query", type: "string", required: true, description: "a & b" },
          { name: "limit", type: "int", required: false, description: "" },
        ],
      }],
    });
    const m = bootMonitor({
      fetchImpl: async url => okJson(url === "api/monitor" ? { requests: [toolReq], capacity: 10, in_flight: 0 } : toolReq),
      i18nOverride: {
        t: key => key === "monitor.tools.required" ? "req & <1>" : key === "monitor.tools.optional" ? 'opt & "2"' : key,
      },
    });
    m.view.start();
    await flush();
    m.clickTab("tools");
    const html = m.getEl("#d-body").innerHTML;
    assert.ok(html.includes("<span>string · req &amp; &lt;1&gt;</span>"), `expected single-escaped required label, got: ${html}`);
    assert.ok(html.includes("<span>int · opt &amp; &quot;2&quot;</span>"), `expected single-escaped optional label, got: ${html}`);
    assert.ok(!html.includes("&amp;amp;") && !html.includes("&amp;lt;") && !html.includes("&amp;quot;"), `double-escaped entity found: ${html}`);
    m.view.stop();
  }

  /* ---- 4. the list names each request's model only while two or more models are loaded ---- */
  {
    let snap = { live: { state: "idle" } };
    const m = bootMonitor({
      fetchImpl: async url => okJson(url === "api/monitor" ? { requests: [reqRecord("a1"), reqRecord("b1", { model: "Other<b>" })], capacity: 10, in_flight: 0 } : reqRecord("a1")),
      bar: { snapshot: () => snap },
    });
    m.view.start();
    await flush();
    const meta = () => [...m.getEl("#rows").innerHTML.matchAll(/<span class="meta">([^<]*(?:<(?!\/span>)[^<]*)*)<\/span>/g)].map(x => x[1]);
    assert.equal(meta().length, 2);
    assert.ok(meta().every(x => !x.includes("model-a1") && !x.includes("Other")), `one model: no model names, got ${meta()}`);
    snap = { live: { state: "generating", models: [{ model: "model-a1", state: "generating" }, { model: "Other<b>", state: "idle" }] } };
    m.view.state(snap);                                       // the stream's next state redraws the list
    assert.ok(meta()[0].includes(" · model-a1 · "), `two models: the row names its model, got ${meta()[0]}`);
    assert.ok(meta()[1].includes(" · Other&lt;b&gt; · "), `the model name is escaped, got ${meta()[1]}`);
    snap = { live: { state: "idle" } };
    m.view.state(snap);
    assert.ok(meta().every(x => !x.includes("model-a1")), "back to one model: the names go");
    m.view.stop();
  }

  console.log("Web monitor: passed");
})().catch(e => { console.error(e); process.exit(1); });
