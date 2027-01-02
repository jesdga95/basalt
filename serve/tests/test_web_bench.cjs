"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { BENCH_ORDER, benchPayload, benchFiller, benchPrefillPayload, benchBody, benchSpec, benchTimings, benchRow } = require("../web/bench.js");

// fixed order: the drafter carries state across requests
assert.deepEqual(BENCH_ORDER, ["conv", "struct", "prose", "prefill"]);

// the payloads are bench.sh's, byte for byte (plus the model)
assert.deepEqual(benchPayload("conv", "m"), { model: "m", messages: [{ role: "user", content: "Explain how a B-tree differs from an LSM tree, with a worked example of each. About 600 words." }],
  max_tokens: 1200, temperature: 0.6, chat_template_kwargs: { enable_thinking: false } });
assert.deepEqual(benchPayload("prose", "m"), { model: "m", messages: [{ role: "user", content: "Write an essay on the Odyssey." }],
  max_tokens: 1200, temperature: 0.6, chat_template_kwargs: { enable_thinking: false } });
const st = benchPayload("struct", "m");
assert.equal(st.messages[0].content, 'Output a JSON array of 200 objects, no prose, no fence. Keys in order: "id" (1..200), "name" ("item_"+id), "category" (cycle alpha,beta,gamma,delta), "value" (id*7), "active" (true if id even), "tags" (["t1","t2"]). Start with [ end with ].');
assert.equal(st.max_tokens, 8192); assert.equal(st.temperature, 0); assert.deepEqual(st.chat_template_kwargs, { enable_thinking: false });
// and they match the rig's script when it is on this machine
const script = path.join(process.env.HOME || "", "tools", "bench.sh");
if (fs.existsSync(script)) {
  const src = fs.readFileSync(script, "utf8");
  for (const id of ["conv", "prose"]) assert.ok(src.includes(benchPayload(id, "").messages[0].content), `${id} prompt differs from bench.sh`);
  assert.ok(src.includes(st.messages[0].content.replace(/"/g, '\\"')), "struct prompt differs from bench.sh");
}

// prefill: ~40k deterministic characters, nonce first, question last
const f = benchFiller();
assert.equal(f.length, 32700);
assert.equal(f, benchFiller());
assert.ok(/^[\x09\x0a\x20-\x7e]+$/.test(f), "plain ASCII");
const p = benchPrefillPayload("m", 1234567);
assert.ok(p.messages[0].content.startsWith("Document 1234567:\n") && p.messages[0].content.endsWith("\n\nIn one sentence, what is this document?"));
assert.equal(p.messages[0].content.length, "Document 1234567:\n".length + 32700 + "\n\nIn one sentence, what is this document?".length);
assert.equal(p.max_tokens, 32); assert.equal(p.temperature, 0); assert.deepEqual(p.chat_template_kwargs, { enable_thinking: false }); assert.equal(p.model, "m");
assert.notEqual(benchPrefillPayload("m", 1).messages[0].content, benchPrefillPayload("m", 2).messages[0].content, "the nonce defeats the prompt cache");
assert.deepEqual(benchBody("prefill", "m", 5), benchPrefillPayload("m", 5));
assert.deepEqual(benchBody("conv", "m", 5), benchPayload("conv", "m"));

// bench.sh report(): acceptance and len = n / (n - accepted); omitted without draft counters
const sp = benchSpec(1000, 400, 300);
assert.ok(Math.abs(sp.acc - 75) < 1e-9 && Math.abs(sp.len - 1000 / 700) < 1e-9);
assert.equal(benchSpec(1000, 0, 0), null);
assert.equal(benchSpec(100, 50, 100), null);

// timings: the server's when present
const T = benchTimings({ timings: { predicted_n: 7230, predicted_per_second: 250.5, prompt_n: 40, prompt_per_second: 900, draft_n: 5000, draft_n_accepted: 4000 }, usage: { completion_tokens: 7230, prompt_tokens: 40 } }, 30000);
assert.equal(T.n, 7230); assert.equal(T.tps, 250.5); assert.equal(T.est, false);
assert.ok(Math.abs(T.spec.acc - 80) < 1e-9 && Math.abs(T.spec.len - 7230 / 3230) < 1e-9);
assert.deepEqual(benchRow("struct", T), { tps: 250.5, n: 7230, acc: T.spec.acc, len: T.spec.len, est: false });
assert.deepEqual(benchRow("prefill", T), { tps: 900, n: 40, est: false });
// no draft counters, no spec
assert.equal(benchTimings({ timings: { predicted_n: 10, predicted_per_second: 5, prompt_n: 3, prompt_per_second: 9 } }, 1000).spec, null);
// fallback: usage over the wall clock, marked estimated
const E = benchTimings({ usage: { completion_tokens: 600, prompt_tokens: 16000 } }, 4000);
assert.equal(E.est, true); assert.equal(E.n, 600); assert.equal(E.tps, 150); assert.equal(E.promptN, 16000); assert.equal(E.promptTps, 4000); assert.equal(E.spec, null);
// a timings block with a null rate (the server has no engine clock) falls back per field
const P = benchTimings({ timings: { predicted_n: 100, predicted_per_second: null, prompt_n: 20, prompt_per_second: 50 }, usage: {} }, 2000);
assert.equal(P.tps, 50); assert.equal(P.promptTps, 50); assert.equal(P.est, true);
assert.equal(benchTimings({}, 1000), null);

// Bug 5: BTBench uses BTLock.key() when sessionStorage is unavailable (private browsing) and falls back when BTLock is absent
const vm = require("node:vm");
(async () => {
  const benchSrc = fs.readFileSync(path.join(__dirname, "../web/bench.js"), "utf8");
  function bootBench({ btLock, sessionStorage, window, urls = [] } = {}) {
    const authHeaders = [];
    const hostChildren = [];
    const makeNode = (tag = "div") => {
      const n = {
        tagName: tag.toUpperCase(),
        className: "",
        id: "",
        _innerHTML: "",
        buttons: {},
        set innerHTML(v) {
          this._innerHTML = String(v);
          this.buttons = {
            "#bn-close": makeNode("button"),
            "#bn-run": makeNode("button"),
            "#bn-cancel": makeNode("button"),
            ".bnp": makeNode("div"),
          };
        },
        get innerHTML() { return this._innerHTML; },
        addEventListener() {},
        focus() {},
        contains: () => false,
        remove() {},
        querySelector(sel) { return this.buttons[sel] || null; },
      };
      return n;
    };
    const ctx = {
      console,
      performance: { now: () => 10 },
      setInterval: () => 1,
      clearInterval() {},
      AbortController,
      sessionStorage,
      BTI18N: { t: k => k, onChange() {}, apply() {} },
      BTShare: { open() {} },
      document: {
        activeElement: null,
        body: { append(x) { hostChildren.push(x); } },
        createElement: makeNode,
        addEventListener() {},
        removeEventListener() {},
        contains: () => false,
      },
      fetch: async (url, opts) => {
        urls.push(url);
        authHeaders.push(opts.headers.Authorization || null);
        return {
          ok: true,
          status: 200,
          json: async () => ({ timings: { predicted_n: 10, predicted_per_second: 50, prompt_n: 10, prompt_per_second: 200 } }),
        };
      },
    };
    if (btLock !== undefined) ctx.BTLock = btLock;
    if (window !== undefined) ctx.window = window;
    vm.runInNewContext(benchSrc + "\nglobalThis.BTBench = BTBench;", ctx);
    return { ctx, hostChildren, authHeaders };
  }
  async function runBenchAuth(options) {
    const { ctx, hostChildren, authHeaders } = bootBench(options);
    ctx.BTBench.open(() => ({ ready: true, busy: false, model: "m", gpu: "g", cpu: "c", build: "b" }), true);
    const host = hostChildren.at(-1);
    await host.querySelector("#bn-run").onclick();
    return authHeaders;
  }

  // A busy rig holds the run. Closing mid-run cancels the first fixture.
  {
    const { ctx, hostChildren } = bootBench();
    const started = [];
    let busy = true;
    ctx.fetch = (url, opts) => new Promise((resolve, reject) => {
      started.push(opts.signal);
      opts.signal.addEventListener("abort", () => reject(new Error("cancelled")));
    });
    ctx.BTBench.open(() => ({ ready: true, busy, model: "m" }), true);
    const panel = hostChildren.at(-1);
    await panel.querySelector("#bn-run").onclick();
    assert.match(panel.innerHTML, /bench.waitIdle/);
    assert.equal(started.length, 0);
    busy = false;
    const run = panel.querySelector("#bn-run").onclick();
    ctx.BTBench.close();
    assert.equal(started.length, 1);
    assert.ok(started[0].aborted, "closing the dialog cancels the active fixture");
    await run;
  }

  // Closing or cancelling just as a fixture response resolves must not record results, advance, or reopen BTShare.
  {
    const okBody = { timings: { predicted_n: 10, predicted_per_second: 50, prompt_n: 10, prompt_per_second: 200 } };
    const saved = [], shared = [], calls = [];
    const storage = { getItem: () => null, setItem: (k, v) => saved.push([k, v]) };
    const { ctx, hostChildren } = bootBench({ sessionStorage: storage });
    ctx.BTShare.open = arg => shared.push(arg);
    let releaseLast, onLast;
    const lastPending = new Promise(resolve => { onLast = resolve; });
    ctx.fetch = async url => {
      calls.push(url);
      if (calls.length < 4) return { ok: true, status: 200, json: async () => okBody };
      return { ok: true, status: 200, json: () => new Promise(resolve => { releaseLast = () => resolve(okBody); onLast(); }) };
    };
    ctx.BTBench.open(() => ({ ready: true, busy: false, model: "m", gpu: "g", cpu: "c", build: "b" }), true);
    const panel = hostChildren.at(-1);
    const run = panel.querySelector("#bn-run").onclick();
    await lastPending;
    assert.equal(calls.length, 4);
    ctx.BTBench.close();
    releaseLast();
    await run;
    assert.equal(saved.length, 0, "closing as the last fixture resolves must not save results");
    assert.equal(shared.length, 0, "closing as the last fixture resolves must not reopen BTShare");
  }
  {
    const okBody = { timings: { predicted_n: 10, predicted_per_second: 50, prompt_n: 10, prompt_per_second: 200 } };
    const saved = [], shared = [], calls = [];
    const storage = { getItem: () => null, setItem: (k, v) => saved.push([k, v]) };
    const { ctx, hostChildren } = bootBench({ sessionStorage: storage });
    ctx.BTShare.open = arg => shared.push(arg);
    let releaseFirst, onFirst;
    const firstPending = new Promise(resolve => { onFirst = resolve; });
    ctx.fetch = async url => {
      calls.push(url);
      if (calls.length === 1) return { ok: true, status: 200, json: () => new Promise(resolve => { releaseFirst = () => resolve(okBody); onFirst(); }) };
      return { ok: true, status: 200, json: async () => okBody };
    };
    ctx.BTBench.open(() => ({ ready: true, busy: false, model: "m", gpu: "g", cpu: "c", build: "b" }), true);
    const panel = hostChildren.at(-1);
    const run = panel.querySelector("#bn-run").onclick();
    await firstPending;
    assert.equal(calls.length, 1);
    panel.querySelector("#bn-cancel").onclick();
    releaseFirst();
    await run;
    assert.equal(calls.length, 1, "cancelling as the first fixture resolves must not start later fixtures");
    assert.equal(saved.length, 0, "cancelling as a fixture resolves must not save results");
    assert.equal(shared.length, 0, "cancelling as a fixture resolves must not open BTShare");
    assert.match(panel.innerHTML, /bench.cancelled/);
  }

  const throwingStorage = {
    getItem() { throw new Error("SecurityError"); },
    setItem() { throw new Error("SecurityError"); },
  };
  const hPrivate = await runBenchAuth({ btLock: { key: () => "mem-bench-key" }, sessionStorage: throwingStorage });
  assert.equal(hPrivate.length, 4, "all 4 benchmark fixtures ran in private mode");
  assert.ok(hPrivate.every(h => h === "Bearer mem-bench-key"), `expected BTLock.key() auth header, got ${JSON.stringify(hPrivate)}`);

  const hFallback = await runBenchAuth({
    btLock: undefined,
    sessionStorage: { getItem: k => (k === "basalt.key" ? "stored-bench-key" : null), setItem() {} },
  });
  assert.equal(hFallback.length, 4);
  assert.ok(hFallback.every(h => h === "Bearer stored-bench-key"), `expected fallback sessionStorage key, got ${JSON.stringify(hFallback)}`);

  // split ports: the server gave the page the API origin (--web-port), and every fixture goes there
  const urls = [];
  await runBenchAuth({ btLock: { key: () => "k" }, sessionStorage: throwingStorage, window: { BT_API_ORIGIN: "http://box.lan:9080/" }, urls });
  assert.equal(urls.length, 4);
  assert.ok(urls.every(u => u === "http://box.lan:9080/v1/chat/completions"), urls.join(","));

  console.log("test_web_bench: ok");
})().catch(e => { console.error(e); process.exit(1); });
