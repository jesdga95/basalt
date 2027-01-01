// serve/tests/test_web_chat_extra.cjs - scroll-follow, reasoning replay, and Salty mood tests for test_web_chat.cjs.
"use strict";
const assert = require("node:assert/strict");

module.exports = async function runExtra(bootChat) {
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
};
