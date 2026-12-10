"use strict";
const assert = require("node:assert/strict");
const { chatRender, chatSplit, chatFrames } = require("../web/chat.js");

const h = chatRender("hi <img src=x onerror=1> `a<b`\n\n- one\n- two\n\n1. x\n\n```js\nif (a<b) { \"q\" }\n```");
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
console.log("ok");
