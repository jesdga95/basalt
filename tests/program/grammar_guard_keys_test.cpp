// tests/program/grammar_guard_keys_test.cpp - grammar_guard_test cases: duplicate JSON object key blocking and deadlock avoidance (CPU only).
#include "grammar_guard_fixture.hpp"

namespace grammar_guard_test {
namespace {

ToolForm json_call_form() {
    ToolForm f;
    f.call_open = "[TOOL_CALLS]";
    f.fn_mid = "[ARGS]";
    f.json_args = true;
    f.trigger = f.call_open;
    return f;
}

// Single-char printable ASCII (0..94), "\n" (95), [TOOL_CALLS] (96), [ARGS] (97), [END] (98),
// plus optional extra multi-byte tokens starting at 99.
PackVocab build_json_call_vocab(const std::vector<std::string>& extra = {}) {
    std::vector<std::string> bytes;
    for (int c = 32; c <= 126; ++c) bytes.push_back(std::string(1, (char) c));
    bytes.push_back("\n");             // 95
    bytes.push_back("[TOOL_CALLS]");   // 96
    bytes.push_back("[ARGS]");         // 97
    bytes.push_back("");               // 98: end
    for (const std::string& e : extra) bytes.push_back(e);
    PackVocab pv;
    pv.vocab = std::make_shared<const Vocab>(std::move(bytes), std::vector<int32_t>{98});
    pv.framing = {96, 97};
    return pv;
}

std::vector<int32_t> encode_call(std::string_view s) {
    std::vector<int32_t> out;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 12, "[TOOL_CALLS]") == 0) { out.push_back(96); i += 12; continue; }
        if (s.compare(i, 6, "[ARGS]") == 0) { out.push_back(97); i += 6; continue; }
        if (s[i] == '\n') { out.push_back(95); ++i; continue; }
        out.push_back((int32_t) (unsigned char) s[i] - 32);
        ++i;
    }
    return out;
}

int scan_call(Guard& g, std::string_view s) {
    const auto ids = encode_call(s);
    return g.scan(ids.data(), (int) ids.size(), 0);
}

int32_t cid(char c) { return c == '\n' ? 95 : (int32_t) (unsigned char) c - 32; }

}  // namespace

void guard_keys_cases(std::string& err) {
    const ToolForm saved_tf = tool_form();
    const ReplyForm saved_rf = reply_form();
    set_tool_form(json_call_form());
    set_reply_form(ReplyForm());

    const PackVocab pv = build_json_call_vocab();

    // 1) Closed schema with optional key: once the sole optional key is used, comma is forbidden and redraw picks '}'.
    {
        const std::string req =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"play","parameters":{"type":"object",)"
            R"("properties":{"query":{"type":"string"},"media_player":{"type":"string"}},)"
            R"("required":["query"],"additionalProperties":false}}}],"tool_choice":"auto"})";
        Guard g(pv);
        CHECK(g.begin(req, nullptr, 0, err) && g.on());
        CHECK(scan_call(g, R"([TOOL_CALLS]play[ARGS]{"query":"jazz","media_player":"a")") == -1);
        const int32_t comma[] = {cid(',')};
        CHECK(g.scan(comma, 1, 0) == 0);   // both declared keys already seen: no non-duplicate key remains
        Draws d{{cid('}')}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == cid('}'));
        CHECK(!d.allows(cid(',')) && d.allows(cid('}')));
        const int32_t end_tok[] = {98};
        CHECK(g.scan(end_tok, 1, 0) == -1);

        // Optional key before required key: comma stays allowed for required key, but repeating optional key is refused.
        Guard g2(pv);
        CHECK(g2.begin(req, nullptr, 0, err));
        CHECK(scan_call(g2, R"([TOOL_CALLS]play[ARGS]{"media_player":"a",")") == -1);
        const int32_t dup_m[] = {cid('m')};
        CHECK(g2.scan(dup_m, 1, 0) == 0);
        Draws d2{{cid('q')}, {}, {}};
        CHECK(g2.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == cid('q'));
        CHECK(!d2.allows(cid('m')) && d2.allows(cid('q')));
        CHECK(scan_call(g2, R"(uery":"jazz"})") == -1);
    }

    // 2) Shared-prefix optional keys (single and multi-key prefix traps) + proper-prefix keys ("a" vs "ab").
    {
        const std::string shared_req =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"play","parameters":{"type":"object",)"
            R"("properties":{"media_player":{"type":"string"},"media_volume":{"type":"integer"}},)"
            R"("additionalProperties":false}}}],"tool_choice":"auto"})";
        Guard g(pv);
        CHECK(g.begin(shared_req, nullptr, 0, err));
        CHECK(scan_call(g, R"([TOOL_CALLS]play[ARGS]{"media_player":"a","media_)") == -1);
        const int32_t bad_p[] = {cid('p')};
        CHECK(g.scan(bad_p, 1, 0) == 0);   // "media_p" would force already-seen "media_player"
        Draws d{{cid('v')}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == cid('v'));
        CHECK(!d.allows(cid('p')) && d.allows(cid('v')));
        CHECK(scan_call(g, R"(olume":5)") == -1);
        const int32_t comma[] = {cid(',')};
        CHECK(g.scan(comma, 1, 0) == 0);   // all keys exhausted
        CHECK(scan_call(g, "}") == -1);

        // Multi-key prefix trap: "ab1" and "ab2" both seen, "cd" remaining -> "a" must be rejected immediately.
        const std::string multi_req =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
            R"("properties":{"ab1":{"type":"integer"},"ab2":{"type":"integer"},"cd":{"type":"integer"}},)"
            R"("additionalProperties":false}}}],"tool_choice":"auto"})";
        Guard gm(pv);
        CHECK(gm.begin(multi_req, nullptr, 0, err));
        CHECK(scan_call(gm, R"([TOOL_CALLS]f[ARGS]{"ab1":1,"ab2":2,")") == -1);
        const int32_t bad_a[] = {cid('a')};
        CHECK(gm.scan(bad_a, 1, 0) == 0);
        Draws dm{{cid('c')}, {}, {}};
        CHECK(gm.redraw({}, dm.draw(), dm.read(), tok) == Redraw::drawn && tok == cid('c'));
        CHECK(!dm.allows(cid('a')) && dm.allows(cid('c')));
        CHECK(scan_call(gm, R"(d":3})") == -1);

        // Proper-prefix keys: "a" and "ab" (both orders).
        const std::string pfx_req =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
            R"("properties":{"a":{"type":"integer"},"ab":{"type":"integer"}},)"
            R"("additionalProperties":false}}}],"tool_choice":"auto"})";
        Guard gp1(pv);
        CHECK(gp1.begin(pfx_req, nullptr, 0, err));
        CHECK(scan_call(gp1, R"([TOOL_CALLS]f[ARGS]{"a":1,"a)") == -1);   // "a" allowed because "ab" still fresh
        const int32_t q[] = {cid('"')};
        CHECK(gp1.scan(q, 1, 0) == 0);                                     // closing "a" refused
        Draws dp1{{cid('b')}, {}, {}};
        CHECK(gp1.redraw({}, dp1.draw(), dp1.read(), tok) == Redraw::drawn && tok == cid('b'));
        CHECK(!dp1.allows(cid('"')) && dp1.allows(cid('b')));
        CHECK(scan_call(gp1, R"(":2})") == -1);

        Guard gp2(pv);
        CHECK(gp2.begin(pfx_req, nullptr, 0, err));
        CHECK(scan_call(gp2, R"([TOOL_CALLS]f[ARGS]{"ab":1,"a)") == -1);   // "a" allowed because "a" itself is fresh
        const int32_t b_tok[] = {cid('b')};
        CHECK(gp2.scan(b_tok, 1, 0) == 0);                                 // "ab" refused immediately on 'b'
        Draws dp2{{cid('"')}, {}, {}};
        CHECK(gp2.redraw({}, dp2.draw(), dp2.read(), tok) == Redraw::drawn && tok == cid('"'));
        CHECK(dp2.allows(cid('"')) && !dp2.allows(cid('b')));
        CHECK(scan_call(gp2, ":2}") == -1);
    }

    // 3) additionalProperties, nested free-form objects, escape normalization (\uXXXX, \/, surrogate pairs), and empty key.
    {
        const std::string open_req =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
            R"("properties":{"city":{"type":"string"},"meta":{"type":"object"}},)"
            R"("required":["city"],"additionalProperties":true}}}],"tool_choice":"auto"})";
        // A long additional key stays valid, and a second copy is rejected only when it closes.
        {
            Guard g(pv);
            CHECK(g.begin(open_req, nullptr, 0, err));
            const std::string key(64, 'a');
            CHECK(scan_call(g, R"([TOOL_CALLS]f[ARGS]{"city":"a",")" + key + R"(":1,")" + key) == -1);
            CHECK(scan_call(g, "\"") == 0);
        }
        // Unicode-escaped duplicate of required key ("city" vs "\u0063ity")
        {
            Guard g(pv);
            CHECK(g.begin(open_req, nullptr, 0, err));
            CHECK(scan_call(g, R"([TOOL_CALLS]f[ARGS]{"city":"a","\u0063ity)") == -1);
            const int32_t q[] = {cid('"')};
            CHECK(g.scan(q, 1, 0) == 0);   // closing quote would duplicate "city"
            Draws d{{cid('2')}, {}, {}};
            int32_t tok = -1;
            CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == cid('2'));
            CHECK(!d.allows(cid('"')) && d.allows(cid('2')));
            CHECK(scan_call(g, R"(":"b"})") == -1);   // "\u0063ity2" is distinct and allowed
        }
        // Undeclared additionalProperties key repeat blocked
        {
            Guard g(pv);
            CHECK(g.begin(open_req, nullptr, 0, err));
            CHECK(scan_call(g, R"([TOOL_CALLS]f[ARGS]{"city":"a","extra":1,"extra)") == -1);
            const int32_t q[] = {cid('"')};
            CHECK(g.scan(q, 1, 0) == 0);
            CHECK(scan_call(g, R"(_2":2})") == -1);
        }
        // Nested free-form object duplicate blocked; sibling objects in array and parallel calls allowed
        {
            Guard g(pv);
            CHECK(g.begin(open_req, nullptr, 0, err));
            CHECK(scan_call(g, R"([TOOL_CALLS]f[ARGS]{"city":"a","meta":{"k":1,"k)") == -1);
            const int32_t q[] = {cid('"')};
            CHECK(g.scan(q, 1, 0) == 0);
            CHECK(scan_call(g, R"(2":2}})") == -1);
        }
        // Escape equivalence: "a/b" vs "a\u002fb" and "a\nb" vs "a\u000ab"
        {
            Guard g(pv);
            CHECK(g.begin(R"({"kind":"json_object"})", nullptr, 0, err));
            CHECK(scan_call(g, R"({"a/b":1,"a\u002fb)") == -1);
            const int32_t q[] = {cid('"')};
            CHECK(g.scan(q, 1, 0) == 0);

            Guard g2(pv);
            CHECK(g2.begin(R"({"kind":"json_object"})", nullptr, 0, err));
            CHECK(scan_call(g2, R"({"a\nb":1,"a\u000ab)") == -1);
            CHECK(g2.scan(q, 1, 0) == 0);
        }
        // Surrogate pair \uD83D\uDE00 vs literal UTF-8 U+1F600 (😀), both orders
        {
            const PackVocab epv = build_json_call_vocab({"\xF0\x9F\x98\x80"});   // token 99 = 😀
            Guard g1(epv);
            CHECK(g1.begin(R"({"kind":"json_object"})", nullptr, 0, err));
            const int32_t open_emoji[] = {cid('{'), cid('"'), 99, cid('"'), cid(':'), cid('1'), cid(',')};
            CHECK(g1.scan(open_emoji, 7, 0) == -1);
            const std::string escaped = "\"\\uD83D\\uDE00";
            CHECK(scan_call(g1, escaped) == -1);
            const int32_t q[] = {cid('"')};
            CHECK(g1.scan(q, 1, 0) == 0);

            Guard g2(epv);
            CHECK(g2.begin(R"({"kind":"json_object"})", nullptr, 0, err));
            CHECK(scan_call(g2, "{" + escaped + "\":1,\"") == -1);
            const int32_t lit_dup[] = {99, cid('"')};
            CHECK(g2.scan(lit_dup, 2, 0) == 1);   // 99 allowed (could extend), closing quote refused
        }
        // Empty key "" in closed schema
        {
            const std::string empty_k =
                R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
                R"("properties":{"":{"type":"integer"}},"additionalProperties":false}}}],"tool_choice":"auto"})";
            Guard g(pv);
            CHECK(g.begin(empty_k, nullptr, 0, err));
            CHECK(scan_call(g, R"([TOOL_CALLS]f[ARGS]{"":1)") == -1);
            const int32_t comma[] = {cid(',')};
            CHECK(g.scan(comma, 1, 0) == 0);
            CHECK(scan_call(g, "}") == -1);
        }
        // Declared schema key with escape ("\n") in closed schema
        {
            const std::string esc_k =
                R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
                R"("properties":{"a\nb":{"type":"integer"}},"additionalProperties":false}}}],"tool_choice":"auto"})";
            Guard g(pv);
            CHECK(g.begin(esc_k, nullptr, 0, err));
            CHECK(scan_call(g, R"([TOOL_CALLS]f[ARGS]{"a\nb":1)") == -1);
            const int32_t comma[] = {cid(',')};
            CHECK(g.scan(comma, 1, 0) == 0);
            CHECK(scan_call(g, "}") == -1);
        }
    }

    // 4) Non-ASCII UTF-8 keys and partial UTF-8 token splits in closed schema ("이름" = EC 9D B4 EB A6 84).
    {
        const PackVocab upv = build_json_call_vocab({"\xEC", "\x9D\xB4", "\xEB\xA6\x84", "\xEA\xB0\x80"});
        const std::string ureq =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
            "\"properties\":{\"\xEC\x9D\xB4\xEB\xA6\x84\":{\"type\":\"integer\"},\"\xEA\xB0\x80\":{\"type\":\"integer\"}},"
            R"("additionalProperties":false}}}],"tool_choice":"auto"})";
        Guard g(upv);
        CHECK(g.begin(ureq, nullptr, 0, err));
        CHECK(scan_call(g, R"([TOOL_CALLS]f[ARGS]{")") == -1);
        const int32_t first[] = {99, 100, 101, cid('"'), cid(':'), cid('1'), cid(','), cid('"')};
        CHECK(g.scan(first, 8, 0) == -1);
        // Leading byte 0xEC only continues to already-seen "이름" -> refused immediately!
        const int32_t bad_lead[] = {99};
        CHECK(g.scan(bad_lead, 1, 0) == 0);
        Draws d{{102}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 102);
        CHECK(!d.allows(99) && d.allows(102));
        CHECK(scan_call(g, R"(":2)") == -1);
        const int32_t comma[] = {cid(',')};
        CHECK(g.scan(comma, 1, 0) == 0);
        CHECK(scan_call(g, "}") == -1);
    }

    // 5) Multi-byte BPE tokens (including `",` inside ValStr, `","media_player":`, refine_drafts parity, and single-token calls).
    {
        // Extra tokens: 99 `",`, 100 `","media_player":`, 101 `"}`, 102 `,"media_player":"b"`, 103 `[TOOL_CALLS]play[ARGS]{"a":1,"a":2}`
        const PackVocab bpv = build_json_call_vocab({
            "\",",
            "\",\"media_player\":",
            "\"}",
            ",\"media_player\":\"b\"",
            "[TOOL_CALLS]play[ARGS]{\"a\":1,\"a\":2}"
        });
        const std::string closed_req =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"play","parameters":{"type":"object",)"
            R"("properties":{"media_player":{"type":"string"}},"additionalProperties":false}}}],"tool_choice":"auto"})";
        // Inside ValStr with sole key already seen: `",` (token 99) closes string and emits dead-end comma -> refused & masked!
        Guard g(bpv);
        CHECK(g.begin(closed_req, nullptr, 0, err));
        CHECK(scan_call(g, R"([TOOL_CALLS]play[ARGS]{"media_player":"ok)") == -1);
        int32_t drafts[4] = {99, 101};
        const auto dr = g.refine_drafts(drafts, 2, 4, false, false);
        CHECK(dr.pruned && dr.kept == 0);
        const int32_t bad_qc[] = {99};
        CHECK(g.scan(bad_qc, 1, 0) == 0);
        Draws d{{101}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == 101);
        CHECK(!d.allows(99) && !d.allows(100) && d.allows(101) && d.allows(cid('"')));

        // Multi-byte duplicate key token (102) refused in open schema too
        const std::string open_req =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"play","parameters":{"type":"object",)"
            R"("properties":{"media_player":{"type":"string"}},"additionalProperties":true}}}],"tool_choice":"auto"})";
        Guard g2(bpv);
        CHECK(g2.begin(open_req, nullptr, 0, err));
        CHECK(scan_call(g2, R"([TOOL_CALLS]play[ARGS]{"media_player":"a")") == -1);
        const int32_t bad_dup[] = {102};
        CHECK(g2.scan(bad_dup, 1, 0) == 0);
        Draws d2{{cid('}')}, {}, {}};
        CHECK(g2.redraw({}, d2.draw(), d2.read(), tok) == Redraw::drawn && tok == cid('}'));
        CHECK(!d2.allows(102) && d2.allows(cid(',')) && d2.allows(cid('}')));

        // Single-token lazy trigger containing duplicate key refused
        Guard g3(bpv);
        CHECK(g3.begin(open_req, nullptr, 0, err));
        const int32_t one_shot[] = {103};
        CHECK(g3.scan(one_shot, 1, 0) == 0);
    }

    // 6) Zero false positives: parallel tool calls, sibling objects in arrays, JSON-like string values, top-level JSON string.
    {
        const std::string req =
            R"({"kind":"tools","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object",)"
            R"("properties":{"k":{"type":"string"},"items":{"type":"array","items":{"type":"object",)"
            R"("properties":{"id":{"type":"integer"}},"required":["id"],"additionalProperties":false}}},)"
            R"("additionalProperties":false}}}],"tool_choice":"auto"})";
        Guard g(pv);
        CHECK(g.begin(req, nullptr, 0, err));
        const std::string ok =
            R"(Checking tools... [TOOL_CALLS]f[ARGS]{"k":"{\"k\":1,\"k\":2}","items":[{"id":1},{"id":2}]})"
            R"([TOOL_CALLS]f[ARGS]{"k":"again","items":[{"id":3},{"id":4}]})";
        CHECK(scan_call(g, ok) == -1);
        const int32_t end_tok[] = {98};
        CHECK(g.scan(end_tok, 1, 0) == -1);

        // Top-level JSON string containing duplicate-key JSON text must pass cleanly.
        Guard gs(pv);
        CHECK(gs.begin(R"({"kind":"json_schema","schema":{"type":"string"}})", nullptr, 0, err));
        const std::string quoted = R"("{\"a\":1,\"a\":2}")";
        CHECK(scan_call(gs, quoted) == -1);
        CHECK(gs.scan(end_tok, 1, 0) == -1);

        // Top-level JSON array of objects: duplicate inside one item blocked, reuse across sibling items allowed.
        Guard ga(pv);
        CHECK(ga.begin(R"({"kind":"json_schema","schema":{"type":"array","items":{"type":"object"}}})", nullptr, 0, err));
        CHECK(scan_call(ga, R"([{"a":1},{"a":2,"b":3}])") == -1);
        Guard ga_bad(pv);
        CHECK(ga_bad.begin(R"({"kind":"json_schema","schema":{"type":"array","items":{"type":"object"}}})", nullptr, 0, err));
        CHECK(scan_call(ga_bad, R"([{"a":1},{"a":2,"a":3}])") > 0);
    }

    // 7) anyOf branch narrowing exhaustion: once branch 1's keys are exhausted, comma is forbidden.
    {
        const std::string anyof_req =
            R"({"kind":"json_schema","schema":{"anyOf":[)"
            R"({"type":"object","properties":{"kind":{"const":"a"},"x":{"type":"integer"}},"required":["kind"],"additionalProperties":false},)"
            R"({"type":"object","properties":{"kind":{"const":"b"},"y":{"type":"integer"}},"required":["kind"],"additionalProperties":false})"
            R"(]}})";
        Guard g(pv);
        CHECK(g.begin(anyof_req, nullptr, 0, err));
        CHECK(scan_call(g, R"({"kind":"a","x":1)") == -1);
        const int32_t comma[] = {cid(',')};
        CHECK(g.scan(comma, 1, 0) == 0);
        Draws d{{cid('}')}, {}, {}};
        int32_t tok = -1;
        CHECK(g.redraw({}, d.draw(), d.read(), tok) == Redraw::drawn && tok == cid('}'));
        CHECK(!d.allows(cid(',')) && d.allows(cid('}')));
    }

    set_tool_form(saved_tf);
    set_reply_form(saved_rf);
}

}  // namespace grammar_guard_test
