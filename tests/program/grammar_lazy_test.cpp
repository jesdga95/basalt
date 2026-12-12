// tests/program/grammar_lazy_test.cpp - grammar_test cases: partial UTF-8 across tokens, walk() parity on illegal UTF-8 and
// the lazy word-trigger bitmask fast-path against token-by-token allows().
#include "grammar_test_fixture.hpp"

namespace grammar_test {
// A byte sequence split across tokens: a prefix is fine while some completion can match.
void test_partial_utf8() {
    auto g = parse("root ::= \"\xC3\xA9\" \"a\"");
    std::vector<std::string> v;
    for (int i = 0; i < 256; ++i) v.push_back(std::string(1, (char) i));
    v.push_back("\xC3\xA9");   // 256
    v.push_back("\xE2\x82");   // 257: a prefix of a euro sign
    v.push_back("\xC3\xA9" "a");
    Vocab voc(v, {});
    GrammarState s(g);
    std::vector<uint8_t> mask;
    unpack_mask(s, voc, mask);
    CHECK(mask[0xC3] && mask[256] && mask[258] && !mask[0xA9] && !mask[0xE2] && !mask[257] && !mask['a']);
    CHECK(s.accept("\xC3") && !s.accepting());
    unpack_mask(s, voc, mask);
    CHECK(mask[0xA9] && !mask[0xC3] && !mask['a']);
    CHECK(s.accept("\xA9") && s.accept("a") && s.accepting());
    // a class that takes any code point takes any lead byte; a negated class too
    auto any = parse("root ::= . [^a]");
    GrammarState t(any);
    unpack_mask(t, voc, mask);
    CHECK(mask[0xE2] && mask[257] && mask['a'] && !mask[0xA9] && !mask[0xFF]);
    CHECK(t.accept("\xE2\x82") && t.accept("\xAC") && t.accept("\xF0\x9F") && t.accept("\x98\x80") && t.accepting());
    // the same stacks with a character half read give another mask, and the cached one for the whole state is not served
    GrammarState w(any);
    unpack_mask(w, voc, mask);
    CHECK(mask['a'] && mask[0xE2] && !mask[0xA9]);
    CHECK(w.accept("\xE2"));
    unpack_mask(w, voc, mask);
    CHECK(mask[0xA9] && !mask['a'] && !mask[0xE2]);
    // a continuation byte after a finished character, or a bad lead, is refused
    GrammarState u(any);
    CHECK(!u.accept("\x80") && !u.accept("\xC0\x80") && !u.accept("\xFF"));
    // partial UTF-8 prefixes whose only completions are surrogates (0xED 0xA0..0xBF) or > U+10FFFF (0xF4 0x90..0xBF)
    // must be rejected before the dead continuation byte so masked sampling cannot deadlock
    CHECK(!u.allows("\xED\xA0") && !u.allows("\xED\xBF") && u.allows("\xED\x9F"));
    CHECK(!u.allows("\xF4\x90") && !u.allows("\xF4\xBF") && u.allows("\xF4\x8F"));
    // negated character class excluding a single non-ASCII code point (or a sub-range): lead bytes that still have
    // valid unexcluded completions must be allowed across token boundaries and in fill_bitmask_view()
    auto not_e = parse("root ::= [^\\u00e9]");
    GrammarState ne(not_e);
    CHECK(ne.allows("\xC3\xA0") && !ne.allows("\xC3\xA9"));
    CHECK(ne.allows("\xC3"));
    unpack_mask(ne, voc, mask);
    CHECK(mask[0xC3] && !mask[256]);
    CHECK(ne.accept("\xC3") && !ne.allows("\xA9") && ne.accept("\xA0") && ne.accepting());
    // negated class excluding C1 controls (0x80..0x9F): lead byte 0xC2 still allows 0xA0..0xBF
    auto not_c1 = parse("root ::= [^\\x7f-\\u009f]");
    GrammarState nc1(not_c1);
    CHECK(nc1.allows("\xC2") && nc1.accept("\xC2") && !nc1.allows("\x80") && nc1.accept("\xA0") && nc1.accepting());
    // negated class covering the entire range of lead byte 0xC3 (U+00C0..U+00FF) across two adjacent ranges must reject 0xC3
    auto not_c3 = parse("root ::= [^\\u00c0-\\u00df\\u00e0-\\u00ff]");
    GrammarState nc3(not_c3);
    CHECK(!nc3.allows("\xC3") && nc3.allows("\xC2"));
}

// Bit-exact parity between walk() / fill_bitmask_view() and allows() across all 46 illegal UTF-8 continuation prefixes,
// overlong, surrogate, >U+10FFFF, and boundary UTF-8 tokens on both wide_uniform and non-wide_uniform grammars.
void test_utf8_walk_parity() {
    std::vector<std::string> toks;
    for (int i = 0; i < 256; ++i) toks.push_back(std::string(1, (char) i));
    // All 46 illegal 2-byte continuation prefixes & full overlong/surrogate/>U+10FFFF sequences
    for (int b = 0x80; b <= 0x9F; ++b) toks.push_back(std::string("\xE0") + (char) b);
    for (int b = 0xA0; b <= 0xBF; ++b) toks.push_back(std::string("\xED") + (char) b);
    for (int b = 0x80; b <= 0x8F; ++b) toks.push_back(std::string("\xF0") + (char) b);
    for (int b = 0x90; b <= 0xBF; ++b) toks.push_back(std::string("\xF4") + (char) b);
    for (const char* s : {"\xC0\x80", "\xC0\xAF", "\xC1\xBF", "\xE0\x80\x80", "\xE0\x82\x80", "\xE0\x9F\xBF",
                          "\xED\xA0\x80", "\xED\xBF\xBF", "\xF0\x80\x80\xAF", "\xF0\x80\x82\x80", "\xF0\x8F\xBF\xBF",
                          "\xF4\x90\x80\x80", "\xF5\x80\x80\x80",
                          "\xC2\x80", "\xC3\xA9", "\xE0\xA0", "\xE0\xA0\x80", "\xED\x9F", "\xED\x9F\xBF",
                          "\xEE\x80\x80", "\xE4\xB8", "\xE4\xB8\xAD", "\xF0\x90", "\xF0\x90\x80", "\xF0\x90\x80\x80",
                          "\xF4\x8F", "\xF4\x8F\xBF\xBF", "\xF0\x9F\x98\x80", "abc", "\"x\"", "{", "}"}) {
        toks.push_back(s);
    }
    const int32_t eos = (int32_t) toks.size();
    toks.push_back("");
    Vocab voc(toks, {eos});

    auto check_state = [&](const GrammarState& s, const char* label) {
        std::vector<uint8_t> m_nocache, m_cache;
        unpack_mask(s, voc, m_nocache, false);
        unpack_mask(s, voc, m_cache, true);
        CHECK(m_cache == m_nocache);
        int bad = 0;
        for (size_t t = 0; t < voc.size(); ++t) {
            const bool want = (int32_t) t == eos ? s.accepting() : (!voc.bytes((int32_t) t).empty() && s.allows(voc.bytes((int32_t) t)));
            if ((m_nocache[t] != 0) != want) ++bad;
        }
        if (bad) std::printf("utf8 walk parity mismatch (%s): %d\n", label, bad);
        CHECK(bad == 0);
    };

    // wide_uniform == true grammars
    auto g_any = parse("root ::= .+");
    auto g_json = parse(kJson);
    CHECK(g_any && g_any->wide_uniform());
    CHECK(g_json && g_json->wide_uniform());
    for (const char* pre : {"", "\xE0", "\xED", "\xF0", "\xF4", "\xF0\x90", "\xE4\xB8"}) {
        GrammarState s(g_any);
        CHECK(s.accept(pre));
        check_state(s, "wide_uniform .+");
    }
    for (const char* pre : {"", "{", "{\"a\": \"", "{\"a\": \"\xE0", "{\"a\": \"\xED", "{\"a\": \"\xF0", "{\"a\": \"\xF4"}) {
        GrammarState s(g_json);
        CHECK(s.accept(pre));
        check_state(s, "wide_uniform json");
    }

    // wide_uniform == false grammars (distinct non-ASCII classes)
    auto g_not_e = parse("root ::= [^\\u00e9]+");
    auto g_non_ascii = parse("root ::= [\\u0080-\\u08ff\\U00010000-\\U00010fff]+");
    CHECK(g_not_e && !g_not_e->wide_uniform());
    CHECK(g_non_ascii && !g_non_ascii->wide_uniform());
    for (const char* pre : {"", "\xE0", "\xED", "\xF0", "\xF4", "\xC3"}) {
        GrammarState s(g_not_e);
        CHECK(s.accept(pre));
        check_state(s, "non_uniform not_e");
    }
    for (const char* pre : {"", "\xE0", "\xF0", "\xF0\x90"}) {
        GrammarState s(g_non_ascii);
        CHECK(s.accept(pre));
        check_state(s, "non_uniform range");
    }

    // Grammar with >256 character equivalence classes (max_flat_sets == 0 overflow path in walk_range)
    {
        std::string gbnf = "root ::= (";
        for (int k = 0; k < 260; ++k) {
            if (k > 0) gbnf += " | ";
            char buf[32];
            std::snprintf(buf, sizeof buf, "\"\\u%04x\"", 0x0100 + k * 2);
            gbnf += buf;
        }
        gbnf += " | [a-z])+";
        auto g_many = parse(gbnf);
        CHECK(g_many && g_many->class_count() > 256);
        GrammarState s(g_many);
        check_state(s, "overflow_classes root");
        CHECK(s.accept("a"));
        check_state(s, "overflow_classes after a");
    }
}

// Bit-exact parity between the inactive lazy word-trigger fast-path and token-by-token allows() across
// multi-token boundary overlaps, self-containing tokens, nested/repeated prefixes, UTF-8 triggers,
// combined word+token triggers, duplicate-text tokens, non-empty end_ids, and LRU cache eviction.
void test_lazy_word_bitmask_parity() {
    auto check_inactive_parity = [](const GrammarState& s, const Vocab& voc, const char* label) {
        CHECK(!s.active());
        std::vector<uint32_t> sc1, sc2, sc_nc;
        const uint32_t* p1 = s.fill_bitmask_view(voc, sc1, true);
        const uint32_t* p2 = s.fill_bitmask_view(voc, sc2, true);
        const uint32_t* pnc = s.fill_bitmask_view(voc, sc_nc, false);
        const std::vector<uint8_t> m1 = unpack_bits(p1, voc.size());
        const std::vector<uint8_t> m2 = unpack_bits(p2, voc.size());
        const std::vector<uint8_t> mnc = unpack_bits(pnc, voc.size());
        CHECK(m1 == m2);
        CHECK(m1 == mnc);
        int bad = 0;
        for (size_t id = 0; id < voc.size(); ++id) {
            const bool want = s.allows(voc.bytes((int32_t) id), (int32_t) id);
            if ((m1[id] != 0) != want) {
                ++bad;
                if (bad <= 5) {
                    std::printf("lazy word parity mismatch (%s) id=%zu got=%u want=%d\n",
                                label, id, (unsigned) m1[id], (int) want);
                }
            }
        }
        CHECK(bad == 0);
    };

    // 1. Case A boundary match overriding Case B self-contained match in BOTH directions:
    //    - "><c>a" fails self-contained ("<c>a") but succeeds with tail "<c" ("<c><c>a")
    //    - "><c>ok" succeeds self-contained ("<c>ok") but fails with tail "<c" ("<c><c>ok")
    {
        auto g = parse("root ::= \"<c><c>a\" | \"<c>ok\"");
        Triggers tr;
        tr.words = {"<c>"};
        std::vector<std::string> toks = {
            "<", "c", ">", "<c", "c>", "<c>", "><c>a", "><c>ok", ">ok", ">1", "<c>a", "<c>ok",
            "<c><c>a", "<c><c>ok", "hello", ""
        };
        Vocab voc(toks, {15});
        GrammarState s(g, tr);
        check_inactive_parity(s, voc, "caseA_vs_caseB empty");
        // Verify zero-overlap cache hit returns direct pointer without populating scratch
        {
            std::vector<uint32_t> sc_a, sc_b;
            const uint32_t* pa = s.fill_bitmask_view(voc, sc_a, true);
            const uint32_t* pb = s.fill_bitmask_view(voc, sc_b, true);
            CHECK(pa == pb && sc_b.empty());
        }
        CHECK(s.accept("hi <") && !s.active());
        check_inactive_parity(s, voc, "caseA_vs_caseB <");
        CHECK(s.accept("c") && !s.active());
        check_inactive_parity(s, voc, "caseA_vs_caseB <c");
        std::vector<uint8_t> m;
        unpack_mask(s, voc, m);
        CHECK(m[6] && !m[7]);   // "><c>a" allowed via boundary; "><c>ok" rejected via boundary
    }

    // 2. Repeated-prefix & overlapping/nested multi-word triggers (including empty word)
    {
        auto g = parse("root ::= \"aaa\" [0-9]+ | \"abcd\" [x-z]+ | \"ab\" [A-Z]+ | \"bc\" [0-9]+");
        Triggers tr;
        tr.words = {"", "aaa", "ab", "abc", "abcd", "bc"};
        std::vector<std::string> toks = {
            "a", "aa", "aaa", "a1", "aa1", "aX", "aaX", "b", "b1", "bX", "bc", "bc1", "bcX",
            "bcd", "bcd1", "bcdx", "c", "c1", "cX", "cd", "cd1", "cdx", "d", "d1", "dx",
            "ab", "ab1", "abX", "abc", "abc1", "abcd", "abcdx", "abcd1", "xab", "xbc1", "xaaa1", ""
        };
        Vocab voc(toks, {(int32_t) (toks.size() - 1)});
        for (const char* tail : {"", "a", "aa", "b", "xa", "xaa", "xb", "z"}) {
            GrammarState s(g, tr);
            if (*tail) CHECK(s.accept(tail) && !s.active());
            check_inactive_parity(s, voc, tail);
        }
        // Multi-word with overlapping nested suffixes without premature activation:
        // tail "ab" matches "abcd" (p=0, rem="cd") and "bc" (p=1, rem="c"); tail "abc" matches "abcd" (p=0, rem="d")
        // and "bcd" (p=1, rem="d") when "bc" is not a trigger.
        auto g2 = parse("root ::= \"abcd\" [x-z]+ | \"bcd\" [0-9]+ | \"aaa\" [0-9]+");
        Triggers tr2;
        tr2.words = {"abcd", "bcd", "aaa"};
        for (const char* tail : {"", "a", "aa", "ab", "abc", "b", "xab", "xabc"}) {
            GrammarState s(g2, tr2);
            if (*tail) CHECK(s.accept(tail) && !s.active());
            check_inactive_parity(s, voc, tail);
        }
        auto g3 = parse("root ::= \"abcd\" [x-z]+ | \"bc\" [0-9]+");
        Triggers tr3;
        tr3.words = {"abcd", "bc"};
        for (const char* tail : {"", "a", "ab", "b", "xab"}) {
            GrammarState s(g3, tr3);
            if (*tail) CHECK(s.accept(tail) && !s.active());
            check_inactive_parity(s, voc, tail);
        }
    }

    // 3. Single-byte trigger mixed with multi-byte trigger
    {
        auto g = parse("root ::= \"{\" [0-9]+ \"}\" | \"<go>\" [a-z]+");
        Triggers tr;
        tr.words = {"{", "<go>"};
        std::vector<std::string> toks = {
            "{", "{1", "{a", "<", "g", "o", ">", "o>a", "o>1", "o>{1", "o>{a", ">a", ">1",
            "<go>a", "<go>1", "<go>{1", "x{1", "x{a", ""
        };
        Vocab voc(toks, {(int32_t) (toks.size() - 1)});
        for (const char* tail : {"", "<", "<g", "<go", "xx<g", "hello"}) {
            GrammarState s(g, tr);
            if (*tail) CHECK(s.accept(tail) && !s.active());
            check_inactive_parity(s, voc, tail);
        }
    }

    // 4. UTF-8 trigger word split mid-codepoint + valid/partial/illegal UTF-8 suffixes (wide_uniform & non-wide_uniform)
    {
        auto g_uni = parse("root ::= \"<tag>\" [^\"]+");
        auto g_non = parse("root ::= \"<tag>\" [^\\u00e9]+");
        CHECK(g_uni && g_uni->wide_uniform());
        CHECK(g_non && !g_non->wide_uniform());
        Triggers tr_ascii;
        tr_ascii.words = {"<tag>"};
        std::vector<std::string> utoks = {
            "ag>a", "ag>\"", "ag>\xC3\xA9", "ag>\xE4\xB8\xAD", "ag>\xE4\xB8",
            "ag>\xED\xA0\x80", "ag>\xF4\x90\x80\x80", "ag>\xC0\xAF", "ag>\xF0\x9F\x98\x80",
            ">a", ">\"", ">\xC3\xA9", ">\xC3", ">\xE4\xB8\xAD", ">\xED\xA0", ">\xF0\x9F",
            "<tag>a", "<tag>\"", "<tag>\xC3\xA9", "<tag>\xED\xA0\x80", "plain", ""
        };
        Vocab uvoc(utoks, {(int32_t) (utoks.size() - 1)});
        for (const char* tail : {"", "<", "<t", "<ta", "<tag"}) {
            GrammarState s1(g_uni, tr_ascii);
            if (*tail) CHECK(s1.accept(tail) && !s1.active());
            check_inactive_parity(s1, uvoc, "utf8_uni");
            GrammarState s2(g_non, tr_ascii);
            if (*tail) CHECK(s2.accept(tail) && !s2.active());
            check_inactive_parity(s2, uvoc, "utf8_non");
        }

        const std::string w = "<\xEF\xBD\x9C" "DSML>";
        auto g_dsml = parse("root ::= \"" + w + "\" [^\"]+");
        auto g_dsml_non = parse("root ::= \"" + w + "\" [^\\u00e9]+");
        CHECK(g_dsml && g_dsml_non);
        Triggers tr;
        tr.words = {w};
        std::vector<std::string> toks = {
            "\x9C" "DSML>a", "\x9C" "DSML>\"", "\x9C" "DSML>\xC3\xA9", "\x9C" "DSML>\xE4\xB8\xAD",
            "\x9C" "DSML>\xE4\xB8", "\x9C" "DSML>\xED\xA0\x80", "\x9C" "DSML>\xF4\x90\x80\x80",
            "\x9C" "DSML>\xC0\xAF", "\x9C" "DSML>\xF0\x9F\x98\x80",
            ">a", ">\"", ">\xC3\xA9", ">\xC3", ">\xE4\xB8\xAD", ">\xED\xA0", ">\xF0\x9F",
            w + "a", w + "\"", w + "\xC3\xA9", w + "\xED\xA0\x80", "plain", ""
        };
        Vocab voc(toks, {(int32_t) (toks.size() - 1)});
        const std::string tails[] = {"", "<", "<\xEF", "<\xEF\xBD", "<\xEF\xBD\x9C", "<\xEF\xBD\x9C" "DSML"};
        for (const std::string& tail : tails) {
            GrammarState s1(g_dsml, tr);
            if (!tail.empty()) CHECK(s1.accept(tail) && !s1.active());
            check_inactive_parity(s1, voc, "utf8_dsml");
            GrammarState s2(g_dsml_non, tr);
            if (!tail.empty()) CHECK(s2.accept(tail) && !s2.active());
            check_inactive_parity(s2, voc, "utf8_dsml_non");
        }
        // Trigger word itself ending mid-UTF-8 code point
        auto g_mid = parse("root ::= \"<\xE4\xB8\xAD\" [a-z]+");
        Triggers tr_mid;
        tr_mid.words = {"<\xE4\xB8"};
        std::vector<std::string> mtoks = {
            "\xB8", "\xB8\xAD", "\xB8\xAD" "a", "\xB8\xAD" "1", "\xB8\x80", "\xB8" "a",
            "<\xE4\xB8\xAD" "a", "<\xE4\xB8\xAD" "1", "<\xE4\xB8\x80", ""
        };
        Vocab mvoc(mtoks, {(int32_t) (mtoks.size() - 1)});
        for (const char* tail : {"", "<", "<\xE4"}) {
            GrammarState sm(g_mid, tr_mid);
            if (*tail) CHECK(sm.accept(tail) && !sm.active());
            check_inactive_parity(sm, mvoc, "utf8_mid_word");
        }
    }

    // 5. Combined word+token triggers, duplicate-text tokens, non-empty end_ids, and Token elements in root_set()
    {
        auto g_mix = parse("root ::= <[0]> | \"<c>\" [a-z]+");
        auto g_tok_only = parse("root ::= <[0]>");
        Triggers tr;
        tr.words = {"<c>"};
        tr.tokens = {0, 2};   // id 0 allowed by <[0]> (even though bytes ">1" fail "<c>>1"); id 2 fails <[0]> (even though ">a" passes "<c>>a")
        std::vector<std::string> toks = {
            ">1",      // 0: trigger token (allowed via <[0]>)
            ">1",      // 1: duplicate text, NOT trigger token (word-triggered -> fails)
            ">a",      // 2: trigger token (rejected by root)
            ">a",      // 3: duplicate text, NOT trigger token (word-triggered -> allowed)
            ">1",      // 4: non-empty end_id (omitted from Vocab::nodes_, must still be boundary-checked!)
            "><c>a",   // 5: non-empty end_id (Case B fails, Case A with "<c" fails)
            "<c>1",    // 6: non-empty end_id (Case B fails)
            "<c>a",    // 7: normal self-passing
            "hello",   // 8
            ""         // 9: normal empty eos
        };
        Vocab voc(toks, {4, 5, 6, 9});
        for (const auto& gr : {g_mix, g_tok_only}) {
            GrammarState s(gr, tr);
            check_inactive_parity(s, voc, "mix_empty");
            CHECK(s.accept("<c") && !s.active());
            check_inactive_parity(s, voc, "mix_boundary");
        }
        // Non-empty end_id is the ONLY token matching boundary suffix (sub_root == 0 in trie)
        std::vector<std::string> end_only_toks = {">1", ">a", "hello", ""};
        Vocab end_only_voc(end_only_toks, {0, 1, 3});
        Triggers tr_w;
        tr_w.words = {"<c>"};
        GrammarState se(parse("root ::= \"<c>\" [a-z]+"), tr_w);
        CHECK(se.accept("<c") && !se.active());
        check_inactive_parity(se, end_only_voc, "non_empty_end_only");
    }

    // 6. Empty Vocab and LRU eviction across >4 distinct Vocabs sharing one Arena
    {
        auto g = parse("root ::= \"<c>\" [a-z]+");
        Triggers tr;
        tr.words = {"<c>"};
        GrammarState s(g, tr);
        Vocab empty_voc({}, {});
        std::vector<uint32_t> sc;
        (void) s.fill_bitmask_view(empty_voc, sc, true);
        CHECK(sc.empty());
        std::vector<Vocab> vocs;
        for (int k = 0; k < 6; ++k) {
            std::vector<std::string> tv = {
                "<c>a", "<c>" + std::to_string(k), ">a", ">" + std::to_string(k), "x" + std::to_string(k), ""
            };
            vocs.emplace_back(std::move(tv), std::vector<int32_t>{5});
        }
        for (int k = 0; k < 6; ++k) check_inactive_parity(s, vocs[(size_t) k], "lru_empty");
        CHECK(s.accept("<c") && !s.active());
        for (int k = 5; k >= 0; --k) check_inactive_parity(s, vocs[(size_t) k], "lru_boundary");
    }
}
}  // namespace grammar_test
