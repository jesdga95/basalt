// tests/program/grammar_lazy_test.cpp - grammar_test cases: partial UTF-8 across tokens, walk() parity on illegal UTF-8 and
// the lazy word-trigger bitmask fast-path against token-by-token allows().
#include "grammar_test_fixture.hpp"
#include "grammar_pattern_set.hpp"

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

// Bit-exact parity for subtree self-loop bulk-accept and sorted-index Vocab build across:
// - root-level and nested ASCII/UTF-8 self-loop subtrees
// - partial coarse-bucket classes exercising the exact 128-bit fallback mask
// - pure UTF-8 continuation subtrees on both looping and single-char grammars
// - invalid UTF-8 descendants poisoning ancestors while clean siblings still bulk-accept
// - non-wide_uniform and >256-class overflow grammars
// - embedded NUL bytes, >9-byte shared prefixes, >256-byte deep tokens, >512-item buckets, duplicates, empty/EOS/<[id]>
// - lazy word-trigger walk_range<true> bulk-accept and prune parity
void test_self_loop_subtree_parity() {
    auto check_active_parity = [](const GrammarState& s, const Vocab& voc, int32_t eos, const char* label) {
        std::vector<uint8_t> m_nc, m_c;
        unpack_mask(s, voc, m_nc, false);
        unpack_mask(s, voc, m_c, true);
        CHECK(m_c == m_nc);
        int bad = 0;
        for (size_t id = 0; id < voc.size(); ++id) {
            bool want = false;
            if ((int32_t) id == eos) {
                want = s.accepting();
            } else {
                const std::string& b = voc.bytes((int32_t) id);
                want = !b.empty() && s.allows(b, (int32_t) id);
            }
            if ((m_nc[id] != 0) != want) {
                ++bad;
                if (bad <= 5) {
                    std::printf("self_loop parity mismatch (%s) id=%zu got=%u want=%d\n",
                                label, id, (unsigned) m_nc[id], (int) want);
                }
            }
        }
        CHECK(bad == 0);
    };

    // 1. Large bucket (>512 tokens sharing byte 0), embedded NULs, >9-byte shared prefixes, >256-byte token,
    //    duplicate texts, valid/partial/invalid UTF-8, empty and EOS tokens.
    std::vector<std::string> toks;
    for (int i = 0; i < 256; ++i) toks.push_back(std::string(1, (char) i));
    // >512 clean words starting with 'a' (exercises 2nd-byte radix pass + bulk-accept on clean subtrees)
    for (int i = 0; i < 650; ++i) {
        std::string w = "a";
        w.push_back((char) ('a' + (i % 26)));
        w.push_back((char) ('a' + ((i / 26) % 26)));
        w.push_back((char) ('a' + ((i / 13) % 26)));
        w.push_back((char) ('a' + ((i * 7) % 26)));
        if (i % 10 == 0) w += "mnopq";  // >9 bytes sharing long prefixes
        if (i % 10 == 1) w += "mnopr";
        toks.push_back(std::move(w));
    }
    // Poison one branch under 'a' ("az...") with quote / newline / invalid UTF-8 while keeping "ab...".."ay..." clean
    toks.push_back("azzz\"");
    toks.push_back("azzy\n");
    toks.push_back(std::string("azzx\xE4") + "q");
    // Embedded NUL edge cases (<= 9 bytes and > 9 bytes)
    toks.push_back(std::string("\0\0", 2));
    toks.push_back(std::string("\0a", 2));
    toks.push_back(std::string("a\0", 2));
    toks.push_back(std::string("a\0b", 3));
    toks.push_back(std::string("abcdefghi", 9));
    toks.push_back(std::string("abcdefghi\0", 10));
    toks.push_back(std::string("abcdefghi\0a", 11));
    // Very deep token (>256 bytes) to exercise heap_path / heap_buf
    toks.push_back(std::string(300, 'm'));
    toks.push_back(std::string(300, 'm') + "n");
    // Pure CJK / accented / emoji subtrees (valid + partial + poisoned sibling)
    for (uint32_t cp = 0x4E00; cp < 0x4E40; ++cp) {
        std::string u;
        u.push_back((char) (0xE0u | (cp >> 12)));
        u.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        u.push_back((char) (0x80u | (cp & 0x3Fu)));
        toks.push_back(u);
        toks.push_back(u + u);
        toks.push_back(u + "hi");
    }
    for (const char* u : {"\xE0\xA0\x80", "\xE0\x80\x80", "\xED\x9F\xBF", "\xED\xA0\x80",
                          "\xF0\x90\x80\x80", "\xF0\x80\x80\x80", "\xF4\x8F\xBF\xBF", "\xF4\x90\x80\x80",
                          "\xC3\xA0", "\xC3\xA9", "\xC3\xA9" "xyz", "\xC3\xA0" "xyz",
                          "dup_text", "dup_text", "dup_text"}) {
        toks.push_back(u);
    }
    const int32_t dup_last = (int32_t) toks.size() - 1;
    const int32_t empty_tok = (int32_t) toks.size();
    toks.push_back("");
    const int32_t eos = (int32_t) toks.size();
    toks.push_back("<eos>");  // non-empty end token omitted from trie
    Vocab voc(toks, {eos, -1, 999999});

    // Duplicate-text longest_match returns the largest token id (matching baseline insertion order)
    {
        size_t len = 0;
        CHECK(voc.longest_match("dup_text_more", len) == dup_last && len == 8);
        CHECK(voc.longest_match(std::string_view("a\0b!", 4), len) >= 0 && len == 3);
        CHECK(voc.longest_match("<eos>", len) == '<' && len == 1);  // non-empty eos is not in the trie
    }

    // Partial coarse-bucket grammars (exercise exact 128-bit sub_masks_ fallback!) and full-bucket grammars
    const char* grammars[] = {
        "root ::= [a-m]+",                      // partial LOWER bucket
        "root ::= [^x]+",                       // negated single char in LOWER bucket
        "root ::= [^\"\\\\\\x00-\\x1F\\x7Fa-e]+",  // partial LOWER + JSON_STOP excluded
        "root ::= .+",                          // all ASCII + wide_cls self-loop
        "root ::= .",                           // single codepoint (no self-loop; pure UTF-8 continuation bulk-accept)
        "root ::= [0-9a-fA-F]+",                // partial LOWER + partial UPPER + full DIGIT
        "root ::= [^\\u00e9]+",                 // non-wide_uniform (pure ASCII subtrees still bulk-accept!)
        "root ::= [a-z\\u0100-\\u01ff]+",       // non-wide_uniform with ASCII self-loop
    };
    for (const char* gstr : grammars) {
        auto g = parse(gstr);
        CHECK(g != nullptr);
        if (!g) continue;
        GrammarState s(g);
        check_active_parity(s, voc, eos, gstr);
        if (s.allows("a")) {
            GrammarState s2 = s.clone();
            CHECK(s2.accept("a"));
            check_active_parity(s2, voc, eos, gstr);
        }
        if (s.allows("\xE4")) {
            GrammarState s3 = s.clone();
            CHECK(s3.accept("\xE4"));
            check_active_parity(s3, voc, eos, gstr);
        }
    }

    // 2. Root-level bulk-accept (start_node == 0 clean vocab where entire trie bulk-accepts in one shot)
    {
        std::vector<std::string> clean_toks = {
            "a", "ab", "abc", "abcd", "abcde", "b", "bc", "bcd", "bcde", "m", "mn", "mno", "mnop", ""
        };
        const int32_t ceos = (int32_t) clean_toks.size() - 1;
        Vocab cvoc(clean_toks, {ceos});
        for (const char* gstr : {"root ::= [a-z]+", "root ::= [a-m]+", "root ::= [^\\u00e9]+"}) {
            GrammarState s(parse(gstr));
            check_active_parity(s, cvoc, ceos, "root_bulk");
            CHECK(s.accept("ab"));
            check_active_parity(s, cvoc, ceos, "root_bulk_after");
        }
    }

    // 3. Token reference <[id]> mixed with character self-loop
    {
        auto g = parse("root ::= ([a-z] | <[" + std::to_string(empty_tok) + "]>)*");
        CHECK(g != nullptr);
        GrammarState s(g);
        std::vector<uint8_t> m_nc, m_c;
        unpack_mask(s, voc, m_nc, false);
        unpack_mask(s, voc, m_c, true);
        CHECK(m_c == m_nc);
        CHECK(m_nc[(size_t) empty_tok] == 1u);
        CHECK(m_nc[(size_t) eos] == 1u);
        for (size_t id = 0; id < voc.size(); ++id) {
            if ((int32_t) id == eos || (int32_t) id == empty_tok) continue;
            const bool want = !voc.bytes((int32_t) id).empty() && s.allows(voc.bytes((int32_t) id), (int32_t) id);
            CHECK((m_nc[id] != 0) == want);
        }
    }

    // 4. Lazy word-trigger walk_range<true> bulk-accept (both overriding failed self-match and pruning bad child)
    {
        auto g = parse("root ::= \"<go>\" [a-z]+ | \"<go><go>\" [0-9]+");
        Triggers tr;
        tr.words = {"<go>"};
        std::vector<std::string> ltoks = {
            "o>a", "o>ab", "o>abc", "o>abcd", "o>abcde", "o>abcdef",
            "o><go>1", "o><go>a", "o>1", "o>1234", "<go>a", "<go>1", "<go>", "hello", ""
        };
        Vocab lvoc(ltoks, {(int32_t) ltoks.size() - 1});
        GrammarState s(g, tr);
        CHECK(s.accept("prefix <g") && !s.active());
        std::vector<uint8_t> m_nc, m_c;
        unpack_mask(s, lvoc, m_nc, false);
        unpack_mask(s, lvoc, m_c, true);
        CHECK(m_c == m_nc);
        for (size_t id = 0; id < lvoc.size(); ++id) {
            CHECK((m_nc[id] != 0) == s.allows(lvoc.bytes((int32_t) id), (int32_t) id));
        }
        // Clean lazy subtree where sub_root itself bulk-accepts all descendants
        std::vector<std::string> ctoks = {"o>a", "o>ab", "o>abc", "o>abcd", "o>abcde", "hello", ""};
        Vocab clvoc(ctoks, {(int32_t) ctoks.size() - 1});
        GrammarState s2(g, tr);
        CHECK(s2.accept("x <g") && !s2.active());
        unpack_mask(s2, clvoc, m_nc, false);
        unpack_mask(s2, clvoc, m_c, true);
        CHECK(m_c == m_nc);
        for (size_t id = 0; id < clvoc.size(); ++id) {
            CHECK((m_nc[id] != 0) == s2.allows(clvoc.bytes((int32_t) id), (int32_t) id));
        }
    }

    // 5. Lazy pattern-trigger literal prefix cache matches brute-force allows() bit-for-bit across all tokens and states.
    {
        auto check_all_tokens = [&](const GrammarState& st, const Vocab& v, const char* tag) {
            std::vector<uint32_t> scratch;
            const uint32_t* mask = st.fill_bitmask_view(v, scratch, true);
            for (size_t id = 0; id < v.size(); ++id) {
                const bool got = ((mask[id >> 5] >> (unsigned) (id & 31u)) & 1u) != 0u;
                const std::string& b = v.bytes((int32_t) id);
                const bool want = b.empty() || st.allows(b, (int32_t) id);
                if (got != want) {
                    std::fprintf(stderr, "pattern_cache mismatch (%s) id=%zu got=%d want=%d\n", tag, id, (int) got, (int) want);
                    CHECK(got == want);
                    return;
                }
            }
        };
        std::vector<std::string> ptoks = {
            "<|message|>", "<|message|>\n", "<|", "|message|>", "message|>", ">", "\n",
            "<atem:function_calls>\n", "<atem:invoke name=\"fact\">\n", "</atem:invoke>\n",
            "</atem:function_calls>", " to=user<|message|>", " to=user", " to=", "user",
            "hello", "world", "foo", "bar", "bad", "endtok", "<|m|>", "<|m|>a", "<|m|><", ""
        };
        const int32_t peos = (int32_t) ptoks.size() - 6;   // non-empty end_id ("bad")
        const int32_t ptrig = (int32_t) ptoks.size() - 5;  // trigger token ("endtok")
        Vocab pvoc(ptoks, {peos});

        // (a) Muse Glimmer style pattern: literal prefix "<|message|>", optional "\n", capture group
        {
            auto g = parse("root ::= \"<atem:function_calls>\\n<atem:invoke name=\\\"fact\\\">\\n</atem:invoke>\\n</atem:function_calls>\"");
            Triggers tr;
            tr.patterns = {"<\\|message\\|>\\n?(<atem:function_calls>)"};
            tr.tokens = {ptrig};
            GrammarState s(g, tr);
            check_all_tokens(s, pvoc, "mg_empty");
            CHECK(s.accept(" to=self") && !s.active());
            check_all_tokens(s, pvoc, "mg_after_self");
            CHECK(s.accept("<|") && !s.active());
            check_all_tokens(s, pvoc, "mg_partial_prefix");
            CHECK(s.accept("|message|>") && !s.active());
            check_all_tokens(s, pvoc, "mg_after_message");
            CHECK(s.accept("hello world hello world hello world") && !s.active());
            check_all_tokens(s, pvoc, "mg_past_bound");
        }
        // (b) Combined word + pattern triggers (json_schema + tools style)
        {
            auto g = parse("root ::= \"<atem:function_calls>\\nok\" | \" to=user<|message|>\" \"{\" \"}\"");
            Triggers tr;
            tr.words = {" to=user<|message|>"};
            tr.patterns = {"<\\|message\\|>\\n?(<atem:function_calls>)"};
            tr.once = true;
            GrammarState s(g, tr);
            check_all_tokens(s, pvoc, "both_empty");
            CHECK(s.accept(" to=user") && !s.active());
            check_all_tokens(s, pvoc, "both_partial_word");
            CHECK(s.accept("hello") && !s.active());
            check_all_tokens(s, pvoc, "both_plain");
        }
        // (c) Patterns without a guaranteed literal prefix fall back cleanly
        for (const char* pat : {"foo|bar", "a?bc", "\\s+hello"}) {
            auto g = parse("root ::= \"foo\" | \"bar\" | \"bc\" | \"hello\"");
            Triggers tr;
            tr.patterns = {pat};
            GrammarState s(g, tr);
            check_all_tokens(s, pvoc, pat);
            CHECK(s.accept(" ") && !s.active());
            check_all_tokens(s, pvoc, pat);
        }
        // (d) Inkling-style negated class after literal prefix
        {
            auto g = parse("root ::= \"a\"");
            Triggers tr;
            tr.patterns = {"<\\|m\\|>[^<]"};
            GrammarState s(g, tr);
            check_all_tokens(s, pvoc, "ink_empty");
            CHECK(s.accept("<|m|>") && !s.active());
            check_all_tokens(s, pvoc, "ink_after_hdr");
            CHECK(s.accept("<<") && !s.active());
            check_all_tokens(s, pvoc, "ink_after_lt");
        }
        // (e) Post-literal divergence, incomplete prefixes, overlaps, shared word+pattern req, and multi-pattern parity
        {
            auto check_post_parse = [](std::string_view pat, bool want_valid, bool want_nl, std::string_view want_post) {
                const std::string lp = pattern_literal_prefix(pat);
                const PatternPostLiteral pl = pattern_post_literal(pat, lp);
                CHECK(pl.valid == want_valid);
                if (want_valid) {
                    CHECK(pl.opt_nl == want_nl);
                    CHECK(pl.post_literal == want_post);
                }
            };
            check_post_parse("<\\|message\\|>\\n?(<atem:function_calls>)", true, true, "<atem:function_calls>");
            check_post_parse("<\\|message\\|>\\n?(?:<atem:function_calls>)", true, true, "<atem:function_calls>");
            check_post_parse("<\\|message\\|>\\n?<atem:function_calls>", true, true, "<atem:function_calls>");
            check_post_parse("aa(bc)", true, false, "bc");
            check_post_parse("aa(?:bc)", true, false, "bc");
            check_post_parse("aa\\n?(\\nab)", true, true, "\nab");
            check_post_parse("<\\|m\\|>[^<]", false, false, "");
            check_post_parse("<\\|message\\|>\\n?(a+)", false, false, "");
            check_post_parse("<\\|message\\|>\\n?(ok|a)", false, false, "");
            check_post_parse("<\\|message\\|>\\n?(ok)x", false, false, "");
            check_post_parse("<\\|message\\|>\\n?(ok)?", false, false, "");
            check_post_parse("^<\\|message\\|>\\n?(ok)", false, false, "");
            check_post_parse("<\\|message\\|>\\n?(?=ok)", false, false, "");
            check_post_parse("foo|bar", false, false, "");
            check_post_parse("a?bc", false, false, "");

            std::vector<std::string> qtoks = {
                "<|message|>", "<|message|>\n", "<|message|>\n<atem:function_calls>", "<|message|><atem:function_calls>",
                "<|message|><atem:function_calls>BAD", "<|message|>\n<atem:function_calls>BAD",
                "<|", "|message|>", "message|>", "\n", "\n<atem:", "\n<atem:function_calls>", "\n<atem:function_calls>BAD",
                "<atem:", "<atem:function_calls>", "<atem:function_calls>\n", "<atem:function_calls>BAD",
                "function_calls>", "function_calls>\n", "function_calls>BAD", "Sure", "Sure, ok",
                "aa", "a", "ab", "b", "bc", "c", "\na", "\nab", "\n\nab",
                "<|m|>", "<|m|>a", "<|m|><", "<tool>", "<tool>ok", "<tool>bad",
                "\n<atem:function_calls>BAD", "function_calls>BAD", "endtok", ""
            };
            // Include non-empty end_ids matching both a post_literal prefix and a full post_literal completion.
            const int32_t qeos1 = (int32_t) qtoks.size() - 4;  // "<tool>bad"
            const int32_t qeos2 = (int32_t) qtoks.size() - 3;  // "\n<atem:function_calls>BAD"
            const int32_t qeos3 = (int32_t) qtoks.size() - 2;  // "function_calls>BAD"
            const int32_t qtrig = (int32_t) qtoks.size() - 1;  // "" -> overwrite below
            (void) qtrig;
            qtoks.back() = "trig_tok";
            qtoks.push_back("");
            const int32_t qtrig_id = (int32_t) qtoks.size() - 2;
            Vocab qvoc(qtoks, {qeos1, qeos2, qeos3, (int32_t) qtoks.size() - 1});

            // Diverged, bare \n, partial post_literal with and without \n, overlapping repeated prefix
            auto g_mg = parse("root ::= \"<atem:function_calls>\\n\" | \"<atem:function_calls>\"");
            Triggers tr_mg;
            tr_mg.patterns = {"<\\|message\\|>\\n?(<atem:function_calls>)"};
            tr_mg.tokens = {qtrig_id};
            const char* mg_tails[] = {
                "<|message|>Sure",
                "<|message|>Sure, I can help",
                "<|message|>\n",
                "<|message|>\nSure",
                "<|message|><atem:",
                "<|message|>\n<atem:",
                "<|message|><|message|>",
                "<|message|><|message|>Sure",
                "<|message|><|message|>\n",
                "<|message|><|message|><atem:",
                "<|message|><|message|>\n<atem:",
                "<|message|><|message|><|message|><atem:",
                "<|message|>Sure<|message|><atem:",
                "<|message|><|message",
            };
            for (const char* tail : mg_tails) {
                GrammarState s(g_mg, tr_mg);
                CHECK(s.accept(tail) && !s.active());
                check_all_tokens(s, qvoc, tail);
            }

            // Combined words + pattern sharing the exact same literal_prefix ("<|message|>")
            auto g_shared = parse("root ::= \"<atem:function_calls>\\n\" | \"<|message|>\" \"Sure\"");
            Triggers tr_shared;
            tr_shared.words = {"<|message|>"};
            tr_shared.patterns = {"<\\|message\\|>\\n?(<atem:function_calls>)"};
            for (const char* tail : {"", "<|", "<|message", "<|message|>", "<|message|>Sure"}) {
                GrammarState s(g_shared, tr_shared);
                if (*tail) {
                    if (!s.accept(tail)) continue;  // word trigger already fired and rejected/accepted
                    if (s.active()) continue;
                }
                check_all_tokens(s, qvoc, "shared_word_pat");
            }
            // Combined distinct word + pattern with post_literal
            auto g_dist = parse("root ::= \"<atem:function_calls>\\n\" | \"<tool>ok\"");
            Triggers tr_dist;
            tr_dist.words = {"<tool>"};
            tr_dist.patterns = {"<\\|message\\|>\\n?(<atem:function_calls>)"};
            for (const char* tail : {"<|message|>Sure", "<|message|>\n", "<|message|><atem:", "<|message|>\n<atem:",
                                     "<|message|>Sure<too", "<|message|><atem:<too"}) {
                GrammarState s(g_dist, tr_dist);
                CHECK(s.accept(tail) && !s.active());
                check_all_tokens(s, qvoc, "distinct_word_pat");
            }

            // Overlapping short literal_prefix ("aa" in "aaa") with post_literal ("bc") and non-capturing/bare/opt_nl=\n
            {
                auto g_ov = parse("root ::= \"bc\" | \"ab\" | \"a\"");
                for (const char* pat : {"aa(bc)", "aa(?:bc)", "aa\\n?(ab)", "aa\\n?(\\nab)"}) {
                    Triggers tr_ov;
                    tr_ov.patterns = {pat};
                    for (const char* tail : {"a", "aa", "aaa", "aaab", "aa\n", "aaa\n", "aa\na", "aa\n\n"}) {
                        GrammarState s(g_ov, tr_ov);
                        if (!s.accept(tail) || s.active()) continue;
                        check_all_tokens(s, qvoc, pat);
                    }
                }
            }

            // Multiple patterns: two post_literal patterns, plus one post_literal + one general fallback pattern
            {
                auto g_multi = parse("root ::= \"<atem:function_calls>\" | \"<tool>ok\" | \"a\"");
                Triggers tr_m1;
                tr_m1.patterns = {"<\\|message\\|>\\n?(<atem:function_calls>)", "<tool>\\n?(ok)"};
                for (const char* tail : {"<|message|>Sure", "<|message|><atem:", "<|message|><tool>",
                                         "<|message|><tool>\n", "<|message|>x<tool>bad", "<tool>x<|message|><atem:"}) {
                    GrammarState s(g_multi, tr_m1);
                    if (!s.accept(tail) || s.active()) continue;
                    check_all_tokens(s, qvoc, "multi_post");
                }
                Triggers tr_m2;
                tr_m2.patterns = {"<\\|message\\|>\\n?(<atem:function_calls>)", "<\\|m\\|>[^<]"};
                for (const char* tail : {"<|message|>Sure", "<|message|><atem:", "<|m|>", "<|m|><", "<|message|><|m|><"}) {
                    GrammarState s(g_multi, tr_m2);
                    if (!s.accept(tail) || s.active()) continue;
                    check_all_tokens(s, qvoc, "multi_mixed");
                }
            }

            // Non-matching shapes stay valid=false and retain full-scan parity
            {
                auto g_fb = parse("root ::= \"<atem:function_calls>\" | \"ok\" | \"a\"");
                for (const char* pat : {"<\\|message\\|>\\n?(a+)", "<\\|message\\|>\\n?(ok|a)",
                                        "<\\|message\\|>\\n?(ok)x", "<\\|message\\|>\\n?(ok)?",
                                        "^<\\|message\\|>\\n?(ok)", "<\\|message\\|>\\n?(?=ok)"}) {
                    Triggers tr_fb;
                    tr_fb.patterns = {pat};
                    for (const char* tail : {"<|message|>", "<|message|>Sure", "<|message|>\n"}) {
                        GrammarState s(g_fb, tr_fb);
                        if (!s.accept(tail) || s.active()) continue;
                        check_all_tokens(s, qvoc, pat);
                    }
                }
            }
        }
    }
}
}  // namespace grammar_test
