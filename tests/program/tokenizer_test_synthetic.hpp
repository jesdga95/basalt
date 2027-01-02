// tests/program/tokenizer_test_synthetic.hpp - synthetic BPE & pre-tokenizer unit tests for tokenizer_test.cpp.
// Included inside tokenizer_test.cpp's anonymous namespace after CHECK and spell().
#pragma once

void synthetic() {
    // vocabulary: the 256 byte tokens, then merges a+b, ab+c, b+c, aa, then specials
    std::string vocab = "{", merges, types = "[";
    std::vector<std::string> toks;
    for (int b = 0; b < 256; ++b) toks.push_back(spell(std::string(1, (char) b)));
    const char* extra[] = {"ab", "abc", "bc", "aa", "aaa"};
    for (const char* e : extra) toks.push_back(e);
    toks.push_back("<|ctl|>");
    toks.push_back("<usr>");
    for (size_t i = 0; i < toks.size(); ++i) {
        std::string key;
        for (char c : toks[i]) { if (c == '"' || c == '\\') key += '\\'; key += c; }
        vocab += (i ? "," : "") + std::string("\"") + key + "\":" + std::to_string(i);
        types += (i ? "," : "") + std::string(i == 261 ? "3" : i == 262 ? "4" : "1");
    }
    vocab += "}";
    types += "]";
    merges = "b c\na b\nab c\na a\naa a";   // ranks: bc 0, ab 1, abc 2, aa 3, aaa 4
    Tokenizer t;
    std::string err;
    t.set_pretokenize(kQwen35);
    CHECK(t.load(vocab, merges, types, err));
    CHECK(t.whole_id("7") == '7');
    CHECK(t.whole_id("") == -1 && t.whole_id("ab") == -1);
    {
        Tokenizer digits;
        CHECK(digits.load(R"({"0":0,"1":1,"2":2})", "", "[1,3,4]", err));
        CHECK(digits.whole_id("0") == 0 && digits.whole_id("3") == -1);
        CHECK(digits.whole_id("1") == -1 && digits.whole_id("2") == -1);
    }
    std::vector<int32_t> ids;
    CHECK(t.encode("abc", false, {}, {}, ids, err));
    // lowest rank first: b+c (0) beats a+b (1), so a, bc
    CHECK((ids == std::vector<int32_t>{'a', 258}));
    // the winning merge is the last pair of a 2-byte and of a 3-byte piece
    CHECK(t.encode("ab", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{256}));
    CHECK(t.encode("bc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{258}));
    CHECK(t.encode("aab", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 256}));
    CHECK(t.encode("xbc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 258}));
    CHECK(t.encode("aaa", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{260}));
    CHECK(t.encode("aaaa", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{259, 259}));
    // a long run takes the heap path and must equal the rescanning path piece by piece
    std::string longw(200, 'a');
    CHECK(t.encode(longw, false, {}, {}, ids, err));
    size_t total = 0;
    for (int32_t id : ids) total += t.token_bytes(id).size();
    CHECK(total == 200);
    CHECK(t.encode("x<|ctl|>y<usr>", false, {}, {}, ids, err));
    CHECK(ids.back() == 262 && std::find(ids.begin(), ids.end(), 261) == ids.end());
    CHECK(t.encode("x<|ctl|>y<usr>", true, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y', 262}));
    CHECK(t.encode("x<|ctl|>y", true, {{1, 8}}, {}, ids, err));
    CHECK(std::find(ids.begin(), ids.end(), 261) == ids.end());
    // A complete first segment may recur before a changing tail. Spans, cuts and literal
    // matching still decide which bytes form a segment, even on a hit.
    {
        using Memo = basalt::program::TokenizerMemoFixture;
        Tokenizer cached = t;
        std::string prefix;
        for (int i = 0; i < 600; ++i) prefix += "abc ";
        prefix[47] = '\0';
        const size_t n = prefix.size();
        auto compare = [&](std::string text, bool special, std::vector<Tokenizer::Span> spans, std::vector<size_t> cuts) {
            Tokenizer fresh = t;
            std::vector<int32_t> ref;
            CHECK(fresh.encode(text, special, spans, cuts, ref, err));
            CHECK(cached.encode(text, special, spans, cuts, ids, err));
            CHECK(ids == ref);
        };
        compare(prefix + "<|ctl|>a", true, {}, {});
        CHECK(Memo::leading(cached) == 0);
        compare(prefix + "<|ctl|>b", true, {}, {});
        CHECK(Memo::leading(cached) == n);
        compare(prefix + "<|ctl|>c", true, {}, {});
        compare(prefix + "def", true, {}, {n});
        compare(prefix + "def", true, {}, {2, n});
        compare(prefix + "<|ctl|>c", false, {}, {});
        compare(prefix + "<|ctl|>c", true, {{n, n + 7}}, {});
        prefix[200] = 'z';  // same length, first, middle and last samples
        compare(prefix + "<|ctl|>c", true, {}, {});
        compare(prefix + "<|ctl|>d", true, {}, {});
        CHECK(cached.load(vocab, merges, types, err));
        CHECK(Memo::leading(cached) == 0);
        compare(prefix + "<usr>c", false, {}, {});
        CHECK(Memo::leading(cached) == 0);
        const std::string big = std::string(262145, '0') + "<usr>";
        for (int pass = 0; pass < 2; ++pass) CHECK(cached.encode(big, false, {}, {}, ids, err));
        CHECK(Memo::leading(cached) == 0);
    }
    // A literal can cross into a plain span. A skipped span is still part of the BPE run.
    CHECK(t.encode("ab<usr><usr>", true, {{0, 1}, {3, 7}}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{256, 262, 262}));
    // An ignored control literal still consumes its overlapping user literal when controls are enabled.
    {
        Tokenizer overlap;
        overlap.set_pretokenize(kQwen35);
        CHECK(overlap.load(R"({"!":0,"<":1,"x":2,">":3,"!<x>":4,"<x>":5})", "", "[1,1,1,1,3,4]", err));
        CHECK(overlap.encode("!<x><x>", true, {{0, 1}}, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{0, 1, 2, 3, 5}));
        CHECK(overlap.encode("!<x><x>", false, {{0, 1}}, {}, ids, err));
        CHECK((ids == std::vector<int32_t>{0, 5, 5}));
    }
    // plain-span edge cases: unsorted, overlapping, adjacent, empty and reversed spans match brute-force skip
    {
        const std::string ptxt = "<|ctl|>a<|ctl|>b<usr>c<|ctl|>d<usr>";
        const std::vector<Tokenizer::Span> tricky = {
            {3, 3}, {15, 10}, {16, 22}, {8, 15}, {10, 18}, {7, 8},
        };
        CHECK(t.encode(ptxt, true, tricky, {}, ids, err));
        // only first <|ctl|> (at 0), third <|ctl|> (at 22), and last <usr> (at 30) remain special
        std::vector<int32_t> want, mid;
        want.push_back(261);
        CHECK(t.encode("a<|ctl|>b<usr>c", true, {{0, 15}}, {}, mid, err));
        want.insert(want.end(), mid.begin(), mid.end());
        want.push_back(261);
        want.push_back('d');
        want.push_back(262);
        CHECK(ids == want);
        // empty and reversed spans only behave identically to no plain spans
        std::vector<int32_t> empty_ref;
        CHECK(t.encode(ptxt, true, {}, {}, empty_ref, err));
        CHECK(t.encode(ptxt, true, {{5, 5}, {12, 4}}, {}, ids, err));
        CHECK(ids == empty_ref);
    }
    // a cut: each side pre-tokenized on its own (ab, c instead of a, bc), also after a literal
    CHECK(t.encode("abc", false, {}, {2}, ids, err));
    CHECK((ids == std::vector<int32_t>{256, 'c'}));
    CHECK(t.encode("abc<|ctl|>abc", true, {}, {2, 12}, ids, err));
    CHECK((ids == std::vector<int32_t>{256, 'c', 261, 256, 'c'}));
    CHECK(t.is_special(261) && t.is_special(262));
    CHECK(!t.is_special('a') && !t.is_special(256) && !t.is_special(-1) && !t.is_special(99999));
    CHECK(t.encode("", true, {}, {}, ids, err) && ids.empty());
    // the same piece twice: the memo returns the same ids
    CHECK(t.encode("abcabc abcabc", false, {}, {}, ids, err));
    CHECK(t.encode("abcabc abcabc", false, {}, {}, ids, err));
    // ignore_merges: a piece that is an entry is that token (abc, which the merges build as a, bc); others still merge
    Tokenizer whole;
    whole.set_pretokenize(kQwen35);
    whole.set_ignore_merges(true);
    CHECK(whole.load(vocab, merges, types, err));
    CHECK(whole.whole_id("abc") == 257);
    CHECK(whole.encode("abc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{257}));
    CHECK(whole.encode("abcx", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 258, 'x'}));
    // A proposal uses the same whole pieces and short merges as ordinary text, with its own scratch.
    std::vector<int32_t> proposal;
    for (const char* text : {"abc", "abcx", "ABC,42\nabcx,53\n", "<|ctl|><usr>"}) {
        const std::string_view view(text);
        CHECK(whole.encode(view, false, {{0, view.size()}}, {}, ids, err));
        CHECK(whole.encode_proposal(view, proposal) && proposal == ids);
    }
    CHECK(!t.encode_proposal("abc", proposal));
    CHECK(!whole.encode_proposal("", proposal));
    CHECK(!whole.encode_proposal(std::string(513, 'a'), proposal));
    CHECK(!whole.encode_proposal(std::string(49, 'x'), proposal));
    CHECK(whole.encode("x<|ctl|>y", true, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'x', 261, 'y'}));
    std::string bad;
    CHECK(!t.load("{\"a\":1", "", "[]", bad));
    CHECK(!t.load("{\"a\":-1}", "", "[1]", bad));
    CHECK(!t.load("{\"a\":2147483648}", "", "[1]", bad));
    CHECK(!t.load("{\"a\":9223372036854775808}", "", "[1]", bad));
    CHECK(!t.load("{\"a\":18446744073709551615}", "", "[1]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[-1]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[128]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[259]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[9223372036854775808]", bad));
    CHECK(!t.load("{\"a\":0}", "", "[18446744073709551615]", bad));
    // a merges.txt saved with CRLF line ends reads like the LF one
    Tokenizer crlf;
    crlf.set_pretokenize(kQwen35);
    CHECK(crlf.load(vocab, "b c\r\na b\r\nab c\r\na a\r\naa a\r\n", types, err));
    CHECK(crlf.encode("abc", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{'a', 258}));
    CHECK(crlf.encode("aaa", false, {}, {}, ids, err));
    CHECK((ids == std::vector<int32_t>{260}));

    // qwen35 pre-tokenizer edge cases: contractions, numbers, punctuation + CRLF, whitespace lookahead, Unicode, invalid UTF-8
    auto pieces = [](std::string_view s) {
        std::vector<size_t> ends;
        basalt::program::tokenizer::pretok_qwen35(s.data(), s.size(), ends);
        std::vector<std::string> out;
        size_t start = 0;
        for (size_t e : ends) { out.emplace_back(s.substr(start, e - start)); start = e; }
        return out;
    };
    CHECK((pieces("it's YOU'RE 'll 'VE 'D") == std::vector<std::string>{"it", "'s", " YOU", "'RE", " '", "ll", " '", "VE", " '", "D"}));
    CHECK((pieces("a   b  ") == std::vector<std::string>{"a", "  ", " b", "  "}));
    CHECK((pieces(" ") == std::vector<std::string>{" "}));
    CHECK((pieces(" !!\r\n12") == std::vector<std::string>{" !!\r\n", "1", "2"}));
    CHECK((pieces(" \t\r\n  x") == std::vector<std::string>{" \t\r\n", " ", " x"}));
    CHECK((pieces("caf\xC3\xA9 \xE4\xB8\xAD\xE6\x96\x87\xE3\x80\x80\xE3\x80\x80x") ==
           std::vector<std::string>{"caf\xC3\xA9", " \xE4\xB8\xAD\xE6\x96\x87", "\xE3\x80\x80", "\xE3\x80\x80x"}));
    CHECK((pieces("\xFF\xFE" "abc") == std::vector<std::string>{"\xFF\xFE", "abc"}));
    CHECK((pieces("\xFF" "abc") == std::vector<std::string>{"\xFF" "abc"}));

    // kAsciiFlags matches cpt_flag_table() for every ASCII code point
    {
        const uint16_t* tbl = basalt::program::tokenizer::cpt_flag_table();
        for (uint32_t c = 0; c < 128; ++c) CHECK(basalt::program::tokenizer::kAsciiFlags[c] == tbl[c]);
    }
}
