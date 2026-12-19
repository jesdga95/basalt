// tests/models/qwen4exp/draft_list_test.cpp - a draft vocabulary given on its own (--draft-vocab): the lists the check
// accepts and refuses (order, repeats, range, size, the room the context rows need), the bytes read once at start,
// which every reader then sees whatever the file holds later, and the Russian promotion built from the pack's own list
// and tokenizer tables - host only.
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"
#include "models/qwen4exp/load/draft_profile.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::core;
using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static std::vector<uint8_t> bytes_of(const std::vector<int32_t>& ids) {
    std::vector<uint8_t> b(ids.size() * 4);
    if (!ids.empty()) std::memcpy(b.data(), ids.data(), b.size());
    return b;
}

static bool accepted(const std::vector<int32_t>& ids, int64_t n_vocab) { return draft_list_check(bytes_of(ids), n_vocab).empty(); }

static std::string write_file(const std::string& name, const std::vector<uint8_t>& b) {
    const std::string path = "draft_list_test_" + name + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        std::printf("FAIL   cannot write the fixture %s\n", path.c_str());
        ++failures;
        return path;
    }
    if (!b.empty()) std::fwrite(b.data(), 1, b.size(), f);
    std::fclose(f);
    return path;
}

int main() {
    std::printf("qwen4exp_draft_list_test:\n");
    const int64_t V = 4096;   // a vocabulary with room for 4096 - 1024 listed ids beside the context rows
    // the lists the converter's form allows and the tiers the drafters read
    check(accepted({0, 5, 9, 4000}, V), "one ascending tier");
    check(accepted({3, 7, 11, 1, 2, 9}, V), "a base tier then an added tier");
    std::vector<int32_t> most;
    for (int32_t i = 0; i < V - Dflash2CtxRows::kRows; ++i) most.push_back(i);
    check(accepted(most, V), "as many ids as leave room for the context rows");
    // refused
    check(!accepted({}, V), "empty: refused");
    check(draft_list_check({1, 0, 0, 0, 2}, V) == "not a file of int32 token ids", "not whole int32 ids: refused");
    check(!accepted({1, 5, 5, 9}, V), "a repeat inside a tier: refused");
    check(!accepted({1, 5, 9, 2, 5}, V), "an id in both tiers: refused");
    check(!accepted({5, 3, 4, 1, 2}, V), "three ascending runs: refused");
    check(!accepted({9, 8, 7}, V), "descending: refused");
    check(!accepted({0, 4096}, V), "an id past the vocabulary: refused");
    check(!accepted({-1, 0, 1}, V), "a negative id: refused");
    check(!accepted({0, 1, 2, -1}, V), "a trailing -1 after a valid base: refused");
    most.push_back(V - Dflash2CtxRows::kRows);
    check(!accepted(most, V), "too many ids for the context rows: refused");
    std::vector<int32_t> all;
    for (int32_t i = 0; i < V; ++i) all.push_back(i);
    check(!accepted(all, V), "every id of the vocabulary: refused");

    // read once: the range answers from the bytes read, not from the file
    FileRange r;
    std::string err;
    check(!draft_list_read("draft_list_test_absent.bin", V, r, err) && !err.empty(), "a missing file: refused");
    std::vector<int32_t> big((size_t) V, 0);   // the size alone refuses it, before any read
    const std::string huge = write_file("huge", bytes_of(big));
    err.clear();
    check(!draft_list_read(huge, V, r, err) && err.find("bytes: more than") != std::string::npos, "an oversized file: refused by its size");
    const std::string odd = write_file("odd", std::vector<uint8_t>{1, 2, 3});
    check(!draft_list_read(odd, V, r, err) && err == "not a file of int32 token ids", "a file not of int32s: refused by its size");
    const std::string bad = write_file("bad", bytes_of({4, 2, 3, 1}));
    check(!draft_list_read(bad, V, r, err) && err == "the ids are not one or two ascending runs", "a malformed file: refused with why");
    const std::vector<int32_t> ids = {2, 6, 30, 1, 4};
    const std::string good = write_file("good", bytes_of(ids));
    err.clear();
    const bool read = draft_list_read(good, V, r, err);
    check(read && err.empty() && r.held != nullptr && r.size() == ids.size() * 4 && r.exists(), "a valid file: held");
    write_file("good", bytes_of({7, 8}));   // the file changes after the read
    std::vector<uint8_t> back;
    check(read_range(r, back, err) && back == bytes_of(ids), "the held bytes, not the file's new ones");
    int32_t third = 0;
    check(read_range_at(r, 8, &third, 4, err) && third == 30, "a read inside the held bytes");
    check(!read_range_at(r, 16, &third, 8, err), "a read past the held bytes: refused");
    std::vector<int32_t> base;
    check(dflash2_read_list(r, V, 2, base, err) && base == std::vector<int32_t>({2, 6, 30}), "a block drafter reads its base tier");
    std::remove(bad.c_str());
    std::remove(good.c_str());
    // the Russian promotion (draft_profile_ru) on a fabricated vocabulary: the letters spelled GPT-2 byte-level in
    // the JSON (\u00d0\u0132 is the Cyrillic A, its bytes D0 90; a type-3/4 special keeps its literal text instead),
    // and the full type row of the vocabulary built with it.  vocab_b adds the Yo word (16), the specials (20, 21),
    // the Greek letter and cut UTF-8 no Russian (22-24), the word with the Russian in its middle (30), U+0404 outside
    // the Russian set (31) and the two D1 bounds (32: D1 80, 33: D1 91)
    const std::string vocab_a = R"({"\u0061":3,"\u0062":7,"\u0063":1,"\u0064":9,"\u007A":4095,"\u00d0\u0132":2,"\u00d0\u0133":11,"\u00d0\u00b6":15})";
    const std::string vocab_b = R"({"\u0061":3,"\u0062":7,"\u0063":1,"\u0064":9,"\u007A":4095,
                                   "\u00d0\u0132":2,"\u00d0\u0133":11,"\u00d0\u00b6":15,
                                   "\u00d0\u0123\u00d1\u0133":16,
                                   "\u0410":20,"\u0451":21,
                                   "\u03b1":22,"\u00d0":23,"\u00d0A":24,
                                   "\u0062\u00d0\u0132\u0064":30,
                                   "\u00d0\u0126":31,
                                   "\u00d1\u0122":32,"\u00d1\u0133":33,
                                   "\u0067":40,"\u0068":50})";
    std::string types = "[";
    for (int i = 0; i < 4096; ++i) {
        if (i) types += ",";
        types += i == 20 ? "3" : i == 21 ? "4" : "0";
    }
    types += "]";
    std::vector<uint8_t> out;
    const auto run = [&](const std::vector<int32_t>& stock, const std::string& vocab) {
        return draft_profile_ru(bytes_of(stock), vocab, types, V, out, err);
    };
    check(run({3, 7, 11, 1, 2, 9}, vocab_a) && out == bytes_of({2, 3, 7, 11, 15, 1, 9}),
          "RU ids added from absent and promoted from the added tier, the base kept");
    const std::vector<uint8_t> once = out;
    std::vector<uint8_t> twice;
    check(draft_profile_ru(once, vocab_a, types, V, twice, err) && twice == once,
          "applying the promotion to its own result changes nothing");
    check(run({40, 50, 20, 21, 22, 23, 24, 31}, vocab_b) &&
              out == bytes_of({2, 11, 15, 16, 30, 32, 33, 40, 50, 20, 21, 22, 23, 24, 31}),
          "the middle Russian and both D1 bounds promoted; U+0404, specials, other letters and cut UTF-8 kept out");
    check(run({1, 2, 3}, vocab_a) && out == bytes_of({1, 2, 3, 11, 15}), "a one-tier list keeps its run");
    check(!run({40, 50, 16, 60}, vocab_b) && !err.empty(),
          "promotion pushing the added tier above the base: refused");
    std::vector<int32_t> wide;
    for (int32_t i = 1024; i < 4096; ++i) wide.push_back(i);
    check(!run(wide, vocab_a) && !err.empty(), "3075 ids past the room the 1024 context rows leave: refused");
    check(!draft_profile_ru(bytes_of({1}), vocab_a, types, 0, out, err) && !err.empty(),
          "no vocabulary to size the list: refused");
    check(!draft_profile_ru(bytes_of({5, 3, 4, 1, 2}), vocab_a, types, V, out, err) && !err.empty(),
          "a malformed stock list: refused");
    check(!draft_profile_ru(bytes_of({1, 2}), "{}", types, V, out, err) && !err.empty(),
          "an empty vocabulary table: refused");
    const std::string vocab_short = R"({"\u0061":3,"\u00d0\u0132":2})";
    check(!draft_profile_ru(bytes_of({1, 2}), vocab_short, types, V, out, err) && !err.empty(),
          "tables not reaching the last id: refused");
    const std::string vocab_plain = R"({"\u0061":1,"\u007A":4095})";
    check(!draft_profile_ru(bytes_of({1}), vocab_plain, types, V, out, err) && !err.empty(),
          "a vocabulary without a Russian letter: refused");
    std::printf("qwen4exp_draft_list_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
