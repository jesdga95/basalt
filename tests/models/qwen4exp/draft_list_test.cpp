// tests/models/qwen4exp/draft_list_test.cpp - a draft vocabulary given on its own (--draft-vocab): the lists the check
// accepts and refuses (order, repeats, range, size, the room the context rows need), and the bytes read once at start,
// which every reader then sees whatever the file holds later - host only.
#include "basalt/models/qwen4exp/decode/dflash2_vocab.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::core;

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

static std::string write_file(const std::string& name, const std::vector<uint8_t>& b, const char* suffix = ".bin") {
    const std::string path = "draft_list_test_" + name + suffix;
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
    // plain-text (.txt) draft vocabularies: comments, optional n_vocab header, whitespace-separated decimal ids
    const std::string txt_good = "draft_list_test_good.txt";
    {
        FILE* f = std::fopen(txt_good.c_str(), "wb");
        const char* body = "# sample (n_vocab=4096)\n2 6 30\n1 4\n";
        if (f != nullptr) { std::fwrite(body, 1, std::strlen(body), f); std::fclose(f); }
    }
    FileRange tr;
    err.clear();
    check(draft_list_read(txt_good, V, tr, err) && err.empty() && tr.held != nullptr && tr.size() == ids.size() * 4,
          "a valid text file: held as int32 bytes");
    std::vector<uint8_t> tback;
    check(read_range(tr, tback, err) && tback == bytes_of(ids), "a valid text file: bytes match binary");
    const std::string packed = write_file("packed", bytes_of(ids), ".txt");
    check(draft_list_read(packed, V, tr, err) && read_range(tr, tback, err) && tback == bytes_of(ids),
          "a packed list with a .txt name keeps both tiers");
    const std::string repeated = write_file("repeated", bytes_of({12, 12}), ".TxT");
    check(!draft_list_read(repeated, V, tr, err) && err == "token id 12 is listed twice",
          "a malformed packed list with a text suffix gets the binary diagnostic");
    const std::string control = write_file("control", {'1', ' ', 'x', 1, 'y'}, ".txt");
    check(!draft_list_read(control, V, tr, err) && err.find("not a token id") != std::string::npos &&
          err.find(char(1)) == std::string::npos, "a text error does not echo control bytes");
    std::remove(packed.c_str());
    std::remove(repeated.c_str());
    std::remove(control.c_str());
    const std::string txt_wrong_vocab = "draft_list_test_wrong_vocab.txt";
    {
        FILE* f = std::fopen(txt_wrong_vocab.c_str(), "wb");
        const char* body = "# sample (n_vocab=9999)\n1 2 3\n";
        if (f != nullptr) { std::fwrite(body, 1, std::strlen(body), f); std::fclose(f); }
    }
    check(!draft_list_read(txt_wrong_vocab, V, tr, err) && err.find("9999") != std::string::npos,
          "a text file for another vocabulary: refused");
    const std::string txt_bad = "draft_list_test_bad.txt";
    {
        FILE* f = std::fopen(txt_bad.c_str(), "wb");
        const char* body = "1 two 3\n";
        if (f != nullptr) { std::fwrite(body, 1, std::strlen(body), f); std::fclose(f); }
    }
    check(!draft_list_read(txt_bad, V, tr, err) && err.find("not a token id") != std::string::npos,
          "a text file with a non-numeric token: refused");
    std::remove(txt_good.c_str());
    std::remove(txt_wrong_vocab.c_str());
    std::remove(txt_bad.c_str());
    std::remove(bad.c_str());
    std::remove(good.c_str());
    std::printf("qwen4exp_draft_list_test: %d failures\n", failures);
    return failures == 0 ? 0 : 1;
}
