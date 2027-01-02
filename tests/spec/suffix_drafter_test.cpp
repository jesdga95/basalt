// tests/spec/suffix_drafter_test.cpp - suffix-lookup drafter unit tests.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using basalt::spec::SuffixDrafter;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}

void unit_tests() {
    {   // Mixed cycles and ascending or descending counters, with no knowledge of the text's format.
        const std::string_view pieces[] = {"", "[", "]", "x", "y", "11", "16", "21", "26", "31", "36", "41"};
        auto bytes = [&](int32_t id) { return pieces[id]; };
        auto piece = [&](std::string_view s) {
            for (int i = 1; i < 12; ++i) if (pieces[i] == s) return i;
            return -1;
        };
        SuffixDrafter d;
        int32_t out[17] = {};
        for (int i = 0; i < 4; ++i) {
            const int32_t line[] = {1, 5 + i, 2, 1, 3 + i % 2, 2, 1, 11 - i, 2, 1, 1, 2};
            d.append(line, 12);
        }
        check(!d.propose_series(23, 16, out, bytes, piece), "earlier requests cannot supply evidence for a series");
        check(!d.propose_series(d.size(), 7, out, bytes, piece), "short tails keep ordinary proposals");
        check(d.propose_series(d.size(), 16, out, bytes, piece) == 16 && out[1] == 9 && out[4] == 3 &&
              out[7] == 7 && out[13] == 10 && out[16] == 0, "series advances both counters and repeats a cycle within budget");
        d.append(0);
        check(!d.propose_series(d.size(), 16, out, bytes, piece), "a break in the pattern leaves no pending proposal");
    }
    {   // The reply renames 7 8 to 9 in a source from the prompt.
        const std::vector<int32_t> src{100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7, 8, 108, 109, 110, 111, 112, 7, 8, 113, 114, 115};
        const auto after = [&](std::initializer_list<int32_t> reply, bool prompt = true) {
            SuffixDrafter d(3, 64);
            if (prompt) d.sync(src.data(), src.size());
            else d.append(src.data(), src.size());
            d.append(1);
            int32_t next = 0;
            for (const int32_t t : reply) { d.append(t); d.propose(1, &next); }   // as a server does: propose, then take tokens
            return d;
        };
        const auto proposes = [](SuffixDrafter& d, std::initializer_list<int32_t> want) {
            int32_t got[32];
            return d.propose((int) want.size(), got) == (int) want.size() && std::equal(want.begin(), want.end(), got);
        };
        const auto agrees = [](SuffixDrafter& d, std::initializer_list<int32_t> taken) {
            int32_t ahead[3] = {}, now[3] = {};
            int match = 0;
            const int k = d.propose_after(taken.begin(), taken.size(), 3, ahead, &match);
            d.append(taken.begin(), taken.size());
            return k > 0 && d.propose(3, now) == k && std::equal(now, now + k, ahead) && d.last_match() == match;
        };
        auto d = after({100, 101, 102, 103, 9, 104, 105, 106});
        check(proposes(d, {107, 9, 108, 109, 110, 111, 112, 9, 113}), "a rename seen once is proposed wherever the old name stands");
        check(proposes(d, {107, 9}) && proposes(d, {107}), "a shorter proposal is the same one cut");
        const int32_t taken[] = {107, 9, 108, 109};
        int32_t ahead[3] = {}, now[3] = {};
        int match = 0;
        const int k = d.propose_after(taken, 4, 3, ahead, &match);
        d.append(taken, 4);
        check(k == 3 && d.propose(3, now) == 3 && std::equal(now, now + 3, ahead) && now[0] == 110 && d.last_match() == match && match == 7,
              "the copy keeps its place and its length across a rename, and looking ahead agrees");
        const std::initializer_list<int32_t> renamed{100, 101, 102, 103, 9, 104, 105, 106, 107, 9, 108, 109, 110, 111, 112};
        auto refused = after(renamed), refused_and_on = after(renamed);
        check(agrees(refused, {7}) && agrees(refused_and_on, {7, 8, 113}), "looking ahead agrees where the reply keeps the old name");
        auto learned = after({100, 101, 102, 103});
        check(agrees(learned, {9, 104, 105, 106}), "looking ahead agrees where the rename is learned on the way");
        auto inside = after({100, 101, 102, 103, 9, 9, 9, 104, 105, 106, 107, 9});
        check(proposes(inside, {9, 9, 108}), "a proposal can start inside a longer new name");
        auto kept = after({100, 101, 102, 103, 9, 104, 105, 106, 107, 7, 8, 108, 109, 110});
        check(proposes(kept, {111, 112, 7, 8, 113}), "a rename the reply did not follow is forgotten");
        auto again = after({100, 101, 102, 103, 9, 104, 105, 106, 107, 9, 108, 109, 110, 111, 112, 7, 8, 113});
        check(proposes(again, {114, 115}) && again.last_match() == 13, "the copy goes on where the reply keeps the old name");
        auto added = after({100, 101, 102, 103, 50, 7, 8, 104, 105, 106});
        check(proposes(added, {107, 7, 8, 108}), "a token only added is no rename");
        auto own = after({100, 101, 102, 103, 9, 104, 105, 106}, false);
        check(proposes(own, {107, 7, 8, 108}), "a reply that copies itself has no renames");
        d.sync(src.data(), src.size());
        for (const int32_t t : {1, 104, 105, 106}) d.append(t);
        check(proposes(d, {107, 7, 8, 108}), "a new history forgets the renames");
        SuffixDrafter end(3, 64);   // the break is two tokens before the end of the prompt
        end.sync(src.data(), 7);
        int32_t next = 0;
        for (const int32_t t : {1, 100, 101, 102, 103, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9}) { end.append(t); end.propose(1, &next); }
        check(end.size() == 24, "a source that ends in the break is not read past its end");
        const auto last = [](const std::vector<int32_t>& prompt, std::initializer_list<int32_t> reply) {
            SuffixDrafter s(3, 64);
            s.sync(prompt.data(), prompt.size());
            int32_t token = 0;
            for (const int32_t t : reply) { s.append(t); s.propose(1, &token); }
            return token;
        };
        check(last({100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7}, {8, 100, 101, 102, 103, 9, 104, 105, 106, 107}) == 7 &&
              last({100, 101, 102, 103, 7, 8, 104, 105, 106, 107, 7, 8}, {1, 100, 101, 102, 103, 9, 104, 105, 106, 107}) == 9,
              "a name cut by the end of the prompt is not the old name");
        check(last({110, 111, 112, 7, 8, 113, 100, 101, 102, 103, 7}, {8, 104, 105, 106, 100, 101, 102, 103, 9, 104, 105, 106, 110, 111, 112}) == 7,
              "no rename is learned past the end of the prompt");
        SuffixDrafter alike(3, 64);   // 5 to 6, 7 8 to 10; the 5 that stays frees its place for 7 to 9
        const std::vector<int32_t> names{11, 12, 13, 5, 14, 15, 16, 7, 8, 17, 18, 19, 5, 20, 21, 22, 7, 23, 24, 25, 7, 8, 26, 27, 28, 7, 29, 30, 31};
        alike.sync(names.data(), names.size());
        for (const int32_t t : {11, 12, 13, 6, 14, 15, 16, 10, 17, 18, 19, 5, 20, 21, 22, 9, 23, 24, 25}) { alike.append(t); alike.propose(1, &next); }
        check(proposes(alike, {10, 26, 27, 28, 9, 29}), "of two old names that start alike, the longer one is proposed");
    }
    {   // Only the first field varies. The sequence 13, 51, 17 has no constant step.
        const std::string_view pieces[] = {"", "13", "51", "17", "99", "11", "a", "b", "c", "d", "e", "f", "g", ","};
        auto bytes = [&](int32_t id) { return pieces[id]; };
        auto piece = [](std::string_view) { return -1; };
        auto next = [&](const std::vector<int32_t>& prompt, bool enabled = true, size_t generated = 24) {
            SuffixDrafter d;
            d.append(prompt.data(), prompt.size());
            for (int i = 1; i <= 3; ++i) {
                const int32_t row[] = {i, 6, 7, 8, 9, 10, 11, 12};
                d.append(row, 8);
            }
            int32_t out[16] = {};
            const int n = d.propose_series(generated, 15, out, bytes, piece, enabled);
            check(out[15] == 0 && d.size() == prompt.size() + 24, "a prompt lookup respects the budget and leaves history intact");
            return std::vector<int32_t>(out, out + n);
        };
        const std::vector<int32_t> want{4, 6, 7, 8, 9, 10, 11, 12};
        check(next({1, 13, 2, 13, 3, 13, 4, 13, 5}) == want && next({1, 2, 3, 4}, false).empty(),
              "an enabled lookup follows one irregular number, then stops before the next");
        check(next({1, 2, 3, 4, 1, 2, 3, 4}) == want && next({1, 2, 3, 4, 1, 2, 3, 5}).empty(),
              "all occurrences must agree on the next number");
        check(next({1, 2, 0, 3, 4}).empty() && next({1, 2, 3}).empty() && next({1, 2, 3, 4}, true, 29).empty(),
              "a match cannot cross a control token or use generated tokens as prompt evidence");
        std::vector<int32_t> prompt{1, 2, 3, 4};
        prompt.resize(2048, 6);
        check(next(prompt) == want, "the first token of the prompt tail is eligible");
        prompt.push_back(6);
        check(next(prompt).empty(), "older prompt tokens are outside the scan");

        SuffixDrafter middle;
        const int32_t list[] = {1, 2, 3, 4};
        middle.append(list, 4);
        for (int i = 1; i <= 3; ++i) {
            const int32_t row[] = {6, 7, 8, i, 9, 10, 11, 12};
            middle.append(row, 8);
        }
        int32_t out[15] = {};
        check(middle.propose_series(24, 15, out, bytes, piece, true) == 11 && out[3] == 4 && out[10] == 8,
              "a field inside the row uses its matching column and stops before the next irregular token");
    }
    {   // One byte per token. The latest four line breaks delimit three complete rows and a partial row.
        const std::string input = "42 Ada\n13 Roe\n91 Ted\n54 Kay\n87 Zoe\n35 Ben\n67 Gus\n92 Pat\n";
        const std::string reply = "name,unit\nAda,42\nRoe,13\nTed,91\n";
        const std::string tail = "Kay,54\nZoe,87\nBen,35\nGus,67\nPat,92\n";
        std::string vocab;
        for (int c = 0; c < 128; ++c) vocab.push_back((char) c);
        auto bytes = [&](int32_t id) {
            return id > 0 && id < 128 ? std::string_view(vocab).substr((size_t) id, 1) : std::string_view{};
        };
        bool supported = true, special = false;
        auto encode = [&](std::string_view text, std::vector<int32_t>& ids) {
            ids.assign(text.begin(), text.end());
            if (special) ids[0] = 0;
            return supported;
        };
        auto propose = [&](const std::string& prompt, const std::string& text, int cap = 31) {
            SuffixDrafter d;
            for (char c : prompt) d.append(c);
            for (char c : text) d.append(c);
            int32_t out[32] = {};
            const int k = d.propose_fields(text.size(), cap, out, bytes, encode);
            check(k >= 0 && k <= cap && k <= 31 && out[k] == 0, "a field lookup writes only the proposed tokens");
            std::string result;
            for (int i = 0; i < k; ++i) result += (char) out[i];
            return result;
        };
        check(propose(input, reply) == tail.substr(0, 31), "copy two changing fields in the output order");
        check(propose(input, reply + "Ka") == tail.substr(2, 31) && propose(input, reply + "Ke").empty(),
              "a partial row must agree byte for byte");
        auto gated = [&](bool greedy, bool grammar) {
            return propose(input, reply, SuffixDrafter::lookup_rows(4, 32, 32, greedy, grammar) - 1);
        };
        check(gated(true, false) == tail.substr(0, 31) && gated(false, false).empty() && gated(true, true).empty(),
              "sampling and grammars keep the neural width");
        check(propose(input, reply, 14) == tail.substr(0, 11) && propose(input, reply, 7) == tail.substr(0, 7) &&
              propose(input, reply, 6).empty(), "a short output or KV budget limits the window");
        check(propose(input, R"([{"id":17,"name":"Amy"},{"id":42,"name":"Ada"},{"id":13,"name":"Roe"},{"id":91,"name":"Ted"},)", 15)
              == std::string(R"({"id":54,"name":"Kay"},)").substr(0, 15), "compact records can have fixed field names");
        check(propose(input + input, reply).empty(), "two matching input runs are ambiguous");
        check(propose(input + "42 Ada\n13 Roe\n91 Ted", reply).empty(),
              "a matching final row without a line ending still counts");
        const std::string duplicate = "42 Ada 42\n13 Roe 13\n91 Ted 91\n54 Kay 54\n";
        check(propose(duplicate, reply).empty() && propose(input + duplicate, reply).empty(),
              "an ambiguous input column rules out the mapping even with another matching run");
        check(propose(input, "name,unit\nAda,42\nAda,13\nAda,91\n").empty(), "one varying field stays with series lookup");
        check(propose(input, "name,unit\nAda,42\nRoe;13\nTed,91\n").empty(), "inconsistent punctuation stops a run");
        check(propose(input.substr(0, 7) + '\0' + input.substr(7), reply).empty() &&
              propose(input, reply.substr(0, 11) + '\0' + reply.substr(11)).empty(), "a control token breaks either run");
        check(propose(input + std::string(4096, 'x'), reply).empty() && propose(input, reply + std::string(192, 'x')).empty(),
              "both history scans are bounded");
        supported = false;
        check(propose(input, reply).empty(), "a failed encoding supplies no proposals");
        supported = true;
        special = true;
        check(propose(input, reply).empty(), "encoded control tokens cannot enter a proposal");
    }
    {
        SuffixDrafter d;
        const int32_t cycle[] = {1, 2, 3, 4};
        for (int i = 0; i < 10; ++i) d.append(cycle, 4);
        int32_t out[64] = {};
        const auto bytes = [](int32_t) { return std::string_view("x"); };
        const auto piece = [](std::string_view) { return -1; };
        const int k = d.propose_series(d.size(), 63, out, bytes, piece);
        bool exact = k == 63 && out[63] == 0;
        for (int i = 0; i < 63; ++i) exact &= out[i] == cycle[i % 4];
        check(exact, "a repeating series fills a wide target window within its proposal budget");
    }
    {   // Single-digit tokens, a carry, a borrow, and a window that ends inside the next counter.
        const std::string_view tokens[] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "x", "y", "z"};
        const auto bytes = [&](int32_t id) { return tokens[id]; };
        const auto piece = [](std::string_view s) { return s.size() == 1 ? s[0] - '0' : -1; };
        SuffixDrafter d;
        for (int i = 0; i < 4; ++i) {
            const int32_t row[] = {10, 1, 9, 6 + i, 11, 2, 0, 3 - i, 12, 11, 12, 10};
            d.append(row, 12);
        }
        int32_t out[16] = {};
        const int32_t want[] = {10, 2, 0, 0, 11, 1, 9, 9, 12, 11, 12, 10, 10, 2, 0};
        const int n = d.propose_series(d.size(), 15, out, bytes, piece);
        check(n == 15 && std::memcmp(out, want, sizeof want) == 0 && out[15] == 0,
              "series carries across adjacent digit tokens and stops within the budget");
    }
    {   // a repeated passage is proposed verbatim
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out[8];
        const int n = d.propose(5, out);
        check(n == 5 && out[0] == 13 && out[4] == 17, "repeat proposes the continuation");
        check(d.last_match() == 3, "match length is the shared suffix");
    }
    {   // no earlier occurrence: nothing proposed
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 4, 5, 6, 7};
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) == 0, "no match proposes nothing");
    }
    {   // two occurrences of the trigram: the longer match wins even though it is older
        SuffixDrafter d;
        const std::vector<int32_t> doc = {7, 8, 1, 2, 3, 100, 101, 9, 1, 2, 3, 200, 201, 50, 7, 8, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        const int n = d.propose(2, out);
        check(n == 2 && out[0] == 100 && out[1] == 101, "longest match preferred over most recent");
        check(d.last_match() == 5, "longest match length 5");
    }
    {   // a match shorter than min_match is ignored (only a bigram in common)
        SuffixDrafter d(4);
        const std::vector<int32_t> doc = {1, 2, 3, 9, 5, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[2];
        check(d.propose(2, out) == 0, "min_match respected");
    }
    {   // periodic text: the continuation may run into the current suffix
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6];
        const int n = d.propose(6, out);
        check(n >= 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
    }
    {   // an old source survives later repeats of a common trigram: the longer key still finds it
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 20; ++i) doc.push_back(1000 + i);                       // the source
        for (int r = 0; r < 8; ++r) {                                               // later repeats of the trigram the quote ends on
            for (int i = 0; i < 4; ++i) doc.push_back(2000 + r * 10 + i);
            for (int i = 9; i < 12; ++i) doc.push_back(1000 + i);
            doc.push_back(3000 + r);
        }
        for (int i = 0; i < 12; ++i) doc.push_back(1000 + i);                       // quoting the source again
        d.append(doc.data(), doc.size());
        int32_t out[4];
        const int n = d.propose(4, out);
        check(n == 4 && out[0] == 1012 && out[3] == 1015, "an old source behind a common trigram is found");
        check(d.last_match() >= 12, "its match is the whole quoted stretch");
    }
    {   // a common trigram keeps its WAYS most recent positions through table growth, a copy and a reset
        SuffixDrafter d;
        for (const int earlier : {SuffixDrafter::WAYS - 1, SuffixDrafter::WAYS}) {
            d.reset();
            const int32_t oldest[] = {7, 8, 1, 2, 3, 100};
            d.append(oldest, 6);
            int32_t next = 1000;
            for (int i = 1; i < earlier; ++i) {
                for (int j = 0; j < 1000; ++j) d.append(next++);
                const int32_t again[] = {1, 2, 3, 200 + i};
                d.append(again, 4);
            }
            const int32_t suffix[] = {7, 8, 1, 2, 3};   // takes one of the positions itself
            d.append(suffix, 5);
            SuffixDrafter copy = d;
            for (SuffixDrafter* s : {&d, &copy}) {
                int32_t out[1] = {};
                const bool kept = earlier < SuffixDrafter::WAYS;
                check(s->propose(1, out) == 1 && out[0] == (kept ? 100 : 200 + earlier - 1) && s->last_match() == (kept ? 5 : 3),
                      kept ? "the oldest kept position wins with the longer match" : "an older position gives way to the latest");
            }
        }
    }
    {   // a reset forgets the whole history
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 40; ++i) doc.push_back(500 + i);
        d.append(doc.data(), doc.size());
        d.reset();
        d.append(doc.data(), 12);
        int32_t out[4];
        check(d.propose(4, out) == 0 && d.size() == 12, "after a reset an earlier history is not proposed from");
        d.append(&doc[0], 3);   // the first 3 of it again: only the new history is searched
        check(d.propose(4, out) == 4 && out[0] == 503, "the history since the reset is");
    }
    {   // a reset after a large history indexes a new, smaller one like a fresh drafter
        SuffixDrafter big;
        uint32_t state = 0x9E3779B9u;
        for (int i = 0; i < 60000; ++i) {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            big.append((int32_t) (100000 + (state % 600000)));
        }
        // Replacing a large history can reuse its tables. The old entries must still be gone.
        std::vector<int32_t> replacement(60000);
        for (int i = 0; i < 60000; ++i) replacement[i] = 1 + i % 257;
        big.sync(replacement.data(), replacement.size());
        SuffixDrafter reference;
        reference.sync(replacement.data(), replacement.size());
        int32_t reused[16] = {}, rebuilt[16] = {};
        const int count = big.propose(16, reused);
        check(count > 0 && count == reference.propose(16, rebuilt) && std::equal(reused, reused + count, rebuilt),
              "a long replacement proposes the same tokens with reused and fresh tables");
        auto mixed = big;
        for (int offset : {1, 2}) {
            const auto* short_doc = replacement.data() + offset;
            mixed.sync(short_doc, 8192);
            SuffixDrafter short_ref;
            short_ref.sync(short_doc, 8192);
            const int n = mixed.propose(16, reused);
            check(n > 0 && n == short_ref.propose(16, rebuilt) && std::equal(reused, reused + n, rebuilt),
                  "both short replacements after a long history match a fresh index");
        }
        big.reset();
        check(big.size() == 0 && big.last_match() == 0, "a reset after a large history leaves size and match at zero");
        SuffixDrafter fresh;
        std::vector<int32_t> next_doc;
        for (int i = 0; i < 3000; ++i) next_doc.push_back(1000 + ((i * 37) % 800));
        for (int i = 0; i < 40; ++i) next_doc.push_back(1000 + i);   // an exact quoted tail
        big.sync(next_doc.data(), next_doc.size());
        fresh.sync(next_doc.data(), next_doc.size());
        bool same = true;
        for (int k = 1; k <= 32; k *= 2) {
            int32_t a[32] = {}, b[32] = {};
            const int na = big.propose(k, a), nb = fresh.propose(k, b);
            same = same && na == nb && big.last_match() == fresh.last_match() && std::equal(a, a + na, b);
        }
        const int32_t extra[] = {1012, 1013, 1014};
        int32_t a[16] = {}, b[16] = {};
        int ma = 0, mb = 0;
        const int na = big.propose_after(extra, 3, 8, a, &ma), nb = fresh.propose_after(extra, 3, 8, b, &mb);
        check(same && na == nb && ma == mb && std::equal(a, a + na, b),
              "after a big reset the rebuilt index proposes exactly like a fresh index");
        std::vector<int32_t> newer(2500, 42);
        big.sync(newer.data(), newer.size());   // non-prefix sync: reset then append
        fresh.sync(newer.data(), newer.size());
        int32_t c[8] = {}, e[8] = {};
        const int nc = big.propose(8, c), ne = fresh.propose(8, e);
        check(nc == ne && big.last_match() == fresh.last_match() && std::equal(c, c + nc, e),
              "a non-prefix sync after a big reset matches a fresh index");
    }
    {   // bounded memory: appending beyond the nominal capacity does not crash and still works
        SuffixDrafter d(3, 32, 1024);
        std::vector<int32_t> doc;
        for (int i = 0; i < 5000; ++i) doc.push_back(i % 997);
        d.append(doc.data(), doc.size());
        int32_t out[4];
        check(d.propose(4, out) > 0, "propose after overflow of nominal capacity");
    }
    {   // propose_after queries speculative suffix continuations without mutating the history
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 32; ++i) doc.push_back(700 + i);
        d.append(doc.data(), doc.size());
        const size_t before = d.size();
        const int32_t extra[] = {705, 706, 707, 708, 709, 710, 711, 712};
        int32_t out_a[8] = {}, out_b[8] = {};
        int match_len = 0;
        const int na = d.propose_after(extra, 8, 8, out_a, &match_len);
        check(d.size() == before, "propose_after leaves indexed history untouched");
        check(na == 8 && match_len == 8 && out_a[0] == 713 && out_a[7] == 720, "propose_after returns exact continuation");
        d.append(extra, 8);
        const int nb = d.propose(8, out_b);
        check(na == nb && std::memcmp(out_a, out_b, 8 * sizeof(int32_t)) == 0, "propose_after matches append + propose");
    }
    {   // sync() extends incrementally on matching prefix and resets cleanly on divergence or shrink
        SuffixDrafter inc(3, 64, 4096);
        std::vector<int32_t> turn1;
        for (int i = 0; i < 64; ++i) turn1.push_back(100 + i);
        inc.sync(turn1.data(), turn1.size());
        check(inc.size() == turn1.size(), "sync from empty indexes initial turn");

        std::vector<int32_t> turn2 = turn1;
        for (int i = 10; i < 18; ++i) turn2.push_back(100 + i);
        inc.sync(turn2.data(), turn2.size());

        SuffixDrafter fresh(3, 64, 4096);
        fresh.append(turn2.data(), turn2.size());
        int32_t oa[8] = {}, ob[8] = {};
        const int na = inc.propose(8, oa);
        const int nb = fresh.propose(8, ob);
        check(na == nb && na == 8 && inc.last_match() == fresh.last_match() &&
              std::memcmp(oa, ob, 8 * sizeof(int32_t)) == 0, "sync incremental extension matches fresh drafter");

        // exact same sequence is a no-op that still proposes identically
        inc.sync(turn2.data(), turn2.size());
        check(inc.last_match() == 0, "sync clears last_match");
        const int nc = inc.propose(8, oa);
        check(nc == nb && std::memcmp(oa, ob, 8 * sizeof(int32_t)) == 0, "sync on identical history preserves proposals");

        // divergent sequence resets and does not propose from earlier history
        std::vector<int32_t> other = {100, 101, 102, 999, 100, 101, 102};
        inc.sync(other.data(), other.size());
        const int nd = inc.propose(4, oa);
        check(inc.size() == other.size() && nd == 4 && oa[0] == 999, "sync on divergent history resets stale entries");

        // shorter prefix resets cleanly
        std::vector<int32_t> shorter = {100, 101, 102};
        inc.sync(shorter.data(), shorter.size());
        check(inc.size() == 3 && inc.propose(4, oa) == 0, "sync on shorter history resets");
        inc.sync(nullptr, 0);
        check(inc.size() == 0, "sync to empty clears history");
    }
    {   // an admission can copy the solo index only for the exact prompt and first pick
        const std::vector<int32_t> prompt = {15, 16, 17, 18, 19, 20, 21, 22, 23, 77, 78, 79,
                                             80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91,
                                             15, 16, 17, 18, 19, 20, 21};
        const int32_t pick = 22;
        SuffixDrafter solo(3, 64, 32768);
        solo.sync(prompt.data(), prompt.size());
        solo.append(pick);
        int32_t draft[8] = {};
        check(solo.propose(8, draft) == 8 && draft[0] == 23 && solo.last_match() >= 8,
              "admission fixture has a long suffix match");

        // The old slot can have grown larger tables than the prepared index.
        std::vector<int32_t> old(10000);
        for (size_t i = 0; i < old.size(); ++i) old[i] = 1000 + (int32_t) i;
        SuffixDrafter slot(3, 64, 32768);
        SuffixDrafter reference(3, 64, 32768);
        const auto start_slot = [&] {
            slot.sync(old.data(), old.size());
            reference.sync(old.data(), old.size());
        };
        const auto init_slot = [&](const std::vector<int32_t>& live, int32_t first, bool reused, const char* what) {
            check(slot.sync_and_append(live.data(), live.size(), first, &solo) == reused, what);
            reference.sync(live.data(), live.size());
            reference.append(first);
            check(slot.size() == reference.size() && slot.last_match() == 0, "admission leaves fresh match state");
        };
        const auto compare = [&] {
            int32_t a[8] = {}, b[8] = {};
            const int na = slot.propose(8, a), nb = reference.propose(8, b);
            check(na == nb && slot.last_match() == reference.last_match() &&
                  std::memcmp(a, b, (size_t) na * sizeof(int32_t)) == 0, "admission matches sync plus append");
        };

        start_slot();
        init_slot(prompt, pick, true, "exact history reuses the prepared index");
        compare();
        slot.append(23);
        reference.append(23);
        compare();
        check(solo.size() == prompt.size() + 1 && solo.last_match() >= 8, "reuse leaves the solo index warm and independent");

        std::vector<int32_t> changed = prompt;
        changed[3] = 999;   // same size and tail
        start_slot();
        init_slot(changed, pick, false, "an interior token mismatch rejects reuse");
        compare();

        start_slot();
        init_slot(prompt, 999, false, "a different first pick rejects reuse");
        compare();

        changed = prompt;
        changed.pop_back();
        start_slot();
        init_slot(changed, pick, false, "a different prompt length rejects reuse");
        compare();

        slot.sync(prompt.data(), prompt.size() - 1);
        reference.sync(prompt.data(), prompt.size() - 1);
        init_slot(prompt, pick, false, "a matching slot prefix extends without copying tables");
        compare();
    }
    {   // the shortcut's token test is the drafter's fill cap: the window's own room up to the cap, LONG_ORDER unless
        // the model raises it (a model with a per-token side table raises it to its window's rows)
        SuffixDrafter d;
        check(d.fill_tokens(8) == 7 && d.fill_tokens(9) == 8, "a narrow window asks for its own room");
        check(d.fill_tokens(16) == SuffixDrafter::LONG_ORDER && d.fill_tokens(32) == SuffixDrafter::LONG_ORDER,
              "a window past LONG_ORDER + 1 asks the cap, not its own room");
        check(d.fill_tokens(4) == 3 && d.fill_tokens(2) == 1, "the cap never binds a narrow window");
    }
    {   // the cursor reads on from the position it found, one accepted token at a time
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 24; ++i) doc.push_back(100 + i);          // the source
        d.append(doc.data(), doc.size());
        for (int i = 0; i < 8; ++i) d.append(100 + i);                // quoting it
        int32_t out[8] = {};
        const int n1 = d.propose(8, out);
        check(n1 == 8 && out[0] == 108 && out[7] == 115, "the quote is answered from the source");
        d.append(out, (size_t) n1);                                   // every token accepted
        const int n2 = d.propose(8, out);
        check(n2 == 8 && out[0] == 116 && out[7] == 123, "the cursor reads on from the same source");
    }
    {   // propose is idempotent: serve calls it twice in a round with no append in between
        SuffixDrafter d;
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        d.append(doc.data(), doc.size());
        const int32_t again[] = {10, 11, 12};
        d.append(again, 3);
        int32_t out1[8] = {}, out2[8] = {};
        const int n1 = d.propose(6, out1);
        const int n2 = d.propose(6, out2);
        check(n1 == n2 && n1 > 0 && d.last_match() > 0 &&
              std::memcmp(out1, out2, (size_t) n1 * sizeof(int32_t)) == 0,
              "propose twice without an append returns the same proposals");
    }
    {   // one token off the source clears the cursor; the next proposal is the search answer
        SuffixDrafter d;
        SuffixDrafter fresh;
        std::vector<int32_t> doc;
        for (int i = 0; i < 24; ++i) doc.push_back(100 + i);
        d.append(doc.data(), doc.size());
        for (int i = 0; i < 8; ++i) d.append(100 + i);
        int32_t out[8] = {};
        d.propose(8, out);
        d.append(108); d.append(109);
        d.append(999);                                                // off the source
        for (int i = 0; i < 8; ++i) d.append(100 + i);                // quoting again
        fresh.append(doc.data(), doc.size());
        const int32_t tail2[] = {100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 999,
                                 100, 101, 102, 103, 104, 105, 106, 107};
        fresh.append(tail2, 19);
        int32_t fo[8] = {};
        const int nf = fresh.propose(8, fo);
        const int n = d.propose(8, out);
        check(n == 8 && n == nf && out[0] == 108 && d.last_match() == 8 &&
              std::memcmp(out, fo, (size_t) nf * sizeof(int32_t)) == 0 &&
              d.last_match() == fresh.last_match(),
              "a divergent token clears the cursor and the search answers");
    }
    {   // last_match is the matched suffix length, not the number of proposals
        SuffixDrafter d;
        std::vector<int32_t> doc;
        for (int i = 0; i < 64; ++i) doc.push_back(7000 + i);
        d.append(doc.data(), doc.size());
        for (int i = 0; i < 12; ++i) d.append(7000 + i);              // quoting twelve
        int32_t out[20] = {};
        const int n = d.propose(20, out);
        check(n == 20 && d.last_match() == 12, "last_match is the matched suffix, not the proposal length");
        d.append(out, (size_t) n);
        int32_t narrow[4] = {};
        const int nn = d.propose(4, narrow);
        check(nn == 4 && d.last_match() == 32, "last_match stays the matched suffix on a narrow proposal");
    }
    {   // periodic text: the cursor keeps the quote going round after round
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[6] = {};
        const int n1 = d.propose(3, out);
        check(n1 == 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "periodic continuation");
        d.append(out, (size_t) n1);
        const int n2 = d.propose(3, out);
        check(n2 == 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "the cursor keeps the periodic quote going");
        d.append(out, (size_t) n2);
        const int n3 = d.propose(3, out);
        check(n3 == 3 && out[0] == 1 && out[1] == 2 && out[2] == 3, "and keeps going after another full round");
    }
    {   // a slot carrying a live cursor into a different admission starts fresh
        const std::vector<int32_t> live1 = {10, 11, 12, 13, 14, 15, 16, 10, 11, 12, 13};
        SuffixDrafter slot(3, 64, 4096);
        slot.sync(live1.data(), live1.size());
        int32_t out[4] = {};
        check(slot.propose(3, out) == 3 && out[0] == 14, "the first conversation seeds the cursor");
        const std::vector<int32_t> live2 = {90, 91, 92, 93, 94, 95, 90, 91, 92, 93};
        const int32_t pick2 = 94;
        SuffixDrafter prepared(3, 64, 4096);
        prepared.sync(live2.data(), live2.size());
        prepared.append(pick2);
        SuffixDrafter reference(3, 64, 4096);
        reference.sync(live2.data(), live2.size());
        reference.append(pick2);
        check(slot.sync_and_append(live2.data(), live2.size(), pick2, &prepared),
              "a different admission reuses the slot");
        int32_t sa[4] = {}, sb[4] = {};
        const int na = slot.propose(3, sa);
        const int nb = reference.propose(3, sb);
        check(na == nb && na == 3 && std::memcmp(sa, sb, 3 * sizeof(int32_t)) == 0 &&
              slot.last_match() == reference.last_match(),
              "a stale cursor does not survive admission");
    }
    {   // the case the cursor is for: two copies of one suffix, different continuations, and an accept that
        // puts the newer copy level. max_match of 8 is what the quote reaches, so both cap alike and the
        // search tie-break (most recent first) hands the answer to the other copy; the locked source does not.
        const std::vector<int32_t> two = {
            90, 91, 92, 93, 94, 95, 96, 97, 98,      // the context only the older copy shares with the quote
            100, 101, 102, 103, 104, 105,            // the suffix, older copy
            300, 301, 302, 303, 304,                 // its continuation
            555, 556, 557, 558,
            60, 61, 62,                              // other context in front of the newer copy
            100, 101, 102, 103, 104, 105,            // the same suffix, newer copy
            300, 301, 302, 400, 401,                 // a continuation that starts alike, then goes elsewhere
            800, 801, 97, 98,                        // the quote, with the older copy's context in front
            100, 101, 102, 103, 104, 105,
        };
        SuffixDrafter d(3, 8);
        d.append(two.data(), two.size());
        int32_t out[4] = {};
        const int n1 = d.propose(4, out);
        check(n1 == 4 && out[0] == 300 && out[3] == 303 && d.last_match() == 8,
              "the older copy answers first: its match runs deeper");
        d.append(300); d.append(301); d.append(302);   // a partial accept: both copies still agree here
        int32_t locked[4] = {};
        const int n2 = d.propose(4, locked);
        SuffixDrafter searched(3, 8);                 // the same history, searched for the first time
        searched.append(two.data(), two.size());
        searched.append(300); searched.append(301); searched.append(302);
        int32_t moved[4] = {};
        int moved_match = 0;
        const int nm = searched.propose_after(nullptr, 0, 4, moved, &moved_match);
        check(nm == 4 && moved[0] == 400 && moved_match == 8, "the accept puts the newer copy level and ahead");
        check(n2 == 4 && locked[0] == 303 && locked[1] == 304 && d.last_match() == moved_match,
              "the cursor still reads on from the position it locked");
    }
    {   // the launch-skip simulation answers exactly as the draft it stands for, the match included
        SuffixDrafter d(3, 8);
        std::vector<int32_t> doc;
        for (int i = 0; i < 16; ++i) doc.push_back(400 + i);   // the source
        for (int i = 0; i < 12; ++i) doc.push_back(400 + i);   // quoting it
        d.append(doc.data(), doc.size());
        int32_t out[8] = {};
        check(d.propose(8, out) == 8 && out[0] == 412, "the quote is answered from the source");
        int32_t sim[8] = {}, real[8] = {};
        int sim_match = 0;
        const int ns = d.propose_after(nullptr, 0, 8, sim, &sim_match);
        const int npr = d.propose(8, real);
        check(ns == npr && ns > 0 && sim_match == d.last_match() &&
              std::memcmp(sim, real, (size_t) npr * sizeof(int32_t)) == 0,
              "the simulation with nothing to add is the draft itself");
        const int32_t accept[] = {412, 413, 414};             // the next three tokens of the source
        int sim_next = 0;
        const int ns2 = d.propose_after(accept, 3, 8, sim, &sim_next);
        d.append(accept, 3);
        const int npr2 = d.propose(8, real);
        check(ns2 == npr2 && ns2 == 8 && sim_next == d.last_match() &&
              std::memcmp(sim, real, (size_t) npr2 * sizeof(int32_t)) == 0,
              "the simulation over an accept is the next draft");
    }
    {   // a source that runs on into the accepted tokens themselves, as it does on periodic text
        SuffixDrafter d;
        const std::vector<int32_t> doc = {1, 2, 3, 1, 2, 3, 1, 2, 3};
        d.append(doc.data(), doc.size());
        int32_t out[3] = {};
        d.propose(3, out);                                   // the cursor locks on the earlier period
        const int32_t accept[] = {1, 2, 3, 1, 2};            // past where the source stops being indexed
        int32_t sim[3] = {}, real[3] = {};
        int sim_match = 0;
        const int ns = d.propose_after(accept, 5, 3, sim, &sim_match);
        d.append(accept, 5);
        const int npr = d.propose(3, real);
        check(ns == npr && ns == 3 && sim_match == d.last_match() &&
              std::memcmp(sim, real, sizeof(real)) == 0,
              "a source running into the accept is followed the same way by both");
    }
    {   // both arms of an admission answer a quote alike, round after round: the copied index and the rebuilt one
        const std::vector<int32_t> prompt = {15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
                                             15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26};
        const int32_t pick = 15;                             // and the quote runs again from the top
        SuffixDrafter solo(3, 64, 32768);
        solo.sync(prompt.data(), prompt.size());
        solo.append(pick);
        const auto same = [](const int32_t* a, int na, const int32_t* b, int nb) {
            return na == nb && std::memcmp(a, b, (size_t) na * sizeof(int32_t)) == 0;
        };
        std::vector<int32_t> other(20000);
        for (size_t i = 0; i < other.size(); ++i) other[i] = 1000 + (int32_t) i;
        SuffixDrafter copied(3, 64, 32768), extended(3, 64, 32768), plain(3, 64, 32768);
        copied.sync(other.data(), other.size());             // no shared prefix: the copy arm
        check(copied.sync_and_append(prompt.data(), prompt.size(), pick, &solo), "the copy arm is taken");
        extended.sync(prompt.data(), prompt.size() - 1);     // a matching prefix: the extending arm
        check(!extended.sync_and_append(prompt.data(), prompt.size(), pick, &solo), "the extending arm is taken");
        plain.sync(prompt.data(), prompt.size());            // and the arm no admission takes
        plain.append(pick);
        for (int round = 0; round < 4; ++round) {            // accepting each draft in full: the quote goes on
            int32_t c[8] = {}, e[8] = {}, p[8] = {};
            const int nc = copied.propose(8, c), ne = extended.propose(8, e), np = plain.propose(8, p);
            check(same(c, nc, e, ne) && same(c, nc, p, np) && copied.last_match() == extended.last_match() &&
                  extended.last_match() == plain.last_match(), "every arm answers the quote the same way");
            copied.append(c, (size_t) nc);
            extended.append(e, (size_t) ne);
            plain.append(p, (size_t) np);
        }
    }
    {   // a window of 8 carries 7 proposals, and a 16-token match behind the tail leaves room for them
        std::vector<int32_t> doc;   // a 16-token stretch quoted once more: a 16-token match behind the tail
        for (int i = 0; i < 32; ++i) doc.push_back(7000 + i);
        for (int i = 0; i < 16; ++i) doc.push_back(7000 + i);
        SuffixDrafter d;
        d.append(doc.data(), doc.size());
        int32_t out[16] = {};
        int match = 0;
        const int k = d.propose_after(nullptr, 0, d.fill_tokens(8), out, &match);
        check(match == 16 && k == 7, "a window of 8 carries 7 proposals behind a 16-token match");
        check(k < SuffixDrafter::LONG_ORDER, "the fixed LONG_ORDER test could not pass in a window of 8");
        check(out[0] == 7016 && out[6] == 7022, "the proposals are the quoted stretch's continuation");
        // a model with a per-token side table raises the cap to its window
        SuffixDrafter wide(3, 32, 1u << 19, 32);
        check(wide.fill_tokens(8) == 7 && wide.fill_tokens(16) == 15 && wide.fill_tokens(32) == 31,
              "a raised cap asks for the window's own room at every width");
    }
    {   // the shortcut's own test: a long match, proposals that fill the window, a trusting policy, and no grammar
        using S = SuffixDrafter;
        check(S::lookup_rows(4, 16, 100, true, false) == 16, "a lookup can fill the verifier beyond a short neural chain");
        check(S::lookup_rows(4, 16, 100, false, false) == 4, "sampled continuations keep the normal width");
        check(S::lookup_rows(4, 16, 9, true, false) == 9, "a copied tail respects the remaining output budget");
        check(S::lookup_rows(4, 16, 4, true, false) == 4, "a KV boundary keeps the normal width");
        check(S::lookup_rows(4, 16, 16, true, true) == 4, "constrained requests keep the normal width");
        check(S::lookup_rows(1, 1, 100, true, false) == 1, "disabled drafting stays disabled");
        check(S::lookup_rows(4, 32, 100, false, false, 8) == 8, "a sampled copy goes as wide as its cap");
        check(S::lookup_rows(4, 32, 100, true, true, 32) == 32, "a constrained copy goes as wide as its cap");
        check(S::lookup_rows(4, 32, 100, false, true, 64) == 32, "a cap past the verifier's rows is cut to them");
        check(S::lookup_rows(4, 32, 11, false, true, 16) == 11, "a capped copy respects the remaining output budget");
        check(S::lookup_rows(4, 32, 4, false, false, 16) == 4, "a capped copy keeps the normal width at a KV boundary");
        check(S::lookup_rows(4, 32, 100, false, false, 3) == 4, "a cap under the normal width does not narrow it");
        check(S::lookup_rows(4, 32, 100, true, false, 8) == 32, "a greedy, unconstrained copy does not ask the cap");
        SuffixDrafter d;   // the default cap: every model without a per-token side table runs this
        check(d.replaces_launch(16, 7, 8, true, false), "a window of 8 with 7 proposals skips the launch");
        check(d.replaces_launch(16, 8, 9, true, false), "a window of 9 with 8 proposals also skips: the old fixed test passed here");
        check(!d.replaces_launch(16, 6, 8, true, false), "one proposal short of the window's fill does not skip");
        check(!d.replaces_launch(16, 7, 16, true, false), "a wider window asks for LONG_ORDER proposals, not its own room");
        check(d.replaces_launch(16, 8, 16, true, false), "a wider window with LONG_ORDER proposals skips");
        check(!d.replaces_launch(15, 7, 8, true, false), "a match under twice LONG_ORDER does not skip");
        check(!d.replaces_launch(16, 7, 8, false, false), "a policy that distrusts the lookup does not skip");
        check(!d.replaces_launch(16, 7, 8, true, true), "a grammar request never skips: its prune needs the neural drafts");
        check(!d.replaces_launch(16, 0, 1, true, false) && !d.replaces_launch(16, 0, 0, true, false),
              "a window of one or none never skips: it carries no proposal");
        // the raised cap (a model with a per-token side table): the window's whole room at every width
        SuffixDrafter wide(3, 32, 1u << 19, 32);
        check(wide.replaces_launch(16, 15, 16, true, false), "a raised cap lets a window of 16 with 15 proposals skip");
        check(!wide.replaces_launch(16, 14, 16, true, false), "one proposal short of a wide window's room does not skip");
        check(wide.replaces_launch(31, 31, 32, true, false), "a window of 32 with 31 proposals skips");
        check(!wide.replaces_launch(31, 30, 32, true, false), "a window of 32 with 30 proposals does not skip");
    }
    {   // min_match < 3 clamps both min_match_ and max_match_ to at least 3
        SuffixDrafter d(1, 2, 1024);
        const std::vector<int32_t> doc = {10, 11, 12, 13, 14, 10, 11, 12};
        d.append(doc.data(), doc.size());
        int32_t out[4] = {};
        check(d.propose(4, out) == 4 && out[0] == 13 && out[1] == 14 && d.last_match() == 3,
              "ctor clamps max_match_ to clamped min_match_");
    }
    {   // Equality-conditioned lookup adoption biases sampled row 0; lookup_adopt_allowed removes it.
        const auto exact_p0 = [](bool adopt0, bool adopt1) {
            const double p[2] = {0.5, 0.5};
            const double q[2] = {0.9, 0.1};
            const bool adopt[2] = {adopt0, adopt1};
            const double r0 = std::max(0.0, p[0] - q[0]);
            const double r1 = std::max(0.0, p[1] - q[1]);
            const double res0 = r0 / (r0 + r1);
            double out = 0.0;
            for (int d = 0; d < 2; ++d) {
                if (adopt[d]) {
                    out += q[d] * p[0];  // from_sfx=true draws row 0 directly from p
                } else {
                    const double a = std::min(1.0, p[d] / q[d]);
                    out += q[d] * (a * (d == 0 ? 1.0 : 0.0) + (1.0 - a) * res0);
                }
            }
            return out;
        };
        const bool old0 = true, old1 = false;
        const bool fix0 = SuffixDrafter::lookup_adopt_allowed(1, 0, 0, false, true);
        const bool fix1 = SuffixDrafter::lookup_adopt_allowed(1, 0, 1, false, true);
        check(std::fabs(exact_p0(old0, old1) - 0.45) < 1e-12, "equality-conditioned lookup skews P(0)=0.45");
        check(!fix0 && !fix1 && std::fabs(exact_p0(fix0, fix1) - 0.50) < 1e-12,
              "sampled lookup_adopt_allowed gives exact P(0)=0.50");
        check(SuffixDrafter::lookup_adopt_allowed(1, 0, 0, false, false) &&
                  !SuffixDrafter::lookup_adopt_allowed(1, 0, 1, false, false),
              "greedy lookup_adopt_allowed keeps equality check");
        check(SuffixDrafter::lookup_adopt_allowed(1, 0, 1, true, true),
              "allow_override ignores draft0");
        check(SuffixDrafter::lookup_adopt_allowed(0, 0, -1, false, true),
              "no neural drafts allows lookup");
        // Counterpart: when neither path draws drafts (both draw row 0 directly from target p),
        // equality-conditioned adoption keeps exact marginal P(0)=0.50.
        const auto exact_p0_direct = [](bool adopt0, bool adopt1) {
            const double p[2] = {0.5, 0.5};
            const double q[2] = {0.9, 0.1};
            (void) adopt0;
            (void) adopt1;
            return q[0] * p[0] + q[1] * p[0];
        };
        const bool direct_guard_seeded = SuffixDrafter::lookup_needs_guard(true, false, false, true);
        const bool direct_guard_undrawn = SuffixDrafter::lookup_needs_guard(true, true, true, false);
        const bool direct0 = SuffixDrafter::lookup_adopt_allowed(1, 0, 0, false, direct_guard_seeded);
        const bool direct1 = SuffixDrafter::lookup_adopt_allowed(1, 0, 1, false, direct_guard_seeded);
        check(!direct_guard_seeded && !direct_guard_undrawn && direct0 && !direct1 &&
                  std::fabs(exact_p0_direct(direct0, direct1) - 0.50) < 1e-12,
              "direct target draw keeps exact P(0)=0.50 with equality adoption");
        check(SuffixDrafter::lookup_needs_guard(true, true, true, true),
              "unseeded drawn drafts keep lookup guard");
        check(SuffixDrafter::lookup_needs_guard(true, true, false, false),
              "unknown draft origin keeps lookup guard when unseeded");
        check(!SuffixDrafter::lookup_needs_guard(false, true, true, true),
              "greedy request does not enable sampled lookup guard");
    }
    std::printf("suffix_drafter unit tests: %s\n", g_fail ? "FAILED" : "OK");
}
}  // namespace

int run_suffix_drafter_test() {
    unit_tests();
    return g_fail ? 1 : 0;
}
