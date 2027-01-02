// tests/model/batch_window_test.cpp - several sessions' windows as one window of segments: rows, positions, the device
// segment table and a row's segment, the refusals, and the composition graphs' least recently used eviction (CPU).
#include "basalt/model/batch_window.hpp"
#include "basalt/model/mixed_batch.hpp"

#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
struct TestSession {
    int id;
    int solo = 0;
    int batched = 0;
    bool fail = false;

    basalt::model::Result decode_window(const basalt::model::DecodeRequest& request) {
        ++solo;
        *request.next_token = id * 10 + request.n_tokens;
        return {};
    }

    basalt::model::Result decode_batch(TestSession* const* peers, const basalt::model::DecodeRequest* requests, int n) {
        check(peers[0] == this && n > 1, "eligible leader owns a real batch");
        if (fail) return {basalt::model::Status::Error, "test failure"};
        for (int i = 0; i < n; ++i) {
            ++peers[i]->batched;
            *requests[i].next_token = peers[i]->id * 10 + requests[i].n_tokens;
        }
        return {};
    }
};

void check_mixed() {
    for (unsigned mask = 0; mask < 16; ++mask) {
        TestSession sessions[] = {{0}, {1}, {2}, {3}};
        TestSession* peers[] = {sessions, sessions + 1, sessions + 2, sessions + 3};
        int32_t tokens[4] = {-1, -1, -1, -1};
        basalt::model::DecodeRequest reqs[4];
        const auto ready = [mask](int i) { return (mask & (1u << i)) != 0; };
        int eligible = 0;
        for (int i = 0; i < 4; ++i) {
            reqs[i].next_token = &tokens[i];
            reqs[i].n_tokens = i + 1;
            eligible += ready(i);
        }
        bool ok = basalt::model::decode_mixed(peers, reqs, 4, ready).ok();
        for (int i = 0; i < 4; ++i) {
            ok = ok && tokens[i] == i * 11 + 1 && sessions[i].batched == int(ready(i) && eligible > 1)
                    && sessions[i].solo + sessions[i].batched == 1;
        }
        check(ok, "mixed windows preserve output ownership and single dispatch");
        if (mask == 6) {
            sessions[1].fail = true;
            check(!basalt::model::decode_mixed(peers, reqs, 4, ready).ok() &&
                  sessions[0].solo == 1 && sessions[1].solo == 0 && sessions[3].solo == 1,
                  "failed batch is not replayed as individual requests");
        }
    }
}
}  // namespace

int main() {
    check_mixed();
    using basalt::model::BatchWindow;
    using basalt::model::DecodeRequest;
    namespace bk = basalt::kernels;
    const int32_t a[3] = {11, 12, 13}, b[1] = {21}, c[4] = {31, 32, 33, 34};
    DecodeRequest r[3];
    r[0].tokens = a, r[0].n_tokens = 3, r[0].pos = 100;
    r[1].tokens = b, r[1].n_tokens = 1, r[1].pos = 7;
    r[2].tokens = c, r[2].n_tokens = 4, r[2].pos = 101;
    BatchWindow w;
    std::string err;
    check(w.build(r, 3, 8, 4096, err), "three windows of 8 rows in all build");
    check(w.rows == 8 && w.segs.size() == 3 && w.segs[1].row0 == 3 && w.segs[2].row0 == 4 && w.segs[2].pos0 == 101, "segments in order");
    check(w.tokens == std::vector<int32_t>({11, 12, 13, 21, 31, 32, 33, 34}), "tokens in row order");
    check(w.positions == std::vector<int32_t>({100, 101, 102, 7, 101, 102, 103, 104}), "each row its own position");
    check(w.max_pos == 104, "the last position");
    const bk::WindowSegs s = w.device_segs();
    check(s.n == 3 && s.row0[0] == 0 && s.row0[1] == 3 && s.row0[2] == 4 && s.row0[3] == 8, "the device table");
    const int seg[8] = {0, 0, 0, 1, 2, 2, 2, 2}, first[8] = {0, 0, 0, 3, 4, 4, 4, 4};
    bool ok = true;
    for (int i = 0; i < 8; ++i) ok = ok && bk::seg_of(s, i) == seg[i] && bk::seg_first(s, i) == first[i];
    check(ok, "each row's segment and first row");
    const bk::WindowSegs solo;
    check(bk::seg_of(solo, 5) == 0 && bk::seg_first(solo, 5) == 0, "no table: one conversation");
    check(!w.build(r, 3, 7, 4096, err), "more rows than the cap refused");
    check(!w.build(r, 3, 8, 104, err), "a window past the context refused");
    r[1].n_tokens = 0;
    check(!w.build(r, 3, 8, 4096, err), "an empty window refused");

    // The first session ends at the context limit. Exercise both segment lookups on uneven runs.
    std::vector<DecodeRequest> requests(bk::kWindowSegsMax + 1);
    for (int i = 0; i <= bk::kWindowSegsMax; ++i) {
        auto& req = requests[(size_t) i];
        req.tokens = a;
        req.n_tokens = 1 + i % 3;
        req.pos = i == 0 ? 255 : i;
    }
    for (int count : {1, 8, 9, bk::kWindowSegsMax}) {
        if (!w.build(requests.data(), count, 3 * count, 256, err)) {
            check(false, "uneven windows within the context build");
            continue;
        }
        const auto table = w.device_segs();
        int row = 0;
        bool mapped = true;
        for (int i = 0; i < count; ++i) {
            const int start = row;
            for (int j = 0; j < requests[(size_t) i].n_tokens; ++j, ++row)
                mapped = mapped && bk::seg_of(table, row) == i && bk::seg_first(table, row) == start;
        }
        check(mapped && table.n == count && table.row0[count] == row && w.max_pos == 255,
              "all rows map to their own session, including the final segment");
    }
    check(!w.build(requests.data(), bk::kWindowSegsMax + 1, 512, 256, err), "one segment over capacity refused");
    check(!w.build(requests.data(), 0, 512, 256, err), "no sessions refused");
    requests[0].pos = -1;
    check(!w.build(requests.data(), 1, 1, 256, err), "negative start refused");
    requests[0].pos = 0;
    requests[0].tokens = nullptr;
    check(!w.build(requests.data(), 1, 1, 256, err), "missing token storage refused");
    check(w.build(r, 1, 3, 103, err) && w.rows == 3 && w.max_pos == 102 && w.tokens.size() == 3,
          "a fresh window after refusal has no stale rows");

    basalt::model::GraphLru<std::unique_ptr<int>> lru(2);
    lru.insert({1}, std::make_unique<int>(1));
    lru.insert({2}, std::make_unique<int>(2));
    check(lru.find({1}) && **lru.find({1}) == 1, "a composition found");
    lru.insert({3}, std::make_unique<int>(3));   // {2} was used longest ago
    check(lru.size() == 2 && lru.find({2}) == nullptr && lru.find({1}) && lru.find({3}), "the least recently used goes");
    lru.find({1});
    lru.make_room();   // {3} was used longest ago
    check(lru.size() == 1 && lru.find({3}) == nullptr && lru.find({1}), "room for one more before an insert");
    check(lru.evict_oldest() && lru.size() == 0 && !lru.evict_oldest(), "the last entry goes, then none");
    basalt::model::GraphLru<int, std::pair<uint64_t, uint64_t>> pairs(1);
    pairs.insert({1, 2}, 12);
    check(pairs.find({1, 2}) && *pairs.find({1, 2}) == 12 && !pairs.find({2, 1}), "a fixed key compared whole");
    pairs.set_cap(3);
    pairs.insert({2, 1}, 21);
    pairs.insert({3, 1}, 31);
    pairs.find({1, 2});
    pairs.set_cap(1);
    check(pairs.size() == 1 && pairs.find({1, 2}) && !pairs.find({3, 1}) && !pairs.find({2, 1}),
          "shrinking evicts by use across multiple entries");
    pairs.clear();
    check(!pairs.find({1, 2}) && pairs.size() == 0, "a cleared session retains no graph");
    return failures ? 1 : 0;
}
