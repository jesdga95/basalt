// src/models/mistral5/idx_share_test.cpp - the sequence-parallel indexer split's shared plan: with the passes two cards
// of different sizes propose, both ranks walk the same groups and their halves cover every row of a group once; the
// rendezvous returns on the pair's abort and on a peer that does not come, and meets again after both counts reset.
#include "models/mistral5/idx_share.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

namespace {
using basalt::models::mistral5::idx_share_group_rows;
using basalt::models::mistral5::idx_share_rows;
using basalt::models::mistral5::idx_pair_meet;
using basalt::models::mistral5::IdxMeet;
using namespace std::chrono_literals;

int failures = 0;
void expect(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

// The group starts a rank walks over `rows` rows with `pass` rows a group.
std::vector<int> groups(int rows, int pass) {
    std::vector<int> g;
    for (int g0 = 0; g0 < rows; g0 += pass) g.push_back(g0);
    return g;
}

// Every row of every group selected exactly once by one of the two ranks.
bool covered(int rows, int pass0, int pass1) {
    std::vector<int> owners((size_t) rows, 0);
    for (int rank = 0; rank < 2; ++rank) {
        const int pass = rank == 0 ? pass0 : pass1;
        for (const int g0 : groups(rows, pass)) {
            const int gn = std::min(pass, rows - g0);
            const auto own = idx_share_rows(gn, rank);
            for (int r = own.lo; r < own.hi; ++r) ++owners[(size_t) (g0 + r)];
        }
    }
    for (const int o : owners)
        if (o != 1) return false;
    return true;
}
}  // namespace

int main() {
    // 3840 rows, FP8, 16 attention heads a rank: 120 and 128 multiprocessors propose 1800 and 1920 rows a group.
    expect(!covered(3840, 1800, 1920), "each card's own pass leaves rows without ids (the bug the shared plan fixes)");
    const int shared = idx_share_group_rows(1800, 1920);
    expect(shared == 1800 && idx_share_group_rows(1920, 1800) == 1800, "the plan is the smaller pass on both ranks");
    expect(groups(3840, shared) == groups(3840, idx_share_group_rows(1920, 1800)), "both ranks walk the same groups");
    for (const int rows : {64, 65, 96, 1000, 2048, 3840, 8671, 16384})
        for (const int pass : {64, 96, 1800, 1920, 2048}) expect(covered(rows, pass, pass), "one plan covers every row once");
    for (const int gn : {64, 65, 95, 96, 2048}) {
        const auto a = idx_share_rows(gn, 0), b = idx_share_rows(gn, 1);
        expect(a.lo == 0 && a.hi == b.lo && b.hi == gn && a.hi % 32 == 0, "rank 0 takes whole 32-row groups first");
    }
    {   // 1000 rendezvous of two threads all meet
        std::atomic<uint64_t> met[2] = {};
        uint64_t count[2] = {0, 0};
        uint32_t abort_word = 0;
        int ok[2] = {0, 0};
        std::thread t([&] { for (int i = 0; i < 1000; ++i) ok[1] += idx_pair_meet(met[1], met[0], count[1], &abort_word, 5000ms) == IdxMeet::Ok; });
        for (int i = 0; i < 1000; ++i) ok[0] += idx_pair_meet(met[0], met[1], count[0], &abort_word, 5000ms) == IdxMeet::Ok;
        t.join();
        expect(ok[0] == 1000 && ok[1] == 1000, "two ranks meet at every rendezvous");
    }
    {   // a peer that stops after 3 rendezvous: the next one times out, bounded
        std::atomic<uint64_t> met[2] = {};
        uint64_t count[2] = {0, 0};
        uint32_t abort_word = 0;
        std::thread t([&] { for (int i = 0; i < 3; ++i) idx_pair_meet(met[1], met[0], count[1], &abort_word, 5000ms); });
        IdxMeet last = IdxMeet::Ok;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4 && last == IdxMeet::Ok; ++i) last = idx_pair_meet(met[0], met[1], count[0], &abort_word, 50ms);
        t.join();
        expect(last == IdxMeet::TimedOut && std::chrono::steady_clock::now() - t0 < 2s, "a missing peer times out within the limit");
    }
    {   // a peer that has arrived does not hide the pair's abort
        std::atomic<uint64_t> met[2] = {0, 1};
        uint64_t count = 0;
        uint32_t abort_word = 1;
        expect(idx_pair_meet(met[0], met[1], count, &abort_word, 5000ms) == IdxMeet::Aborted,
               "the abort word wins over a peer that has arrived");
    }
    {   // the pair's abort word wakes a waiting rank at once
        std::atomic<uint64_t> met[2] = {};
        uint64_t count[2] = {0, 0};
        volatile uint32_t abort_word = 0;
        std::thread t([&] { std::this_thread::sleep_for(20ms); abort_word = 1; });
        const auto t0 = std::chrono::steady_clock::now();
        const IdxMeet r = idx_pair_meet(met[0], met[1], count[0], &abort_word, 10000ms);
        t.join();
        expect(r == IdxMeet::Aborted && std::chrono::steady_clock::now() - t0 < 5s, "the abort word ends the wait");
        // a failed pass left the counts apart (1 against 0): both reset to 0 for the next pass, then they meet again
        met[0] = met[1] = 0;
        count[0] = count[1] = 0;
        uint32_t clear = 0;
        int ok = 0;
        std::thread u([&] { for (int i = 0; i < 10; ++i) idx_pair_meet(met[1], met[0], count[1], &clear, 5000ms); });
        for (int i = 0; i < 10; ++i) ok += idx_pair_meet(met[0], met[1], count[0], &clear, 5000ms) == IdxMeet::Ok;
        u.join();
        expect(ok == 10, "after a reset of both counts the ranks meet again");
    }
    if (failures) return 1;
    std::printf("mistral5_idx_share_test: all passed\n");
    return 0;
}
