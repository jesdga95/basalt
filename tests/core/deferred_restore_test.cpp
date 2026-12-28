// tests/core/deferred_restore_test.cpp - CUDA-free host tests for deferred peer-homed restore state transitions.
#include "basalt/core/deferred_restore.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using basalt::core::can_defer_peer_restore;
using basalt::core::cancel_deferred_entries;
using basalt::core::drain_deferred_on_end;
using basalt::core::lend_with_deferred_cancel;
using basalt::core::prompt_end_drains_deferred;
using basalt::core::should_defer_slot;
using basalt::core::submit_deferred_entries;

struct Entry {
    int layer = 0;
    int expert = 0;
    int32_t slot = -1;
};

int g_fail = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

struct FakeTier {
    int n_layers = 2;
    int n_expert = 8;
    std::vector<int32_t> owner;
    std::vector<uint8_t> busy;
    std::vector<uint8_t> is_pinned;
    std::vector<uint8_t> is_ram_homed;
    std::vector<uint8_t> has_peer_blob;
    std::vector<uint64_t> stamp;
    std::vector<std::vector<int32_t>> recall;
    std::vector<Entry> deferred_queue;
    std::vector<Entry> synced;
    std::vector<Entry> copied;
    int fail_copy_at = -1;
    int copy_calls = 0;

    FakeTier()
        : owner(6, -1),
          busy(6, 0),
          is_pinned((size_t) (n_layers * n_expert), 1),
          is_ram_homed((size_t) (n_layers * n_expert), 0),
          has_peer_blob((size_t) (n_layers * n_expert), 1),
          stamp((size_t) (n_layers * n_expert), 0),
          recall((size_t) n_layers) {}

    size_t idx(int l, int e) const { return (size_t) (l * n_expert + e); }

    void recall_entry(const Entry& p) {
        auto& r = recall[(size_t) p.layer];
        if (std::find(r.begin(), r.end(), p.expert) == r.end()) r.push_back(p.expert);
    }

    void clear_slot(const Entry& p) {
        if (owner[(size_t) p.slot] == p.expert) owner[(size_t) p.slot] = -1;
        busy[(size_t) p.slot] = 0;
    }

    void sort_layers() {
        for (int l = 0; l < n_layers; ++l) {
            std::stable_sort(recall[(size_t) l].begin(), recall[(size_t) l].end(), [&](int32_t a, int32_t b) {
                const bool ra = is_ram_homed[idx(l, a)] != 0;
                const bool rb = is_ram_homed[idx(l, b)] != 0;
                if (ra != rb) return ra;
                return stamp[idx(l, a)] > stamp[idx(l, b)];
            });
        }
    }

    void enqueue_restore(int l, int e, int32_t slot, uint64_t st) {
        stamp[idx(l, e)] = st;
        if (should_defer_slot(is_ram_homed[idx(l, e)] != 0, has_peer_blob[idx(l, e)] != 0)) {
            owner[(size_t) slot] = e;
            busy[(size_t) slot] = 1;
            deferred_queue.push_back({l, e, slot});
        } else {
            owner[(size_t) slot] = e;
            synced.push_back({l, e, slot});
        }
    }

    bool cancel() {
        cancel_deferred_entries(
            deferred_queue,
            [&](const Entry& p) { recall_entry(p); },
            [&](const Entry& p) { clear_slot(p); },
            [&] { sort_layers(); });
        return true;
    }

    bool drain() {
        return submit_deferred_entries(
            deferred_queue,
            [&](const Entry& p) { return is_pinned[idx(p.layer, p.expert)] != 0; },
            [&](const Entry& p) {
                if (copy_calls++ == fail_copy_at) return false;
                copied.push_back(p);
                return true;
            },
            [&](const Entry& p) { recall_entry(p); },
            [&](const Entry& p) { clear_slot(p); },
            [&] { sort_layers(); });
    }
};

void test_predicates() {
    check(can_defer_peer_restore(true, false, false), "uniform peer tier without file homes defers");
    check(!can_defer_peer_restore(false, false, false), "single-card tier does not defer");
    check(!can_defer_peer_restore(true, true, false), "file-backed tier does not defer");
    check(!can_defer_peer_restore(true, false, true), "multi-class tier does not defer");

    check(should_defer_slot(false, true), "peer-homed copy defers");
    check(!should_defer_slot(true, true), "RAM-homed copy syncs immediately");
    check(!should_defer_slot(false, false), "non-peer copy syncs immediately");

    check(!prompt_end_drains_deferred(false, true, true), "end(defer_peer=true) keeps deferred");
    check(prompt_end_drains_deferred(false, false, true), "end(defer_peer=false) drains when !began_");
    check(!prompt_end_drains_deferred(false, false, false), "end(defer_peer=false) is no-op without deferred");
    check(!prompt_end_drains_deferred(true, false, true), "open prompt uses normal reclaim path");
}

void test_enqueue_and_end_drain() {
    FakeTier t;
    t.is_ram_homed[t.idx(0, 1)] = 1;
    t.has_peer_blob[t.idx(0, 2)] = 0;
    t.enqueue_restore(0, 1, 0, 10);
    t.enqueue_restore(0, 2, 1, 20);
    t.enqueue_restore(0, 3, 2, 30);
    t.enqueue_restore(1, 4, 3, 40);

    check(t.synced.size() == 2, "RAM-homed and non-peer experts sync immediately");
    check(t.deferred_queue.size() == 2, "peer-homed experts enter deferred queue");
    check(t.owner[2] == 3 && t.busy[2] == 1, "deferred slot 2 claimed and marked busy");
    check(t.owner[3] == 4 && t.busy[3] == 1, "deferred slot 3 claimed and marked busy");

    // PromptPath::end(defer_peer=true) with !began_ must keep deferred queue untouched.
    int drains = 0;
    const bool keep_ok = drain_deferred_on_end(false, true, !t.deferred_queue.empty(), [&] {
        ++drains;
        return t.drain();
    });
    check(keep_ok && drains == 0 && t.deferred_queue.size() == 2, "end(defer_peer=true) preserves deferred queue");

    // PromptPath::end(defer_peer=false) with !began_ must drain queued entries.
    const bool drain_ok = drain_deferred_on_end(false, false, !t.deferred_queue.empty(), [&] {
        ++drains;
        return t.drain();
    });
    check(drain_ok && drains == 1 && t.deferred_queue.empty(), "end(defer_peer=false) drains even when !began_");
    check(t.copied.size() == 2 && t.copied[0].expert == 3 && t.copied[1].expert == 4,
          "drained deferred entries copied in queue order");
}

void test_lend_cancels_before_free_early_return() {
    FakeTier t;
    t.is_ram_homed[t.idx(0, 5)] = 1;
    t.recall[0].push_back(5);
    t.stamp[t.idx(0, 5)] = 1;
    t.enqueue_restore(0, 2, 0, 100);
    t.enqueue_restore(0, 3, 1, 200);
    t.enqueue_restore(1, 6, 2, 50);

    bool lend_bytes_called = false;
    const bool ok = lend_with_deferred_cancel(
        !t.deferred_queue.empty(),
        [&] { return t.cancel(); },
        [&] { return true; },   // free_b >= bytes + free_floor_ early return
        [&] {
            lend_bytes_called = true;
            return true;
        });
    check(ok && !lend_bytes_called, "lend() returns true early when free memory suffices");
    check(t.deferred_queue.empty(), "lend() cancels deferred queue before free_b early return");
    check(t.owner[0] == -1 && t.busy[0] == 0 && t.owner[1] == -1 && t.busy[1] == 0 &&
              t.owner[2] == -1 && t.busy[2] == 0,
          "cancelled slots release owner_ and busy_");
    check(t.recall[0].size() == 3 && t.recall[0][0] == 5 && t.recall[0][1] == 3 && t.recall[0][2] == 2,
          "cancelled recall_ keeps RAM-homed expert first, then newest peer-homed");
    check(t.recall[1].size() == 1 && t.recall[1][0] == 6, "layer 1 cancelled expert returns to recall_");

    // When cancel fails, lend() returns false without entering early return or lend_bytes().
    t.deferred_queue.push_back({0, 4, 3});
    bool enough_called = false;
    lend_bytes_called = false;
    const bool fail_ok = lend_with_deferred_cancel(
        true,
        [] { return false; },
        [&] {
            enough_called = true;
            return true;
        },
        [&] {
            lend_bytes_called = true;
            return true;
        });
    check(!fail_ok && !enough_called && !lend_bytes_called, "failed cancel aborts lend() immediately");
}

void test_submit_skips_unpinned_and_rolls_back_tail() {
    FakeTier t;
    t.enqueue_restore(0, 1, 0, 10);
    t.enqueue_restore(0, 2, 1, 20);
    t.enqueue_restore(0, 3, 2, 30);
    t.enqueue_restore(0, 4, 3, 40);
    t.is_pinned[t.idx(0, 1)] = 0;   // evicted from RAM before drain
    t.fail_copy_at = 1;             // expert 2 copies ok, expert 3 fails

    const bool ok = t.drain();
    check(!ok, "copy error reports failure");
    check(t.deferred_queue.empty(), "queue cleared after partial failure");
    check(t.owner[0] == -1 && t.busy[0] == 0, "unpinned expert releases slot without copying");
    check(t.copied.size() == 1 && t.copied[0].expert == 2, "only expert before failure copied");
    check(t.owner[1] == 2 && t.busy[1] == 1, "submitted expert stays claimed for finish_bulk()");
    check(t.owner[2] == -1 && t.busy[2] == 0 && t.owner[3] == -1 && t.busy[3] == 0,
          "failed entry and tail release their slots");
    check(t.recall[0].size() == 2 && t.recall[0][0] == 4 && t.recall[0][1] == 3,
          "failed entry and tail return to recall_ sorted newest-first");
}

}  // namespace

int main() {
    test_predicates();
    test_enqueue_and_end_drain();
    test_lend_cancels_before_free_early_return();
    test_submit_skips_unpinned_and_rolls_back_tail();
    if (g_fail != 0) return 1;
    std::printf("deferred_restore_test: ok\n");
    return 0;
}
