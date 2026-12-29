// tests/core/expert_tier_land_fail_test.cpp - a land whose copy's event will not synchronize, or whose peer read
// will not wait, must not apply the promotion: tier_failed_ is set, the home keeps its RAM place, the incoming
// expert stays unmapped and the event is not recycled.  Host-driven over a bare ExpertTier (no model); exit 77
// without a GPU.
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/peer_experts.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
struct TierLandTestAccess {   // (the name ExpertTier and PeerExperts befriend)
    static void setup(ExpertTier& t, int layers, int experts, int slots) {
        t.n_layers_ = layers;
        t.n_expert_ = experts;
        t.res_.assign((size_t) layers * experts, -1);
        t.ram_idx_.assign((size_t) layers * experts, -1);
        t.spare_.assign((size_t) layers, -1);
        t.busy_.assign((size_t) slots, 0);
        t.events_ = {nullptr};   // cudaEventSynchronize(nullptr) fails cleanly
        t.free_events_.clear();
        t.pending_.clear();
        t.peer_moves_.clear();
        t.peers_.clear();
    }
    static void home_pending(ExpertTier& t, int layer, int expert, int slot, int out, int place) {
        t.pending_.push_back(ExpertTier::Pending{layer, expert, slot, 0, out, place});
    }
    static void peer_move(ExpertTier& t, int layer, int in, int out, int slot, int place) {
        ExpertTier::PeerMove m;
        m.layer = layer; m.in = in; m.out = out; m.slot = slot; m.place = place;
        m.in_mark = 0; m.card = 0;   // in_bytes/out_bytes stay 0: issue_peer issues nothing
        t.peer_moves_.push_back(m);
    }
    static void set_peer(ExpertTier& t, std::unique_ptr<PeerExperts> p) { t.peers_.push_back(std::move(p)); }
    static void bad_marks(PeerExperts& p) {   // read_until synchronizes marks_[0]: a null event
        p.n_expert_ = 8;
        p.res_.assign(8, -1);
        p.marks_ = {nullptr};
        p.marks_made_ = 0;
    }
    static void install_event(ExpertTier& t, cudaEvent_t ev) { t.events_ = {ev}; }
    static void set_ram(ExpertTier& t, int idx, int32_t place) { t.ram_idx_[(size_t) idx] = place; }
    static void set_busy(ExpertTier& t, int slot, bool b) { t.busy_[(size_t) slot] = b ? 1 : 0; }
    static bool busy(const ExpertTier& t, int slot) { return t.busy_[(size_t) slot] != 0; }
    static size_t pending_count(const ExpertTier& t) { return t.pending_.size(); }
    static size_t free_events(const ExpertTier& t) { return t.free_events_.size(); }
    static size_t peer_move_count(const ExpertTier& t) { return t.peer_moves_.size(); }
    static void land(ExpertTier& t, int layer) { t.land(layer); }
    static void land_all(ExpertTier& t) { t.land_all(); }
};
}  // namespace basalt::core

namespace {

using basalt::core::ExpertTier;
using basalt::core::PeerExperts;
using basalt::core::TierLandTestAccess;

int fails = 0;

void check(bool ok, const char* what) {
    if (ok) return;
    std::printf("expert_tier_land_fail_test: FAIL %s\n", what);
    ++fails;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("no GPU\n");
        return 77;
    }

    {   // land(): the copy's event will not synchronize
        ExpertTier t(basalt::core::ExpertTierSpec{});
        TierLandTestAccess::setup(t, 1, 8, 2);
        TierLandTestAccess::set_ram(t, 1, 3);   // the home's RAM place, before the promotion
        TierLandTestAccess::set_busy(t, 0, true);   // claim marked the slot busy
        TierLandTestAccess::home_pending(t, 0, 4, 0, 1, 7);
        TierLandTestAccess::land(t, 0);
        check(t.tier_failed(), "land: a failed sync sets tier_failed_");
        check(t.residency_table()[4] == -1, "land: the incoming expert stays unmapped");
        check(t.ram_table()[1] == 3, "land: the home keeps its RAM place");
        check(t.ram_table()[4] == -1, "land: the incoming expert takes no RAM place");
        check(TierLandTestAccess::busy(t, 0), "land: the slot is not freed");
        check(TierLandTestAccess::pending_count(t) == 1, "land: the failed pending is kept");
        check(TierLandTestAccess::free_events(t) == 0, "land: the event is not recycled");
    }
    {   // land_all(): the copy's event will not synchronize
        ExpertTier t(basalt::core::ExpertTierSpec{});
        TierLandTestAccess::setup(t, 1, 8, 2);
        TierLandTestAccess::set_ram(t, 1, 3);
        TierLandTestAccess::home_pending(t, 0, 4, 0, 1, 7);
        TierLandTestAccess::land_all(t);
        check(t.tier_failed(), "land_all: a failed sync sets tier_failed_");
        check(t.residency_table()[4] == -1, "land_all: the incoming expert stays unmapped");
        check(t.ram_table()[1] == 3, "land_all: the home keeps its RAM place");
    }
    {   // land(): the peer read will not wait (a null mark)
        ExpertTier t(basalt::core::ExpertTierSpec{});
        TierLandTestAccess::setup(t, 1, 8, 2);
        TierLandTestAccess::set_ram(t, 1, 3);
        auto peer = std::make_unique<PeerExperts>();
        TierLandTestAccess::bad_marks(*peer);
        PeerExperts* raw = peer.get();
        TierLandTestAccess::set_peer(t, std::move(peer));
        TierLandTestAccess::peer_move(t, 0, 4, 1, 0, 7);
        TierLandTestAccess::land(t, 0);
        check(t.tier_failed(), "land: a failed peer read sets tier_failed_");
        check(t.ram_table()[1] == 3, "land: a failed peer read keeps the home's RAM place");
        check(raw->residency()[4] == -1, "land: a failed peer read does not admit the incoming expert");
        check(TierLandTestAccess::peer_move_count(t) == 1, "land: the failed peer move is kept");
    }
    // land_all()'s read_wait is not exercised: it synchronizes the peer's refill stream, and this driver
    // returns success for a stream sync with a latched error and segfaults on a destroyed stream, so no bad
    // stream fails it cleanly.  The guard there is the same one line as land()'s read_until, tested above.
    {   // the good path: a real event recorded on a real stream lands, swaps the home and frees the slot
        ExpertTier t(basalt::core::ExpertTierSpec{});
        TierLandTestAccess::setup(t, 1, 8, 2);
        TierLandTestAccess::set_ram(t, 1, 3);
        TierLandTestAccess::home_pending(t, 0, 4, 0, 1, 7);
        cudaEvent_t ev = nullptr;
        cudaStream_t stream = nullptr;
        if (cudaEventCreate(&ev) != cudaSuccess || cudaStreamCreate(&stream) != cudaSuccess) return 77;
        TierLandTestAccess::install_event(t, ev);
        (void) cudaEventRecord(ev, stream);
        TierLandTestAccess::land(t, 0);
        check(!t.tier_failed(), "good path: no tier failure");
        check(t.residency_table()[4] == 0, "good path: the incoming expert takes the slot");
        check(t.ram_table()[1] == 7, "good path: the home takes the spare place");
        check(t.ram_table()[4] == -1, "good path: the incoming expert leaves its RAM place");
        check(!TierLandTestAccess::busy(t, 0), "good path: the slot is freed");
        check(TierLandTestAccess::pending_count(t) == 0, "good path: the pending is consumed");
        check(TierLandTestAccess::free_events(t) == 1, "good path: the event is recycled");
        cudaStreamDestroy(stream);   // the event itself goes with the tier's destructor
    }
    if (fails == 0) std::printf("expert_tier_land_fail_test: ok\n");
    return fails ? 1 : 0;
}
