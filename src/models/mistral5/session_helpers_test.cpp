// src/models/mistral5/session_helpers_test.cpp - Host regression checks for tier reclaim propagation,
// TP=2 graph-mode selection, TP=2 vision positional validity, split spill shares, checkpoint cell validity, and
// running-state clearing on reuse.
#include "models/mistral5/residency.hpp"
#include "models/mistral5/session_state_rules.hpp"
#include "models/mistral5/tier_reclaim.hpp"
#include "models/mistral5/tp2_graph_mode.hpp"
#include "models/mistral5/vision_tp2_plan.hpp"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include <cstdio>
#include <set>
#include <string>

using namespace basalt::models::mistral5;

namespace {
int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)
}  // namespace

int main() {
    // TP=2 graph mode: nocapture and one-shot direct shapes run direct; embeddings direct; both graphs replay.
    {
        const uint64_t key = 0x1234;
        std::set<uint64_t> direct, nocapture;
        CHECK(tp2_select_graph_mode(true, true, direct, nocapture, key, true) == Tp2GraphMode::Direct);
        CHECK(direct.empty());
        CHECK(tp2_select_graph_mode(false, true, direct, nocapture, key, true) == Tp2GraphMode::Replay);
        CHECK(direct.empty());
        nocapture.insert(key);
        CHECK(tp2_select_graph_mode(false, false, direct, nocapture, key, true) == Tp2GraphMode::Direct);
        CHECK(direct.empty());
        nocapture.clear();
        CHECK(tp2_select_graph_mode(false, false, direct, nocapture, key, true) == Tp2GraphMode::Direct);
        CHECK(direct.count(key) == 1);
        CHECK(tp2_select_graph_mode(false, false, direct, nocapture, key, true) == Tp2GraphMode::Capture);
        CHECK(tp2_select_graph_mode(false, false, direct, nocapture, key, false) == Tp2GraphMode::Capture);
    }
    // A real reclaim failure propagates through err; a no-room shortfall warns and is tolerated.
    {
        std::string err = "keep";
        int warned = 0, calls = 0;
        const bool ok = reclaim_tier_or_warn(
            [&](std::string& reason, bool& no_room) {
                ++calls;
                no_room = false;
                reason = "reclaim broke";
                return false;
            },
            [&](const std::string&) { ++warned; }, err);
        CHECK(!ok && calls == 1 && warned == 0 && err == "reclaim broke");
    }
    {
        std::string err = "keep";
        int warned = 0;
        std::string warned_reason;
        const bool ok = reclaim_tier_or_warn(
            [&](std::string& reason, bool& no_room) {
                no_room = true;
                reason = "no room";
                return false;
            },
            [&](const std::string& reason) {
                ++warned;
                warned_reason = reason;
            },
            err);
        CHECK(ok && warned == 1 && warned_reason == "no room" && err == "keep");
    }
    {
        std::string err = "keep";
        int warned = 0;
        const bool ok = reclaim_tier_or_warn(
            [&](std::string&, bool& no_room) {
                no_room = false;
                return true;
            },
            [&](const std::string&) { ++warned; }, err);
        CHECK(ok && warned == 0 && err == "keep");
    }
    // TP=2 vision positional validity: begin never increases the valid extent; commit covers the picture.
    {
        CHECK(tp_vision_cells_begin(100, 40) == 40);
        CHECK(tp_vision_cells_begin(40, 80) == 40);
        CHECK(tp_vision_cells_begin(0, 0) == 0);
        CHECK(tp_vision_cells_committed(40, 16) == 56);
    }
    // Split spill share: the cards' tier slots are summed, clamped to [0, 1], and a zero total is 0.
    {
        struct FakeTier {
            int64_t slots = 0;
            int64_t gpu_slots() const { return slots; }
        };
        FakeTier a{12}, b{4};
        const std::vector<FakeTier*> full{&a, &b, nullptr};
        CHECK(off_card_share(16, full) == 0.0);
        FakeTier c{6}, d{4};
        const std::vector<FakeTier*> spilled{&c, &d, nullptr};
        CHECK(off_card_share(16, spilled) == 0.375);
        const std::vector<FakeTier*> none;
        CHECK(off_card_share(16, none) == 1.0);
        CHECK(off_card_share(16, 16) == 0.0);
        CHECK(off_card_share(16, 20) == 0.0);
        CHECK(off_card_share(16, static_cast<int64_t>(-4)) == 1.0);
        CHECK(off_card_share(0, 0) == 0.0);
    }
    // Checkpoint cell validity: stale reads and positions past the valid prefix are refused before any copy.
    {
        // Restoring an earlier checkpoint lowers cells_valid_ but leaves backed_ at the old allocation extent.
        const int64_t backed = 10;
        const int64_t cells_valid = 4;   // running_restored(4)
        CHECK(check_park_cells(false, 10, backed, cells_valid) == ParkCellsCheck::PastValidCells);
        CHECK(check_park_cells(false, 4, backed, cells_valid) == ParkCellsCheck::Ok);
        CHECK(check_park_cells(false, 0, backed, cells_valid) == ParkCellsCheck::Ok);
        // A failed or in-flight prefill sets stale_; even the prior valid prefix must not be saved as valid.
        CHECK(check_park_cells(true, 4, backed, 4) == ParkCellsCheck::Stale);
        CHECK(check_park_cells(true, 10, backed, 10) == ParkCellsCheck::Stale);
        CHECK(check_park_cells(false, -1, backed, cells_valid) == ParkCellsCheck::NeverRun);
        CHECK(check_park_cells(false, 11, backed, cells_valid) == ParkCellsCheck::NeverRun);
    }
    // Reusing one RunningState object: clearing before a new view drops the old head and regions so the layout and
    // byte count stay those of one save.
    {
        basalt::core::RunningState st;
        st.head = {'T', 'P', '2', 1};
        st.regions.push_back({nullptr, 16});
        st.regions.push_back({nullptr, 32});
        st.peer_regions.push_back({nullptr, 64});
        st.further.emplace_back();
        st.further.back().regions.push_back({nullptr, 8});
        clear_running_state(st);
        CHECK(st.head.empty() && st.regions.empty() && st.peer_regions.empty() && st.further.empty());
        CHECK(st.stream == nullptr && st.peer_stream == nullptr && st.peer_device == -1);
        st.regions.push_back({nullptr, 16});
        st.regions.push_back({nullptr, 32});
        const size_t bytes1 = st.bytes(), regions1 = st.regions.size();
        CHECK(bytes1 == 48 && regions1 == 2 && st.head.empty());
        clear_running_state(st);
        st.regions.push_back({nullptr, 16});
        st.regions.push_back({nullptr, 32});
        CHECK(st.bytes() == bytes1 && st.regions.size() == regions1);
    }

    if (g_fail) {
        std::printf("mistral5_session_helpers_test: %d failed\n", g_fail);
        return 1;
    }
    std::printf("mistral5_session_helpers_test: all passed\n");
    return 0;
}
