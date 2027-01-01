// src/models/qwen4exp/load/elastic_plan.hpp - elastic session and MTP drafter KV accounting shared by memory_plan and tests.
#pragma once

#include "basalt/core/elastic_kv.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/cli/kv_batch.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::qwen4exp::generate {

/// A split that cannot batch uses the solo floor even before the loader turns off its slots.
inline int64_t elastic_kv_floor_cells(const Options& o, int64_t max_context, bool split,
                                      bool vmm = core::vmm::supported() && core::vmm::granularity() > 0) {
    // Host pool admission maps only RAM. Keep the resident window and slot state backed on the GPU.
    if (o.kv_ram_pool_mib > 0) return 0;
    if (!o.serve || o.gpus.mode == program::GpuMode::Tensor || o.vram_elastic || !vmm) return 0;
    const bool batch = !cli::batch_slots_off_reason(o.serve, o.batch, false, split, o.kv, (int) o.kv_resident);
    const int64_t base = batch ? core::kElasticKvBaseBatch : core::kElasticKvBase;
    return max_context > base ? base : 0;
}

/// Fixed VRAM taken by MtpDrafter::load()'s working state and buffers under elastic floor `floor` (0: eager).
/// Mirrors sessions.cpp setting qsa_set_kv_elastic(floor) before mtp.load(): batch stores keep the working state whole
/// via DraftKvFormat(true), while solo elastic starts leave an unbounded working state's K/V pools elastic.
inline uint64_t mtp_working_bytes(const core::ModelGeometry& draft, int64_t k, int64_t want, int spec, int64_t window,
                                  int stores, int64_t floor) {
    struct Guard {
        int64_t prev;
        explicit Guard(int64_t f) : prev(core::qsa_kv_elastic()) { core::qsa_set_kv_elastic(f); }
        ~Guard() { core::qsa_set_kv_elastic(prev); }
    };
    const Guard guard(floor);
    return core::MtpDrafter::working_bytes(draft, k, want, spec, window, stores);
}

/// Page demand shared by startup sizing and --kv-pool. The first conversation owns RoPE and the
/// main draft store. Every admitted slot has a draft store of its own, including slot 0.
struct SessionPages {
    const Options& o;
    const core::ModelGeometry& g;
    const core::ModelGeometry* draft;
    int spec;
    int64_t want, lo, hi;
    uint64_t gran = core::KvArena::map_granularity();

    enum Use { Startup, First, Extra };

    uint64_t bytes(Use use, int64_t cells) const {
        if (use == Startup) cells = std::min(cells, want);
        const bool own = use != Extra;
        uint64_t n = core::session_kv_floor_bytes(g, want, lo, hi, own, gran, cells);
        if (!draft || cells <= 0) return n;
        if (o.batch <= 0) {
            if (own) n += core::MtpDrafter::working_floor_bytes(*draft, want, spec, o.mtp_window, gran, cells);
            return n;
        }
        if (own) n += core::MtpDrafter::store_floor_bytes(*draft, want, -1, spec, o.mtp_window, gran, cells);
        if (use != Startup) {
            const bool view = core::MtpDrafter::view_stores_possible(want, o.mtp_window, o.batch);
            n += core::MtpDrafter::store_floor_bytes(*draft, want, want, spec, o.mtp_window, gran, cells, view);
        }
        return n;
    }
};

/// Price startup and one full conversation. Return the cache space all sessions can reclaim as they grow.
/// Extra slots share the main session's scratch and RoPE and start with no pages when elastic.
inline uint64_t size_sessions(model::CardMemory& c, const Options& o, const core::ModelGeometry& g,
                              const core::ModelGeometry* draft, int spec, int64_t want, int64_t floor, int extra,
                              int64_t lo = 0, int64_t hi = -1) {
    const auto bytes = [&](int64_t cells) {
        uint64_t n = core::session_bytes(g, cells, g.n_expert_used, lo, hi, false);
        if (floor == 0 && extra > 0) n += (uint64_t) extra * core::slot_state_bytes(g, cells, lo, hi, false);
        return n;
    };
    const uint64_t unrounded = bytes(want);
    c.kv_per_token = (bytes(want + 1024) - unrounded) / 1024;
    if (floor <= 0) {
        c.kv = c.kv_full = unrounded;
        return 0;
    }
    const SessionPages pages{o, g, draft, spec, want, lo, hi};
    const uint64_t fixed = core::session_bytes(g, want, g.n_expert_used, lo, hi, true);
    c.kv = fixed + pages.bytes(SessionPages::Startup, floor);
    c.kv_full = fixed + pages.bytes(SessionPages::First, want);
    const uint64_t tail = c.kv_full > c.kv ? c.kv_full - c.kv : 0;
    return tail + (extra > 0 ? (uint64_t) extra * pages.bytes(SessionPages::Extra, want) : 0);
}

}  // namespace basalt::models::qwen4exp::generate
