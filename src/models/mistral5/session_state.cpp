// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/decode_copies_state.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/tp_experts.hpp"
#include "models/mistral5/tp_worker.hpp"

#include "basalt/core/cell_copy.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_kv_stream.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie
}

bool Session::run_kv_vram(const std::function<uint64_t()>& need_fn,
                          const std::function<bool(uint64_t, bool&, std::string&)>& op, const std::string& label,
                          bool& refused, std::string& err, bool* host_pressure) {
    refused = false;
    if (host_pressure) *host_pressure = false;
    core::SharedKvPool& pool = m_.kv_pool();
    const auto locked_need = [&] {
        const std::lock_guard<std::mutex> lk(pool.mu);
        return need_fn();
    };
    const auto pool_short_for = [&] {
        const std::lock_guard<std::mutex> lk(pool.mu);
        return need_fn() > pool.pool.free();
    };
    if (pool_short_for()) {
        m_.reclaim_idle_kv(this, locked_need(), 0, 0, false);
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = need_fn();
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + label + " (" + std::to_string(pool.pool.free() >> 20) +
                  " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // the card short of room: the tier's grown slots close, then copies-only tiers lend part or all of their copies;
    // when expert homes keep nothing lendable, KV growth eats into the soft prompt reserve down to free_floor() rather
    // than refusing the conversation (what the cells leave, the tier takes back via restore_tier).
    core::ExpertTier* const tier = m_.tier();
    const bool has_homes = tier->main_card_homes() > 0;
    KvEnsureState st;
    for (;;) {
        bool short_pool = false;
        std::string e;
        const uint64_t prompt_room = m_.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        const uint64_t shrinkable_ext = kv_ensure_shrinkable_ext(tier->frozen(), !has_homes && tier->partial_lend(), tier->mapped_ext());
        const uint64_t keep_free =
            kv_ensure_keep_free(tier->free_floor(), prompt_room, st, m_.experts()->copy_bytes(), shrinkable_ext);
        if (op(keep_free, short_pool, e)) break;
        const bool pool_short = pool_short_for();
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = pool_short && pk_.usable();
            err = "the caches cannot " + label + ": " + e;
            return false;
        }
        // Host RAM exhaustion cannot be relieved by shrinking/lending VRAM experts or swapping slots to RAM.
        if (m_.kv_host_vmm() && pk_.host_out_of_memory()) {
            if (m_.reclaim_idle_kv(this, UINT64_MAX, 0, 0, false)) continue;
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = true;
            if (host_pressure) *host_pressure = true;
            err = "the caches cannot " + label + " (host RAM full): " + e;
            return false;
        }
        // Reclaim empty idle-kept slot state first, then return optional decode copies before disturbing the tier.
        const uint64_t need = locked_need();
        if (m_.reclaim_idle_kv(this, 0, need, keep_free, true)) continue;
        if (m_.experts()->copy_bytes()) {
            if (!m_.experts()->release_copies(stream_, err)) return false;
            continue;
        }
        // When elastic ext_ holds part of the prompt reserve, try dropping only the leftover soft prompt slack before
        // shrinking and reloading the whole ext_ arena (still shrinking if free_floor itself is short).
        if (has_homes && shrinkable_ext > 0 && st.keep_prompt && prompt_room > shrinkable_ext) {
            st.keep_prompt = false;
            continue;
        }
        const KvEnsureStep step = kv_ensure_next_step(st, tier->frozen(), has_homes, tier->partial_lend(), prompt_room);
        if (step == KvEnsureStep::DropPromptRoom) {
            st.keep_prompt = false;
            continue;
        }
        if (step == KvEnsureStep::Refuse) {
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = true;
            size_t fr = 0, tot = 0;
            if (core::gpu_mem_info(&fr, &tot) != cudaSuccess) (void) cudaGetLastError();
            err = "the caches cannot " + label + " (" + std::to_string(need >> 20) + " MiB, " + std::to_string(fr >> 20) +
                  " MiB free): " + e + "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (step == KvEnsureStep::Shrink) {
            tier->shrink();
            st.shrunk = true;
            st.attempt = 1;
        } else if (step == KvEnsureStep::PartialLend && tier->lend(need + (st.keep_prompt ? prompt_room : 0))) {
            st.lent = true;
            st.attempt = 2;
        } else {
            std::string r;
            if (st.lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            st.lent = true;
            st.attempt = 3;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    return !st.needs_restore() || prompt_->restore_tier(stream_, err);
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err, bool* host_pressure) {
    if (m_.tp2()) return ensure_tp2(positions, refused, err);
    refused = false;
    if (host_pressure) *host_pressure = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    struct IdleGuard {
        Session& s;
        bool armed = false;
        ~IdleGuard() {
            if (armed && s.backed_ == 0 && (s.pk_.backed() > 0 || s.pk_.backing() > 0)) s.pk_.trim(0, s.m_.kv_pool());
        }
    } idle_guard{*this, m_.claim_idle_kv(this)};
    if (m_.kv_host_vmm()) {
        const auto host_fits = [&] {
            const uint64_t need = pk_.host_growth(positions);
            if (need == 0) return true;
            bool known = false;
            const uint64_t avail = platform::ram_budget(&known, true);
            return !known || need <= avail;
        };
        if (!host_fits()) {
            m_.reclaim_idle_kv(this, UINT64_MAX, 0, 0, false);
            if (!host_fits()) {
                refused = true;
                if (host_pressure) *host_pressure = true;
                err = "--kv-resident host: not enough pinned RAM to back " + std::to_string(positions) + " positions";
                return false;
            }
        }
    }
    core::SharedKvPool& pool = m_.kv_pool();
    if (!run_kv_vram(
            [&] { return pk_.growth(positions); },
            [&](uint64_t keep_free, bool& short_pool, std::string& e) {
                return pk_.back(positions, pool, stream_, short_pool, e, keep_free);
            },
            "grow to " + std::to_string(positions) + " positions in this slot", refused, err, host_pressure))
        return false;
    backed_ = positions;
    idle_guard.armed = false;
    return true;
}

bool Session::privatize(int64_t pos, int64_t end, bool& refused, std::string& err, bool trim_tail, bool replacing) {
    refused = false;
    if (m_.tp2() || !pk_.has_read_only()) return true;
    const int64_t write_pos = replacing ? pos : core::pooled_kv_write_pos(pos, m_.mtp() != nullptr, win_pos_, win_rows_, mtp_next_);
    if (!pk_.needs_privatize(write_pos)) return true;
    // Copy only pages the write reaches, preserving the old suffix and checkpoint through any pool refusal.
    core::SharedKvPool& pool = m_.kv_pool();
    const bool ok = run_kv_vram(
        [&] { return pk_.privatize_bytes(write_pos, end); },
        [&](uint64_t keep_free, bool& short_pool, std::string& e) {
            return pk_.privatize_from(write_pos, pool, stream_, short_pool, e, keep_free, end);
        },
        "privatize shared prefix at position " + std::to_string(write_pos), refused, err);
    if (!ok) return false;
    // Beyond the current backing, ensure() can still refuse. No tail is stale there.
    if (trim_tail && end > 0 && end <= backed_) {
        if (!pk_.trim_read_only(end, pool)) {
            err = "trimming stale read-only KV tail failed";
            return false;
        }
        backed_ = std::min(backed_, pk_.backed());
        cells_valid_ = std::min(cells_valid_, backed_);
        keep_restored(backed_);
    }
    return true;
}

model::Result Session::privatized(int64_t pos, int64_t end, bool trim_tail) {
    bool refused = false;
    std::string err;
    if (privatize(pos, end, refused, err, trim_tail)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false, host_pressure = false;
    std::string err;
    if (ensure(positions, refused, err, &host_pressure)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err, host_pressure};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

uint64_t Session::kv_room_wanted(int64_t positions) {
    if (m_.tp2() ? tp_prompt_->began() : prompt_->began()) return 0;
    if (m_.tp2()) {
        TpExpertStore* const ex = m_.tp_experts();
        if (!ex) return 0;
        const auto net_grow = [](uint64_t g, uint64_t held) { return g > held ? g - held : 0; };
        size_t fr[2] = {}, tot[2] = {};
        bool ok[2] = {};
        m_.tp_worker().run_pair(
            [&] {
                const core::OnDevice on(m_.device(0));
                ok[0] = core::gpu_mem_info(&fr[0], &tot[0]) == cudaSuccess;
                if (!ok[0]) cudaGetLastError();
            },
            [&] {
                ok[1] = core::gpu_mem_info(&fr[1], &tot[1]) == cudaSuccess;
                if (!ok[1]) cudaGetLastError();
            });
        if (!ok[0] || !ok[1]) return 0;
        // Held reservoir floor pages serve growth without allocating new device VRAM.
        const uint64_t grow0 = positions > backed_ ? net_grow(pk_.growth(positions), m_.kv_pool(0).reservoir.free_bytes()) : 0;
        const uint64_t grow1 = positions > backed_ ? net_grow(r1_.pk.growth(positions), m_.kv_pool(1).reservoir.free_bytes()) : 0;
        const uint64_t after0 = fr[0] > grow0 ? fr[0] - grow0 : 0;
        const uint64_t after1 = fr[1] > grow1 ? fr[1] - grow1 : 0;
        if (const uint64_t closed = ex->closed_wanted(after0, after1); closed > 0) return closed;
        if (!ex->frozen()) {
            const uint64_t fl = ex->free_floor();
            uint64_t need = 0;
            if (grow0 > 0 && fr[0] < fl + grow0) need = std::max(need, fl + grow0 - fr[0]);
            if (grow1 > 0 && fr[1] < fl + grow1) need = std::max(need, fl + grow1 - fr[1]);
            if (need > 0) return need;
        }
        return 0;
    }
    core::ExpertTier* const t = m_.tier();
    if (!t) return 0;
    const core::OnDevice on(m_.device());
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t grow = positions > backed_ ? pk_.growth(positions) : 0;
    const uint64_t avail = decode_copies_available_vram(free_b, m_.experts()->copy_bytes(), m_.idle_kept_bytes(this));
    const uint64_t after = avail > grow ? avail - grow : 0;
    if (const uint64_t closed = t->closed_wanted(after); closed > 0) return closed;
    if (!t->frozen() && grow > 0 && avail < t->free_floor() + grow) return t->free_floor() + grow - avail;
    return 0;
}

uint64_t Session::prompt_preempt_wanted(int64_t positions, int64_t prompt_tokens,
                                        const ModelSession* const* idle, int n_idle) {
    if (prompt_tokens <= 0 || m_.tp2() || prompt_->began() || m_.vram_loan()) return 0;
    const uint64_t grow = positions > backed_ ? pk_.growth(positions) : 0;
    uint64_t idle_vram = 0, idle_pool = 0;
    const bool have_idle = idle != nullptr && n_idle > 0;
    if (have_idle) {
        for (int i = 0; i < n_idle; ++i) {
            const auto* other = dynamic_cast<const Session*>(idle[i]);
            if (!other || &other->m_ != &m_ || other == this) continue;
            const uint64_t dev = other->pk_.device_backing();
            const uint64_t shr = other->pk_.shared_bytes();
            idle_vram += dev > shr ? dev - shr : 0;
            idle_pool += other->pk_.pool_held();
        }
        if (idle_vram == 0 && idle_pool == 0) return 0;
    }
    // Park unripe idle slots losslessly before ensure() hits KV pool refusal.
    if (grow > 0) {
        core::SharedKvPool& pool = m_.kv_pool();
        uint64_t pool_free = 0;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_free = pool.pool.free();
        }
        const uint64_t avail_pool = pool_free + m_.idle_kept_bytes(this);
        if (grow > avail_pool && (!have_idle || idle_pool > 0)) return grow - avail_pool;
    }
    // Short prompts run through decode windows rather than PromptPath::begin().
    if (prompt_tokens <= chunk_from()) return 0;
    if (have_idle && idle_vram == 0) return 0;
    core::ExpertTier* const t = m_.tier();
    if (!t) return 0;
    const core::OnDevice on(m_.device());
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t res_free = m_.kv_pool().reservoir.free_bytes();
    const uint64_t net_grow = grow > res_free ? grow - res_free : 0;
    const uint64_t avail = decode_copies_available_vram(free_b, m_.experts()->copy_bytes(), m_.idle_kept_bytes(this));
    const uint64_t shortfall = prompt_->room_shortfall(prompt_tokens, avail, net_grow);
    if (shortfall == 0) return 0;
    // With a held KV floor, parking idle KV frees driver VRAM only above the floor (or offsets net_grow via the floor).
    const core::KvReservoir& r = m_.kv_pool().reservoir;
    if (r.active() && r.floor_bytes() > 0 && r.owned_bytes() <= r.floor_bytes() && net_grow == 0) return 0;
    return shortfall;
}

uint64_t Session::release_idle_kv_locked() {
    if (!idle_kept_) return 0;
    keep_restored(0);
    const uint64_t had = pk_.backing();
    pk_.trim(0, m_.kv_pool());
    if (!clear_tail_tags())
        basalt::log::warn("basalt mistral5", "failed to clear host-VMM KV VRAM cache tags on idle release");
    idle_kept_ = false;
    backed_ = 0;
    const uint64_t freed = had > pk_.backing() ? had - pk_.backing() : 0;
    if (freed > 0 && m_.experts()) m_.experts()->rearm_copies();
    return freed;
}

void Session::kv_trim(int64_t positions) {
    keep_restored(positions);
    if (m_.tp2()) {
        kv_trim_tp2(positions);
        return;
    }
    positions = std::max<int64_t>(positions, 0);
    cells_valid_ = std::min(cells_valid_, positions);
    if (m_.vram_loan()) {
        if (positions == 0) {
            if (!clear_tail_tags())
                basalt::log::warn("basalt mistral5", "failed to clear host-VMM KV VRAM cache tags on loaned trim");
            stale_ = false;
        }
        return;   // keep the backing promised to this slot for the duration of the loan
    }
    if (positions >= backed_ && !(positions == 0 && pk_.has_read_only())) return;
    cudaStreamSynchronize(stream_);
    const uint64_t had = pk_.backing();
    if (!pk_.has_read_only() && idle_kv_keep_on_trim(positions, m_.slots(), pk_.usable(), m_.vram_loan())) {
        {
            const std::lock_guard<std::mutex> lk(m_.sessions_mu());
            // Keep fixed state and the first cell granule mapped for immediate slot reuse;
            // excess cell granules return now, and reclaim_idle_kv() releases the rest on pressure.
            pk_.trim(1, m_.kv_pool());
            if (!clear_tail_tags())
                basalt::log::warn("basalt mistral5", "failed to clear host-VMM KV VRAM cache tags on idle trim");
            backed_ = 0;
            idle_kept_ = pk_.backed() > 0;
            stale_ = false;
        }
        if (pk_.backing() < had && m_.experts()) m_.experts()->rearm_copies();
        return;
    }
    if (positions == 0) {
        const std::lock_guard<std::mutex> lk(m_.sessions_mu());
        idle_kept_ = false;
    }
    pk_.trim(positions, m_.kv_pool());
    if (!clear_tail_tags())
        basalt::log::warn("basalt mistral5", "failed to clear host-VMM KV VRAM cache tags on trim");
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
    if (pk_.backing() < had && m_.experts()) m_.experts()->rearm_copies();
}

bool Session::clear_tail_tags() {
    bool has_any = mtp_cache_.tail_tags != nullptr;
    for (const auto& c : caches_) has_any = has_any || c.tail_tags != nullptr;
    if (!has_any) return true;
    const core::OnDevice on(m_.device());
    bool ok = true;
    const auto clr = [&](int32_t* tags) {
        if (!tags) return;
        if (cudaMemsetAsync(tags, 0xff, (size_t) kKvTailTagInts * sizeof(int32_t), stream_) != cudaSuccess) {
            (void) cudaGetLastError();
            ok = false;
        }
    };
    for (const auto& c : caches_) clr(c.tail_tags);
    clr(mtp_cache_.tail_tags);
    return ok;
}

bool Session::evict_graphs(int64_t keep_keys) {
    const core::OnDevice on(m_.device());
    bool removed = false;
    if (keep_keys < 0) {
        removed = !graphs_.empty() || !ds_.graphs.empty();
        graphs_.clear();
        ds_.graphs.clear();
    } else {
        for (auto it = graphs_.begin(); it != graphs_.end();) {
            if (single_window_graph_keys(it->first) != keep_keys) {
                it = graphs_.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        for (auto it = ds_.graphs.begin(); it != ds_.graphs.end();) {
            if (draft_graph_keys(it->first) != keep_keys) {
                it = ds_.graphs.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
    }
    if (keep_keys < 0 || removed) {
        nocapture_.clear();
        ds_nocapture_.clear();
    }
    if (removed) (void) cudaDeviceGraphMemTrim(m_.device());
    return removed;
}

void Session::kv_room_take() {
    if (m_.tp2() ? tp_prompt_->began() : prompt_->began()) return;
    if (m_.tp2()) {
        TpExpertStore* const ex = m_.tp_experts();
        if (!ex || ex->closed_wanted(0, 0) == 0) return;
        size_t fr[2] = {}, tot[2] = {};
        bool ok[2] = {};
        m_.tp_worker().run_pair(
            [&] {
                const core::OnDevice on(m_.device(0));
                ok[0] = core::gpu_mem_info(&fr[0], &tot[0]) == cudaSuccess;
                if (!ok[0]) cudaGetLastError();
            },
            [&] {
                ok[1] = core::gpu_mem_info(&fr[1], &tot[1]) == cudaSuccess;
                if (!ok[1]) cudaGetLastError();
            });
        if (!ok[0] || !ok[1] || (fr[0] <= ex->free_floor() && fr[1] <= ex->free_floor())) return;
        m_.tp_worker().run_pair(
            [&] { const core::OnDevice on(m_.device(0)); cudaDeviceSynchronize(); },
            [&] { cudaDeviceSynchronize(); });
        const uint64_t before = ex->gpu_bytes(-1);
        std::string r, e;
        if (!ex->reclaim(m_.tp_worker(), r, true)) {
            basalt::log::warn("basalt mistral5", "the tensor pair's expert copies stay closed: %s", r.c_str());
        } else if (ex->gpu_bytes(-1) != before) {
            if (!ex->prompt_begin(stream_, r1_.stream, m_.tp_worker(), e))
                basalt::log::warn("basalt mistral5", "the tensor pair's expert tables after a reclaim: %s", e.c_str());
            else
                m_.tp_worker().run_pair(
                    [&] { const core::OnDevice on(m_.device(0)); cudaStreamSynchronize(stream_); },
                    [&] { cudaStreamSynchronize(r1_.stream); });
        }
        return;
    }
    core::ExpertTier* const t = m_.tier();
    if (!t || !m_.experts()) return;
    if (t->closed_wanted(0) == 0) {
        m_.experts()->rearm_copies();
        return;
    }
    m_.reclaim_idle_kv(nullptr, UINT64_MAX, 0, 0, false);
    const core::OnDevice on(m_.device());
    cudaDeviceSynchronize();
    std::string e;
    if (!prompt_->restore_tier(stream_, e)) basalt::log::warn("basalt mistral5", "VRAM expert tier stays closed: %s", e.c_str());
}

std::string Session::kv_pool_line() const {
    char line[200];
    if (m_.tp2()) {
        const core::KvPool& p0 = m_.kv_pool(0).pool;
        const core::KvPool& p1 = m_.kv_pool(1).pool;
        std::snprintf(line, sizeof line, "KV pool %.0f/%.0f of %.0f/%.0f MiB free, this slot backs %.0f/%.0f MiB",
                      (double) p0.free() / 1048576.0, (double) p1.free() / 1048576.0,
                      (double) p0.budget() / 1048576.0, (double) p1.budget() / 1048576.0,
                      (double) pk_.backing() / 1048576.0, (double) r1_.pk.backing() / 1048576.0);
        return line;
    }
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pk_.empty()) return -1;
    if (positions > m_.context()) return 0;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    int first = pk_.fits_after(positions, m_.kv_pool(), other->pk_);
    if (!m_.tp2()) {
        if (first == 0) {
            const uint64_t reclaimable = m_.idle_kept_bytes(this, other);
            if (reclaimable > 0) {
                const std::lock_guard<std::mutex> lk(m_.kv_pool().mu);
                const uint64_t need = positions > pk_.backed() ? pk_.growth(positions) : 0;
                if (idle_kv_fits_after(m_.kv_pool().pool.free(), other->pk_.pool_held(), reclaimable, need)) first = 1;
            }
        }
        return first;
    }
    if (first == 0) return first;
    if (r1_.pk.empty()) return -1;
    return kv_pair_fits_after(first, r1_.pk.fits_after(positions, m_.kv_pool(1), other->r1_.pk));
}

// The cells and the state are all on the main card (a peer card holds experts only; a tensor pair holds the same cells on
// each card), so the INFO cards= line and basalt_gpu_memory_part_bytes{part="kv"} carry what the slot maps: an idle slot's
// cached conversation too, which basalt_kv_cache_used_tokens leaves out.
std::vector<Session::CardKv> Session::kv_by_card() const {
    if (m_.tp2()) return {{m_.device(0), pk_.backing()}, {m_.device(1), r1_.pk.backing()}};
    return {{m_.device(), m_.session_unique_kv_bytes(this)}};
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    if (m_.tp2()) {
        std::vector<CardKv> out;
        if (const uint64_t h0 = m_.kv_pool(0).reservoir.free_bytes(); h0 > 0) out.push_back({m_.device(0), h0});
        if (const uint64_t h1 = m_.kv_pool(1).reservoir.free_bytes(); h1 > 0) out.push_back({m_.device(1), h1});
        return out;
    }
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    const size_t one = gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
    return m_.tp2() ? 4 + 2 * one : one;   // a tensor pair: its 4-byte head, then each card's half of the heads
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (win_rows_ > 0 && m_.mtp()) {
            if (model::Result p = privatized(pos, pos, false); !p.ok()) return p;
        }
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    running_view(st);
    return {};
}

// The caller has settled the window or completed a whole prompt pass on this stream.
void Session::running_view(core::RunningState& st) const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, conv});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    if (m_.tp2()) {
        st.head = {'T', 'P', '2', 1};
        st.peer_regions.push_back({r1_.gs, gs_floats_ * 4});
        st.peer_regions.push_back({r1_.gconv, conv});
        if (m_.mtp()) st.peer_regions.push_back({r1_.h_last, (size_t) g_.n_embd * 4});
        st.peer_stream = r1_.stream;
        st.peer_device = m_.device(1);
    }
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    if (pos > cells_valid_) return {model::Status::Error, "mistral5: restored checkpoint past valid cells"};
    if (m_.tp2() && (!head || head[0] != 'T' || head[1] != 'P' || head[2] != '2' || head[3] != 1))
        return {model::Status::Error, "mistral5: the checkpoint is not a tensor pair's running state"};
    cells_valid_ = pos;
    keep_restored(pos);
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    head_full_ = true;
    stale_ = false;
    return {};
}

// An FP8 row and an int8 row have the same bytes: nothing in a conversation's file tells which its cells hold. A file
// without words is from before there were any, and may be of either format.
bool Session::disk_identity_extra(std::string& out) const {
    out = std::string("kv ") + kv_name(m_.kv_fmt());
    return true;
}

int64_t Session::reusable_prefix(int64_t positions, const core::ConversationKvReuse& reuse) const {
    // A plan for positions the live range no longer holds (trimmed, partially restored, unbacked) would be
    // admitted by cells_capture_bytes() and then refused by save_reusing_cells(); refuse it here instead, so
    // admission falls back to a fresh capture.
    if (stale_ || positions <= 0 || positions > m_.context() || positions > cells_valid_ || positions > backed_ ||
        (positions > 0 && !pk_.usable()) || restored_tokens_ <= 0 ||
        reuse.unchanged_tokens <= 0 || reuse.unchanged_tokens > reuse.captured_tokens ||
        reuse.captured_tokens > m_.context() || !reuse.stages.empty() || reuse.kv.empty() ||
        restored_image_ != reinterpret_cast<uintptr_t>(reuse.kv.data()))
        return 0;
    const size_t n_kv = kv_layers_.size();
    const size_t want_n = n_kv > 0 ? n_kv + (idx_cells_ ? 1 : 0) : 1;
    if (reuse.kv.size() != want_n) return 0;
    // Keep a 16-token overlap before the old tail (covers the MTP row rewritten at pos - 1).
    const int64_t copy_from = std::min({positions, restored_tokens_, reuse.captured_tokens, reuse.unchanged_tokens}) - 16;
    if (copy_from <= 0) return 0;
    auto ok_one = [&](size_t idx, int64_t stride) {
        const core::ConversationKv& k = reuse.kv[idx];
        return stride > 0 && k.format == kCellFormat && k.page_size == 1 && k.cells == reuse.captured_tokens &&
               k.heads == 0 && k.head_dim == stride &&
               k.k.size() == (size_t) reuse.captured_tokens * (size_t) stride &&
               k.v.empty() && k.k_scale.empty() && k.v_scale.empty() && k.pooled.empty();
    };
    if (n_kv > 0) {
        for (size_t i = 0; i < n_kv; ++i)
            if (!ok_one(i, kv_layer_cs_[i])) return 0;
        if (idx_cells_ && !ok_one(n_kv, idx_cs_)) return 0;
    } else if (!ok_one(0, cs_)) {
        return 0;
    }
    return copy_from;
}

size_t Session::cells_capture_bytes(int64_t positions, const core::ConversationKvReuse* reuse) const {
    if (positions < 0) return 0;
    const size_t n_kv = kv_layers_.size();
    const size_t want_n = n_kv > 0 ? n_kv + (idx_cells_ ? 1 : 0) : 1;
    auto stride_of = [&](size_t i) -> int64_t {
        if (n_kv > 0) return i < n_kv ? kv_layer_cs_[i] : idx_cs_;
        return cs_;
    };
    if (!reuse) {
        const core::ConversationBuffer empty;
        size_t fresh = want_n * sizeof(core::ConversationKv);
        for (size_t i = 0; i < want_n; ++i) {
            const size_t b = empty.allocation_peak((size_t) positions * (size_t) stride_of(i), false);
            if (b == SIZE_MAX || b > SIZE_MAX - fresh) return SIZE_MAX;
            fresh += b;
        }
        return fresh;
    }
    if (!reusable_prefix(positions, *reuse)) return SIZE_MAX;
    size_t peak = reuse->bytes();
    for (size_t i = 0; i < reuse->kv.size(); ++i) {
        const size_t new_bytes = (size_t) positions * (size_t) stride_of(i);
        const core::ConversationBuffer& b = reuse->kv[i].k;
        const size_t now = b.bytes(), next = b.allocation_peak(new_bytes, true);
        if (next == SIZE_MAX || next < now || next - now > SIZE_MAX - peak) return SIZE_MAX;
        peak += next - now;
    }
    return peak;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

std::vector<size_t> Session::park_prefault_sizes(int64_t positions) const {
    // The prompt may not have backed these positions yet. Match save_park_cells()'s buffer layout.
    std::vector<size_t> sizes;
    if (positions > 0 && positions <= m_.context()) {
        if (!kv_layers_.empty()) {
            for (int64_t stride : kv_layer_cs_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) stride);
            if (idx_cells_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) idx_cs_);
        } else {
            core::ConversationBuffer::append_prefault_sizes(sizes, cells_bytes(positions));
        }
    }
    return sizes;
}

namespace {
// fn(i) for every layer on up to `workers` threads, the caller's among them; fn must not throw.
template <class Fn> bool each_layer(size_t n, size_t workers, const Fn& fn) {
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    const auto loop = [&] {
        for (size_t i; (i = next.fetch_add(1)) < n;)
            if (!fn(i)) ok = false;
    };
    std::vector<std::thread> pool;
    try {
        for (size_t t = 1; t < std::min(n, workers); ++t) pool.emplace_back(loop);
    } catch (const std::exception&) {   // fewer threads: the caller's takes the rest
    }
    loop();
    for (std::thread& t : pool) t.join();
    return ok;
}

// Host-VMM rows copy on a few threads from 8192 positions; shorter rows and device copies stay on cudaMemcpy on the caller's thread.
size_t copy_workers(bool host, int64_t positions) {
    return host && positions >= 8192 ? std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 8) : 1;
}
}  // namespace

model::Result Session::save_cells_from(std::vector<core::ConversationKv>& kv, int64_t positions, int64_t copy_from,
                                       core::ConversationSegmentPool* pool, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    // backed_ can exceed cells_valid_ after kv_back() or a partial restore.
    if (positions < 0 || positions > cells_valid_ || positions > backed_)
        return {model::Status::Error, "mistral5: positions that were never run"};
    if (positions > 0 && !pk_.usable()) return {model::Status::Error, "mistral5: the cell range is not backed"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    const bool reusing = copy_from > 0;
    const size_t n_kv = kv_layers_.size();
    if (!reusing) {
        kv.clear();
        kv.reserve(n_kv > 0 ? n_kv + (idx_cells_ ? 1 : 0) : 1);
    }
    size_t kept_total = 0;
    const auto prepare = [&](size_t idx, int64_t stride) {   // on this thread: the segment pool is not thread-safe
        core::ConversationKv& k = reusing ? kv[idx] : kv.emplace_back();
        if (!reusing) {
            k.format = kCellFormat;
            k.page_size = 1;
            k.head_dim = stride;
        }
        k.cells = positions;
        k.k.resize_for_overwrite((size_t) positions * (size_t) stride, reusing ? nullptr : pool, reusing);
        if (reusing) kept_total += (size_t) copy_from * (size_t) stride;
    };
    const auto copy_layer = [&](size_t idx, const uint8_t* ptr, int64_t stride, bool host) {
        const size_t offset = (size_t) copy_from * (size_t) stride;
        return kv[idx].k.visit(offset, kv[idx].k.size() - offset, [&](uint8_t* p, size_t n, size_t at) {
            if (host) return std::memcpy(p, ptr + at, n) != nullptr;
            core::map_copy_target(p, n);
            return core::device_copy(p, ptr + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    for (size_t i = 0; i < n_kv; ++i) prepare(i, kv_layer_cs_[i]);
    // KV layers are registered in pk_ first, in order (see session.cpp).
    const size_t workers = copy_workers(pk_.host_vmm(n_kv), positions - copy_from);
    if (!each_layer(n_kv, workers, [&](size_t i) { return copy_layer(i, kv_layers_[i], kv_layer_cs_[i], workers > 1); }))
        return {model::Status::Error, reusing ? "mistral5: reading the cells delta failed" : "mistral5: reading the cells failed"};
    if (n_kv > 0 && !idx_cells_) {
        if (reused_bytes) *reused_bytes = kept_total;
        return {};
    }
    const int64_t tail_cs = n_kv > 0 ? idx_cs_ : cs_;
    prepare(n_kv, tail_cs);
    if (!copy_layer(n_kv, n_kv > 0 ? idx_cells_ : cells_, tail_cs, false))
        return {model::Status::Error,
                std::string("mistral5: reading the ") + (n_kv > 0 ? "indexer cells" : "cells") + (reusing ? " delta failed" : " failed")};
    if (reused_bytes) *reused_bytes = kept_total;
    return {};
}

model::Result Session::save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                       core::ConversationSegmentPool* pool) {
    return save_cells_from(kv, positions, 0, pool, nullptr);
}

model::Result Session::save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                          core::ConversationKvReuse& reuse, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    if (stale_) return {model::Status::Error, "mistral5: the conversation has no state to save"};
    if (positions < 0 || positions > backed_ || positions > cells_valid_)
        return {model::Status::Error, "mistral5: positions that were never run"};
    // Refuse before clearing the restored identity: save_cells_from re-checks usability, but only after
    // keep_restored(0) below would have dropped the reuse opportunity on a failed save.
    if (positions > 0 && !pk_.usable()) return {model::Status::Error, "mistral5: the cell range is not backed"};
    const int64_t copy_from = reusable_prefix(positions, reuse);
    keep_restored(0);
    if (!copy_from) {
        if (&kv != &reuse.kv) reuse = {};
        else {
            reuse.captured_tokens = 0;
            reuse.unchanged_tokens = 0;
            reuse.stages.clear();
        }
        return save_cells_from(kv, positions, 0, nullptr, nullptr);
    }
    reuse.unchanged_tokens = copy_from;
    if (&kv != &reuse.kv) kv = std::move(reuse.kv);
    return save_cells_from(kv, positions, copy_from, nullptr, reused_bytes);
}

// Both image and streamed restores replace the cells behind the same host-VMM attention cache.
model::Result Session::begin_cell_restore(int64_t positions) {
    if (model::Result p = privatized(0, std::max<int64_t>(positions, 1)); !p.ok()) return p;
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    // ensured() may return early when positions <= backed_ without re-checking usability: a failed trim can
    // leave the ranges unmapped while backed_ still claims them. Refuse before invalidating anything.
    if (!pk_.usable() || positions > backed_) return {model::Status::Error, "mistral5: the cell range is not backed"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (m_.tp2()) {
        bool ok1 = false;
        m_.tp_worker().run([&] { ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        if (!ok1) return {model::Status::Error, "mistral5: the second card's stream failed"};
    }
    cells_valid_ = 0;
    keep_restored(0);
    if (!kv_layers_.empty() && !clear_tail_tags()) {
        stale_ = true;
        return {model::Status::Error, "mistral5: clearing the host-VMM KV VRAM cache tags failed"};
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    const size_t want_n = !kv_layers_.empty() ? kv_layers_.size() + (idx_cells_ ? 1 : 0) : 1;
    if (kv.size() != want_n) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    // The exact serializer shape: one entry per layer (the indexer's its own), no sub-parts, no pooled rows,
    // no draft provenance - a file that differs in any of these is another model's or another layout's, and
    // is refused before a byte is written.
    auto check_one = [&](size_t idx, int64_t stride) {
        return kv[idx].format == kCellFormat && kv[idx].cells == positions && kv[idx].head_dim == stride &&
               kv[idx].page_size == 1 && kv[idx].heads == 0 && kv[idx].pooled_rows == 0 && kv[idx].idx_dim == 0 &&
               kv[idx].held_from == -1 && kv[idx].k.size() == (size_t) positions * (size_t) stride &&
               kv[idx].v.size() == 0 && kv[idx].k_scale.size() == 0 && kv[idx].v_scale.size() == 0 &&
               kv[idx].pooled.size() == 0;
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (!check_one(i, kv_layer_cs_[i])) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
        if (idx_cells_ && !check_one(kv_layers_.size(), idx_cs_))
            return {model::Status::Error, "mistral5: a parked conversation has other indexer cells"};
    } else if (!check_one(0, cs_)) {
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    }
    if (model::Result r = begin_cell_restore(positions); !r.ok()) return r;
    const size_t workers = copy_workers(pk_.host_vmm(kv_layers_.size()), positions);
    auto load = [&](size_t idx, uint8_t* ptr, int64_t stride, bool host_rows) {
        return kv[idx].k.visit(0, (size_t) positions * (size_t) stride, [&](const uint8_t* p, size_t n, size_t at) {
            if (host_rows) return std::memcpy(ptr + at, p, n) != nullptr;
            if (core::device_copy(ptr + at, p, n, cudaMemcpyHostToDevice) != cudaSuccess) return false;
            if (!m_.tp2() || ptr != cells_) return true;
            bool ok1 = false;
            m_.tp_worker().run([&] { ok1 = core::device_copy(r1_.cells + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess; });
            return ok1;
        });
    };
    if (!kv_layers_.empty()) {
        if (!each_layer(kv_layers_.size(), workers,
                        [&](size_t i) { return load(i, kv_layers_[i], kv_layer_cs_[i], workers > 1); })) {
            stale_ = true;
            return {model::Status::Error, "mistral5: writing the cells back failed"};
        }
        if (idx_cells_ && !load(kv_layers_.size(), idx_cells_, idx_cs_, false)) {
            stale_ = true;
            return {model::Status::Error, "mistral5: writing the indexer cells back failed"};
        }
        cells_valid_ = positions;
        restored_image_ = reinterpret_cast<uintptr_t>(kv.data());
        restored_tokens_ = positions;
        return {};
    }
    if (!load(0, cells_, cs_, false)) return {model::Status::Error, "mistral5: writing the cells back failed"};
    cells_valid_ = positions;
    restored_image_ = reinterpret_cast<uintptr_t>(kv.data());
    restored_tokens_ = positions;
    return {};
}

// Read where they lie: the parked conversation's cell ranges, one buffer at a time, from the session's own
// memory. The same fields save_park_cells stamps, entry for entry, so the disk image is identical whichever
// route wrote it; the ranges belong to this session alone, so no other window's write makes them `shared`.
model::Result Session::cells_source(std::vector<core::ConversationKvSource>& kv, int64_t positions) {
    if (!streams_cells()) return {model::Status::NotImplemented, "mistral5: a tensor pair's cells are copied"};
    if (stale_ || positions < 0 || positions > cells_valid_ || positions > backed_ || !pk_.usable())
        return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    const int dev = m_.device();
    auto source_one = [&](uint8_t* ptr, int64_t stride) {
        core::ConversationKvSource s;
        s.format = kCellFormat;
        s.page_size = 1;
        s.cells = positions;
        s.head_dim = stride;
        s.parts[0].size = (uint64_t) positions * (uint64_t) stride;
        s.parts[0].read = [ptr, dev](uint64_t off, uint8_t* dst, uint64_t n) {
            // dst is the store's fresh write stage: map its pages before the first device write, as
            // save_park_cells does for its own destinations (integrated GPUs fault them in one by one).
            core::map_copy_target(dst, (size_t) n);
            int previous = 0;
            if (cudaGetDevice(&previous) != cudaSuccess) return false;
            if (cudaSetDevice(dev) != cudaSuccess) return false;
            const bool ok = core::device_copy(dst, ptr + off, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            const bool restored = cudaSetDevice(previous) == cudaSuccess;
            // The store's caller thread is entitled to find the device it left, even after a failed copy.
            return ok && restored;
        };
        kv.push_back(std::move(s));
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            source_one(kv_layers_[i], kv_layer_cs_[i]);
        if (idx_cells_) source_one(idx_cells_, idx_cs_);
    } else {
        source_one(cells_, cs_);
    }
    return {};
}

// Cells from a disk read that left them in its files: grow the destination exactly as the whole-image restore
// does, invalidate before the first write, and let the shared driver hold the sink contract (validated sizes,
// checked device, landing guard, completion barrier) before validity is published.
model::Result Session::restore_cells_read(const std::vector<core::ConversationKv>& shapes, core::ConversationKvRead& kv,
                                          int64_t positions) {
    if (!streams_cells()) return {model::Status::NotImplemented, "mistral5: a tensor pair's cells are copied"};
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    const size_t want_n = !kv_layers_.empty() ? kv_layers_.size() + (idx_cells_ ? 1 : 0) : 1;
    // The store's shapes: the description restore_cells checks, with empty buffers - payload sizes come from `kv`.
    if (shapes.size() != want_n) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    auto shape_ok = [&](const core::ConversationKv& sh, int64_t stride) {
        return sh.format == kCellFormat && sh.cells == positions && sh.head_dim == stride && sh.page_size == 1 &&
               sh.heads == 0 && sh.pooled_rows == 0 && sh.idx_dim == 0 && sh.held_from == -1 && sh.k.size() == 0 &&
               sh.v.size() == 0 && sh.k_scale.size() == 0 && sh.v_scale.size() == 0 && sh.pooled.size() == 0;
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (!shape_ok(shapes[i], kv_layer_cs_[i])) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
        if (idx_cells_ && !shape_ok(shapes[kv_layers_.size()], idx_cs_))
            return {model::Status::Error, "mistral5: a parked conversation has other indexer cells"};
    } else if (!shape_ok(shapes[0], cs_)) {
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    }
    if (model::Result r = begin_cell_restore(positions); !r.ok()) return r;
    std::vector<core::ConversationKvLayer> layers(want_n);
    auto dest_one = [&](core::ConversationKvLayer& l, uint8_t* ptr, int64_t stride) {
        l.parts[0] = {ptr, (uint64_t) positions * (uint64_t) stride, 0, 0, (int) m_.device()};
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            dest_one(layers[i], kv_layers_[i], kv_layer_cs_[i]);
        if (idx_cells_) dest_one(layers[kv_layers_.size()], idx_cells_, idx_cs_);
    } else {
        dest_one(layers[0], cells_, cs_);
    }
    std::string e;
    if (!core::conversation_kv_stream_restore(kv, layers, e)) {
        if (!kv_layers_.empty()) stale_ = true;
        return {model::Status::Error, "mistral5: " + e};
    }
    cells_valid_ = positions;
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    if (m_.tp2() || !kv_layers_.empty()) return false;
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || !src->kv_layers_.empty() ||
        positions < 0 || positions > m_.context() ||
        src->stale_ || positions > src->cells_valid_ || positions > src->backed_ ||
        cs_ == 0 || cs_ != src->cs_ || !cells_ || !src->cells_ || !pk_.usable() || !src->pk_.usable())
        return false;
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::NotImplemented, "mistral5: incompatible positional caches"};
    auto& src = static_cast<Session&>(from);
    const core::OnDevice on(m_.device());
    std::string err;
    core::CellCopyPlan plan;
    plan.add_stream(m_.device(), stream_);
    plan.add_stream(m_.device(), side_);
    plan.add_stream(m_.device(), src.stream_);
    plan.add_stream(m_.device(), src.side_);
    const size_t total_bytes = (size_t) positions * (size_t) cs_;
    if (positions > 0) plan.contiguous(cells_, src.cells_, total_bytes, m_.device(), stream_, src.stream_);
    if (!plan.valid(err) || !plan.drain(err)) {
        cells_valid_ = 0;
        keep_restored(0);
        return {model::Status::Error, "mistral5: " + err};
    }
    (void) m_.claim_idle_kv(this);
    const int64_t old_backed = backed_;
    const int64_t share_pos = core::pooled_kv_share_positions(
        positions, m_.mtp() != nullptr, src.win_pos_, src.win_rows_, src.mtp_next_);
    const auto share_error = [&]() -> model::Result {
        if (!src.pk_.usable()) {
            src.backed_ = std::min(src.backed_, src.pk_.backed());
            src.cells_valid_ = std::min(src.cells_valid_, src.backed_);
            src.stale_ = true;
        }
        stale_ = true;
        return {model::Status::Error, "mistral5: " + err};
    };
    // A live destination keeps its old pages until the new conversation's tail fits. The staged extension
    // contains aliases only. Dropping it on refusal leaves both conversations' original data in place.
    const bool staged = old_backed > 0;
    const uint64_t prefix = pk_.share_prefix_from(src.pk_, share_pos, m_.kv_pool(), err, staged);
    if (!err.empty()) return share_error();
    const int64_t need = std::max<int64_t>(positions, 1);
    if (staged) {
        bool refused = false;
        if (!privatize(prefix ? share_pos : 0, need, refused, err, true, true)) {
            pk_.trim(old_backed, m_.kv_pool());
            if (!pk_.usable()) return share_error();
            return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
        }
    }
    if (model::Result r = ensured(need); !r.ok()) {
        pk_.trim(old_backed, m_.kv_pool());
        if (!pk_.usable()) return {model::Status::Error, "mistral5: failed to drop staged KV pages"};
        return r;
    }
    if (staged && prefix) {
        (void) pk_.share_prefix_from(src.pk_, share_pos, m_.kv_pool(), err);
        if (!err.empty()) return share_error();
    }
    cells_valid_ = 0;
    keep_restored(0);
    uint64_t ptr_off = 0;
    const uint64_t shared = pk_.shared_prefix_for_ptr(src.pk_, cells_, src.cells_, ptr_off);
    const size_t skip = (size_t) std::min<uint64_t>(shared > ptr_off ? shared - ptr_off : 0, total_bytes);
    if (skip < total_bytes) {
        core::CellCopyPlan tail_plan;
        tail_plan.add_stream(m_.device(), stream_);
        tail_plan.add_stream(m_.device(), src.stream_);
        tail_plan.contiguous(cells_ + skip, src.cells_ + skip, total_bytes - skip, m_.device(), stream_, src.stream_);
        if (!tail_plan.copy(err)) {
            stale_ = true;
            return {model::Status::Error, "mistral5: " + err};
        }
    }
    cells_valid_ = positions;
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::mistral5
