// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    core::SharedKvPool& pool = m_.kv_pool();
    {
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // the card short of room: the tier's grown slots close, then copies-only tiers lend part or all of their copies;
    // when expert homes keep nothing lendable, KV growth eats into the soft prompt reserve down to free_floor() rather
    // than refusing the conversation (what the cells leave, the tier takes back via restore_tier).
    core::ExpertTier* const tier = m_.tier();
    const bool has_homes = tier->main_card_homes() > 0;
    KvEnsureState st;
    bool graphs_evicted = false;
    for (;;) {
        bool short_pool = false;
        std::string e;
        const uint64_t prompt_room = m_.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        const uint64_t keep_free = kv_ensure_keep_free(tier->free_floor(), prompt_room, st);
        if (pk_.back(positions, pool, stream_, short_pool, e, keep_free)) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            if (st.needs_restore() && !prompt_->restore_tier(stream_, err)) return false;
            refused = pool_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        // Reclaim VRAM held by cached CUDA graphs before lending any resident experts.
        const bool has_batch_graphs = m_.batch().shared.graphs.size() > 0;
        if (!graphs_evicted && (!graphs_.empty() || !ds_.graphs.empty() || has_batch_graphs)) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess) {
                err = "the session stream failed";
                return false;
            }
            evict_graphs();
            graphs_evicted = true;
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
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
                  " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (step == KvEnsureStep::Shrink) {
            tier->shrink();
            st.shrunk = true;
            st.attempt = 1;
        } else if (step == KvEnsureStep::PartialLend && tier->lend(pk_.growth(positions) + (st.keep_prompt ? prompt_room : 0))) {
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
    backed_ = positions;
    return !st.needs_restore() || prompt_->restore_tier(stream_, err);
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

uint64_t Session::kv_room_wanted(int64_t positions) {
    if (prompt_->began()) return 0;
    core::ExpertTier* const t = m_.tier();
    if (!t) return 0;
    const core::OnDevice on(m_.device());
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint64_t grow = positions > backed_ ? pk_.growth(positions) : 0;
    const uint64_t after = free_b > grow ? free_b - grow : 0;
    if (const uint64_t closed = t->closed_wanted(after); closed > 0) return closed;
    if (!t->frozen() && grow > 0 && free_b < t->free_floor() + grow) return t->free_floor() + grow - free_b;
    return 0;
}

void Session::kv_trim(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    kv_trimmed_ = true;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
}

bool Session::evict_graphs(int64_t keep_keys) {
    bool removed = false;
    if (keep_keys < 0) {
        const bool has_batch = m_.batch().shared.graphs.size() > 0;
        removed = !graphs_.empty() || !ds_.graphs.empty() || has_batch;
        graphs_.clear();
        ds_.graphs.clear();
        nocapture_.clear();
        if (has_batch) m_.batch().shared.graphs.clear();
    } else {
        for (auto it = graphs_.begin(); it != graphs_.end();) {
            if ((int64_t) (it->first >> 16) != keep_keys) {
                it = graphs_.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        for (auto it = ds_.graphs.begin(); it != ds_.graphs.end();) {
            if ((int64_t) (it->first >> 8) != keep_keys) {
                it = ds_.graphs.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        if (removed) nocapture_.clear();
    }
    if (removed) (void) cudaDeviceGraphMemTrim(m_.device());
    return removed;
}

void Session::kv_room_take() {
    const bool trimmed = kv_trimmed_;
    kv_trimmed_ = false;
    if (prompt_->began()) return;
    core::ExpertTier* const t = m_.tier();
    if (!t || !m_.experts() || t->closed_wanted(0) == 0) return;
    const core::OnDevice on(m_.device());
    cudaDeviceSynchronize();
    std::string e;
    if (!prompt_->restore_tier(stream_, e)) {
        basalt::log::warn("basalt mistral5", "VRAM expert tier stays closed: %s", e.c_str());
        return;
    }
    // After KV actually shrank, drop cached CUDA graphs if experts are still lent and retry only when VRAM grew.
    const bool has_batch_graphs = m_.batch().shared.graphs.size() > 0;
    if (trimmed && t->closed_wanted(0) > 0 && (!graphs_.empty() || !ds_.graphs.empty() || has_batch_graphs)) {
        size_t free_before = 0, total_b = 0;
        const bool have_before = core::gpu_mem_info(&free_before, &total_b) == cudaSuccess;
        if (!have_before) (void) cudaGetLastError();
        if (evict_graphs()) {
            cudaDeviceSynchronize();
            size_t free_after = 0;
            const bool grew = !have_before || (core::gpu_mem_info(&free_after, &total_b) == cudaSuccess && free_after > free_before);
            if (grew && !prompt_->restore_tier(stream_, e))
                basalt::log::warn("basalt mistral5", "VRAM expert tier stays closed after graph eviction: %s", e.c_str());
        }
    }
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    return line;
}

// The cells and the state are all on the main card (a second card holds experts only), so the INFO cards= line and
// basalt_gpu_memory_part_bytes{part="kv"} carry what the slot maps: an idle slot's cached conversation too, which
// basalt_kv_cache_used_tokens leaves out.
std::vector<Session::CardKv> Session::kv_by_card() const { return {{m_.device(), pk_.backing()}}; }

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    return gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    stale_ = false;
    return {};
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    core::ConversationKv k;
    k.format = kCellFormat;
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    k.k.resize_for_overwrite((size_t) positions * (size_t) cs_);
    if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
            return core::device_copy(p, cells_ + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        }))
        return {model::Status::Error, "mistral5: reading the cells back failed"};
    kv.push_back(std::move(k));
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (kv.size() != 1 || kv[0].format != kCellFormat || kv[0].cells != positions || kv[0].head_dim != cs_ ||
        kv[0].k.size() < (size_t) positions * (size_t) cs_)
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!kv[0].k.visit(0, (size_t) positions * (size_t) cs_, [&](const uint8_t* p, size_t n, size_t at) {
            return core::device_copy(cells_ + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        }))
        return {model::Status::Error, "mistral5: writing the cells back failed"};
    return {};
}

}  // namespace basalt::models::mistral5
