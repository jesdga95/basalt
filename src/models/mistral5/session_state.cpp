// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pools (continuous.md): each
// card's cells (its caches of a position side by side in one range) backed as the conversation grows, its state (one
// fixed region) with its first position; and the conversation's running state and cells for checkpoints and swap
// preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/split_plan.hpp"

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

std::vector<CardCells> cell_layouts(const Mistral5Model& m) {
    std::vector<int> begin, end;
    for (int c = 0; c < m.cards(); ++c) {
        begin.push_back(m.block_begin(c));
        end.push_back(m.block_end(c));
    }
    return cards_cells_layout(m.geo(), m.kv_fmt(), m.mtp() != nullptr, begin, end);
}

// One card's byte span of `rows` positions between its cell rows (pitch cs_card) and the shared image (pitch cs_image).
template <bool ToHost>
bool copy_cells_span(const core::ConversationBuffer& buf, uint8_t* dev, int64_t rows, int64_t cs_card, int64_t cs_image,
                     const CardCellSpan& sp, cudaStream_t st) {
    if (sp.bytes == 0 || rows <= 0) return true;
    if (cs_image <= 0 || cs_card <= 0) return false;
    const size_t span_lo = (size_t) sp.image_offset;
    const size_t span_hi = span_lo + (size_t) sp.bytes;
    const size_t card_col = (size_t) sp.card_offset;
    const size_t pitch_img = (size_t) cs_image, pitch_card = (size_t) cs_card;
    bool ok = true;
    const size_t total = (size_t) rows * pitch_img;
    const auto issue = [&](const uint8_t* host, uint8_t* dev_at, size_t width, size_t height) -> bool {
        if (width == 0 || height == 0) return true;
        if constexpr (ToHost)
            return cudaMemcpy2DAsync(const_cast<uint8_t*>(host), pitch_img, dev_at, pitch_card, width, height, cudaMemcpyDeviceToHost,
                                     st) == cudaSuccess;
        else
            return cudaMemcpy2DAsync(dev_at, pitch_card, const_cast<uint8_t*>(host), pitch_img, width, height, cudaMemcpyHostToDevice,
                                     st) == cudaSuccess;
    };
    buf.visit(0, total, [&](const uint8_t* p, size_t n, size_t at) -> bool {
        if (!ok) return false;
        size_t off = at, left = n;
        size_t row = off / pitch_img, col = off % pitch_img;
        if (col != 0) {   // the rest of the chunk's first row
            const size_t take = std::min(left, pitch_img - col);
            const size_t lo = std::max(col, span_lo), hi = std::min(col + take, span_hi);
            if (hi > lo) {
                const uint8_t* host = p + (off - at) + (lo - col);
                uint8_t* dev_at = dev + row * pitch_card + card_col + (lo - span_lo);
                if (!issue(host, dev_at, hi - lo, 1)) ok = false;
            }
            off += take, left -= take;
            if (!ok) return false;
        }
        const size_t full_rows = left / pitch_img;
        if (full_rows > 0) {
            row = off / pitch_img;
            const uint8_t* host = p + (off - at) + span_lo;
            uint8_t* dev_at = dev + row * pitch_card + card_col;
            if (!issue(host, dev_at, (size_t) sp.bytes, full_rows)) ok = false;
            off += full_rows * pitch_img, left -= full_rows * pitch_img;
            if (!ok) return false;
        }
        if (left > 0) {   // the chunk's last partial row, at column 0
            row = off / pitch_img;
            const size_t lo = span_lo, hi = std::min(left, span_hi);
            if (hi > lo) {
                const uint8_t* host = p + (off - at) + lo;
                uint8_t* dev_at = dev + row * pitch_card + card_col + (lo - span_lo);
                if (!issue(host, dev_at, hi - lo, 1)) ok = false;
            }
        }
        return ok;
    });
    return ok;
}

bool finish_copies(bool to_host, cudaStream_t st) {
    if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    if (!to_host && core::any_integrated_device() && cudaStreamSynchronize(nullptr) != cudaSuccess) return false;
    return true;
}
}  // namespace

bool Session::ensure(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    for (int c = 0; c < m_.cards(); ++c) {
        core::SharedKvPool& pool = m_.kv_pool(c);
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = card_state(c).pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    const int64_t was = backed_;
    bool any_restore = false;
    for (int c = 0; c < m_.cards(); ++c) {
        CardSession& cs = card_state(c);
        core::SharedKvPool& pool = m_.kv_pool(c);
        const core::OnDevice on(m_.card_device(c));
        const cudaStream_t st = stream_of(c);
        const bool restore_before = any_restore;
        const auto rollback = [&]() {
            for (int j = 0; j < c; ++j) {
                const core::OnDevice on_j(m_.card_device(j));
                card_state(j).pk_.trim(was, m_.kv_pool(j));
            }
        };
        // the card short of room: the tier's grown slots close, then copies-only tiers lend part or all of their copies;
        // when expert homes keep nothing lendable, KV growth eats into the soft prompt reserve down to free_floor() rather
        // than refusing the conversation (what the cells leave, the tier takes back via take_back).
        core::ExpertTier* const tier = m_.tier(c);
        const bool has_homes = tier->main_card_homes() > 0;
        KvEnsureState kst;
        const auto abort = [&]() -> bool {
            bool ok = true;
            if (kst.needs_restore() || restore_before) {
                if (!take_back(err)) ok = false;
            }
            rollback();
            return ok;
        };
        for (;;) {
            bool short_pool = false;
            std::string e;
            const uint64_t prompt_room = m_.prompt_room(c);   // read again each attempt: ending the prompt frees its buffers
            const uint64_t keep_free = kv_ensure_keep_free(tier->free_floor(), prompt_room, kst);
            if (cs.pk_.back(positions, pool, st, short_pool, e, keep_free)) break;
            bool pool_short = false;
            {
                const std::lock_guard<std::mutex> lk(pool.mu);
                pool_short = cs.pk_.growth(positions) > pool.pool.free();
            }
            if (pool_short || !cs.pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
                if (!abort()) return false;
                refused = pool_short;
                err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
                return false;
            }
            const KvEnsureStep step = kv_ensure_next_step(kst, tier->frozen(), has_homes, tier->partial_lend(), prompt_room);
            if (step == KvEnsureStep::DropPromptRoom) {
                kst.keep_prompt = false;
                continue;
            }
            if (step == KvEnsureStep::Refuse) {
                if (!abort()) return false;
                refused = true;
                size_t fr = 0, tot = 0;
                if (core::gpu_mem_info(&fr, &tot) != cudaSuccess) (void) cudaGetLastError();
                err = "the caches cannot grow to " + std::to_string(positions) + " positions (" +
                      std::to_string(cs.pk_.growth(positions) >> 20) + " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                      "; a smaller --max-context leaves more for the expert tier";
                return false;
            }
            if (!prompt_end(err) || cudaStreamSynchronize(st) != cudaSuccess) {
                (void) abort();
                return false;
            }
            if (step == KvEnsureStep::Shrink) {
                tier->shrink();
                kst.shrunk = true;
                kst.attempt = 1;
                any_restore = true;
            } else if (step == KvEnsureStep::PartialLend && tier->partial_lend() &&
                       tier->lend(cs.pk_.growth(positions) + (kst.keep_prompt ? prompt_room : 0))) {
                kst.lent = true;
                kst.attempt = 2;
                any_restore = true;
            } else {
                std::string r;
                if (kst.lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
                tier->lend_all();
                kst.lent = true;
                kst.attempt = 3;
                any_restore = true;
            }
            tier->settle();   // the slots given up are unmapped once their experts' copies landed
            if (!m_.experts(c)->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
                (void) abort();
                return false;
            }
        }
    }
    backed_ = positions;
    return !any_restore || take_back(err);
}

// The tier's copies back where the card has room for them (they refill), its tables rebuilt.
bool Session::take_back(std::string& err) {
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        core::ExpertTier* const tier = m_.tier(c);
        std::string r;
        bool no_room = false;
        if (!tier->reclaim(r, true, &no_room)) {
            if (!no_room) basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", r.c_str());
        }
        tier->grow();
        const cudaStream_t st = stream_of(c);
        if (!m_.experts(c)->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    }
    return true;
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

uint64_t Session::kv_room_wanted(int64_t positions) {
    if (any_prompt_began()) return 0;
    uint64_t want = 0;
    for (int c = 0; c < m_.cards(); ++c) {
        core::ExpertTier* const t = m_.tier(c);
        if (!t) continue;
        const core::OnDevice on(m_.card_device(c));
        size_t free_b = 0, total_b = 0;
        if (core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        const uint64_t grow = positions > backed_ ? card_state(c).pk_.growth(positions) : 0;
        const uint64_t after = free_b > grow ? free_b - grow : 0;
        if (const uint64_t closed = t->closed_wanted(after); closed > 0) {
            want += closed;
            continue;
        }
        if (!t->frozen() && grow > 0 && free_b < t->free_floor() + grow) want += t->free_floor() + grow - free_b;
    }
    return want;
}

void Session::kv_trim(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    if (positions >= backed_) return;
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        cudaStreamSynchronize(stream_of(c));
        card_state(c).pk_.trim(positions, m_.kv_pool(c));
    }
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
}

void Session::kv_room_take() {
    if (any_prompt_began()) return;
    bool closed = false;
    for (int c = 0; c < m_.cards(); ++c) {
        core::ExpertTier* const t = m_.tier(c);
        closed = closed || (t && t->closed_wanted(0) > 0);
    }
    if (!closed) return;
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        cudaDeviceSynchronize();
    }
    std::string e;
    if (!take_back(e)) basalt::log::warn("basalt mistral5", "VRAM expert tier stays closed: %s", e.c_str());
}

std::string Session::kv_pool_line() const {
    char line[200];
    uint64_t free = 0, budget = 0, backing = 0;
    for (int c = 0; c < m_.cards(); ++c) {
        const core::KvPool& p = m_.kv_pool(c).pool;
        free += p.free();
        budget += p.budget();
        backing += card_state(c).pk_.backing();
    }
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) free / 1048576.0,
                  (double) budget / 1048576.0, (double) backing / 1048576.0);
    return line;
}

// The cells and the state live on each card (a layer's caches and recurrent state on its card), so the INFO cards= line
// and basalt_gpu_memory_part_bytes{part="kv"} carry what each slot maps: an idle slot's cached conversation too, which
// basalt_kv_cache_used_tokens leaves out.
std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c) out.push_back({m_.card_device(c), card_state(c).pk_.backing()});
    return out;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes(); held > 0) out.push_back({m_.card_device(c), held});
    return out;
}

// The running state: each card's DeltaProduct layers' kept states and convolution histories, and the MTP block's last
// final state on card 0. It is the state at the conversation's settled position: a save first moves the kept state on by
// the last window's kept rows.
size_t Session::running_bytes() const {
    size_t n = 0;
    for (int c = 0; c < m_.cards(); ++c) {
        const CardSession& cs = card_state(c);
        const size_t conv = (size_t) cs.gdp_n_ * (size_t) std::max(g_.gdp.conv - 1, 0) * (size_t) g_.gdp.conv_cols() * 4;
        n += cs.gs_floats_ * 4 + conv;
    }
    return n + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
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
    st.peer_regions.clear();
    st.further.clear();
    for (int c = 0; c < m_.cards(); ++c) {
        const CardSession& cs = card_state(c);
        const size_t gs_bytes = cs.gs_floats_ * 4;
        const size_t conv = (size_t) cs.gdp_n_ * (size_t) std::max(g_.gdp.conv - 1, 0) * (size_t) g_.gdp.conv_cols() * 4;
        if (c == 0) {
            st.regions.push_back({cs.gs_, gs_bytes});
            st.regions.push_back({cs.gconv_, conv});
            if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
        } else if (gs_bytes || conv) {
            std::vector<core::DeviceRegion> regions;
            regions.push_back({cs.gs_, gs_bytes});
            regions.push_back({cs.gconv_, conv});
            if (c == 1) {
                st.peer_regions = std::move(regions);
                st.peer_stream = stream_of(c);
                st.peer_device = m_.card_device(c);
            } else {
                core::RunningState::LaterCard later;
                later.regions = std::move(regions);
                later.stream = stream_of(c);
                later.device = m_.card_device(c);
                st.further.push_back(std::move(later));
            }
        }
    }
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
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        if (cudaStreamSynchronize(stream_of(c)) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    }
    kv.clear();
    core::ConversationKv k;
    k.format = kCellFormat;
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    k.k.resize_for_overwrite((size_t) positions * (size_t) cs_);
    const std::vector<CardCells> layouts = cell_layouts(m_);
    bool ok = true;
    for (int c = 0; c < m_.cards() && ok; ++c) {
        const CardSession& cs = card_state(c);
        const core::OnDevice on(m_.card_device(c));
        for (const CardCellSpan& sp : card_cell_spans(layouts, c)) {
            if (sp.bytes == 0) continue;
            if (!cs.cells_ || !copy_cells_span<true>(k.k, cs.cells_, positions, cs.cs_card_, cs_, sp, stream_of(c))) {
                ok = false;
                break;
            }
        }
        if (ok && !finish_copies(true, stream_of(c))) ok = false;
    }
    if (!ok) return {model::Status::Error, "mistral5: reading the cells back failed"};
    kv.push_back(std::move(k));
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (kv.size() != 1 || kv[0].format != kCellFormat || kv[0].cells != positions || kv[0].head_dim != cs_ ||
        kv[0].k.size() < (size_t) positions * (size_t) cs_)
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        if (cudaStreamSynchronize(stream_of(c)) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    }
    const std::vector<CardCells> layouts = cell_layouts(m_);
    bool ok = true;
    for (int c = 0; c < m_.cards() && ok; ++c) {
        const CardSession& cs = card_state(c);
        const core::OnDevice on(m_.card_device(c));
        for (const CardCellSpan& sp : card_cell_spans(layouts, c)) {
            if (sp.bytes == 0) continue;
            if (!cs.cells_ || !copy_cells_span<false>(kv[0].k, cs.cells_, positions, cs.cs_card_, cs_, sp, stream_of(c))) {
                ok = false;
                break;
            }
        }
        if (ok && !finish_copies(false, stream_of(c))) ok = false;
    }
    if (!ok) return {model::Status::Error, "mistral5: writing the cells back failed"};
    return {};
}

}  // namespace basalt::models::mistral5
