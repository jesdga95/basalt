// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pools (continuous.md): each
// card's cells (its caches of a position side by side in one range) backed as the conversation grows, its state (one
// fixed region) with its first position; and the conversation's running state and cells for checkpoints and swap
// preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/kv_ensure.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/residency.hpp"
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/session_state_rules.hpp"
#include "models/mistral5/split_plan.hpp"
#include "models/mistral5/split_run.hpp"
#include "models/mistral5/tier_reclaim.hpp"
#include "models/mistral5/tp_experts.hpp"
#include "models/mistral5/tp_worker.hpp"

#include "basalt/core/cell_copy.hpp"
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
    if (m_.tp2()) return ensure_tp2(positions, refused, err);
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
            const uint64_t keep_free = kv_ensure_keep_free(tier->free_floor(), prompt_room, kst, m_.experts(c)->copy_bytes());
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
            // Return the optional decode allocation before disturbing the tier or the prompt reserve.
            if (m_.experts(c)->copy_bytes()) {
                if (!m_.experts(c)->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
                continue;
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
        if (!reclaim_tier_or_warn(
                [&](std::string& e, bool& no_room) { return tier->reclaim(e, true, &no_room); },
                [&](const std::string& e) {
                    basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", e.c_str());
                },
                err))
            return false;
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
        const uint64_t grow0 = positions > backed_
                                   ? net_grow(card_state(0).pk_.growth(positions), m_.kv_pool(0).reservoir.free_bytes())
                                   : 0;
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
        free_b += m_.experts(c)->copy_bytes();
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
    if (m_.tp2()) {
        kv_trim_tp2(positions);
        return;
    }
    positions = std::max<int64_t>(positions, 0);
    cells_valid_ = std::min(cells_valid_, positions);
    if (m_.vram_loan()) {
        if (positions == 0) stale_ = false;
        return;   // keep the backing promised to this slot for the duration of the loan
    }
    if (positions >= backed_) return;
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.card_device(c));
        cudaStreamSynchronize(stream_of(c));
        card_state(c).pk_.trim(positions, m_.kv_pool(c));
    }
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
}

bool Session::evict_graphs(int64_t keep_keys) {
    // Per-card split caches are cleared only after every card's main and
    // MoE-fork streams drain (all-card, head and transport work); a failed
    // drain leaves every split cache untouched.
    if (m_.split()) {
        if (const SplitShared* sp = m_.split_shared(); sp && !sp->sync_all()) return false;
    }
    bool removed = false;
    std::vector<int> affected;   // devices that lost graphs (deduped: --diag-gpu-same maps every card to device 0)
    const auto note_device = [&](int dev) {
        if (std::find(affected.begin(), affected.end(), dev) == affected.end()) affected.push_back(dev);
    };
    // Decode caches keep the current `{keys}` bucket; serial-batch buckets are
    // ordered segment-key lists, which a single `keep_keys` cannot retain, so
    // a kept-key eviction drops every serial-batch set.
    const auto evict_split = [&](std::vector<std::unique_ptr<SplitGraphCache>>& caches, bool decode) {
        for (size_t c = 0; c < caches.size(); ++c) {
            SplitGraphCache* const cache = caches[c].get();
            if (!cache) continue;
            bool dropped = false;
            if (keep_keys < 0) {
                dropped = cache->size() > 0;
                cache->clear();
            } else if (decode) {
                dropped = cache->evict_bucket({keep_keys}) > 0;
            } else {
                dropped = cache->size() > 0;
                cache->clear();
            }
            if (dropped) {
                removed = true;
                note_device(m_.card_device((int) c));
            }
        }
    };
    evict_split(split_decode_graphs_, true);
    evict_split(split_serial_batch_graphs_, false);
    const bool single_removed = [&] {
        if (keep_keys < 0) {
            const bool any = !graphs_.empty() || !ds_.graphs.empty();
            graphs_.clear();
            ds_.graphs.clear();
            nocapture_.clear();
            return any;
        }
        bool any = false;
        for (auto it = graphs_.begin(); it != graphs_.end();) {
            if (single_window_graph_keys(it->first) != keep_keys) {
                it = graphs_.erase(it);
                any = true;
            } else {
                ++it;
            }
        }
        for (auto it = ds_.graphs.begin(); it != ds_.graphs.end();) {
            if (draft_graph_keys(it->first) != keep_keys) {
                it = ds_.graphs.erase(it);
                any = true;
            } else {
                ++it;
            }
        }
        if (any) nocapture_.clear();
        return any;
    }();
    if (single_removed) {
        removed = true;
        note_device(m_.device());
    }
    for (int dev : affected) {
        const core::OnDevice on(dev);
        (void) cudaDeviceGraphMemTrim(dev);
    }
    return removed;
}

void Session::kv_room_take() {
    if (any_prompt_began()) return;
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
    if (m_.tp2()) {
        const core::KvPool& p0 = m_.kv_pool(0).pool;
        const core::KvPool& p1 = m_.kv_pool(1).pool;
        std::snprintf(line, sizeof line, "KV pool %.0f/%.0f of %.0f/%.0f MiB free, this slot backs %.0f/%.0f MiB",
                      (double) p0.free() / 1048576.0, (double) p1.free() / 1048576.0,
                      (double) p0.budget() / 1048576.0, (double) p1.budget() / 1048576.0,
                      (double) card_state(0).pk_.backing() / 1048576.0, (double) r1_.pk.backing() / 1048576.0);
        return line;
    }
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

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (card_state(0).pk_.empty()) return -1;
    if (positions > m_.context()) return 0;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    if (m_.tp2()) {
        const int first = card_state(0).pk_.fits_after(positions, m_.kv_pool(0), other->card_state(0).pk_);
        if (first == 0) return 0;
        if (r1_.pk.empty()) return -1;
        return kv_pair_fits_after(first, r1_.pk.fits_after(positions, m_.kv_pool(1), other->r1_.pk));
    }
    // Every card's pool has to fit the backing after the freed slot's cells return to it (the cards' states and pools
    // are per card with --gpu-mode split; one card with a peer or a single run).
    std::vector<core::KvCardNeed> cards;
    cards.reserve((size_t) m_.cards());
    for (int c = 0; c < m_.cards(); ++c) {
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const core::PooledKv& pk = card_state(c).pk_;
        const std::lock_guard<std::mutex> lk(shared.mu);
        cards.push_back({positions > pk.backed() ? (uint64_t) pk.growth(positions) : 0, shared.pool.free(),
                         other->card_state(c).pk_.pool_held()});
    }
    return core::kv_pool_fits_after(cards.data(), cards.size());
}

// The cells and the state live on each card (a layer's caches and recurrent state on its card), so the INFO cards= line
// and basalt_gpu_memory_part_bytes{part="kv"} carry what each slot maps: an idle slot's cached conversation too, which
// basalt_kv_cache_used_tokens leaves out.
std::vector<Session::CardKv> Session::kv_by_card() const {
    if (m_.tp2()) return {{m_.device(0), card_state(0).pk_.backing()}, {m_.device(1), r1_.pk.backing()}};
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c) out.push_back({m_.card_device(c), card_state(c).pk_.backing()});
    return out;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    if (m_.tp2()) {
        std::vector<CardKv> out;
        if (const uint64_t h0 = m_.kv_pool(0).reservoir.free_bytes(); h0 > 0) out.push_back({m_.device(0), h0});
        if (const uint64_t h1 = m_.kv_pool(1).reservoir.free_bytes(); h1 > 0) out.push_back({m_.device(1), h1});
        return out;
    }
    std::vector<CardKv> out;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes(); held > 0) out.push_back({m_.card_device(c), held});
    return out;
}

// The running state: each card's DeltaProduct layers' kept states and convolution histories, and the MTP block's last
// final state on card 0. It is the state at the conversation's settled position: a save first moves the kept state on by
// the last window's kept rows.
size_t Session::running_bytes() const {
    if (m_.tp2()) {
        const CardSession& cs = card_state(0);
        const size_t conv = (size_t) g_.gdp_layers() * (size_t) std::max(g_.gdp.conv - 1, 0) * (size_t) g_.gdp.conv_cols() * 4;
        const size_t one = cs.gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
        return 4 + 2 * one;   // a tensor pair: its 4-byte head, then each card's half of the heads
    }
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
    clear_running_state(st);
    running_view(st);
    return {};
}

// The caller has settled the window or completed a whole prompt pass on this stream.
void Session::running_view(core::RunningState& st) const {
    if (m_.tp2()) {
        const CardSession& cs = card_state(0);
        const size_t conv = (size_t) g_.gdp_layers() * (size_t) std::max(g_.gdp.conv - 1, 0) * (size_t) g_.gdp.conv_cols() * 4;
        st.regions.push_back({cs.gs_, cs.gs_floats_ * 4});
        st.regions.push_back({cs.gconv_, conv});
        if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
        st.stream = stream_;
        st.head = {'T', 'P', '2', 1};
        st.peer_regions.push_back({r1_.gs, cs.gs_floats_ * 4});
        st.peer_regions.push_back({r1_.gconv, conv});
        if (m_.mtp()) st.peer_regions.push_back({r1_.h_last, (size_t) g_.n_embd * 4});
        st.peer_stream = r1_.stream;
        st.peer_device = m_.device(1);
        return;
    }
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
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    if (pos > cells_valid_) return {model::Status::Error, "mistral5: restored checkpoint past valid cells"};
    if (m_.tp2() && (!head || head[0] != 'T' || head[1] != 'P' || head[2] != '2' || head[3] != 1))
        return {model::Status::Error, "mistral5: the checkpoint is not a tensor pair's running state"};
    cells_valid_ = pos;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    head_full_ = true;
    stale_ = false;
    return {};
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

std::vector<size_t> Session::park_prefault_sizes(int64_t positions) const {
    // The prompt may not have backed these positions yet. Its cells form one contiguous range.
    std::vector<size_t> sizes;
    if (positions > 0 && positions <= m_.context())
        core::ConversationBuffer::append_prefault_sizes(sizes, cells_bytes(positions));
    return sizes;
}

model::Result Session::save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                       core::ConversationSegmentPool* pool) {
    switch (check_park_cells(stale_, positions, backed_, cells_valid_)) {
        case ParkCellsCheck::Ok: break;
        case ParkCellsCheck::Stale: return stale();
        case ParkCellsCheck::NeverRun: return {model::Status::Error, "mistral5: positions that were never run"};
        case ParkCellsCheck::PastValidCells: return {model::Status::Error, "mistral5: positions past valid cells"};
    }
    if (m_.tp2()) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
        bool ok1 = false;
        m_.tp_worker().run([&] { ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        if (!ok1) return {model::Status::Error, "mistral5: the second card's stream failed"};
        kv.clear();
        core::ConversationKv k;
        k.format = kCellFormat;
        k.page_size = 1;
        k.cells = positions;
        k.head_dim = cs_;
        k.k.resize_for_overwrite(cells_bytes(positions), pool);
        const uint8_t* cells0 = card_state(0).cells_;
        if (!cells0 || !k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::device_copy(p, cells0 + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            }))
            return {model::Status::Error, "mistral5: reading the cells back failed"};
        kv.push_back(std::move(k));
        return {};
    }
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
    k.k.resize_for_overwrite(cells_bytes(positions), pool);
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
    cells_valid_ = 0;
    if (m_.tp2()) {
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
        bool ok1 = false;
        m_.tp_worker().run([&] { ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        if (!ok1) return {model::Status::Error, "mistral5: the second card's stream failed"};
        uint8_t* cells0 = card_state(0).cells_;
        if (!cells0 || !kv[0].k.visit(0, (size_t) positions * (size_t) cs_, [&](const uint8_t* p, size_t n, size_t at) {
                if (core::device_copy(cells0 + at, p, n, cudaMemcpyHostToDevice) != cudaSuccess) return false;
                bool ok_1 = false;
                m_.tp_worker().run([&] {
                    ok_1 = core::device_copy(r1_.cells + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
                });
                return ok_1;
            }))
            return {model::Status::Error, "mistral5: writing the cells back failed"};
    } else {
        for (int c = 0; c < m_.cards(); ++c) {
            const core::OnDevice on(m_.card_device(c));
            if (cudaStreamSynchronize(stream_of(c)) != cudaSuccess)
                return {model::Status::Error, "mistral5: the session stream failed"};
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
    }
    cells_valid_ = positions;
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    if (m_.tp2()) return false;
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || positions < 0 || positions > m_.context() ||
        src->stale_ || positions > src->cells_valid_ || positions > src->backed_ ||
        cs_ == 0 || cs_ != src->cs_)
        return false;
    const std::vector<CardCells> layouts = cell_layouts(m_);
    for (int c = 0; c < m_.cards(); ++c) {
        if (card_cell_spans(layouts, c).empty()) continue;
        const CardSession& dst = card_state(c);
        const CardSession& s = src->card_state(c);
        if (!dst.cells_ || !s.cells_ || !dst.pk_.usable() || !s.pk_.usable()) return false;
    }
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::NotImplemented, "mistral5: incompatible positional caches"};
    const auto& src = static_cast<const Session&>(from);
    const std::vector<CardCells> layouts = cell_layouts(m_);
    std::string err;
    core::CellCopyPlan plan;
    const auto add_streams = [&](const Session& s, int card) {
        const int device = m_.card_device(card);
        plan.add_stream(device, s.stream_of(card));
        if (card == 0) plan.add_stream(device, s.side_);
        const SplitShared* const split = s.m_.split() ? s.m_.split_shared() : nullptr;
        if (split && card >= 0 && card < (int) split->cards.size())
            plan.add_stream(device, split->card(card).side);
    };
    for (int c = 0; c < m_.cards(); ++c) {
        const CardSession& dst = card_state(c);
        const CardSession& s = src.card_state(c);
        const int device = m_.card_device(c);
        add_streams(*this, c);
        add_streams(src, c);
        if (positions == 0) continue;
        for (const CardCellSpan& sp : card_cell_spans(layouts, c)) {
            if (sp.bytes == 0) continue;
            plan.rows(dst.cells_ + sp.card_offset, s.cells_ + sp.card_offset, (size_t) sp.bytes, positions,
                      dst.cs_card_, s.cs_card_, device, stream_of(c), src.stream_of(c));
        }
    }
    if (!plan.valid(err) || !plan.drain(err)) {
        cells_valid_ = 0;
        return {model::Status::Error, "mistral5: " + err};
    }
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    cells_valid_ = 0;
    if (!plan.copy(err)) {
        stale_ = true;
        return {model::Status::Error, "mistral5: " + err};
    }
    cells_valid_ = positions;
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::mistral5
