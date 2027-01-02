// src/models/gemma4/session_state.cpp - a Gemma 4 session's state out of the forward: the rings' checkpoints, the full
// layers' cells, the KV pool's growth and trim, and the expert counts.
#include "models/gemma4/session_internal.hpp"
#include "basalt/core/mongrelkv_upload.hpp"

namespace basalt::models::gemma4 {

size_t Session::running_bytes() const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (g_.swa[(size_t) l]) {
            const SegKv c = (size_t) l < caches_.size() ? caches_[(size_t) l] : SegKv{};
            if (c.cs != 0) return (size_t) g_.shape(l).window * (size_t) c.cs;   // every ring in one range (running_state)
            n += 2 * (size_t) g_.shape(l).window * cell_bytes(l);
        }
    return n;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0 || pos > m_.context() || (save && pos > cells_valid_))
        return {model::Status::Error, "gemma4: checkpoint past valid cells"};
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kChunk)
        return {model::Status::Error, "gemma4: the rings have moved on more than " + std::to_string(kChunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "gemma4: a checkpoint past the session's position"};
    bool rings_done = false;
    for (int l = 0; l < g_.n_layers; ++l)
        if (g_.swa[(size_t) l]) {
            // cells pos - window .. pos - 1 in ring order: a run to the ring's end, then its start (two pieces at every
            // position; the second is empty when the run does not wrap). Before the window fills, the cells of the
            // negative positions are ones a later row writes before it reads them. Rings side by side in one range (the
            // KV pool): the same two runs hold every window layer's cells.
            const SegKv& c = caches_[(size_t) l];
            if (c.cs != 0) {
                if (rings_done) continue;
                rings_done = true;
                uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
                if (pos < g_.shape(l).window) {   // (the ring maps only the positions held: cells 0 .. pos - 1)
                    st.regions.push_back({base, (size_t) pos * c.cs});
                    continue;
                }
                const int64_t w = g_.shape(l).window, first = ((pos - w) % c.cap + c.cap) % c.cap;
                const int64_t run = std::min(w, c.cap - first);
                st.regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
                st.regions.push_back({base, (size_t) (w - run) * c.cs});
                continue;
            }
            const int64_t w = g_.shape(l).window, first = ((pos - w) % c.cap + c.cap) % c.cap;
            const int64_t run = std::min(w, c.cap - first);
            const size_t cb = cell_bytes(l);
            for (void* base : {c.k, c.v}) {
                st.regions.push_back({(uint8_t*) base + (size_t) first * cb, (size_t) run * cb});
                st.regions.push_back({base, (size_t) (w - run) * cb});
            }
        }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0 || pos > cells_valid_) return {model::Status::Error, "gemma4: restored checkpoint past valid cells"};
    cells_valid_ = pos;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    win_rows_ = 0;
    ds_.pending = 0;
    stale_ = false;
    return {};
}

bool Session::cells_plan(const Session& from, int64_t positions, core::CellCopyPlan& plan) const {
    if (&from == this || &from.m_ != &m_ || positions < 0 || positions > m_.context() ||
        positions > from.cells_valid_ || caches_.size() != from.caches_.size() || !pooled_.usable() || !from.pooled_.usable() ||
        (!from.pooled_.empty() && positions > from.pooled_.backed())) return false;
    plan.add_stream(m_.device(), stream_);
    plan.add_stream(m_.device(), from.stream_);
    for (int l = 0; l < g_.n_layers; ++l) {
        const SegKv& a = caches_[(size_t) l];
        const SegKv& b = from.caches_[(size_t) l];
        if (a.cap != b.cap || a.cs != b.cs || a.vcs != b.vcs) return false;
        if (g_.swa[(size_t) l]) continue;   // window cells are restored from the checkpoint's rings
        if (positions > a.cap) return false;
        plan.rows(a.k, b.k, cell_bytes(l), positions, a.cs, b.cs, m_.device(), stream_, from.stream_);
        if (!g_.shape(l).one)
            plan.rows(a.v, b.v, cell_bytes(l), positions, a.vcs, b.vcs, m_.device(), stream_, from.stream_);
    }
    std::string err;
    return plan.valid(err);
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* src = dynamic_cast<const Session*>(&from);
    core::CellCopyPlan plan;
    return src != nullptr && cells_plan(*src, positions, plan);
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    const auto* src = dynamic_cast<const Session*>(&from);
    core::CellCopyPlan plan;
    if (src == nullptr || !cells_plan(*src, positions, plan))
        return {model::Status::NotImplemented, "gemma4: incompatible positional caches"};
    std::string err;
    if (!plan.drain(err)) {
        cells_valid_ = 0;
        return {model::Status::Error, "gemma4: " + err};
    }
    const core::OnDevice on(m_.device());
    if (model::Result r = kv_back(positions); !r.ok()) return r;
    cells_valid_ = 0;
    if (!plan.copy(err)) {
        stale_ = true;
        return {model::Status::Error, "gemma4: " + err};
    }
    set_swa_skip(0, 0);
    cells_valid_ = positions;
    return {};
}

size_t Session::cell_bytes(int l) const {
    const LayerShape s = g_.shape(l);
    return (size_t) s.n_kv * (size_t) kv_row_bytes(s.hd, m_.kv_type());
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += (g_.shape(l).one ? 1 : 2) * (size_t) positions * cell_bytes(l);
    return n;
}

// A full layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run (V alone when its keys
// are its values).
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > cells_valid_) return {model::Status::Error, "gemma4: positions past valid cells"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the session stream failed"};
    kv.clear();
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes(l);
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes(l);
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        if (!s.one) k.v.resize_for_overwrite(run);
        if (!down(caches_[(size_t) l].k, k.k) || (!s.one && !down(caches_[(size_t) l].v, k.v)))
            return {model::Status::Error, "gemma4: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "gemma4: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    cells_valid_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "gemma4: the session stream failed"};
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes(l);
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
            kv[i].head_dim != s.hd || kv[i].k.size() < run || (!s.one && kv[i].v.size() < run))
            return {model::Status::Error, "gemma4: a parked conversation has other caches"};
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes(l);
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        if (!up(caches_[(size_t) l].k, kv[i].k) || (!s.one && !up(caches_[(size_t) l].v, kv[i].v)))
            return {model::Status::Error, "gemma4: writing a cache back failed"};
        ++i;
    }
    if (i != kv.size()) return {model::Status::Error, "gemma4: a parked conversation has other caches"};
    set_swa_skip(0, 0);
    cells_valid_ = positions;
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    if (pooled_.empty()) return {};
    const int64_t want = std::min<int64_t>(positions, m_.context());
    if (want <= pooled_.backed()) return {};
    core::ExpertTier* tier = m_.tier();
    bool lent = false;
    bool lent_all = false;
    for (int attempt = 0;; ++attempt) {
        bool refused = false;
        bool query_failed = false;
        std::string err;
        bool backed_ok = false;
        {
            const std::lock_guard<std::mutex> lk(m_.kv_back_mu());
            bool room_ok = true;
            if (m_.pool_spare() > 0) {
                const uint64_t need = pooled_.growth(want);
                const uint64_t unmapped = pooled_.backed() == 0 && want > 0 ? pooled_.unmapped() : 0;
                const uint64_t page_need = need > unmapped ? need - unmapped : 0;
                const uint64_t free_res = page_need > 0 ? m_.kv_pool().reservoir.free_bytes() : 0;
                const uint64_t fresh = page_need > free_res ? page_need - free_res : 0;
                if (fresh > 0) {
                    const core::OnDevice on(m_.device());
                    uint64_t room = 0;
                    if (!on.ok()) {
                        err = "cannot select device " + std::to_string(m_.device());
                        (void) cudaGetLastError();
                        room_ok = false;
                        query_failed = true;
                    } else if (!m_.pool_room(room, err)) {
                        room_ok = false;
                        query_failed = true;
                    } else if (fresh > room) {
                        room_ok = false;
                        refused = true;
                        err = "the VRAM reserve of " + std::to_string(m_.pool_spare() >> 20) + " MiB stays free";
                    }
                }
            }
            if (room_ok) backed_ok = pooled_.back(want, m_.kv_pool(), m_.clear_stream(), refused, err, 0);
        }
        if (query_failed) {
            if (lent && tier) {
                std::string r;
                tier->reclaim(r);
                tier->grow();
            }
            return {model::Status::Error, "gemma4: " + err};
        }
        if (backed_ok) {
            if (lent_all && tier) {
                std::string r;
                if (!tier->reclaim(r))
                    basalt::log::warn("basalt gemma4", "the KV caches took expert slots at %lld positions: %s", (long long) want, r.c_str());
            }
            return {};
        }
        if (!pooled_.usable() || pooled_.growth(want) > m_.kv_pool().pool.free() || !tier || tier->frozen() ||
            tier->main_card_homes() > 0 || attempt == 3 || lent_all) {
            if (lent && tier) {
                std::string r;
                tier->reclaim(r);
                tier->grow();
            }
            return {refused ? model::Status::Refused : model::Status::Error, "gemma4: " + err};
        }
        core::window_sync::host_sync(stream_);
        tier->settle();
        if (attempt == 0) {
            tier->shrink();
            lent = true;
        } else if (attempt == 1 && tier->partial_lend()) {
            const uint64_t need_b = pooled_.growth(want);
            if (tier->lend(need_b)) lent = true;
            else {
                tier->lend_all();
                lent = lent_all = true;
            }
        } else {
            tier->lend_all();
            lent = lent_all = true;
        }
    }
}

uint64_t Session::kv_room_wanted(int64_t) {
    core::ExpertTier* t = m_.tier();
    if (!t || t->main_card_homes() > 0) return 0;
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) return 0;
    return t->closed_wanted(free_b);
}

void Session::kv_room_take() {
    core::ExpertTier* t = m_.tier();
    if (!t || t->main_card_homes() > 0) return;
    const uint64_t need = t->closed_wanted(0);
    const uint64_t closed = need > t->free_floor() ? need - t->free_floor() : 0;
    if (closed == 0) return;
    size_t free_b = 0, total_b = 0;
    const uint64_t need_full = t->free_floor() + closed;
    const uint64_t need_one = t->free_floor() + (256ull << 20);
    if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && t->partial_lend() &&
        free_b < std::min(need_full, need_one))
        return;
    cudaDeviceSynchronize();
    t->settle();
    std::string e;
    if (!t->reclaim(e, /*restore=*/true)) basalt::log::warn("basalt gemma4", "the expert tier stays small: %s", e.c_str());
    t->grow();
}

// a slot that holds nothing gives back its rings, logits and window graphs (their memory is counted in the pool's)
void Session::kv_trim(int64_t positions) {
    if (positions <= 0) set_swa_skip(0, 0);
    cells_valid_ = std::min(cells_valid_, std::max<int64_t>(positions, 0));
    if (pooled_.empty()) return;
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        graphs_.clear();
        direct_.clear();
        nocapture_.clear();
        ds_.graphs.clear();
        ds_.direct.clear();
        ds_.nocapture.clear();
    }
    pooled_.trim(positions, m_.kv_pool());
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty()) return {};
    char line[200];
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                  (double) m_.kv_pool().pool.free() / 1048576.0, (double) m_.kv_pool().pool.budget() / 1048576.0,
                  (long long) pooled_.backed(), (double) pooled_.backing() / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pooled_.empty()) return -1;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    return pooled_.fits_after(std::min<int64_t>(positions, m_.context()), m_.kv_pool(), other->pooled_);
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    if (!pooled_.empty()) return {{m_.device(), pooled_.backing()}};
    uint64_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l) n += g_.swa[(size_t) l] ? 2 * ring_bytes(l) : cells_bytes_layer(l);
    return {{m_.device(), n}};
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

// the tier's lookups when experts are off the card; else every lookup is a hit
Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups(), t->peer_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    return core::tier_cards({&t, 1});
}

void Session::set_swa_skip(int32_t lo, int32_t hi, const std::vector<bool>* uncovered_swa) {
    std::vector<uint8_t> skip_flags((size_t) g_.n_layers, 0u);
    bool any_skipped = false;
    for (int l = 0; l < g_.n_layers && (size_t) l < caches_.size(); ++l) {
        const bool skip_layer = g_.swa[(size_t) l] && hi > lo &&
                                (!uncovered_swa || ((size_t) l < uncovered_swa->size() && (*uncovered_swa)[(size_t) l]));
        if (skip_layer) {
            caches_[(size_t) l].swa_skip_lo = lo;
            caches_[(size_t) l].swa_skip_hi = hi;
            skip_flags[(size_t) l] = 1u;
            any_skipped = true;
        } else {
            caches_[(size_t) l].swa_skip_lo = 0;
            caches_[(size_t) l].swa_skip_hi = 0;
        }
    }
    swa_skip_lo_ = any_skipped ? lo : 0;
    swa_skip_hi_ = any_skipped ? hi : 0;
    swa_skip_mask_hash_ = any_skipped ? core::mongrelkv_hash_swa_skip_mask(skip_flags.data(), skip_flags.size()) : 0ull;
}

void Session::clear_mongrel_kv_state() { set_swa_skip(0, 0); }

model::Result Session::inject_mongrel_kv(const core::StagedMongrelKv& staged, MongrelKvInjectResult& out) {
    out = {};
    if (staged.format != MK_FORMAT_MKKV) {
        return {model::Status::NotImplemented,
                "mongrelkv: gemma4 supports MKKV v1/v2 pages only (hybrid MHSP/CHSP unsupported on gemma4)"};
    }
    if (staged.mkkv.is_mla || staged.mkkv.scope == MK_SCOPE_GENERIC_MLA) {
        return {model::Status::Error,
                "mongrelkv: gemma4 does not support K-only generic_mla MKKV pages"};
    }
    const int64_t pos0 = staged.pos_offset;
    const int64_t n_tok = static_cast<int64_t>(staged.mkkv.n_tokens);
    if (pos0 < 0 || n_tok <= 0 || pos0 > m_.context() - n_tok) {
        return {model::Status::Error, "mongrelkv: MKKV token span exceeds gemma4 context"};
    }
    if (pos0 > 0 && pos0 > cells_valid_) {
        return {model::Status::Error, "mongrelkv: pos_offset exceeds valid warmed prefix cells"};
    }

    // Phase 1: Validate geometry, RoPE contract, and directly pack every layer in parallel on host
    // (zero 256 MiB deep copy, zero full-page FP32 scratch, zero GPU mutation on failure).
    const core::StagedMkkvPage& src = staged.mkkv;
    int first_global_rot = -1;
    bool has_any_swa_in_page = false;
    std::vector<bool> layer_covered((size_t) g_.n_layers, false);
    for (const core::StagedMkkvLayer& lv : src.layers) {
        if (lv.layer_id >= (uint16_t) g_.n_layers) {
            return {model::Status::Error, "mongrelkv: MKKV layer_id exceeds gemma4 block_count"};
        }
        const int lid = (int) lv.layer_id;
        if (layer_covered[(size_t) lid]) {
            return {model::Status::Error, "mongrelkv: duplicate MKKV layer_id in page"};
        }
        const bool model_is_global = !g_.swa[(size_t) lid];
        if (lv.is_global != model_is_global) {
            return {model::Status::Error, "mongrelkv: MKKV layer is_global disagrees with gemma4 layer schedule"};
        }
        const LayerShape sh = g_.shape(lid);
        if ((int) src.n_kv_heads != sh.n_kv || (int) lv.head_dim != sh.hd) {
            return {model::Status::Error, "mongrelkv: MKKV layer geometry mismatch with gemma4"};
        }
        if (sh.one) {
            return {model::Status::Error,
                    "mongrelkv: gemma4 k_eq_v global layers derive K from V and cannot inject decoupled K/V"};
        }
        if (g_.swa[(size_t) lid]) {
            has_any_swa_in_page = true;
        } else {
            if (first_global_rot < 0) first_global_rot = 2 * sh.rot;
            else if (first_global_rot != 2 * sh.rot) {
                return {model::Status::Error, "mongrelkv: inconsistent gemma4 global rotary dimensions"};
            }
        }
        layer_covered[(size_t) lid] = true;
    }
    for (int l = 0; l < g_.n_layers; ++l) {
        if (!g_.swa[(size_t) l] && !layer_covered[(size_t) l]) {
            return {model::Status::Error, "mongrelkv: MKKV page omits a required global attention layer"};
        }
    }

    const int64_t delta_pos = pos0 - src.captured_token_origin;
    const double yarn_ext = m_.flags().rope.type == "yarn" ? 1.0 : m_.flags().rope.ext_factor;
    std::string rerr;
    if (delta_pos != 0 && has_any_swa_in_page) {
        return {model::Status::Error,
                "mongrelkv: non-zero RoPE delta_pos is forbidden for pages containing local SWA layers"};
    }
    if (!core::mongrelkv_validate_mkkv_rope_contract(src, pos0, /*has_k_norm_after_rope=*/false, yarn_ext, rerr)) {
        return {model::Status::Error, rerr};
    }

    core::Gemma4RopeRebaseConfig rope_cfg;
    rope_cfg.delta_pos = delta_pos;
    rope_cfg.style = MK_ROPE_PROPORTIONAL;
    rope_cfg.rope_dim = first_global_rot > 0 ? (size_t) first_global_rot : 0u;
    rope_cfg.rope_base = (double) g_.rope_base;
    rope_cfg.freq_scale = 1.0;

    const core::Gemma4KvPacking pack_fmt =
        m_.kv_type() == KvType::F4 ? core::Gemma4KvPacking::F4
                                   : (m_.kv_type() == KvType::F8 ? core::Gemma4KvPacking::F8 : core::Gemma4KvPacking::F16);
    struct PackedLayer {
        int lid = 0;
        std::vector<uint8_t> k_bytes;
        std::vector<uint8_t> v_bytes;
    };
    std::vector<PackedLayer> packed(src.layers.size());
    std::vector<core::Gemma4PackedLayerDst> pack_dsts(src.layers.size());
    for (size_t idx = 0; idx < src.layers.size(); ++idx) {
        const core::StagedMkkvLayer& lv = src.layers[idx];
        const int lid = (int) lv.layer_id;
        const LayerShape sh = g_.shape(lid);
        const int rb = kv_row_bytes(sh.hd, m_.kv_type());
        const size_t cell_b = (size_t) sh.n_kv * (size_t) rb;
        packed[idx].lid = lid;
        packed[idx].k_bytes.resize((size_t) n_tok * cell_b);
        packed[idx].v_bytes.resize((size_t) n_tok * cell_b);
        pack_dsts[idx] = {idx, (m_.kv_type() == KvType::F4 && sh.hd == 256 && !sh.one),
                          packed[idx].k_bytes.data(), packed[idx].v_bytes.data()};
    }
    if (!core::mongrelkv_pack_gemma4_mkkv_layers(src, pack_fmt, delta_pos != 0 ? &rope_cfg : nullptr,
                                                 pack_dsts.data(), pack_dsts.size(), rerr)) {
        return {model::Status::Error, rerr};
    }

    std::vector<bool> uncovered_swa((size_t) g_.n_layers, false);
    bool any_uncovered_swa = false;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l] && !layer_covered[(size_t) l]) {
            uncovered_swa[(size_t) l] = true;
            any_uncovered_swa = true;
        }
    }

    // Phase 2: Atomic GPU commit (kv_back, reset speculative drafter, contiguous/wrap-split upload, sparse SWA clear).
    const core::OnDevice on(m_.device());
    if (model::Result b = kv_back(pos0 + n_tok); !b.ok()) return b;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        return {model::Status::Error, "gemma4: session stream sync failed before MongrelKV commit"};
    }
    win_rows_ = 0;
    head_rows_ = 0;
    ds_.pending = 0;

    for (const PackedLayer& pl : packed) {
        const SegKv& c = caches_[(size_t) pl.lid];
        const size_t row_b = cell_bytes(pl.lid);
        const bool is_ring = g_.swa[(size_t) pl.lid];
        if (core::mongrelkv_upload_kv_rows_async(c.k, c.cs, c.cap, is_ring, pos0, pl.k_bytes.data(), n_tok, row_b,
                                                 stream_) != cudaSuccess ||
            core::mongrelkv_upload_kv_rows_async(c.v, c.vcs, c.cap, is_ring, pos0, pl.v_bytes.data(), n_tok, row_b,
                                                 stream_) != cudaSuccess) {
            stale_ = true;
            return {model::Status::Error, "gemma4: CUDA upload failed during MongrelKV commit"};
        }
    }

    // Empty-SWA hygiene (spec/MKKV-v2.md §7): zero any unpopulated SWA ring slots in <= 2 wrap-split calls per cache.
    if (any_uncovered_swa) {
        for (int l = 0; l < g_.n_layers; ++l) {
            if (!g_.swa[(size_t) l] || layer_covered[(size_t) l]) continue;
            const SegKv& c = caches_[(size_t) l];
            const size_t row_b = cell_bytes(l);
            if (core::mongrelkv_clear_kv_ring_async(c.k, c.cs, c.cap, pos0, n_tok, row_b, stream_) != cudaSuccess ||
                (c.v && core::mongrelkv_clear_kv_ring_async(c.v, c.vcs, c.cap, pos0, n_tok, row_b, stream_) !=
                            cudaSuccess)) {
                stale_ = true;
                return {model::Status::Error, "gemma4: CUDA memset failed clearing sparse SWA ring"};
            }
        }
        set_swa_skip(static_cast<int32_t>(pos0), static_cast<int32_t>(pos0 + n_tok), &uncovered_swa);
    } else {
        set_swa_skip(0, 0);
    }

    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        stale_ = true;
        return {model::Status::Error, "gemma4: CUDA sync failed after MongrelKV commit"};
    }
    cells_valid_ = pos0 + n_tok;
    if ((int64_t) hist_.size() < pos0 + n_tok) hist_.resize((size_t) (pos0 + n_tok), 0);
    stale_ = false;
    out.injected_tokens = n_tok;
    out.swa_sparse = any_uncovered_swa;
    return {};
}

}  // namespace basalt::models::gemma4
