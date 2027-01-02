// src/models/museglimmer/session_state.cpp - a Muse Glimmer session's state out of the forward: the rings' checkpoints, the
// global layers' cells, the KV pool's growth and trim.
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

namespace {

// A cell holds every head's codes, then every head's scales; a card's half cell holds only its own heads'.
struct CellParts {
    size_t code = 0;
    size_t scale = 0;
};

CellParts cell_parts(KvType t, int hd) {
    return {t == KvType::N4 ? (size_t) hd / 2 : (size_t) hd * (size_t) kv_elem_bytes(t),
            t == KvType::I8 ? (size_t) (hd / kKvGroup) * 2 : t == KvType::N4 ? (size_t) hd / kKvGroup4 : 0};
}

void pack_cell(uint8_t* full, size_t row, const uint8_t* h0, const uint8_t* h1, int n_kv, const CellParts& part) {
    const int nh = n_kv / 2;
    const size_t codes = (size_t) n_kv * part.code;
    for (int h = 0; h < n_kv; ++h) {
        const bool second = h >= nh;
        const uint8_t* src = (second ? h1 : h0) + (size_t) (second ? h - nh : h) * part.code;
        std::memcpy(full + (size_t) h * part.code, src, part.code);
        if (part.scale != 0) {
            const uint8_t* sc = (second ? h1 : h0) + (size_t) nh * part.code + (size_t) (second ? h - nh : h) * part.scale;
            std::memcpy(full + codes + (size_t) h * part.scale, sc, part.scale);
        }
    }
    std::memset(full + codes + (size_t) n_kv * part.scale, 0, row - codes - (size_t) n_kv * part.scale);
}

void unpack_cell(uint8_t* h0, uint8_t* h1, const uint8_t* full, int n_kv, const CellParts& part) {
    const int nh = n_kv / 2;
    const size_t codes = (size_t) n_kv * part.code;
    for (int h = 0; h < n_kv; ++h) {
        const bool second = h >= nh;
        uint8_t* dst = (second ? h1 : h0) + (size_t) (second ? h - nh : h) * part.code;
        std::memcpy(dst, full + (size_t) h * part.code, part.code);
        if (part.scale != 0) {
            uint8_t* sc = (second ? h1 : h0) + (size_t) nh * part.code + (size_t) (second ? h - nh : h) * part.scale;
            std::memcpy(sc, full + codes + (size_t) h * part.scale, part.scale);
        }
    }
}

}  // namespace

size_t Session::running_bytes() const {
    size_t n = 0;
    if (m_.tensor()) {
        for (int l = 0; l < g_.n_layers; ++l)
            if (g_.swa[(size_t) l]) {
                n += (size_t) g_.window * (size_t) caches_[(size_t) l].cs;
                n += (size_t) g_.window * (size_t) tensor_caches_[(size_t) l].cs;
                break;
            }
        return n;
    }
    for (int c = 0; c < m_.cut().cards(); ++c)   // a card's rings in one range
        for (int l = m_.cut().begin(c); l < m_.cut().end(c); ++l)
            if (g_.swa[(size_t) l]) {
                n += (size_t) g_.window * (size_t) caches_[(size_t) l].cs;
                break;
            }
    return n;
}

// A checkpoint is each card's rings as they lie, its layers side by side in a cell: over another cut, or as a tensor pair's halves,
// the same number of bytes is another order. One card's is a cut nowhere: a file without words may be a split's from before there
// were any.
bool Session::disk_identity_extra(std::string& out) const {
    out = m_.tensor() ? "rings halves" : "rings cut";
    for (int c = 1; !m_.tensor() && c < m_.cut().cards(); ++c) out += " " + std::to_string(m_.cut().begin(c));
    return true;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > g_.chunk)
        return {model::Status::Error, "museglimmer: the rings have moved on more than " + std::to_string(g_.chunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "museglimmer: a checkpoint past the session's position"};
    st.peer_regions.clear();
    st.further.clear();
    for (int card = 0; card < m_.cards(); ++card) {
        // a later card's rings: the first one's in peer_regions, the rest's in further
        std::vector<core::DeviceRegion> regions;
        bool rings_done = false;
        const int l0 = m_.tensor() ? 0 : m_.cut().begin(card);
        const int l1 = m_.tensor() ? g_.n_layers : m_.cut().end(card);
        const std::vector<SegKv>& src = m_.tensor() && card == 1 ? tensor_caches_ : caches_;
        for (int l = l0; l < l1; ++l)
            if (g_.swa[(size_t) l]) {
                const SegKv& c = src[(size_t) l];
                if (rings_done) continue;
                rings_done = true;
                uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
                if (pos < g_.window) {   // (the ring maps only the positions held: cells 0 .. pos - 1)
                    regions.push_back({base, (size_t) pos * c.cs});
                    continue;
                }
                const int64_t w = g_.window, first = ((pos - w) % c.cap + c.cap) % c.cap;
                const int64_t run = std::min(w, c.cap - first);
                regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
                regions.push_back({base, (size_t) (w - run) * c.cs});
            }
        if (card == 0) {
            st.regions.insert(st.regions.end(), regions.begin(), regions.end());
        } else if (card == 1) {
            st.peer_regions = std::move(regions);
            st.peer_stream = m_.tensor() ? sh_->tensor->stream1 : sh_->split->cards[1].stream;
            st.peer_device = m_.device_of(1);
        } else {
            core::RunningState::LaterCard later;
            later.regions = std::move(regions);
            later.stream = sh_->split->cards[(size_t) card].stream;
            later.device = m_.device_of(card);
            st.further.push_back(std::move(later));
        }
    }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    keep_before(pos);
    mirrored_ = 0;
    cells_valid_ = std::min(cells_valid_, std::max<int64_t>(pos, 0));
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    const bool was_stale = stale_;
    stale_ = false;
    if (was_stale) draft_reset(pos);
    else if (ds_) note_rewind(*ds_, pos);   // restore_cells already reset a parked or swapped slot
    return {};
}

bool Session::cells_plan(const Session& from, int64_t positions, core::CellCopyPlan& plan) const {
    if (&from == this || &from.m_ != &m_ || from.stale_ || positions < 0 || positions > m_.context() ||
        positions > from.cells_valid_ || caches_.size() != from.caches_.size() ||
        pooled_.size() != from.pooled_.size() || pooled_.size() != (size_t) m_.cut().cards())
        return false;
    for (int c = 0; c < m_.cut().cards(); ++c) {
        if (!pooled_[(size_t) c].usable() || !from.pooled_[(size_t) c].usable()) return false;
        if (!from.pooled_[(size_t) c].empty() && positions > from.pooled_[(size_t) c].backed()) return false;
    }
    const auto card_stream = [](const Session& s, int c) -> cudaStream_t {
        if (c == 0) return s.stream_;
        return s.sh_ && s.sh_->split && (size_t) c < s.sh_->split->cards.size()
            ? s.sh_->split->cards[(size_t) c].stream
            : nullptr;
    };
    plan.add_stream(m_.device_of(0), stream_);
    plan.add_stream(m_.device_of(0), from.stream_);
    for (const Session* owner : {this, &from}) {
        if (!owner->sh_) continue;
        if (cudaStream_t bs = owner->sh_->prompt.beside_stream()) plan.add_stream(m_.device_of(0), bs);
        if (!owner->sh_->split) continue;
        const SplitShared& sp = *owner->sh_->split;
        if (sp.stage0_stream) plan.add_stream(m_.device_of(0), sp.stage0_stream);
        if (sp.head_stream) plan.add_stream(m_.device_of(0), sp.head_stream);
        for (int c = 1; c < m_.cut().cards(); ++c)
            if ((size_t) c < sp.cards.size() && sp.cards[(size_t) c].stream)
                plan.add_stream(m_.device_of(c), sp.cards[(size_t) c].stream);
    }
    const size_t row = cell_bytes();
    for (int l = 0; l < g_.n_layers; ++l) {
        const SegKv& a = caches_[(size_t) l];
        const SegKv& b = from.caches_[(size_t) l];
        if (a.cap != b.cap || a.cs != b.cs || a.vcs != b.vcs) return false;
        if (g_.swa[(size_t) l]) continue;   // window cells are restored from the checkpoint's rings
        if (positions > a.cap) return false;
        const int c = m_.card_of(l);
        const int dev = m_.device_of(c);
        const cudaStream_t to_s = card_stream(*this, c), from_s = card_stream(from, c);
        if (!to_s || !from_s) return false;
        plan.rows(a.k, b.k, row, positions, a.cs, b.cs, dev, to_s, from_s);
        plan.rows(a.v, b.v, row, positions, a.vcs, b.vcs, dev, to_s, from_s);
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
        return {model::Status::Refused, "museglimmer: incompatible positional caches"};
    return copy_cells(plan, positions);
}

model::Result Session::copy_cells(const core::CellCopyPlan& plan, int64_t positions) {
    std::string err;
    if (!plan.drain(err)) {
        cells_valid_ = 0;
        stale_ = true;
        return {model::Status::Error, "museglimmer: " + err};
    }
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    keep_before(0);
    mirrored_ = 0;
    cells_valid_ = 0;
    draft_reset(positions);
    if (!plan.copy(err)) {
        stale_ = true;
        return {model::Status::Error, "museglimmer: " + err};
    }
    stale_ = false;
    cells_valid_ = positions;
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += 2 * (size_t) positions * cell_bytes();
    return n;
}

// A global layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
int64_t Session::reusable_prefix(int64_t positions, const core::ConversationKvReuse& reuse) const {
    if (!reuses_restored_cells() || positions <= 0 || positions > m_.context() || restored_tokens_ <= 0 ||
        reuse.unchanged_tokens <= 0 || reuse.unchanged_tokens > reuse.captured_tokens ||
        reuse.captured_tokens > m_.context() || !reuse.stages.empty() || reuse.kv.empty() ||
        restored_image_ != reinterpret_cast<uintptr_t>(reuse.kv.data())) return 0;
    const size_t run = (size_t) reuse.captured_tokens * cell_bytes();
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        if (i >= reuse.kv.size()) return 0;
        const auto& k = reuse.kv[i++];
        const LayerShape s = g_.shape(l);
        if (k.format != cell_format() || k.page_size != 1 || k.cells != reuse.captured_tokens ||
            k.heads != s.n_kv || k.head_dim != s.hd || k.k.size() != run || k.v.size() != run ||
            !k.k_scale.empty() || !k.v_scale.empty() || !k.pooled.empty()) return 0;
    }
    return i == reuse.kv.size() ? std::min({positions, restored_tokens_, reuse.unchanged_tokens}) : 0;
}

size_t Session::cells_capture_bytes(int64_t positions, const core::ConversationKvReuse* reuse) const {
    if (!reuse) return cells_bytes(positions);
    if (!reusable_prefix(positions, *reuse)) return SIZE_MAX;
    const size_t run = (size_t) positions * cell_bytes();
    size_t peak = reuse->bytes();
    for (const auto& k : reuse->kv) {
        for (const auto* b : {&k.k, &k.v}) {
            const size_t now = b->bytes(), next = b->allocation_peak(run, true);
            if (next == SIZE_MAX || next < now || next - now > SIZE_MAX - peak) return SIZE_MAX;
            peak += next - now;
        }
    }
    return peak;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    return save_global(kv, positions, nullptr, nullptr);
}

model::Result Session::save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                         core::ConversationKvReuse& reuse, size_t* reused_bytes) {
    return save_global(kv, positions, &reuse, reused_bytes);
}

model::Result Session::save_global(std::vector<core::ConversationKv>& kv, int64_t positions,
                                  core::ConversationKvReuse* reuse, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "museglimmer: stream failed before transferring global KV"};
    if (!split_sync() || !tensor_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    const int64_t prefix = reuse ? reusable_prefix(positions, *reuse) : 0;
    const size_t skip = (size_t) prefix * cell_bytes();
    if (skip) {
        if (&kv != &reuse->kv) kv = std::move(reuse->kv);
        reuse->unchanged_tokens = prefix;
        restored_tokens_ = 0;
    } else {
        if (reuse) *reuse = {};
        kv.clear();
    }
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        core::ConversationKv& k = skip ? kv[i] : kv.emplace_back();
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(skip, to.size() - skip, [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run, nullptr, skip != 0);
        k.v.resize_for_overwrite(run, nullptr, skip != 0);
        if (m_.tensor()) {   // the cards' halves are joined anew: nothing is kept (reuses_restored_cells), so `skip` is 0
            const KvType t = layer_kv(m_.kv_type(), false);
            const size_t half = (size_t) kv_cell_bytes(t, g_.n_kv / 2, g_.hd);
            if (g_.n_kv % 2 != 0) return {model::Status::NotImplemented, "museglimmer: tensor cell parking needs an even KV head count"};
            const CellParts part = cell_parts(t, g_.hd);
            std::vector<uint8_t> h0((size_t) positions * half), h1((size_t) positions * half);
            auto copy_pair = [&](const void* d0, int64_t cs0, const void* d1, int64_t cs1, core::ConversationBuffer& to) {
                {
                    const core::OnDevice on0(m_.device_of(0));
                    if (!core::cells_copy(h0.data(), (uint8_t*) d0, 0, h0.size(), half, cs0, true)) return false;
                }
                {
                    const core::OnDevice on1(m_.device_of(1));
                    if (!core::cells_copy(h1.data(), (uint8_t*) d1, 0, h1.size(), half, cs1, true)) return false;
                }
                std::vector<uint8_t> full(row);
                size_t built = (size_t) -1;
                return to.visit(0, to.size(), [&](uint8_t* p_buf, size_t n, size_t at) {
                    for (size_t off = 0; off < n; ) {
                        const size_t pos_i = (at + off) / row;
                        const size_t in_r = (at + off) % row;
                        const size_t take = std::min(n - off, row - in_r);
                        if (built != pos_i) {
                            pack_cell(full.data(), row, h0.data() + pos_i * half, h1.data() + pos_i * half, g_.n_kv, part);
                            built = pos_i;
                        }
                        std::memcpy(p_buf + off, full.data() + in_r, take);
                        off += take;
                    }
                    return true;
                });
            };
            if (!copy_pair(caches_[(size_t) l].k, caches_[(size_t) l].cs, tensor_caches_[(size_t) l].k, tensor_caches_[(size_t) l].cs, k.k) ||
                !copy_pair(caches_[(size_t) l].v, caches_[(size_t) l].cs, tensor_caches_[(size_t) l].v, tensor_caches_[(size_t) l].cs, k.v))
                return {model::Status::Error, "museglimmer: reading a cache back failed"};
        } else {
            const core::OnDevice on(m_.device_of(m_.card_of(l)));   // [split] the cells' card: its pool maps them for it alone
            if (!down(caches_[(size_t) l].k, k.k) || !down(caches_[(size_t) l].v, k.v))
                return {model::Status::Error, "museglimmer: reading a cache back failed"};
        }
        ++i;
    }
    if (reused_bytes) *reused_bytes = 2 * i * skip;
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    keep_before(0);
    mirrored_ = 0;
    cells_valid_ = 0;
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "museglimmer: stream failed before restoring global KV"};
    draft_reset(positions);
    if (!split_sync() || !tensor_sync()) return {model::Status::Error, "museglimmer: a card's stream failed"};
    size_t i = 0;
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        if (i >= kv.size() || kv[i].format != cell_format() || kv[i].cells != positions || kv[i].heads != s.n_kv ||
            kv[i].head_dim != s.hd || kv[i].k.size() < run || kv[i].v.size() < run)
            return {model::Status::Error, "museglimmer: a parked conversation has other caches"};
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto up = [&](void* dev, const core::ConversationBuffer& from) {
            return from.visit(0, run, [&](const uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(const_cast<uint8_t*>(p), (uint8_t*) dev, at, n, row, cs, false);
            });
        };
        if (m_.tensor()) {
            const KvType t = layer_kv(m_.kv_type(), false);
            const size_t half = (size_t) kv_cell_bytes(t, g_.n_kv / 2, g_.hd);
            if (g_.n_kv % 2 != 0) return {model::Status::NotImplemented, "museglimmer: tensor cell restore needs an even KV head count"};
            const CellParts part = cell_parts(t, g_.hd);
            std::vector<uint8_t> h0((size_t) positions * half), h1((size_t) positions * half);
            auto put_pair = [&](void* d0, int64_t cs0, void* d1, int64_t cs1, const core::ConversationBuffer& from) {
                std::vector<uint8_t> full(row);
                const bool ok = from.visit(0, run, [&](const uint8_t* p_buf, size_t n, size_t at) {
                    for (size_t off = 0; off < n; ) {
                        const size_t pos_i = (at + off) / row;
                        const size_t in_r = (at + off) % row;
                        const size_t take = std::min(n - off, row - in_r);
                        std::memcpy(full.data() + in_r, p_buf + off, take);
                        off += take;
                        if (in_r + take == row)
                            unpack_cell(h0.data() + pos_i * half, h1.data() + pos_i * half, full.data(), g_.n_kv, part);
                    }
                    return true;
                });
                if (!ok) return false;
                {
                    const core::OnDevice on0(m_.device_of(0));
                    if (!core::cells_copy(h0.data(), (uint8_t*) d0, 0, h0.size(), half, cs0, false)) return false;
                }
                {
                    const core::OnDevice on1(m_.device_of(1));
                    if (!core::cells_copy(h1.data(), (uint8_t*) d1, 0, h1.size(), half, cs1, false)) return false;
                }
                return true;
            };
            if (!put_pair(caches_[(size_t) l].k, caches_[(size_t) l].cs, tensor_caches_[(size_t) l].k, tensor_caches_[(size_t) l].cs, kv[i].k) ||
                !put_pair(caches_[(size_t) l].v, caches_[(size_t) l].cs, tensor_caches_[(size_t) l].v, tensor_caches_[(size_t) l].cs, kv[i].v))
                return {model::Status::Error, "museglimmer: writing a cache back failed"};
        } else {
            const core::OnDevice on(m_.device_of(m_.card_of(l)));
            if (!up(caches_[(size_t) l].k, kv[i].k) || !up(caches_[(size_t) l].v, kv[i].v))
                return {model::Status::Error, "museglimmer: writing a cache back failed"};
        }
        ++i;
    }
    cells_valid_ = positions;
    if (reuses_restored_cells()) {
        restored_image_ = reinterpret_cast<uintptr_t>(kv.data());
        restored_tokens_ = positions;
    }
    return {};
}

model::Result Session::copy_idle_end(ModelSession& from, int64_t positions) {
    const auto* f = dynamic_cast<const Session*>(&from);
    core::CellCopyPlan plan;
    if (idle_copy_limit() <= 0 || !f || !cells_plan(*f, positions, plan))
        return {model::Status::Error, "museglimmer: cannot copy this idle slot"};
    core::RunningState src, dst;
    if (model::Result r = from.running_state(positions, true, src); !r.ok()) return r;
    if (model::Result r = running_state(positions, false, dst); !r.ok()) return r;
    // Copy the rings with the global cells so a failed enqueue drains all streams and invalidates the slot.
    const auto rings = [&](const std::vector<core::DeviceRegion>& s, const std::vector<core::DeviceRegion>& d,
                           void* from_stream, void* to_stream, int dev) {
        if (s.size() != d.size()) return false;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i].bytes != d[i].bytes) return false;
            plan.contiguous(d[i].dev, s[i].dev, s[i].bytes, dev, static_cast<cudaStream_t>(to_stream),
                            static_cast<cudaStream_t>(from_stream));
        }
        return true;
    };
    if (src.further.size() != dst.further.size() ||
        !rings(src.regions, dst.regions, src.stream, dst.stream, m_.device_of(0)) ||
        !rings(src.peer_regions, dst.peer_regions, src.peer_stream, dst.peer_stream, dst.peer_device))
        return {model::Status::Error, "museglimmer: idle slot ring layout mismatch"};
    for (size_t i = 0; i < src.further.size(); ++i) {
        const auto& a = src.further[i];
        const auto& b = dst.further[i];
        if (!rings(a.regions, b.regions, a.stream, b.stream, b.device))
            return {model::Status::Error, "museglimmer: idle slot ring layout mismatch"};
    }
    if (model::Result r = copy_cells(plan, positions); !r.ok()) return r;
    hist_.assign(f->hist_.begin(), f->hist_.begin() + (ptrdiff_t) positions);
    return running_restored(positions, src.head.data());
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    for (int c = 0; c < m_.cards(); ++c) {   // each card's layers from its own pool
        bool refused = false;
        std::string err;
        const core::OnDevice on(m_.device_of(c));
        if (!pooled_[(size_t) c].back(std::min<int64_t>(positions, m_.context()), m_.kv_pool(c), m_.clear_stream(c), refused, err))
            return {refused ? model::Status::Refused : model::Status::Error, "museglimmer: " + err};
    }
    return {};
}

// a slot that holds nothing gives back its rings, logits and window graphs (their memory is counted in the pool's)
void Session::clear_graphs() {
    graphs_.clear();
    direct_.clear();
    nocapture_.clear();
    split_graphs_.clear();
    tensor_graphs_.clear();
    drop_draft_graphs();
    heads_.reset();
    mirrored_ = 0;
    tried_heads_ = false;
}

void Session::evict_graphs(uint64_t keep_bucket) {
    for (auto it = graphs_.begin(); it != graphs_.end();) {
        if (((it->first >> 40) & 0x3fffffull) != keep_bucket) it = graphs_.erase(it);
        else ++it;
    }
    for (auto it = direct_.begin(); it != direct_.end();) {
        if (((*it >> 40) & 0x3fffffull) != keep_bucket) it = direct_.erase(it);
        else ++it;
    }
}

void Session::kv_trim(int64_t positions) {
    keep_before(positions);
    mirrored_ = std::clamp<int64_t>(positions, 0, mirrored_);
    cells_valid_ = std::min(cells_valid_, std::max<int64_t>(positions, 0));
    nocapture_.clear();   // each request may find the memory for a graph that an earlier one did not
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        if (alone()) split_sync();
        tensor_sync();
        clear_graphs();
        draft_reset(0);   // the drafter's rings go with the fixed region
    } else if (ds_ && positions < ds_->end) {
        ds_->rewind(positions);
    }
    for (int c = 0; c < m_.cards(); ++c) {
        const core::OnDevice on(m_.device_of(c));
        pooled_[(size_t) c].trim(positions, m_.kv_pool(c));
    }
}

std::string Session::kv_pool_line() const {
    if (pooled_.empty() || pooled_[0].empty()) return {};
    uint64_t free = 0, budget = 0, dev_backing = 0, all_backing = 0;
    for (int c = 0; c < m_.cards(); ++c) {
        free += m_.kv_pool(c).pool.free();
        budget += m_.kv_pool(c).pool.budget();
        dev_backing += pooled_[(size_t) c].device_backing();
        all_backing += pooled_[(size_t) c].backing();
    }
    const uint64_t host_backing = all_backing > dev_backing ? all_backing - dev_backing : 0;
    char line[240];
    if (host_backing > 0)
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB VRAM, %.0f MiB host VMM)",
                      (double) free / 1048576.0, (double) budget / 1048576.0, (long long) pooled_[0].backed(),
                      (double) dev_backing / 1048576.0, (double) host_backing / 1048576.0);
    else
        std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %lld positions (%.0f MiB)",
                      (double) free / 1048576.0, (double) budget / 1048576.0, (long long) pooled_[0].backed(),
                      (double) dev_backing / 1048576.0);
    return line;
}

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    if (pooled_.empty() || pooled_[0].empty()) return -1;
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->m_ != &m_) return -1;
    const int64_t want = std::min<int64_t>(positions, m_.context());
    std::vector<core::KvCardNeed> cards;
    cards.reserve((size_t) m_.cards());
    for (int c = 0; c < m_.cards(); ++c) {
        const core::SharedKvPool& shared = m_.kv_pool(c);
        const core::PooledKv& pk = pooled_[(size_t) c];
        const std::lock_guard<std::mutex> lk(shared.mu);
        cards.push_back({want > pk.backed() ? pk.growth(want) : 0, shared.pool.free(), other->pooled_[(size_t) c].pool_held()});
    }
    return core::kv_pool_fits_after(cards.data(), cards.size());
}

std::vector<Session::CardKv> Session::kv_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cards(); ++c) v.push_back({m_.device_of(c), pooled_[(size_t) c].device_backing()});
    return v;
}

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    std::vector<CardKv> v;
    for (int c = 0; c < m_.cards(); ++c)
        if (const uint64_t held = m_.kv_pool(c).reservoir.free_bytes()) v.push_back({m_.device_of(c), held});
    return v;
}

}  // namespace basalt::models::museglimmer
