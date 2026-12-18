// src/models/museglimmer/session_state.cpp - a Muse Glimmer session's state out of the forward: the rings' checkpoints, the
// global layers' cells, the KV pool's growth and trim.
#include "models/museglimmer/session_internal.hpp"

namespace basalt::models::museglimmer {

size_t Session::running_bytes() const {
    for (int l = 0; l < g_.n_layers; ++l)
        if (g_.swa[(size_t) l]) return (size_t) g_.window * (size_t) caches_[(size_t) l].cs;   // every ring in one range
    return 0;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (save && stale_) return stale();
    if (save && (int64_t) hist_.size() - pos > kChunk)
        return {model::Status::Error, "museglimmer: the rings have moved on more than " + std::to_string(kChunk) + " positions past the checkpoint"};
    if (save && pos > (int64_t) hist_.size()) return {model::Status::Error, "museglimmer: a checkpoint past the session's position"};
    bool rings_done = false;
    for (int l = 0; l < g_.n_layers; ++l)
        if (g_.swa[(size_t) l]) {
            // cells pos - window .. pos - 1 in ring order: a run to the ring's end, then its start (two pieces at every
            // position; the second is empty when the run does not wrap). Before the window fills, the cells of the
            // negative positions are ones a later row writes before it reads them. Rings side by side in one range (the
            // KV pool): the same two runs hold every window layer's cells.
            const SegKv& c = caches_[(size_t) l];
            if (rings_done) continue;
            rings_done = true;
            uint8_t* base = static_cast<uint8_t*>(c.k);   // the range's first cache
            if (pos < g_.window) {   // (the ring maps only the positions held: cells 0 .. pos - 1)
                st.regions.push_back({base, (size_t) pos * c.cs});
                continue;
            }
            const int64_t w = g_.window, first = ((pos - w) % c.cap + c.cap) % c.cap;
            const int64_t run = std::min(w, c.cap - first);
            st.regions.push_back({base + (size_t) first * c.cs, (size_t) run * c.cs});
            st.regions.push_back({base, (size_t) (w - run) * c.cs});
        }
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    stale_ = false;
    draft_reset(pos);   // the drafter's rings are not part of a checkpoint: its context starts again here
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    size_t n = 0;
    for (int l = 0; l < g_.n_layers; ++l)
        if (!g_.swa[(size_t) l]) n += 2 * (size_t) positions * cell_bytes();
    return n;
}

// A global layer's cache is cell-major ([cell][head][dim]): its first `positions` cells are one run.
model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (stale_) return stale();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    cudaStreamSynchronize(stream_);
    kv.clear();
    for (int l = 0; l < g_.n_layers; ++l) {
        if (g_.swa[(size_t) l]) continue;
        const LayerShape s = g_.shape(l);
        const size_t run = (size_t) positions * cell_bytes();
        core::ConversationKv k;
        k.format = cell_format();
        k.page_size = 1;
        k.cells = positions;
        k.heads = s.n_kv;
        k.head_dim = s.hd;
        const int64_t cs = caches_[(size_t) l].cs;
        const size_t row = cell_bytes();
        const auto down = [&](const void* dev, core::ConversationBuffer& to) {
            return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                return core::cells_copy(p, (uint8_t*) dev, at, n, row, cs, true);
            });
        };
        k.k.resize_for_overwrite(run);
        k.v.resize_for_overwrite(run);
        if (!down(caches_[(size_t) l].k, k.k) || !down(caches_[(size_t) l].v, k.v))
            return {model::Status::Error, "museglimmer: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "museglimmer: positions past the context"};
    if (model::Result b = kv_back(positions); !b.ok()) return b;
    cudaStreamSynchronize(stream_);
    draft_reset(positions);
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
        if (!up(caches_[(size_t) l].k, kv[i].k) || !up(caches_[(size_t) l].v, kv[i].v))
            return {model::Status::Error, "museglimmer: writing a cache back failed"};
        ++i;
    }
    return {};
}

// ---- the KV pool (model/adapter.hpp, core/pooled_kv.hpp)
model::Result Session::kv_back(int64_t positions) {
    bool refused = false;
    std::string err;
    if (pooled_.back(std::min<int64_t>(positions, m_.context()), m_.kv_pool(), m_.clear_stream(), refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "museglimmer: " + err};
}

// a slot that holds nothing gives back its rings, logits and window graphs (their memory is counted in the pool's)
void Session::kv_trim(int64_t positions) {
    if (positions <= 0) {
        cudaStreamSynchronize(stream_);
        graphs_.clear();
        direct_.clear();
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

std::vector<Session::CardKv> Session::kv_by_card() const { return {{m_.device(), pooled_.backing()}}; }

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const {
    const uint64_t held = m_.kv_pool().reservoir.free_bytes();
    if (held == 0) return {};
    return {{m_.device(), held}};
}

}  // namespace basalt::models::museglimmer
