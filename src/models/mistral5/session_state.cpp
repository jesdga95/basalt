// src/models/mistral5/session_state.cpp - a Mistral 5 session's conversation checkpoints, cell parking and slot copies:
// DeltaProduct states (gs_, gconv_, and h_last_ when MTP is on) by checkpoint (running_state), sparse attention KV and
// indexer rows by position (save_cells / restore_cells / copy_cells_from).
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"

namespace basalt::models::mistral5 {

namespace {

size_t gconv_bytes(const Geometry& g) {
    return (size_t) g.gdp_layers() * (size_t) (g.gdp.conv - 1) * (size_t) g.gdp.conv_cols() * sizeof(float);
}

}  // namespace

size_t Session::running_bytes() const {
    const size_t mtp_bytes = m_.mtp() ? (size_t) g_.n_embd * sizeof(float) : 0;
    return gs_floats_ * sizeof(float) + gconv_bytes(g_) + mtp_bytes;
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    const core::OnDevice on(m_.device());
    if (pos < 0 || pos > m_.context())
        return {model::Status::Error, "mistral5: checkpoint position out of context"};
    if (save) {
        if (stale_ && pos > 0) return stale();
        if (pos == 0) {
            if (win_pos_ > 0 || win_rows_ > 0)
                return {model::Status::Error, "mistral5: cannot checkpoint position 0 past start"};
        } else {
            std::string err;
            if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
        }
    }
    st.head.clear();
    st.regions.clear();
    st.peer_regions.clear();
    st.further.clear();
    st.regions.push_back({gs_, gs_floats_ * sizeof(float)});
    st.regions.push_back({gconv_, gconv_bytes(g_)});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * sizeof(float)});
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    (void) head;
    if (pos < 0 || pos > m_.context())
        return {model::Status::Error, "mistral5: restored position out of context"};
    win_pos_ = pos;
    win_rows_ = 0;
    win_tok_.clear();
    head_rows_ = 0;
    ds_.pending = 0;
    stale_ = false;
    mtp_next_ = (m_.mtp() && pos > 0) ? (pos - 1) : 0;
    if ((int64_t) hist_.size() > pos) hist_.resize((size_t) pos);
    return {};
}

size_t Session::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    size_t per_pos = 0;
    for (const SdsaCache& c : caches_) per_pos += kv_row_bytes(c.fmt) + kIdxRowBytes;
    if (m_.mtp()) per_pos += kv_row_bytes(KvFmt::Bf16) + kIdxRowBytes;
    return (size_t) positions * per_pos;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    const core::OnDevice on(m_.device());
    if (positions < 0 || positions > m_.context())
        return {model::Status::Error, "mistral5: positions past the context"};
    if (stale_ && positions > 0) return stale();
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the window before a save failed"};
    kv.clear();
    const auto down = [](const uint8_t* dev, core::ConversationBuffer& to, size_t bytes) {
        return to.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            return core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    const auto save_one = [&](const SdsaCache& c) -> bool {
        core::ConversationKv k;
        k.format = static_cast<int>(c.fmt);
        k.page_size = 1;
        k.cells = positions;
        const size_t kv_bytes = (size_t) positions * kv_row_bytes(c.fmt);
        const size_t idx_bytes = (size_t) positions * kIdxRowBytes;
        k.k.resize_for_overwrite(kv_bytes);
        k.v.resize_for_overwrite(idx_bytes);
        if (kv_bytes > 0 && !down(c.kv, k.k, kv_bytes)) return false;
        if (idx_bytes > 0 && !down(c.idx, k.v, idx_bytes)) return false;
        kv.push_back(std::move(k));
        return true;
    };
    for (const SdsaCache& c : caches_)
        if (!save_one(c)) return {model::Status::Error, "mistral5: reading a cache back failed"};
    if (m_.mtp() && !save_one(mtp_cache_))
        return {model::Status::Error, "mistral5: reading the drafter's cache back failed"};
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const core::OnDevice on(m_.device());
    if (positions < 0 || positions > m_.context())
        return {model::Status::Error, "mistral5: positions past the context"};
    const size_t expected = caches_.size() + (m_.mtp() ? 1u : 0u);
    if (kv.size() != expected)
        return {model::Status::Error, "mistral5: a parked conversation has other caches"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: the window before a restore failed"};
    const auto up = [](uint8_t* dev, const core::ConversationBuffer& from, size_t bytes) {
        return from.visit(0, bytes, [&](const uint8_t* p, size_t n, size_t at) {
            return core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    const auto restore_one = [&](const SdsaCache& c, const core::ConversationKv& k) -> model::Result {
        const size_t kv_bytes = (size_t) positions * kv_row_bytes(c.fmt);
        const size_t idx_bytes = (size_t) positions * kIdxRowBytes;
        if (k.format != static_cast<int>(c.fmt) || k.page_size != 1 || k.cells != positions ||
            k.k.size() < kv_bytes || k.v.size() < idx_bytes)
            return {model::Status::Error, "mistral5: a parked conversation has other caches"};
        if (kv_bytes > 0 && !up(c.kv, k.k, kv_bytes))
            return {model::Status::Error, "mistral5: writing a cache back failed"};
        if (idx_bytes > 0 && !up(c.idx, k.v, idx_bytes))
            return {model::Status::Error, "mistral5: writing an indexer cache back failed"};
        return {};
    };
    for (size_t i = 0; i < caches_.size(); ++i)
        if (model::Result r = restore_one(caches_[i], kv[i]); !r.ok()) return r;
    if (m_.mtp())
        if (model::Result r = restore_one(mtp_cache_, kv.back()); !r.ok()) return r;
    head_rows_ = 0;
    ds_.pending = 0;
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    const auto* f = dynamic_cast<const Session*>(&from);
    return f != nullptr && &f->m_ == &m_ && f != this && !f->stale_ && positions >= 0 && positions <= m_.context();
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    const core::OnDevice on(m_.device());
    const auto* f = dynamic_cast<const Session*>(&from);
    if (f == nullptr || &f->m_ != &m_ || f == this)
        return {model::Status::Error, "mistral5: cells copy only from another slot of this engine"};
    if (f->stale_ && positions > 0) return stale();
    if (positions < 0 || positions > m_.context())
        return {model::Status::Error, "mistral5: positions past the context"};
    if (cudaStreamSynchronize(f->stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: syncing the source slot failed"};
    const auto copy_one = [&](const SdsaCache& dst, const SdsaCache& src) -> bool {
        if (positions == 0) return true;
        const size_t kv_bytes = (size_t) positions * kv_row_bytes(dst.fmt);
        const size_t idx_bytes = (size_t) positions * kIdxRowBytes;
        return cudaMemcpyAsync(dst.kv, src.kv, kv_bytes, cudaMemcpyDeviceToDevice, stream_) == cudaSuccess &&
               cudaMemcpyAsync(dst.idx, src.idx, idx_bytes, cudaMemcpyDeviceToDevice, stream_) == cudaSuccess;
    };
    for (size_t i = 0; i < caches_.size(); ++i)
        if (!copy_one(caches_[i], f->caches_[i]))
            return {model::Status::Error, "mistral5: copying a slot's cache failed"};
    if (m_.mtp() && !copy_one(mtp_cache_, f->mtp_cache_))
        return {model::Status::Error, "mistral5: copying the drafter's cache failed"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: syncing the copied cache failed"};
    head_rows_ = 0;
    ds_.pending = 0;
    return {};
}

model::Result Session::copy_idle_end(model::ModelSession& from, int64_t positions) {
    const core::OnDevice on(m_.device());
    if (!can_copy_cells_from(from, positions))
        return {model::Status::Error, "mistral5: cannot copy this idle slot"};
    // Settle source first so GDP states and MTP caches are populated up to `positions` before copying cells.
    core::RunningState src, dst;
    if (model::Result r = from.running_state(positions, true, src); !r.ok()) return r;
    if (model::Result r = copy_cells_from(from, positions); !r.ok()) return r;
    if (model::Result r = running_state(positions, false, dst); !r.ok()) return r;
    if (src.head.size() != dst.head.size() || src.regions.size() != dst.regions.size())
        return {model::Status::Error, "mistral5: idle slot state layout mismatch"};
    for (size_t i = 0; i < src.regions.size(); ++i) {
        if (src.regions[i].bytes != dst.regions[i].bytes ||
            (src.regions[i].bytes && (!src.regions[i].dev || !dst.regions[i].dev)))
            return {model::Status::Error, "mistral5: idle slot region mismatch"};
    }
    if (cudaStreamSynchronize((cudaStream_t) src.stream) != cudaSuccess)
        return {model::Status::Error, "mistral5: syncing the source slot's running state failed"};
    for (size_t i = 0; i < src.regions.size(); ++i) {
        if (src.regions[i].bytes &&
            cudaMemcpyAsync(dst.regions[i].dev, src.regions[i].dev, src.regions[i].bytes,
                            cudaMemcpyDeviceToDevice, stream_) != cudaSuccess) {
            (void) cudaStreamSynchronize(stream_);
            return {model::Status::Error, "mistral5: copying idle slot running state failed"};
        }
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: syncing the copied running state failed"};
    return running_restored(positions, src.head.data());
}

}  // namespace basalt::models::mistral5
