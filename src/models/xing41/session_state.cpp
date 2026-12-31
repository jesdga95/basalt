// src/models/xing41/session_state.cpp - parked MLA and indexer rows and the MTP bridge.
#include "models/xing41/session.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "models/xing41/model.hpp"

namespace basalt::models::xing41 {

size_t XingSession::running_bytes() const {
    return mtp_state_.prev_h ? (size_t) model_.geo().n_embd * sizeof(float) : 0;
}

model::Result XingSession::running_state(int64_t pos, bool save, core::RunningState& state) {
    state = {};
    if (pos < 0 || pos > (int64_t) context_) return {model::Status::Error, "xing41: bad checkpoint position"};
    if (!pos || !mtp_state_.prev_h) return {};
    // The next token completes cell pos-1. Only the accepted row of the last verify window is needed.
    const int row = save ? mtp_state_.keep_row(pos - 1) : 0;
    if (row < 0) return {model::Status::Refused, "xing41: MTP hidden row unavailable"};
    state.stream = stream(0);
    if (head_card_) {
        state.peer_device = device(head_card_);
        state.peer_stream = stream(head_card_);
    }
    auto& regions = head_card_ ? state.peer_regions : state.regions;
    regions.push_back({mtp_state_.prev_h + (size_t) row * model_.geo().n_embd, running_bytes()});
    return {};
}

model::Result XingSession::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0 || pos > (int64_t) context_) return {model::Status::Error, "xing41: bad restore position"};
    draft_armed_ = false;
    last_logit_rows_ = 0;
    mtp_state_.reset();
    if (pos && mtp_state_.prev_h) {
        mtp_state_.prev_pos0 = pos - 1;
        mtp_state_.keep = 1;
    }
    return {};
}

size_t XingSession::cells_bytes(int64_t positions) const {
    if (positions <= 0) return 0;
    const auto& layout = caches_[0].layout();
    return layout.total_bytes(positions) + (mtp_state_.prev_h ? layout.mtp_bytes(positions) : 0);
}

namespace {

struct Rows {
    int card;
    uint8_t* kv;
    uint8_t* idx;
};

std::vector<Rows> cache_rows(XingSession& s) {
    const auto& m = s.model();
    const auto& g = m.geo();
    std::vector<Rows> rows;
    for (int c = 0; c < m.cards(); ++c) {
        auto& cache = s.caches(c);
        for (int l = m.layer_begin(c); l < m.layer_end(c); ++l) {
            auto* idx = g.is_full_indexer(l) ? cache.idx_k(g.indexer_slot[(size_t) l]) : nullptr;
            rows.push_back({c, cache.kv(l), idx});
        }
        if (cache.mtp_kv()) rows.push_back({c, cache.mtp_kv(), cache.mtp_idx_k()});
    }
    return rows;
}

}  // namespace

model::Result XingSession::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > (int64_t) context_) return {model::Status::Error, "xing41: invalid park length"};
    for (int c = 0; c < cards_; ++c) {
        const core::OnDevice here(device(c));
        if (positions > caches_[c].backed() || cudaStreamSynchronize(stream(c)) != cudaSuccess)
            return {model::Status::Error, "xing41: cannot park unready cache"};
    }
    const auto& layout = caches_[0].layout();
    kv.clear();
    for (const auto& row : cache_rows(*this)) {
        const core::OnDevice here(device(row.card));
        auto& k = kv.emplace_back();
        k.page_size = 1;
        k.cells = positions;
        k.format = layout.fp8 ? 8 : 16;
        const bool draft = row.kv == caches_[head_card_].mtp_kv();
        const auto down = [&](core::ConversationBuffer& buf, const uint8_t* dev, size_t stride) {
            // Never persist a speculative or unwritten final cell. The bridge reconstructs it on resume.
            const size_t valid = (size_t) positions - (draft && positions ? 1 : 0);
            buf.resize_for_overwrite(valid * stride);
            if (!buf.visit(0, buf.size(), [&](uint8_t* p, size_t n, size_t at) {
                    return core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
                })) return false;
            buf.resize((size_t) positions * stride);
            return true;
        };
        if (!down(k.k, row.kv, layout.kv_row_bytes()) || (row.idx && !down(k.v, row.idx, layout.idx_row_bytes())))
            return {model::Status::Error, "xing41: saving parked cache failed"};
    }
    return {};
}

model::Result XingSession::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    const auto rows = cache_rows(*this);
    if (positions < 0 || positions > (int64_t) context_ || kv.size() != rows.size())
        return {model::Status::Error, "xing41: invalid parked cache length"};
    const auto& layout = caches_[0].layout();
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& k = kv[i];
        if (k.cells != positions || k.page_size != 1 || k.format != (layout.fp8 ? 8 : 16) ||
            k.k.size() != layout.kv_layer_bytes(positions) ||
            k.v.size() != (rows[i].idx ? layout.idx_layer_bytes(positions) : 0))
            return {model::Status::Error, "xing41: incompatible parked cache"};
    }
    if (auto r = ensure_kv_backed(positions); !r.ok()) return r;
    int card = -1;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        const core::OnDevice here(device(row.card));
        if (card != row.card && cudaStreamSynchronize(stream(row.card)) != cudaSuccess)
            return {model::Status::Error, "xing41: cache restore sync failed"};
        card = row.card;
        const auto up = [](uint8_t* dev, const core::ConversationBuffer& buf) {
            return buf.visit(0, buf.size(), [&](const uint8_t* p, size_t n, size_t at) {
                return core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            });
        };
        if (!up(row.kv, kv[i].k) || (row.idx && !up(row.idx, kv[i].v)))
            return {model::Status::Error, "xing41: restoring parked cache failed"};
    }
    return {};
}

}  // namespace basalt::models::xing41
