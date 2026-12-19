// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (one range, or separate index and prefix ranges) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // interleaved cells
constexpr int kSplitFormat = 0x4d36;  // indices followed by layer-major K/V
}

size_t Session::pages_for(int64_t positions) const {
    const int64_t tail = positions - m_.resident();
    return tail > 0 ? (size_t) ((tail + kKvPage - 1) / kKvPage) : 0;
}

// One allocation per page across all layers. The optional BF16 draft layer comes last.
size_t Session::layer_offset(int layer) const {
    return (size_t) layer * kKvPage * kv_row_bytes(m_.kv_fmt());
}

bool Session::grow_tail(int64_t positions, std::string& err) {
    const size_t layers = caches_.size() + (mtp_cache_.pages ? 1 : 0);
    while (mapped_.size() < pages_for(positions)) {
        uint8_t *page = nullptr, *dev = nullptr;
        cudaError_t e = cudaHostAlloc((void**) &page, page_bytes_, cudaHostAllocMapped);
        if (e == cudaSuccess) {
            mapped_.push_back(page);
            std::memset(page, 0, page_bytes_);
            e = cudaHostGetDevicePointer((void**) &dev, page, 0);
        }
        for (size_t i = 0; e == cudaSuccess && i < layers; ++i) {
            auto& c = i == caches_.size() ? mtp_cache_ : caches_[i];
            uint8_t* p = dev + layer_offset((int) i);
            e = core::device_copy(c.pages + mapped_.size() - 1, &p, sizeof p, cudaMemcpyHostToDevice);
        }
        if (e != cudaSuccess) {
            err = std::string("cannot map a KV page: ") + cudaGetErrorString(e);
            return false;
        }
    }
    return true;
}

void Session::trim_tail(int64_t positions) {
    while (mapped_.size() > pages_for(positions)) {
        cudaFreeHost(mapped_.back());
        mapped_.pop_back();
    }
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
    // the card short of room: the tier's grown slots close, then it lends part of its copies, then all of them; what the
    // cells leave it takes back (a prompt's lend stays until the prompt ends)
    core::ExpertTier* const tier = m_.tier();
    bool lent = false;
    for (int attempt = 0;; ++attempt) {
        bool short_pool = false;
        std::string e;
        if (pk_.back(positions, pool, stream_, short_pool, e, tier->free_floor())) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            refused = pool_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        if (tier->frozen() || attempt == 3) {
            if (lent && !take_back(err)) return false;
            refused = true;
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
                  " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (attempt == 0) {
            tier->shrink();
        } else if (attempt == 1 && tier->partial_lend() && tier->lend(pk_.growth(positions))) {
            lent = true;
        } else {
            std::string r;
            if (lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            lent = true;
            attempt = 2;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    if (page_bytes_ && !grow_tail(positions, err)) {
        cudaStreamSynchronize(stream_);
        trim_tail(backed_);
        pk_.trim(backed_, pool);
        if (lent) take_back(err);
        return false;
    }
    backed_ = positions;
    return !lent || take_back(err);
}

// The tier's copies back where the card has room for them (they refill), its tables rebuilt.
bool Session::take_back(std::string& err) {
    core::ExpertTier* const tier = m_.tier();
    std::string r;
    if (!tier->reclaim(r, true))
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", r.c_str());
    return m_.experts()->prompt_begin(stream_, err) && cudaStreamSynchronize(stream_) == cudaSuccess;
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

void Session::kv_trim(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    pk_.trim(positions, m_.kv_pool());
    trim_tail(positions);
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    if (page_bytes_) return std::string(line) + ", mapped KV " + std::to_string(mapped_.size() * page_bytes_ / 1048576) + " MiB";
    return line;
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

// A split image holds the indices, then each layer's packed rows independent of the page and split boundaries.
template <class Buffer>
bool Session::transfer_cells(Buffer& buf, int64_t positions) {
    constexpr bool save = !std::is_const_v<Buffer>;
    size_t offset = 0;
    const auto device = [&](uint8_t* base, size_t bytes, size_t row, int64_t stride) {
        const bool ok = buf.visit(offset, bytes, [&](auto* p, size_t n, size_t at) {
            return core::cells_copy(const_cast<uint8_t*>(p), base, at - offset, n, row, stride, save);
        });
        offset += bytes;
        return ok;
    };
    if (!page_bytes_) return device(cells_, (size_t) positions * cs_, 1, 0);
    if (!device(cells_, (size_t) positions * caches_.front().index_cs, 1, 0)) return false;
    const size_t layers = caches_.size() + (mtp_cache_.pages ? 1 : 0);
    for (size_t i = 0; i < layers; ++i) {
        const auto& c = i == caches_.size() ? mtp_cache_ : caches_[i];
        const size_t rb = kv_row_bytes(c.fmt);
        if (!device(c.kv, (size_t) std::min(positions, m_.resident()) * rb, rb, c.cs)) return false;
        for (size_t j = 0; j < pages_for(positions); ++j) {
            uint8_t* page = mapped_[j] + layer_offset((int) i);
            const size_t bytes = std::min<size_t>(kKvPage, (size_t) (positions - m_.resident()) - j * kKvPage) * rb;
            if (!buf.visit(offset, bytes, [&](auto* p, size_t n, size_t at) {
                    if constexpr (save) std::memcpy(p, page + (at - offset), n);
                    else std::memcpy(page + (at - offset), p, n);
                    return true;
                })) return false;
            offset += bytes;
        }
    }
    return true;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    core::ConversationKv k;
    k.format = (page_bytes_ ? kSplitFormat : kCellFormat);
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    k.k.resize_for_overwrite((size_t) positions * (size_t) cs_);
    if (!transfer_cells(k.k, positions))
        return {model::Status::Error, "mistral5: reading the cells back failed"};
    kv.push_back(std::move(k));
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (kv.size() != 1 || kv[0].format != (page_bytes_ ? kSplitFormat : kCellFormat) || kv[0].cells != positions || kv[0].head_dim != cs_ ||
        kv[0].k.size() < (size_t) positions * (size_t) cs_)
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!transfer_cells(kv[0].k, positions))
        return {model::Status::Error, "mistral5: writing the cells back failed"};
    return {};
}

}  // namespace basalt::models::mistral5
