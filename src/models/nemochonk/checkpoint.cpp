#include "checkpoint.hpp"

#include "basalt/core/conversation_cache.hpp"

#include <cstring>
#include <new>
#include <type_traits>

namespace basalt::models::nemochonk {
namespace {

using model::Result;
using model::Status;

constexpr int kFormat = 0x4e430001;   // Nano cache layout v1
constexpr int kRow = 256 + 256 + 128;  // [K, V, index key], one contiguous BF16 row per token
constexpr size_t kRowBytes = kRow * sizeof(uint16_t);
struct Head {
    uint32_t format;
    uint32_t next;
};
static_assert(sizeof(Head) == 8);

Result copy_error(cudaError_t e) {
    return {Status::Error, std::string("nemochonk: checkpoint transfer failed: ") + cudaGetErrorString(e)};
}

// A layer's rows may span several host segments. The session stream orders the copies
// with pending graph writes. Drain it on failure too, before any host buffers are released.
template <class Cells>
Result transfer(Cells& cells, uint16_t* device, int context, cudaStream_t stream) {
    cudaError_t e = cudaSuccess;
    for (auto& layer : cells) {
        auto* base = reinterpret_cast<uint8_t*>(device);
        const bool ok = layer.k.visit(0, layer.k.size(), [&](auto* p, size_t n, size_t offset) {
            if constexpr (std::is_const_v<Cells>)
                e = cudaMemcpyAsync(base + offset, p, n, cudaMemcpyHostToDevice, stream);
            else
                e = cudaMemcpyAsync(p, base + offset, n, cudaMemcpyDeviceToHost, stream);
            return e == cudaSuccess;
        });
        if (!ok) {
            if (e == cudaSuccess) e = cudaErrorInvalidValue;
            break;
        }
        device += size_t(context) * layer.head_dim;
    }
    const auto done = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return copy_error(e);
    return done == cudaSuccess ? Result{} : copy_error(done);
}

}  // namespace

size_t CheckpointSession::running_bytes() const {
    return sizeof(Head) + sizeof(Recurrent) + (mtp_hidden_ ? width*sizeof(float) : 0);
}

model::Result CheckpointSession::running_state(int64_t pos, bool save, core::RunningState& state) {
    if (pos < 0 || pos > context_ || !states_)
        return {Status::Error, "nemochonk: invalid checkpoint position or missing recurrent state"};
    // A non-saving call is also used to price a parked conversation before loading it.
    if (save && pos != next_)
        return {Status::Refused, "nemochonk: checkpoint is not at the current recurrent position"};
    if (save && pos == 0) {
        if (auto e = cudaMemsetAsync(states_, 0, sizeof(Recurrent), st_); e != cudaSuccess) return copy_error(e);
        if (mtp_hidden_)
            if (auto e = cudaMemsetAsync(mtp_hidden_,0,width*sizeof(float),st_); e != cudaSuccess) return copy_error(e);
    }
    state = {};
    const Head header{uint32_t(kFormat+int(mtp_hidden_ != nullptr)+2*int(fp8_)), static_cast<uint32_t>(pos)};
    state.head.resize(sizeof(header));
    std::memcpy(state.head.data(), &header, sizeof(header));
    state.regions.push_back({states_, sizeof(Recurrent)});
    if (mtp_hidden_) state.regions.push_back({mtp_hidden_,width*sizeof(float)});
    state.stream = st_;
    return {};
}

model::Result CheckpointSession::running_restored(int64_t pos, const uint8_t* head) {
    const int rows = next_ >= 0 ? next_ : restored_rows_;
    // The device copy has already replaced the running state. Invalidate the old
    // cursor and logit row even when this head fails validation.
    next_ = restored_rows_ = -1;
    has_logits_ = false;
    Head h{};
    if (head) std::memcpy(&h, head, sizeof(h));
    if (pos < 0 || pos > context_ || pos > rows ||
        h.format != uint32_t(kFormat+int(mtp_hidden_ != nullptr)+2*int(fp8_)) || h.next != pos)
        return {Status::Error, "nemochonk: incompatible checkpoint or missing positional cache"};
    next_ = static_cast<int>(pos);
    return {};
}

size_t CheckpointSession::cells_bytes(int64_t positions) const {
    return positions > 0 && positions <= context_ ?
        size_t(positions) * (kv_layers*cache_words(0)*sizeof(uint16_t)+(mtp_hidden_ ? kRowBytes : 0)) : 0;
}

model::Result CheckpointSession::save_cells(std::vector<core::ConversationKv>& cells, int64_t positions) try {
    if (positions < 0 || positions > context_ || positions > next_ || !kv_)
        return {Status::Error, "nemochonk: missing positional cache at requested length"};
    std::vector<core::ConversationKv> saved(static_cast<size_t>(cache_layers()));
    for (int i = 0; i < cache_layers(); ++i) {
        auto& layer = saved[i];
        layer.format = kFormat;
        layer.cells = positions;
        layer.heads = 1;
        layer.head_dim = cache_words(i);
        layer.page_size = 1;
        layer.k.resize_for_overwrite(size_t(positions)*layer.head_dim*sizeof(uint16_t));
    }
    if (Result r = transfer(saved, kv_, context_, st_); !r.ok()) return r;
    // The pair of the last target row needs the next token, which is not
    // part of this prefix. Never persist an unverified proposal in its place.
    if (mtp_hidden_ && positions > 0) {
        const bool ok = saved.back().k.visit(size_t(positions-1)*kRowBytes,kRowBytes,
            [](auto* dst, size_t n, size_t) { std::memset(dst,0,n); return true; });
        if (!ok) return {Status::Error,"nemochonk: could not clear the pending MTP cache row"};
    }
    cells.swap(saved);
    return {};
} catch (const std::bad_alloc&) {
    return {Status::Refused, "nemochonk: not enough RAM to park attention caches"};
}

model::Result CheckpointSession::restore_cells(const std::vector<core::ConversationKv>& cells, int64_t positions) {
    if (positions < 0 || positions > context_ || cells.size() != size_t(cache_layers()) || !kv_)
        return {Status::Error, "nemochonk: invalid positional cache size"};
    // Validate every layer before overwriting any of the current conversation.
    for (int i = 0; i < cache_layers(); ++i) {
        const auto& layer = cells[i];
        if (layer.format != kFormat || layer.page_size != 1 || layer.cells != positions ||
            layer.heads != 1 || layer.head_dim != cache_words(i) ||
            layer.k.size() != size_t(positions)*layer.head_dim*sizeof(uint16_t) ||
            !layer.v.empty() || !layer.k_scale.empty() || !layer.v_scale.empty() ||
            !layer.pooled.empty() || layer.pooled_rows || layer.idx_dim)
            return {Status::Error, "nemochonk: incompatible parked attention cache"};
    }
    next_ = restored_rows_ = -1;
    has_logits_ = false;
    if (Result r = transfer(cells, kv_, context_, st_); !r.ok()) return r;
    restored_rows_ = static_cast<int>(positions);
    return {};
}

}  // namespace basalt::models::nemochonk
