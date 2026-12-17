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
        device += size_t(context) * kRow;
    }
    const auto done = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) return copy_error(e);
    return done == cudaSuccess ? Result{} : copy_error(done);
}

}  // namespace

size_t CheckpointSession::running_bytes() const {
    return sizeof(Head) + sizeof(Recurrent);
}

model::Result CheckpointSession::running_state(int64_t pos, bool save, core::RunningState& state) {
    if (pos < 0 || pos > context_ || !states_)
        return {Status::Error, "nemochonk: invalid checkpoint position or missing recurrent state"};
    // A non-saving call is also used to price a parked conversation before loading it.
    if (save && pos != next_)
        return {Status::Refused, "nemochonk: checkpoint is not at the current recurrent position"};
    if (save && pos == 0) {
        if (auto e = cudaMemsetAsync(states_, 0, sizeof(Recurrent), st_); e != cudaSuccess) return copy_error(e);
    }
    state = {};
    const Head header{kFormat, static_cast<uint32_t>(pos)};
    state.head.resize(sizeof(header));
    std::memcpy(state.head.data(), &header, sizeof(header));
    state.regions.push_back({states_, sizeof(Recurrent)});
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
    if (pos < 0 || pos > context_ || pos > rows || h.format != kFormat || h.next != pos)
        return {Status::Error, "nemochonk: incompatible checkpoint or missing positional cache"};
    next_ = static_cast<int>(pos);
    return {};
}

size_t CheckpointSession::cells_bytes(int64_t positions) const {
    return positions > 0 && positions <= context_ ? size_t(positions) * kv_layers * kRowBytes : 0;
}

model::Result CheckpointSession::save_cells(std::vector<core::ConversationKv>& cells, int64_t positions) try {
    if (positions < 0 || positions > context_ || positions > next_ || !kv_)
        return {Status::Error, "nemochonk: missing positional cache at requested length"};
    std::vector<core::ConversationKv> saved(kv_layers);
    for (auto& layer : saved) {
        layer.format = kFormat;
        layer.cells = positions;
        layer.heads = 1;
        layer.head_dim = kRow;
        layer.page_size = 1;
        layer.k.resize_for_overwrite(size_t(positions) * kRowBytes);
    }
    if (Result r = transfer(saved, kv_, context_, st_); !r.ok()) return r;
    cells.swap(saved);
    return {};
} catch (const std::bad_alloc&) {
    return {Status::Refused, "nemochonk: not enough RAM to park attention caches"};
}

model::Result CheckpointSession::restore_cells(const std::vector<core::ConversationKv>& cells, int64_t positions) {
    if (positions < 0 || positions > context_ || cells.size() != kv_layers || !kv_)
        return {Status::Error, "nemochonk: invalid positional cache size"};
    // Validate every layer before overwriting any of the current conversation.
    for (const auto& layer : cells) {
        if (layer.format != kFormat || layer.page_size != 1 || layer.cells != positions ||
            layer.heads != 1 || layer.head_dim != kRow || layer.k.size() != size_t(positions) * kRowBytes ||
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
