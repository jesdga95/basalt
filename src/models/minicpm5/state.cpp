#include "model.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"

#include <cstring>

namespace basalt::models::minicpm5 {

// Only the prefix length is non-positional. The engine keeps the cells below it.
constexpr int64_t StateVersion = 1;

Result Session::running_state(int64_t pos, bool save, core::RunningState& state) {
    if (pos < 0 || pos > m.capacity || (save && pos > valid)) return error("invalid checkpoint position");
    state = {};
    state.stream = m.stream;
    state.head.resize(running_bytes());
    if (save) {
        const int64_t head[] = {StateVersion, pos};
        std::memcpy(state.head.data(), head, sizeof(head));
    }
    return {};
}

Result Session::running_restored(int64_t pos, const uint8_t* head) {
    int64_t saved[2];
    if (!head) return error("missing checkpoint header");
    std::memcpy(saved, head, sizeof(saved));
    if (pos < 0 || pos > m.capacity || saved[0] != StateVersion || saved[1] != pos) return error("invalid checkpoint");
    valid = (int) pos;
    rows = {};
    return {};
}

Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) try {
    if (positions < 0 || positions > valid) return error("invalid cache prefix");
    check(cudaStreamSynchronize(m.stream));
    kv.clear();
    kv.resize(m.cache_layers());
    const size_t bytes = m.data_bytes(positions), scales = m.scale_bytes(positions);
    auto save = [&](core::ConversationBuffer& b, const void* src, size_t bytes) {
        b.resize_for_overwrite(bytes);
        return b.visit(0, bytes, [&](uint8_t* dst, size_t n, size_t off) {
            return core::device_copy(dst, (const uint8_t*) src + off, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    for (size_t i = 0; i < kv.size(); ++i) {
        auto& l = kv[i];
        l.format = m.int8_kv ? 2 : 1;
        l.cells = positions;
        l.heads = KvHeads;
        l.head_dim = D;
        l.page_size = 1;
        const auto& src = m.layer(i);
        if (!save(l.k, src.key_data(), bytes) || !save(l.v, src.value_data(), bytes) ||
            (scales && (!save(l.k_scale, src.q8.ks, scales) || !save(l.v_scale, src.q8.vs, scales))))
            return error("saving KV failed");
    }
    return {};
} catch (const std::exception& e) { return error(e.what()); }

Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) try {
    if (positions < 0 || positions > m.capacity || kv.size() != (size_t) m.cache_layers()) return error("invalid saved KV dimensions");
    const size_t bytes = m.data_bytes(positions), scales = m.scale_bytes(positions);
    for (const auto& l : kv)
        if (l.format != (m.int8_kv ? 2 : 1) || l.cells < positions || l.heads != KvHeads || l.head_dim != D || l.page_size != 1 ||
            l.k.size() < bytes || l.v.size() < bytes || l.k_scale.size() < scales || l.v_scale.size() < scales ||
            (!m.int8_kv && (l.k_scale.size() || l.v_scale.size())) || l.pooled.size())
            return error("incompatible saved KV layer");
    check(cudaStreamSynchronize(m.stream));
    valid = 0;
    rows = {};
    auto restore = [&](const core::ConversationBuffer& b, void* dst, size_t bytes) {
        return b.visit(0, bytes, [&](const uint8_t* src, size_t n, size_t off) {
            return core::device_copy((uint8_t*) dst + off, src, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    for (size_t i = 0; i < kv.size(); ++i) {
        const auto& dst = m.layer(i);
        const auto& l = kv[i];
        if (!restore(l.k, dst.key_data(), bytes) || !restore(l.v, dst.value_data(), bytes) ||
            (scales && (!restore(l.k_scale, dst.q8.ks, scales) || !restore(l.v_scale, dst.q8.vs, scales))))
            return error("restoring KV failed");
    }
    valid = (int) positions;
    return {};
} catch (const std::exception& e) { return error(e.what()); }

}  // namespace basalt::models::minicpm5
