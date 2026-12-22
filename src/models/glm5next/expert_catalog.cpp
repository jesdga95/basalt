#include "models/glm5next/expert_catalog.hpp"

#include "basalt/kernels/iq_kernels.hpp"
#include "models/glm5next/pack.hpp"

#include <algorithm>
#include <utility>

namespace basalt::models::glm5next {

bool read_expert_catalog(const std::string& path, core::ExpertCatalog& out, std::string& err) {
    out = {};
    Pack pack;
    if (!open_pack(path, pack, err)) return false;
    const Geometry& g = pack.geo;
    if (g.nextn < 0 || g.nextn >= g.n_layers || g.leading_dense < 0 || g.leading_dense >= g.n_model_layers() ||
        g.n_expert <= 0 || g.n_used <= 0 || g.n_used > g.n_expert || g.n_ff_exp <= 0) {
        err = "glm5next: invalid routed-expert geometry";
        return false;
    }
    core::ExpertCatalog catalog;
    catalog.width=(uint32_t)g.n_embd; catalog.picks=(uint32_t)g.n_used;
    const auto add = [&](core::ExpertSet set, const std::vector<ExpertLayer>& layers, const core::FileRange& range,
                         int first, int end) {
        std::vector<std::pair<uint64_t, uint64_t>> intervals;
        for (size_t i = 0; i < layers.size(); ++i) {
            if (layers[i].blob_bytes && ((int) i < first || (int) i >= end)) {
                err = "glm5next: expert layout names a layer outside its set";
                return false;
            }
        }
        for (int layer = first; layer < end; ++layer) {
            if ((size_t) layer >= layers.size() || !layers[(size_t) layer].blob_bytes) {
                err = "glm5next: missing expert layout for layer " + std::to_string(layer);
                return false;
            }
            const auto& e = layers[(size_t) layer];
            if (!kernels::native_expert_supported(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp)) {
                err = "glm5next: unsupported expert layout at layer " + std::to_string(layer);
                return false;
            }
            const auto layout = kernels::native_expert_layout(e.gu_type, e.d_type, g.n_embd, g.n_ff_exp);
            if (layout.bytes != e.blob_bytes) {
                err = "glm5next: expert blob size disagrees with its native layout at layer " + std::to_string(layer);
                return false;
            }
            // Division before multiplication checks both overflow and the section boundary.
            if (range.empty() || e.offset > range.bytes || e.blob_bytes > (range.bytes - e.offset) / (uint64_t) g.n_expert) {
                err = "glm5next: expert layer exceeds its section";
                return false;
            }
            intervals.emplace_back(e.offset, e.offset + e.blob_bytes * (uint64_t) g.n_expert);
            for (int expert = 0; expert < g.n_expert; ++expert)
                catalog.experts.push_back({{set, (uint32_t) layer, (uint32_t) expert}, e.blob_bytes,
                    range.offset + e.offset + (uint64_t) expert * e.blob_bytes});
        }
        std::sort(intervals.begin(), intervals.end());
        for (size_t i = 1; i < intervals.size(); ++i) {
            if (intervals[i].first < intervals[i - 1].second) {
                err = "glm5next: overlapping expert layer regions";
                return false;
            }
        }
        return true;
    };
    if (!add(core::ExpertSet::Main, pack.experts, pack.experts_range, g.leading_dense, g.n_model_layers())) return false;
    if (!pack.mtp_experts_range.empty() &&
        !add(core::ExpertSet::Draft, pack.mtp_experts, pack.mtp_experts_range, g.n_model_layers(), g.n_layers)) return false;
    std::vector<uint8_t> layouts;
    for (const char* name : {"experts.layout", "mtp/experts.layout"}) {
        std::vector<uint8_t> bytes;
        if (pack.file.find(name) && !pack.file.read(name, bytes, err)) return false;
        const uint64_t size = bytes.size();
        for (int i = 0; i < 8; ++i) layouts.push_back((uint8_t) (size >> (8*i)));
        layouts.insert(layouts.end(), bytes.begin(), bytes.end());
    }
    catalog.layout_identity = core::sha256(layouts.data(), layouts.size());
    out = std::move(catalog);
    return true;
}

}  // namespace basalt::models::glm5next
