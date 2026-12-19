#pragma once

#include "models/muse_glimmer/loaded.hpp"

namespace basalt::models::muse_glimmer {

inline std::string session_refusal(int sessions, int64_t context, uint64_t need, uint64_t reserve, uint64_t free) {
    constexpr uint64_t margin = 512ull << 20;
    const uint64_t total = need + reserve + margin;
    if (total <= free) return {};
    const auto mib = [](uint64_t n) { return std::to_string((n + (1ull << 20) - 1) >> 20); };
    return "muse_glimmer: " + std::to_string(sessions) + " slot(s) at context " + std::to_string(context) +
           " need " + mib(need) + " MiB plus " + mib(reserve) + " MiB reserve and " + mib(margin) +
           " MiB startup margin (" + mib(total - free) + " MiB short). Free VRAM or lower --max-context" +
           (sessions > 1 ? " or --max-running" : "");
}

program::VramReserve vram_reserve(const model::LoadRequest& req);
bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err);
uint64_t weight_bytes(const TensorInfo& t);
bool on_card(const std::string& name, const dense::Options& o, int lo, int hi);
dense::Options run_options(const GgufFile& gg, int64_t max_context, int sessions, int spec, bool draft, const std::string& kv);
std::vector<uint64_t> layer_weights(const GgufFile& gg, int n_layers);

}  // namespace basalt::models::muse_glimmer
