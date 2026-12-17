#pragma once

#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::core::verify_detail {

double card_bandwidth(int dev);

// The main card's key heads when the peer's bandwidth warrants a split; zero means no split.
inline int gdn_keep_heads(const ModelGeometry& g, double main_bw, double peer_bw) {
    const int hk = (int) g.ssm_k_heads, hv = (int) g.ssm_v_heads, s = (int) g.ssm_state_size;
    constexpr int block_cols = 256;
    int unit = 1;
    while (unit <= hk && (unit * s) % block_cols != 0) ++unit;
    if (hk <= 0 || hv % hk != 0 || unit > hk || hk % unit != 0 || g.n_embd % block_cols != 0 ||
        g.ssm_d_conv < 2 || g.ssm_conv_channels != (int64_t) (2 * hk + hv) * s ||
        g.ssm_value_dim != (int64_t) hv * s || main_bw <= 0.0 || peer_bw <= 0.0)
        return 0;
    const int units = hk / unit;
    const int peer_units = std::min(units - 1, (int) std::floor(units * peer_bw / (main_bw + peer_bw)));
    return peer_units * 4 < units ? 0 : hk - peer_units * unit;
}

// The stream-time saving (seconds) before the split displaces any experts from the peer.
inline double gdn_stream_saving(double bytes, double main_bw, double peer_bw, int max_t) {
    constexpr double kMainEff = 0.71, kTokGrowth = 0.71;
    const double expected = std::max(1.0, (max_t + 2) / 3.0);
    return bytes / (kMainEff * main_bw) - kTokGrowth * (expected - 1.0) * bytes / peer_bw;
}

}  // namespace basalt::core::verify_detail
