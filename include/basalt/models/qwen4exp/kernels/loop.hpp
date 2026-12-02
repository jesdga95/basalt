// include/basalt/models/qwen4exp/kernels/loop.hpp - the looped adapter's device tables (see basalt/models/qwen4exp/loop.hpp).
#pragma once

namespace basalt::kernels {

inline constexpr int kLoopLoraMaxRank = 16;    ///< the per-row LoRA kernels hold a row's rank in registers
inline constexpr int kLoopMixMaxRank = 128;    ///< the entry's and the mixers' low rank

/// One LoRA pair, folded: y[o] += sum_k b[o][k] * sum_j a[k][j] * x[j].  a is [rank, in], b is [out, rank].
struct LoopLora {
    const float* a = nullptr;
    const float* b = nullptr;
    int in = 0, out = 0, rank = 0;
    bool on() const { return a != nullptr; }
};

/// The workspace entry of one pass: R = A + gs (GRMS(M; norm_s) rms(A) - A) + gm (b . a . [GRMS(M); GRMS(A)]).
struct LoopEntry {
    const float* norm_s = nullptr;
    const float* norm_a = nullptr;
    const float* a = nullptr;    ///< [rank, 2 hc_dim]
    const float* b = nullptr;    ///< [hc_dim, rank]
    const float* gs = nullptr;   ///< [hc_dim], tanh already applied
    const float* gm = nullptr;   ///< [hc_dim]
    int rank = 0;
};

/// The cross-pass mixer of one (pass, core step): R = R + dk R + g (b . a . GRMS(M; norm)).
struct LoopMixer {
    const float* norm = nullptr;
    const float* a = nullptr;    ///< [rank, hc_dim]
    const float* b = nullptr;    ///< [hc_dim, rank]
    const float* g = nullptr;    ///< [hc_dim]
    const float* dk = nullptr;   ///< [hc_dim]
    int rank = 0;
};

}  // namespace basalt::kernels
