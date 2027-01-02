// src/prefill/moe_iq_internal.hpp - Shared layout and per-format launcher declarations for prefill_iq.
#pragma once

#include "basalt/prefill/moe_iq.hpp"

#include "basalt/ggml/ggml.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::iq::detail {

constexpr int AB = 80;              // 64 int8 codes + {d0, d1} + 8 B pad
constexpr int kThreads = 256;
constexpr int kOutRows = 256;       // weight rows per CTA tile
constexpr int kTileNr = kTileRows;  // 128
constexpr int kFmtCount = 8;

constexpr int T_Q2_K = GGML_TYPE_Q2_K;
constexpr int T_IQ1_S = GGML_TYPE_IQ1_S;
constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS;
constexpr int T_IQ2_XS = GGML_TYPE_IQ2_XS;
constexpr int T_IQ2_S = GGML_TYPE_IQ2_S;
constexpr int T_IQ3_XXS = GGML_TYPE_IQ3_XXS;
constexpr int T_IQ3_S = GGML_TYPE_IQ3_S;
constexpr int T_MXFP4 = GGML_TYPE_MXFP4;

struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};

inline size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 4) * 4 + 15) / 16 * 16; }

inline Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

inline int* item_counters(void* scratch, int n_expert) { return (int*) scratch + 4 * n_expert + 2; }

#if defined(__CUDACC__)
#define BASALT_IQ_HD __host__ __device__
#else
#define BASALT_IQ_HD
#endif

BASALT_IQ_HD constexpr int block_bytes(int t) {
    return t == T_Q2_K ? 84
         : t == T_IQ1_S ? 50
         : t == T_IQ2_XXS ? 66
         : t == T_IQ2_XS ? 74
         : t == T_IQ2_S ? 82
         : t == T_IQ3_XXS ? 98
         : t == T_IQ3_S ? 110
         : t == T_MXFP4 ? 136
         : 0;
}

inline int fmt_index(int t) {
    switch (t) {
        case T_Q2_K: return 0;
        case T_IQ1_S: return 1;
        case T_IQ2_XXS: return 2;
        case T_IQ2_XS: return 3;
        case T_IQ2_S: return 4;
        case T_IQ3_XXS: return 5;
        case T_IQ3_S: return 6;
        case T_MXFP4: return 7;
        default: return -1;
    }
}

using SetupFn = bool (*)(int& occ_gu, int& occ_dn);
using LaunchFn = void (*)(bool gu, unsigned grid, const Geom& g, int n_expert, const void* const* blobs,
                          const Tables& tb, const void* act, const int32_t* src, void* out, float* dm,
                          const int32_t* base_off, int* ctr, cudaStream_t s);

#define BASALT_DECLARE_IQ_FMT(name)                                                                                   \
    bool setup_iq_##name(int& occ_gu, int& occ_dn);                                                                   \
    void launch_iq_##name(bool gu, unsigned grid, const Geom& g, int n_expert, const void* const* blobs,              \
                          const Tables& tb, const void* act, const int32_t* src, void* out, float* dm,                \
                          const int32_t* base_off, int* ctr, cudaStream_t s);

BASALT_DECLARE_IQ_FMT(q2k)
BASALT_DECLARE_IQ_FMT(iq1s)
BASALT_DECLARE_IQ_FMT(iq2xxs)
BASALT_DECLARE_IQ_FMT(iq2xs)
BASALT_DECLARE_IQ_FMT(iq2s)
BASALT_DECLARE_IQ_FMT(iq3xxs)
BASALT_DECLARE_IQ_FMT(iq3s)
BASALT_DECLARE_IQ_FMT(mxfp4)

#undef BASALT_DECLARE_IQ_FMT

}  // namespace basalt::prefill::iq::detail
