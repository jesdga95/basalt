// src/models/qwen4exp/kernels/hc_fp8_mix_up.cuh - the up products of hc_fp8_mix.cu, with the gate and mix
// epilogue (ported from NInfer, Apache-2.0: see hc_fp8_mix.cu's head and THIRD_PARTY_LICENSES).
#pragma once

#include "hc_fp8_mix_encoded.cuh"

#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/pdl.hpp"

namespace basalt::kernels {
namespace {

// ---- the up products --------------------------------------------------------------------------------------------

template <class Sg, int Tokens>
struct GroupedUpSchedule : Fp8A8MmaSchedule<Tokens, 128, Sg::kUpGroup, Tokens / 16, 8, 2, 2, Cache::cg,
                                            Cache::ca, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast> {
    static constexpr int kStages = Sg::kRank == Sg::kUpGroup ? 1 : 2;
    static constexpr int kScaleOffset = kStages * (Tokens + 128) * Sg::kUpGroup;
    static constexpr int kWeightScaleOffset = kScaleOffset + Tokens * (Sg::kRank / Sg::kUpGroup) * 4;
    static constexpr int kNormalizedOffset = kWeightScaleOffset + 128 * 2;
    static constexpr int kSharedBytes = kNormalizedOffset + Tokens * 128 * 2;
};

// Each CTA owns 128 up rows (32 consecutive output features across 4 streams), matching one q8_1 block.
// Constant weights and row scales stage before wait_for_dependencies().
// Encoded route (`!Latent`): reads finish_small_down's E4M3 codes and scales via cp.async.
// Stream route (`Latent`): quantizes up to two FP32 latent rows in place and copies staged R' rows to `updated`.
template <class Sg, int Tokens, bool Latent, bool Compact = Latent>
__global__ __launch_bounds__(256, 2) void grouped_up_kernel(const std::uint8_t* input, const float* input_scales,
                                                            const std::uint8_t* weights, const Bf* weight_scales,
                                                            UpOutput output, const float* latent, const float* staged,
                                                            float* updated) {
    using S = GroupedUpSchedule<Sg, Tokens>;
    constexpr int Rows = S::kBlockRows, Group = Sg::kUpGroup, Groups = Sg::kRank / Group;
    constexpr int Threads = S::kThreads;
    static_assert(Sg::kRank == Group && Groups == 1 && Rows == 128 && Threads == 256 && Tokens == 16);
    static_assert(A8UpEpilogue<>::template kSharedBytes<S> <= S::kScaleOffset);
    auto* shared = shared_storage<S::kSharedBytes>();
    auto* x = shared;
    auto* w = shared + S::kStages * Tokens * Group;
    auto* scales = reinterpret_cast<float*>(shared + S::kScaleOffset);
    auto* row_scales = reinterpret_cast<Bf*>(shared + S::kWeightScaleOffset);
    auto* normalized = reinterpret_cast<Bf*>(shared + S::kNormalizedOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = (int) blockIdx.x * Rows;
    if constexpr (!Latent) {
        const int c0 = (int) blockIdx.y * Tokens;
        input += (std::size_t) c0 * Sg::kRank;
        input_scales += (std::size_t) c0;
        output.z += (std::int64_t) c0 * Sg::kTotal;
        output.x += (std::int64_t) c0 * Sg::kWidth;
        if (output.xq != nullptr) output.xq += (std::size_t) c0 * (Sg::kWidth / 32);
        if (output.tap_bf16 != nullptr) output.tap_bf16 += (std::int64_t) c0 * output.tap_ld;
        output.columns = min(Tokens, output.columns - c0);
    }

    // Weights and row scales are constant and independent of the preceding down/finish kernel.
#pragma unroll
    for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
        const int row = tid / (Group / 16) + i * Threads / (Group / 16);
        const int k = tid % (Group / 16) * 16;
        const int parent = row / (Rows / 4) * Sg::kWidth + row_begin / 4 + row % (Rows / 4);
        cp_async<16, Cache::cg>(w + row * Group + fp8_mma_shared_byte<S>(row, k),
                                weights + parent * Sg::kRank + k);
    }
    if (tid < 16) {
        const int stream = tid / 4, chunk = tid % 4;
        cp_async<16, Cache::ca>(row_scales + stream * (Rows / Sg::kStreams) + chunk * 8,
                                weight_scales + stream * Sg::kWidth + row_begin / Sg::kStreams + chunk * 8);
    }
    cp_commit();
    if (tid == 0) trigger_dependents();
    // On the small encoded path all of W fits in registers. Form its MMA fragments
    // while the preceding grid finishes the activations, in the same K order.
    unsigned a[Group / 32][4];
    if constexpr (Compact && !Latent) {
        cp_wait<0>();
        __syncthreads();
        const int row = warp * 16 + (lane & 15);
#pragma unroll
        for (int m = 0; m < Group / 32; ++m) {
            const int wk = fp8_mma_shared_byte<S>(row, m * 32 + (lane >> 4) * 16);
            ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], smem_addr(w + row * Group + wk));
        }
    }
    wait_for_dependencies();

    {
        const int token = tid / 16, stream = (tid / 4) % 4, c = tid % 4;
        const bool valid = token < output.columns;
        cp_async_zfill<16, Cache::ca>(
            normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / Sg::kStreams) + c * 8, token),
            output.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams +
                c * 8,
            valid ? 16 : 0);
    }
    if constexpr (!Latent) {
        const int row = tid / (Group / 16);
        const int k = (tid % (Group / 16)) * 16;
        const bool valid = row < output.columns;
        cp_async_zfill<16, Cache::ca>(x + row * Group + fp8_mma_shared_byte<S>(row, k),
                                      input + (std::size_t) (valid ? row : 0) * Sg::kRank + k, valid ? 16 : 0);
        if (tid < Tokens / 4) {
            const int bytes = min(16, max(0, (output.columns - tid * 4) * 4));
            cp_async_zfill<16, Cache::ca>(scales + tid * 4, input_scales + (bytes ? tid * 4 : 0), bytes);
        }
        cp_commit();
    } else {
        cp_commit();
        static_assert(hi::kStreamKernelColumns == 2 && Compact);
        __shared__ float maxima[2][8];
        const int cols = output.columns;
        float lv[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (k < cols) {
                lv[k] = latent[(std::size_t) k * Sg::kRank + tid];
                const float m = warp_magnitude_max(fmaxf(0.F, fabsf(lv[k])));
                if (lane == 0) maxima[k][warp] = m;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            if (k < cols) {
                float mx = maxima[k][0];
#pragma unroll
                for (int i = 1; i < 8; ++i) mx = fmaxf(mx, maxima[k][i]);
                const float scale = mx > 0 ? mx / 448.F : 0.F;
                const float inv = scale > 0 ? 1.F / scale : 0.F;
                x[k * Group + fp8_mma_shared_byte<S>(k, tid)] =
                    __nv_cvt_float_to_fp8(lv[k] * inv, __NV_SATFINITE, __NV_E4M3);
                if (tid == 0) scales[k] = scale;
            }
        }
        // Every ldmatrix reads eight rows, including the unused rows of a short window.
        if (tid >= cols * (Group / 16) && tid < 8 * (Group / 16))
            reinterpret_cast<uint4*>(x)[tid] = make_uint4(0, 0, 0, 0);
        if (staged != nullptr) {
            for (int i = tid; i < Rows * cols; i += Threads) {
                const int t = i / Rows, stream = (i % Rows) / (Rows / Sg::kStreams), f = i % (Rows / Sg::kStreams);
                const std::int64_t at = std::int64_t(t) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams + f;
                updated[at] = staged[at];
            }
        }
    }
    cp_wait<0>();
    __syncthreads();
    if constexpr (Compact) {
        // The transposed tile assigns two features and two tokens to each lane.
        // Keep gates separate from the MMA operands until every warp has consumed the weights.
        __shared__ float gates[8 * Rows];
        float v[4]{};
        if constexpr (Latent) {
            fp8_mma_compute_stage_compact_x<S>(x, w, v, warp, lane);
        } else {
#pragma unroll
            for (int m = 0; m < Group / 32; ++m) {
                const int token = lane & 7;
                const int xk = fp8_mma_shared_byte<S>(token, m * 32 + ((lane >> 3) & 1) * 16);
                unsigned b0, b1;
                ldmatrix_x2(b0, b1, smem_addr(x + token * Group + xk));
                mma_fp8_e4m3(v[0], v[1], v[2], v[3], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1);
            }
        }
        const int r0 = warp * 16 + (lane >> 2);
        const int t0 = 2 * (lane & 3);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = r0 + 8 * i;
            const float scale = __bfloat162float(row_scales[r]);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int t = t0 + j;
                if (t < output.columns) {
                    const float z = __bfloat162float(normalized[A8UpEpilogue<>::template at<Tokens>(r, t)]);
                    const float val = fmaf(v[2 * i + j], scales[t], 0.F);
                    gates[A8UpEpilogue<>::template at<8>(r, t)] = sigmoid(val * scale) * z;
                }
            }
        }
        __syncthreads();
        A8UpEpilogue<>::template write_mixed<8>(output, gates, row_begin, 0, warp, lane);
    } else {
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S>(x, w, value, warp, lane);
        float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0 = scales[token];
            const float s1 = scales[token + 8];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        // Wait until all warps finish reading `x` and `w` before the epilogue writes into `shared`.
        __syncthreads();
        const auto load = [&](int row, int token, int) {
            const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(row, token));
            return typename A8UpEpilogue<>::GateInput{__bfloat1622float2(z),
                                                      __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + row))};
        };
        A8UpEpilogue<>::template finish<S, true>(output, shared, sum, row_begin, 0, load);
    }
}

// Weight-cached wide up kernel for m > 80: stages w_up (128 x 256 = 32 KiB) and its 128 BF16 row scales once into
// SMEM before wait_for_dependencies(), then sweeps Chunks sub-tiles of 16 tokens while aliasing x and epi.
template <class Sg, int Chunks>
__global__ __launch_bounds__(256, 2) void grouped_up_wide_kernel(const std::uint8_t* input, const float* input_scales,
                                                                 const std::uint8_t* weights, const Bf* weight_scales,
                                                                 UpOutput output) {
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr int Rows = S::kBlockRows, Group = Sg::kUpGroup, Tokens = 16, Threads = S::kThreads;
    static_assert(Sg::kRank == Group && Rows == 128 && Threads == 256);
    constexpr int kWBytes = Rows * Group;                               // 32768 B
    constexpr int kXBytes = Tokens * Group;                             // 4096 B
    constexpr int kEpiBytes = Rows * Tokens * 4;                        // 8192 B
    constexpr int kXOrEpiBytes = kXBytes > kEpiBytes ? kXBytes : kEpiBytes;
    constexpr int kNormBytes = Tokens * Rows * 2;                       // 4096 B
    constexpr int kScaleBytes = Tokens * 4;                             // 64 B
    constexpr int kRowScaleBytes = Rows * 2;                            // 256 B
    constexpr int kSharedBytes = kWBytes + kXOrEpiBytes + kNormBytes + kScaleBytes + kRowScaleBytes;   // 45376 B
    static_assert(kSharedBytes <= 48 * 1024);
    auto* shared = shared_storage<kSharedBytes>();
    auto* w = shared;
    auto* x = w + kWBytes;
    auto* epi = x;
    auto* normalized = reinterpret_cast<Bf*>(x + kXOrEpiBytes);
    auto* scales = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(normalized) + kNormBytes);
    auto* row_scales = reinterpret_cast<Bf*>(reinterpret_cast<unsigned char*>(scales) + kScaleBytes);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = (int) blockIdx.x * Rows;
    // Stage constant weights and row scales once before wait_for_dependencies().
#pragma unroll
    for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
        const int row = tid / (Group / 16) + i * Threads / (Group / 16);
        const int k = tid % (Group / 16) * 16;
        const int parent = row / (Rows / 4) * Sg::kWidth + row_begin / 4 + row % (Rows / 4);
        cp_async<16, Cache::cg>(w + row * Group + fp8_mma_shared_byte<S>(row, k),
                                weights + parent * Sg::kRank + k);
    }
    if (tid < 16) {
        const int stream = tid / 4, chunk = tid % 4;
        cp_async<16, Cache::ca>(row_scales + stream * (Rows / Sg::kStreams) + chunk * 8,
                                weight_scales + stream * Sg::kWidth + row_begin / Sg::kStreams + chunk * 8);
    }
    cp_commit();
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    const int total_columns = output.columns;
    const auto load = [&](int row, int token, int) {
        const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(row, token));
        return typename A8UpEpilogue<>::GateInput{__bfloat1622float2(z),
                                                  __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + row))};
    };
#pragma unroll 1
    for (int ch = 0; ch < Chunks; ++ch) {
        const int c0 = ((int) blockIdx.y * Chunks + ch) * Tokens;
        if (c0 >= total_columns) break;
        const int cols = min(Tokens, total_columns - c0);
        const std::uint8_t* const inp = input + (std::size_t) c0 * Sg::kRank;
        const float* const isc = input_scales + (std::size_t) c0;
        UpOutput sub_out{output.z + (std::int64_t) c0 * Sg::kTotal, output.x + (std::int64_t) c0 * Sg::kWidth,
                         output.xq != nullptr ? output.xq + (std::size_t) c0 * (G::kWidth / 32) : nullptr,
                         output.tap_bf16 != nullptr ? output.tap_bf16 + (std::int64_t) c0 * output.tap_ld : nullptr,
                         output.tap_ld, cols};
        if (ch > 0) __syncthreads();
        {
            const int row = tid / (Group / 16);
            const int k = (tid % (Group / 16)) * 16;
            const bool valid = row < cols;
            cp_async_zfill<16, Cache::ca>(x + row * Group + fp8_mma_shared_byte<S>(row, k),
                                          inp + (std::size_t) (valid ? row : 0) * Sg::kRank + k, valid ? 16 : 0);
        }
        if (tid < Tokens / 4) {
            const int bytes = min(16, max(0, (cols - tid * 4) * 4));
            cp_async_zfill<16, Cache::ca>(scales + tid * 4, isc + (bytes ? tid * 4 : 0), bytes);
        }
        {
            const int token = tid / 16, stream = (tid / 4) % 4, c = tid % 4;
            const bool valid = token < cols;
            cp_async_zfill<16, Cache::ca>(
                normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / Sg::kStreams) + c * 8, token),
                sub_out.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth +
                    row_begin / Sg::kStreams + c * 8,
                valid ? 16 : 0);
        }
        cp_commit();
        cp_wait<0>();
        __syncthreads();
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S>(x, w, value, warp, lane);
        float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0 = scales[token];
            const float s1 = scales[token + 8];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        // `epi` aliases `x`: wait until all warps finish reading `x` in the MMA stage.
        __syncthreads();
        A8UpEpilogue<>::template finish<S, true>(sub_out, epi, sum, row_begin, 0, load);
    }
}

}  // namespace
}  // namespace basalt::kernels
