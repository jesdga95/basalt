// src/models/qwen4exp/kernels/hc_fp8_mix_up.cuh - the up products of hc_fp8_mix.cu, with the gate and mix
// epilogue (ported from NInfer, Apache-2.0: see hc_fp8_mix.cu's head and THIRD_PARTY_LICENSES).
#pragma once

#include "hc_fp8_mix_io.cuh"

#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/pdl.hpp"

namespace basalt::kernels {
namespace {

// ---- the up products --------------------------------------------------------------------------------------------

template <class Sg, int Tokens>
struct GroupedUpSchedule : Fp8A8MmaSchedule<Tokens, 32, Sg::kUpGroup, Tokens / 16, 64 / Tokens, 2, 2, Cache::cg,
                                            Cache::ca, Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast> {
    static constexpr int kStages = Sg::kRank == Sg::kUpGroup ? 1 : 2;
    static constexpr int kScaleOffset = kStages * (Tokens + 32) * Sg::kUpGroup;
    static constexpr int kWeightScaleOffset = kScaleOffset + Tokens * (Sg::kRank / Sg::kUpGroup) * 4;
    static constexpr int kNormalizedOffset = kWeightScaleOffset + 32 * 2;
    static constexpr int kSharedBytes = kNormalizedOffset + Tokens * 32 * 2;
};

// Scales and normalized values enter shared memory with the first K group.
// Latent (the stream route): the rank vector arrives as FP32 values (finish_small_down's SiLU outputs) and is quantized
// here as finish_small_down quantizes it; the staged rows are copied to `updated`.
template <class Sg, int Tokens, bool Latent>
__global__ __launch_bounds__(128, 2) void grouped_up_kernel(const std::uint8_t* input, const float* input_scales,
                                                            const std::uint8_t* weights, const Bf* weight_scales,
                                                            UpOutput output, const float* latent, const float* staged,
                                                            float* updated) {
    using S = GroupedUpSchedule<Sg, Tokens>;
    constexpr int Rows = S::kBlockRows, Group = Sg::kUpGroup, Groups = Sg::kRank / Group;
    constexpr int Threads = S::kThreads;
    static_assert(Sg::kRank % Group == 0);
    static_assert(A8UpEpilogue<>::template kSharedBytes<S> <= S::kScaleOffset);
    auto* shared = shared_storage<S::kSharedBytes>();
    auto* x = shared;
    auto* w = x + S::kStages * Tokens * Group;
    auto* scales = reinterpret_cast<float*>(shared + S::kScaleOffset);
    auto* row_scales = reinterpret_cast<Bf*>(shared + S::kWeightScaleOffset);
    auto* normalized = reinterpret_cast<Bf*>(shared + S::kNormalizedOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows;
    if constexpr (!Latent) {   // blockIdx.y: the window's tile of Tokens columns (a column's products are its own)
        const int c0 = (int) blockIdx.y * Tokens;
        input += (std::size_t) c0 * Sg::kRank;
        input_scales += (std::size_t) c0 * Groups;
        output.z += (std::int64_t) c0 * Sg::kTotal;
        output.x += (std::int64_t) c0 * Sg::kWidth;
        output.columns = min(Tokens, output.columns - c0);
    }
    const auto stage_weight = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const int parent = row / (Rows / 4) * Sg::kWidth + row_begin / 4 + row % (Rows / 4);
            cp_async<16, Cache::cg>(w + (slot * Rows + row) * Group + fp8_mma_shared_byte<S>(row, k),
                                    weights + parent * Sg::kRank + group * Group + k);
        }
    };
    const auto stage_input = [&](int slot, int group) {
#pragma unroll
        for (int i = 0; i < (Latent ? 0 : Tokens * (Group / 16) / Threads); ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const bool valid = row < output.columns;
            cp_async_zfill<16, Cache::ca>(x + (slot * Tokens + row) * Group + fp8_mma_shared_byte<S>(row, k),
                                          input + (valid ? row : 0) * Sg::kRank + group * Group + k, valid ? 16 : 0);
        }
        if (group == 0) {
            if (!Latent && tid < Tokens * Groups / 4) {
                const int bytes = min(16, max(0, (output.columns * Groups - tid * 4) * 4));
                cp_async_zfill<16, Cache::ca>(scales + tid * 4, input_scales + (bytes ? tid * 4 : 0), bytes);
            }
            if (tid < Sg::kStreams)
                cp_async<16, Cache::ca>(row_scales + tid * (Rows / Sg::kStreams),
                                        weight_scales + tid * Sg::kWidth + row_begin / Sg::kStreams);
            if (tid < Tokens * Sg::kStreams) {
                const int token = tid / Sg::kStreams, stream = tid % Sg::kStreams;
                const bool valid = token < output.columns;
                cp_async_zfill<16, Cache::ca>(
                    normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / Sg::kStreams), token),
                    output.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams,
                    valid ? 16 : 0);
            }
        }
    };
    const auto stage = [&](int slot, int group) {
        stage_weight(slot, group);
        stage_input(slot, group);
        cp_commit();
    };
    // Weight reads are independent of the preceding down projection.
    stage_weight(0, 0);
    if constexpr (Groups > 1) stage_weight(1, 1);
    // the next kernel (the q8_1 rows, then the attention or the MoE) stages its weights while this one finishes
    if (threadIdx.x == 0) trigger_dependents();
    wait_for_dependencies();
    stage_input(0, 0);
    cp_commit();
    if constexpr (Latent) {
        // A warp handles a full rank vector, including its scale. The
        // wait for the weight tile also publishes the codes to the other warps.
        static_assert(Groups == 1 && Group == 32 * 8 && hi::kStreamKernelColumns <= Threads / 32);
        if (warp < output.columns) {
            const int k = 8 * lane;
            const float* src = latent + warp * Group + k;
            const float4 lo = load_vec<float4>(src), hi = load_vec<float4>(src + 4);
            const float2 v[4] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
            float m = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) m = fmaxf(m, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
            const float scale = warp_max(m) / 448.F;
            const float inverse = scale > 0 ? 1.F / scale : 0.F;
            alignas(8) std::uint16_t bits[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                bits[i] = __nv_cvt_float2_to_fp8x2(make_float2(v[i].x * inverse, v[i].y * inverse), __NV_SATFINITE, __NV_E4M3);
            store_vec(x + warp * Group + fp8_mma_shared_byte<S>(warp, k), load_vec<uint2>(bits));
            if (lane == 0) scales[warp] = scale;
        }
        if (staged != nullptr && tid < 32 * output.columns) {
            const int t = tid / 32, stream = tid % 32 / 8, f = tid % 8;
            const std::int64_t at = std::int64_t(t) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams + f;
            updated[at] = staged[at];
        }
    }
    if constexpr (Groups > 1) {
        stage_input(1, 1);
        cp_commit();
    }
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int group = 0; group < Groups; ++group) {
        const int slot = group % S::kStages;
        if (group + 2 <= Groups)
            cp_wait<1>();
        else
            cp_wait<0>();
        __syncthreads();
        float value[S::kMmaTokens][S::kMmaRows][4]{};
        fp8_mma_compute_stage<S>(x + slot * Tokens * Group, w + slot * Rows * Group, value, warp, lane);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
            const float s0 = scales[token * Groups + group];
            const float s1 = scales[(token + 8) * Groups + group];
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                sum[mt][mr][0] = fmaf(value[mt][mr][0], s0, sum[mt][mr][0]);
                sum[mt][mr][1] = fmaf(value[mt][mr][1], s0, sum[mt][mr][1]);
                sum[mt][mr][2] = fmaf(value[mt][mr][2], s1, sum[mt][mr][2]);
                sum[mt][mr][3] = fmaf(value[mt][mr][3], s1, sum[mt][mr][3]);
            }
        }
        __syncthreads();
        if (group + 2 < Groups) stage(slot, group + 2);
    }
    const auto load = [&](int row, int token, int) {
        const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(row, token));
        return typename A8UpEpilogue<>::GateInput{__bfloat1622float2(z),
                                                  __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + row))};
    };
    A8UpEpilogue<>::template finish<S, true>(output, shared, sum, row_begin, 0, load);
}

// Weight-cached wide up kernel for m > 80: stages w_up (32 x 256 = 8 KiB) and its 32 BF16 row scales once into SMEM
// before wait_for_dependencies(), then sweeps Chunks sub-tiles of 16 tokens in ~15.1 KiB SMEM.
// Executes the exact GroupedUpSchedule<Sg, 16> MMA and A8UpEpilogue arithmetic bit for bit.
template <class Sg, int Chunks>
__global__ __launch_bounds__(128, 4) void grouped_up_wide_kernel(const std::uint8_t* input, const float* input_scales,
                                                                 const std::uint8_t* weights, const Bf* weight_scales,
                                                                 UpOutput output) {
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr int Rows = S::kBlockRows, Group = Sg::kUpGroup, Tokens = 16, Threads = S::kThreads;
    static_assert(Sg::kRank == Group && Rows == 32);
    constexpr int kWBytes = Rows * Group;                               // 8192 B
    constexpr int kXBytes = Tokens * Group;                             // 4096 B
    constexpr int kEpiBytes = Rows * Tokens * 4;                        // 2048 B
    constexpr int kNormBytes = Tokens * Rows * 2;                       // 1024 B
    constexpr int kScaleBytes = Tokens * 4;                             // 64 B
    constexpr int kRowScaleBytes = Rows * 2;                            // 64 B
    constexpr int kSharedBytes = kWBytes + kXBytes + kEpiBytes + kNormBytes + kScaleBytes + kRowScaleBytes;
    auto* shared = shared_storage<kSharedBytes>();
    auto* w = shared;
    auto* x = w + kWBytes;
    auto* epi = x + kXBytes;
    auto* normalized = reinterpret_cast<Bf*>(epi + kEpiBytes);
    auto* scales = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(normalized) + kNormBytes);
    auto* row_scales = reinterpret_cast<Bf*>(reinterpret_cast<unsigned char*>(scales) + kScaleBytes);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int row_begin = blockIdx.x * Rows;
    // Stage constant weights and row scales once before wait_for_dependencies().
#pragma unroll
    for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
        const int row = tid / (Group / 16) + i * Threads / (Group / 16);
        const int k = tid % (Group / 16) * 16;
        const int parent = row / (Rows / 4) * Sg::kWidth + row_begin / 4 + row % (Rows / 4);
        cp_async<16, Cache::cg>(w + row * Group + fp8_mma_shared_byte<S>(row, k),
                                weights + parent * Sg::kRank + k);
    }
    if (tid < Sg::kStreams)
        cp_async<16, Cache::ca>(row_scales + tid * (Rows / Sg::kStreams),
                                weight_scales + tid * Sg::kWidth + row_begin / Sg::kStreams);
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
        UpOutput sub_out{output.z + (std::int64_t) c0 * Sg::kTotal, output.x + (std::int64_t) c0 * Sg::kWidth, cols};
        if (ch > 0) __syncthreads();
#pragma unroll
        for (int i = 0; i < Tokens * (Group / 16) / Threads; ++i) {
            const int row = tid / (Group / 16) + i * Threads / (Group / 16);
            const int k = tid % (Group / 16) * 16;
            const bool valid = row < cols;
            cp_async_zfill<16, Cache::ca>(x + row * Group + fp8_mma_shared_byte<S>(row, k),
                                          inp + (valid ? row : 0) * Sg::kRank + k, valid ? 16 : 0);
        }
        if (tid < Tokens / 4) {
            const int bytes = min(16, max(0, (cols - tid * 4) * 4));
            cp_async_zfill<16, Cache::ca>(scales + tid * 4, isc + (bytes ? tid * 4 : 0), bytes);
        }
        if (tid < Tokens * Sg::kStreams) {
            const int token = tid / Sg::kStreams, stream = tid % Sg::kStreams;
            const bool valid = token < cols;
            cp_async_zfill<16, Cache::ca>(
                normalized + A8UpEpilogue<>::template at<Tokens>(stream * (Rows / Sg::kStreams), token),
                sub_out.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth + row_begin / Sg::kStreams,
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
        A8UpEpilogue<>::template finish<S, true>(sub_out, epi, sum, row_begin, 0, load);
    }
}

// Fused up product + Q8_1 quantization epilogue for m <= 16:
// Rows = 128 (32 features x 4 streams) -> 64 CTAs, 256 threads (1 warp T x 8 warps R).
// Each CTA owns one exact 32-element Q8_1 block for every token in the tile and writes xq directly from registers,
// eliminating the separate native_quantize_q8_1 launch and mixed global round-trip.
template <class Sg>
struct GroupedUpQ8Schedule : Fp8A8MmaSchedule<16, 128, Sg::kUpGroup, 1, 8, 2, 1, Cache::cg, Cache::ca,
                                              Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast> {
    static constexpr int kWBytes = 128 * Sg::kUpGroup;                        // 32768
    static constexpr int kXBytes = 16 * Sg::kUpGroup;                         // 4096
    static constexpr int kScaleOffset = kWBytes + kXBytes;                    // 36864
    static constexpr int kWeightScaleOffset = kScaleOffset + 16 * 4;          // 36928
    static constexpr int kNormalizedOffset = kWeightScaleOffset + 128 * 2;    // 37184
    static constexpr int kSharedBytes = kNormalizedOffset + 16 * 128 * 2;     // 41280
};

struct alignas(4) HcQ81Block {
    half2 ds;
    std::int8_t qs[32];
};
static_assert(sizeof(HcQ81Block) == 36);

template <class Sg, bool Latent>
__global__ __launch_bounds__(256, 2) void grouped_up_q8_kernel(const std::uint8_t* input, const float* input_scales,
                                                               const std::uint8_t* weights, const Bf* weight_scales,
                                                               UpOutput output, const float* latent, const float* staged,
                                                               float* updated, void* xq_out) {
    using S = GroupedUpQ8Schedule<Sg>;
    constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, Group = Sg::kUpGroup, Threads = S::kThreads;
    constexpr int Features = Rows / Sg::kStreams;   // 32
    static_assert(Sg::kRank == Group && Rows == 128 && Features == 32 && Threads == 256);
    static_assert(A8UpEpilogue<>::template kSharedBytes<S> <= S::kWBytes);
    auto* shared = shared_storage<S::kSharedBytes>();
    auto* w = shared;
    auto* x = w + S::kWBytes;
    auto* scales = reinterpret_cast<float*>(shared + S::kScaleOffset);
    auto* row_scales = reinterpret_cast<Bf*>(shared + S::kWeightScaleOffset);
    auto* normalized = reinterpret_cast<Bf*>(shared + S::kNormalizedOffset);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int feat0 = blockIdx.x * Features;
    // Stage weights + row scales before waiting on preceding kernel.
#pragma unroll
    for (int i = 0; i < Rows * (Group / 16) / Threads; ++i) {
        const int idx = tid + i * Threads;
        const int row = idx / (Group / 16);
        const int k = (idx % (Group / 16)) * 16;
        const int parent = (row / Features) * Sg::kWidth + feat0 + (row % Features);
        cp_async<16, Cache::cg>(w + row * Group + fp8_mma_shared_byte<S>(row, k),
                                weights + parent * Sg::kRank + k);
    }
    if (tid < Rows / 8) {
        const int stream = tid / 4, ch = tid % 4;
        cp_async<16, Cache::ca>(row_scales + tid * 8,
                                weight_scales + stream * Sg::kWidth + feat0 + ch * 8);
    }
    cp_commit();
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    if constexpr (!Latent) {
#pragma unroll
        for (int i = 0; i < Tokens * (Group / 16) / Threads; ++i) {
            const int idx = tid + i * Threads;
            const int row = idx / (Group / 16);
            const int k = (idx % (Group / 16)) * 16;
            const bool valid = row < output.columns;
            cp_async_zfill<16, Cache::ca>(x + row * Group + fp8_mma_shared_byte<S>(row, k),
                                          input + (valid ? row : 0) * Sg::kRank + k, valid ? 16 : 0);
        }
        if (tid < Tokens / 4) {
            const int bytes = min(16, max(0, (output.columns - tid * 4) * 4));
            cp_async_zfill<16, Cache::ca>(scales + tid * 4, input_scales + (bytes ? tid * 4 : 0), bytes);
        }
    }
    {
        const int token = tid / 16, stream = (tid / 4) % 4, ch = tid % 4;
        const bool valid = token < output.columns;
        cp_async_zfill<16, Cache::ca>(
            normalized + A8UpEpilogue<>::template at<Tokens>(stream * Features + ch * 8, token),
            output.z + std::int64_t(valid ? token : 0) * Sg::kTotal + stream * Sg::kWidth + feat0 + ch * 8,
            valid ? 16 : 0);
    }
    cp_commit();
    if constexpr (Latent) {
        __shared__ float maxima[8];
        for (int t = 0; t < output.columns; ++t) {
            const float v = latent[t * Sg::kRank + tid];
            const float m = warp_max(fabsf(v));
            if (lane == 0) maxima[warp] = m;
            __syncthreads();
            float maximum = maxima[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) maximum = fmaxf(maximum, maxima[i]);
            const float scale = maximum > 0 ? maximum / 448.F : 0.F;
            const float inverse = scale > 0 ? 1.F / scale : 0.F;
            x[t * Group + fp8_mma_shared_byte<S>(t, tid)] = __nv_cvt_float_to_fp8(v * inverse, __NV_SATFINITE, __NV_E4M3);
            if (tid == 0) scales[t] = scale;
            __syncthreads();
        }
        if (staged != nullptr) {
            for (int idx = tid; idx < Rows * output.columns; idx += Threads) {
                const int t = idx / Rows, rem = idx % Rows, stream = rem / Features, f = rem % Features;
                const std::int64_t at = std::int64_t(t) * Sg::kTotal + stream * Sg::kWidth + feat0 + f;
                updated[at] = staged[at];
            }
        }
    }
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
    __syncthreads();   // w and x are fully consumed; alias shared[0..8192) for gated outputs
    auto* c = reinterpret_cast<float*>(shared);
    const auto store = [&](int r, int t, int token, float v0, float v1) {
        if (token < output.columns) {
            const auto z = load_vec<Pair>(normalized + A8UpEpilogue<>::template at<Tokens>(r, t));
            const auto zf = __bfloat1622float2(z);
            const auto wsf = __bfloat1622float2(*reinterpret_cast<const Pair*>(row_scales + r));
            *reinterpret_cast<float2*>(c + A8UpEpilogue<>::template at<Tokens>(r, t)) =
                make_float2(sigmoid(v0 * wsf.x) * zf.x, sigmoid(v1 * wsf.y) * zf.y);
        }
    };
#pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int t = mt * 16 + (lane >> 2);
#pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp * S::kWarpRows + mr * 8 + 2 * (lane & 3);
            const auto& v = sum[mt][mr];
            store(r, t, t, v[0], v[1]);
            store(r, t + 8, t + 8, v[2], v[3]);
        }
    }
    __syncthreads();
    auto* xq = reinterpret_cast<HcQ81Block*>(xq_out);
    constexpr int kBlocksPerRow = Sg::kWidth / 32;
    for (int t = warp; t < output.columns; t += 8) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) acc += c[A8UpEpilogue<>::template at<Tokens>(s * Features + lane, t)];
        const float xi = acc * .25F;
        output.x[std::int64_t(t) * Sg::kWidth + feat0 + lane] = xi;
        if (xq != nullptr) {
            // Exact match to native_quantize_q8_1_kernel (built with --use_fast_math, __shfl_xor_sync)
            const float amax = warp_max(fabsf(xi));
            const float wsum = warp_sum(xi);
            const float d_raw = __fdividef(amax, 127.0f);
            const float d = fabsf(d_raw) > 65504.0f ? copysignf(65504.0f, d_raw) : d_raw;
            const float s_fin = fabsf(wsum) > 65504.0f ? copysignf(65504.0f, wsum) : wsum;
            int8_t qi = 0;
            if (amax != 0.0f) {
                const float q = roundf(__fdividef(xi, d));
                qi = (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
            }
            HcQ81Block& blk = xq[t * kBlocksPerRow + blockIdx.x];
            blk.qs[lane] = qi;
            if (lane == 0) blk.ds = make_half2(__float2half(d), __float2half(s_fin));
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
