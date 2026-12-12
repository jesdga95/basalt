// src/models/qwen4exp/kernels/hc_fp8_mix.cu - the hyper-connection read of a verify window at the 2048-wide shape (hc_lr 256)
// as NInfer's FP8 gated-residual mix chain (Apache-2.0, see THIRD_PARTY_LICENSES), ported verbatim from ninfer
// src/ops/gated_residual/mix/fp8/rtx5090/{fused_prefill.cuh (combine_stream_encode), small.cuh (down_small,
// finish_small_down, grouped_up_kernel), shapes/fused_h2048.cu} and
// mix/fp8/kernel/output.cuh.  The stream route of a few tokens is Basalt's: NInfer's (small_mix.cuh) computes in BF16 on
// CUDA cores, so a token's bits would depend on its window's size.
//
// The matrices are the pack's hc_fp8 copies (E4M3 codes, one BF16 scale a row, rounded once from the checkpoint's BF16).
// The chain at m tokens:
//   m <= 2:   combine_stream_down (the encoded route's combine, codes, down product and SiLU in one kernel) +
//             grouped_up_kernel quantizing the rank vector itself: the same bits as the route below
//   m > 2:    combine_stream_encode (R', the norms, E4M3 codes per K segment, injection dots) + down_small (TMA) +
//             finish_small_down (silu, E4M3 rank vector) + the up product with the fused gate/mix epilogue:
//             grouped_up_kernel in tiles of 16 columns
// Every width takes the same K segments (16 a stream row) and the same up kernel: a token's bits do not depend on its
// window.
//
// Where Basalt's state differs from NInfer's, only the loads and stores at the boundary change: the residual R and
// the block output are FP32 rows (the block output may be the routed experts' combine, formed here), the injection
// coefficients are carried raw (gate 2 sigmoid(inj / 4) applied where read), the norm gain is the FP32 (1 + w), the
// normalized rows the epilogues read are a BF16 copy the combine writes, and the mixed rows are FP32.
#include "basalt/log.hpp"
#include "basalt/kernels/fp8_tma/fp8_gemm.cuh"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "hc_fp8_mix_internal.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace basalt::kernels {
namespace {
using namespace fp8_tma;
using Bf = __nv_bfloat16;
using Pair = __nv_bfloat162;

template <int Width, int Rank>
struct Geometry {
    static constexpr int kWidth = Width, kRank = Rank, kStreams = 4;
    static constexpr int kTotal = Width * kStreams;
};
namespace hi = hc_fp8_mix_internal;
using Hc2048 = Geometry<hi::kWidth, hi::kRank>;
using G = Hc2048;
static_assert(G::kStreams == hi::kStreams && G::kTotal == hi::kTotal);

constexpr int kMaxColumns = 512;   // NInfer's fused medium route (kMedium)

// ---- Basalt's inputs ------------------------------------------------------------------------------------------------

enum class Mode { None, Block, Parts };   // R' = R; R + bo * gate; R + (sum_j w_j parts_j + shared) * gate

struct Inputs {
    const float* R;
    float* R_out;
    const float* bo;        // [m][H]
    const float* c_parts;   // [m][c_k][H]
    const float* c_w;       // [m][c_k]
    const float* c_shared;  // [m][H] or null
    int c_k;
    const float* inj_prev;  // [m][4], raw
    const float* w_norm;    // [4H], (1 + w)
    float epsilon;
    int columns;
};

__device__ __forceinline__ float gate_of(const Inputs& o, int row) { return 2.F * sigmoid(o.inj_prev[row] * .25F); }

// Eight consecutive block-output values of token t at feature d.
template <Mode M>
__device__ __forceinline__ void block8(const Inputs& o, int t, int d, float (&b)[8]) {
    if constexpr (M == Mode::Block) {
        const float4 lo = load_vec<float4>(o.bo + (std::int64_t) t * G::kWidth + d);
        const float4 hi = load_vec<float4>(o.bo + (std::int64_t) t * G::kWidth + d + 4);
        b[0] = lo.x; b[1] = lo.y; b[2] = lo.z; b[3] = lo.w; b[4] = hi.x; b[5] = hi.y; b[6] = hi.z; b[7] = hi.w;
    } else if constexpr (M == Mode::Parts) {
        const float* p = o.c_parts + (std::int64_t) t * o.c_k * G::kWidth + d;
        const float* w = o.c_w + t * o.c_k;
        float4 lo = load_vec<float4>(p), hi = load_vec<float4>(p + 4);
        const float w0 = w[0];
        b[0] = lo.x * w0; b[1] = lo.y * w0; b[2] = lo.z * w0; b[3] = lo.w * w0;
        b[4] = hi.x * w0; b[5] = hi.y * w0; b[6] = hi.z * w0; b[7] = hi.w * w0;
        for (int j = 1; j < o.c_k; ++j) {
            lo = load_vec<float4>(p + (std::int64_t) j * G::kWidth);
            hi = load_vec<float4>(p + (std::int64_t) j * G::kWidth + 4);
            const float wj = w[j];
            b[0] = fmaf(lo.x, wj, b[0]); b[1] = fmaf(lo.y, wj, b[1]); b[2] = fmaf(lo.z, wj, b[2]); b[3] = fmaf(lo.w, wj, b[3]);
            b[4] = fmaf(hi.x, wj, b[4]); b[5] = fmaf(hi.y, wj, b[5]); b[6] = fmaf(hi.z, wj, b[6]); b[7] = fmaf(hi.w, wj, b[7]);
        }
        if (o.c_shared != nullptr) {
            lo = load_vec<float4>(o.c_shared + (std::int64_t) t * G::kWidth + d);
            hi = load_vec<float4>(o.c_shared + (std::int64_t) t * G::kWidth + d + 4);
            b[0] += lo.x; b[1] += lo.y; b[2] += lo.z; b[3] += lo.w; b[4] += hi.x; b[5] += hi.y; b[6] += hi.z; b[7] += hi.w;
        }
    }
}

// The block output of token t at features d, d + 1 when it is the routed experts' combine, as block8 forms it: every
// pick's loads issued together (at most kMaxParts picks).
constexpr int kMaxParts = 16;
__device__ __forceinline__ float2 parts2(const Inputs& o, int t, int d) {
    const float* p = o.c_parts + (std::int64_t) t * o.c_k * G::kWidth + d;
    const float* w = o.c_w + t * o.c_k;
    float2 x[kMaxParts];
    float wj[kMaxParts];
#pragma unroll
    for (int j = 0; j < kMaxParts; ++j)
        if (j < o.c_k) {
            x[j] = load_vec<float2>(p + (std::int64_t) j * G::kWidth);
            wj[j] = w[j];
        }
    float2 sh{};
    if (o.c_shared != nullptr) sh = load_vec<float2>(o.c_shared + (std::int64_t) t * G::kWidth + d);
    float2 b{x[0].x * wj[0], x[0].y * wj[0]};
#pragma unroll
    for (int j = 1; j < kMaxParts; ++j)
        if (j < o.c_k) {
            b.x = fmaf(x[j].x, wj[j], b.x);
            b.y = fmaf(x[j].y, wj[j], b.y);
        }
    if (o.c_shared != nullptr) {
        b.x += sh.x;
        b.y += sh.y;
    }
    return b;
}

// combine_pack: eight values of residual row `row` (token t, stream row % 4) at feature d, updated; `dest` takes them
// (null: none).  Adds their squares to sum.  `formed`: the token's block output row, formed already (Mode::Parts).
template <Mode M>
__device__ __forceinline__ void combine8(const Inputs& o, int t, std::int64_t row, int d, float (&v)[8], float& sum,
                                         float* dest, const float* formed = nullptr) {
    const float* in = o.R + row * G::kWidth + d;
    const float4 lo = load_vec<float4>(in), hi = load_vec<float4>(in + 4);
    v[0] = lo.x; v[1] = lo.y; v[2] = lo.z; v[3] = lo.w; v[4] = hi.x; v[5] = hi.y; v[6] = hi.z; v[7] = hi.w;
    if constexpr (M != Mode::None) {
        float b[8];
        if (formed != nullptr) {
            const float4 blo = load_vec<float4>(formed + d), bhi = load_vec<float4>(formed + d + 4);
            b[0] = blo.x; b[1] = blo.y; b[2] = blo.z; b[3] = blo.w; b[4] = bhi.x; b[5] = bhi.y; b[6] = bhi.z; b[7] = bhi.w;
        } else {
            block8<M>(o, t, d, b);
        }
        const float gate = gate_of(o, (int) row);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = fmaf(b[i], gate, v[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += v[i] * v[i];
    if (dest != nullptr) {
        store_vec(dest + row * G::kWidth + d, make_float4(v[0], v[1], v[2], v[3]));
        store_vec(dest + row * G::kWidth + d + 4, make_float4(v[4], v[5], v[6], v[7]));
    }
}

// normalize_pair over FP32 values and the FP32 gain (1 + w): the normalized BF16 words
__device__ __forceinline__ Bf16x8Pack normalize8(const float (&v)[8], const float* gain, float inverse) {
    const float4 g0 = load_vec<float4>(gain), g1 = load_vec<float4>(gain + 4);
    const float w[8]{g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    Bf16x8Pack r;
#pragma unroll
    for (int p = 0; p < 4; ++p)
        r.pair[p] = __floats2bfloat162_rn(v[2 * p] * inverse * w[2 * p], v[2 * p + 1] * inverse * w[2 * p + 1]);
    return r;
}

// ---- outputs (mix/fp8/kernel/output.cuh) ----------------------------------------------------------------------------

struct UpOutput {
    const Bf* z;     // the normalized rows, BF16 [m][4H]
    float* x;        // the mixed rows, FP32 [m][H]
    int columns;
};

// Store adjacent FP32 sigmoid values in 8-feature groups. Rotate the shared-memory bank groups by feature block so MMA
// writers and output readers can use vectors.
struct PackedGateOutput {
    template <int Tokens>
    __device__ static int at(int row, int token) {
        static_assert(Tokens % 8 == 0);
        return ((row / 8) * (Tokens / 8) + token / 8) * 64 + ((token % 8) ^ ((row / 8) % 4)) * 8 + row % 8;
    }

    template <class S>
    __device__ static void store(UpOutput o, const float* shared, int first, int token0) {
        constexpr int Features = S::kBlockRows / G::kStreams;
        constexpr int Tokens = S::kBlockTokens, Vectors = Features / 8;
        static_assert(S::kBlockRows % (G::kStreams * 8) == 0);
        for (int i = threadIdx.x; i < Tokens * Vectors; i += S::kThreads) {
            const int t = i / Vectors, d = i % Vectors * 8;
            const auto token = std::int64_t(token0) + t;
            if (token < o.columns) {
                float2 acc[4]{};
#pragma unroll
                for (int stream = 0; stream < G::kStreams; ++stream) {
                    const auto* z = o.z + token * G::kTotal + stream * G::kWidth + first / G::kStreams + d;
                    const uint4 bits = load_vec<uint4>(z);
                    const auto residual = load_vec<Bf16x8Pack>(&bits);
                    const auto* source = shared + at<Tokens>(stream * Features + d, t);
                    const auto lo = load_vec<float4>(source);
                    const auto hi = load_vec<float4>(source + 4);
                    const float2 gates[4]{{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
#pragma unroll
                    for (int pair = 0; pair < 4; ++pair) {
                        const auto x = __bfloat1622float2(residual.pair[pair]);
                        acc[pair].x += __fmul_rn(gates[pair].x, x.x);
                        acc[pair].y += __fmul_rn(gates[pair].y, x.y);
                    }
                }
                float* out = o.x + token * G::kWidth + first / G::kStreams + d;
                store_vec(out, make_float4(acc[0].x * .25F, acc[0].y * .25F, acc[1].x * .25F, acc[1].y * .25F));
                store_vec(out + 4, make_float4(acc[2].x * .25F, acc[2].y * .25F, acc[3].x * .25F, acc[3].y * .25F));
            }
        }
    }
};

// Pairwise, 8x8 microtiles match A8 MMA lanes.
template <bool Coalesced = false>
struct A8UpEpilogue {
    struct GateInput {
        float2 normalized;
        float2 weight_scale;
    };

    template <class S>
    static constexpr int kSharedBytes = S::kBlockRows * S::kBlockTokens * 4;

    template <int Tokens>
    __device__ static int at(int r, int t) {
        static_assert(Tokens % 8 == 0);
        return ((r / 8) * (Tokens / 8) + t / 8) * 64 + (t % 8) * 8 + r % 8;
    }

    template <class S, bool GuardGates, class A, class LoadGateInput>
    __device__ __forceinline__ static void finish(UpOutput o, unsigned char* storage, A& values, int first, int token0,
                                                  LoadGateInput load) {
        constexpr int Rows = S::kBlockRows, Tokens = S::kBlockTokens, F = Rows / 4;
        static_assert(Rows % (4 * 8) == 0);
        const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
        auto* c = reinterpret_cast<float*>(storage);
        const auto store = [&](int r, int t, int token, float x, float y) {
            if (!GuardGates || token < o.columns) {
                const auto gate = load(r, t, token);
                *reinterpret_cast<float2*>(c + at<Tokens>(r, t)) =
                    make_float2(sigmoid(x * gate.weight_scale.x) * gate.normalized.x,
                                sigmoid(y * gate.weight_scale.y) * gate.normalized.y);
            }
        };
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int t = wt * S::kWarpTokens + mt * 16 + (lane >> 2);
            const int token = GuardGates ? token0 + t : min(token0 + t, o.columns - 1);
            const int next = GuardGates ? token0 + t + 8 : min(token0 + t + 8, o.columns - 1);
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                const int r = wr * S::kWarpRows + mr * 8 + 2 * (lane & 3);
                const auto& v = values[mt][mr];
                store(r, t, token, v[0], v[1]);
                store(r, t + 8, next, v[2], v[3]);
            }
        }
        __syncthreads();
        for (int tile = warp; tile < Tokens / 8 * (F / 8); tile += S::kThreads / 32) {
            const int t = tile / (F / 8) * 8 + (lane >> 2), d = tile % (F / 8) * 8 + 2 * (lane & 3);
            if (token0 + t < o.columns) {
                float2 sum{0, 0};
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const auto x = *reinterpret_cast<const float2*>(c + at<Tokens>(s * F + d, t));
                    sum.x += x.x;
                    sum.y += x.y;
                }
                *reinterpret_cast<float2*>(o.x + std::int64_t(token0 + t) * G::kWidth + first / 4 + d) =
                    make_float2(sum.x * .25F, sum.y * .25F);
            }
        }
    }

    template <class S, bool Full, class A>
    __device__ void finish_tile(UpOutput o, unsigned char* storage, A& values, int first, int token0, int, int) const {
        if constexpr (Coalesced) {
            constexpr int Tokens = S::kBlockTokens;
            const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
            const int wr = warp % S::kWarpsRows, wt = warp / S::kWarpsRows;
            auto* c = reinterpret_cast<float*>(storage);
#pragma unroll
            for (int mt = 0; mt < S::kMmaTokens; ++mt) {
                const int t = wt * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
                for (int mr = 0; mr < S::kMmaRows; ++mr) {
                    const int r = wr * S::kWarpRows + mr * 8 + 2 * (lane % 4);
                    const auto& v = values[mt][mr];
                    store_vec(c + PackedGateOutput::template at<Tokens>(r, t), make_float2(sigmoid(v[0]), sigmoid(v[1])));
                    store_vec(c + PackedGateOutput::template at<Tokens>(r, t + 8), make_float2(sigmoid(v[2]), sigmoid(v[3])));
                }
            }
            __syncthreads();
            // Full describes the encoded tile and can include private padding.
            PackedGateOutput::template store<S>(o, c, first, token0);
        } else {
            const auto load = [&](int row, int, int token) {
                constexpr int Features = S::kBlockRows / 4;
                const int stream = row / Features, d = first / 4 + row % Features;
                const auto z = load_vec<Pair>(o.z + (std::int64_t(token) * 4 + stream) * G::kWidth + d);
                return GateInput{__bfloat1622float2(z), make_float2(1.F, 1.F)};
            };
            finish<S, false>(o, storage, values, first, token0, load);
        }
    }
};

// ---- m > 2: the combine and the encoded down (fused_prefill.cuh, small.cuh) ---------------------------------------

template <int Parts, int Rows>
struct Segment : G {
    static constexpr int kSegmentPartitions = Parts, kSegmentK = kTotal / Parts;
    static constexpr int kSmallRows = Rows, kUpGroup = kRank;
    static constexpr bool kTokenMajorPartials = true;
};

// One CTA owns a stream. Each K segment supplies its scale and BF16 injection partials to the down reduction.
template <class S, Mode M, bool Inject>
__global__ __launch_bounds__(256) void combine_stream_encode(Inputs o, const Bf* weight, std::uint8_t* codes,
                                                             float* controls, Bf* normalized) {
    constexpr int H = S::kWidth, Parts = S::kSegmentPartitions, LocalParts = Parts / 4;
    static_assert(Parts >= 4 && Parts <= 32);
    constexpr int WarpsPerPart = 8 / LocalParts;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, t = blockIdx.x / 4, s = blockIdx.x % 4;
    const int start = (t * 4 + s) * H + tid * 8;
    float sum = 0;
    const int row = t * 4 + s;
    float v[8];
    // a programmatic launch: the down kernel's blocks are scheduled at once and wait for this grid themselves
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    combine8<M>(o, t, row, tid * 8, v, sum, M != Mode::None || o.R_out != o.R ? o.R_out : nullptr);
    __shared__ float sums[8], inverse, warp_maxima[8], warp_dots[4][8], segment_scales[LocalParts];
    sum = block_reduce_sum<256>(sum, sums);
    if (tid == 0) inverse = rsqrtf(sum * (1.F / H) + o.epsilon);
    __syncthreads();
    const Bf16x8Pack xn = normalize8(v, o.w_norm + s * H + tid * 8, inverse);
    store_vec(normalized + start, load_vec<uint4>(&xn));
    float2 x[4];
    float maximum = 0;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        x[p] = __bfloat1622float2(xn.pair[p]);
        maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
    }
    if constexpr (Inject) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto w = load_vec<Bf16x8Pack>(weight + (j * 4 + s) * H + tid * 8);
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) warp_dots[j][warp] = a;
        }
    }
    maximum = warp_max(maximum);
    if (lane == 0) warp_maxima[warp] = maximum;
    __syncthreads();
    const int part = warp / WarpsPerPart, idx = t * Parts + s * LocalParts + part;
    if (warp % WarpsPerPart == 0) {
        if (lane == 0) {
            maximum = warp_maxima[warp];
#pragma unroll
            for (int i = 1; i < WarpsPerPart; ++i) maximum = fmaxf(maximum, warp_maxima[warp + i]);
            controls[idx] = segment_scales[part] = maximum / 448.F;
        }
        if constexpr (Inject)
            if (lane < 4) {
                float a = warp_dots[lane][warp];
#pragma unroll
                for (int i = 1; i < WarpsPerPart; ++i) a += warp_dots[lane][warp + i];
                controls[o.columns * Parts + idx * 4 + lane] = a;
            }
    }
    __syncthreads();
    const float inv = segment_scales[part] > 0 ? 1.F / segment_scales[part] : 0;
    alignas(8) std::uint16_t bits[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x[p].x * inv, x[p].y * inv), __NV_SATFINITE, __NV_E4M3);
    store_vec(codes + start, load_vec<uint2>(bits));
}

// a stage for every K step of a partition (or 2 stages for wider tiles so SMEM stays compact):
// the first Ahead weight tiles are requested before the wait
template <class Sg, int Columns, int Stages = Sg::kSegmentK / 128>
struct SmallDownSchedule : Fp8A8TmaMmaSchedule<Columns, Sg::kSmallRows, 128, Columns / 16, Sg::kSmallRows / 16,
                                               Stages, 1> {};

// Every CTA owns one fixed row/K partition and publishes raw FP32 partials.  The first stages' weight tiles are requested
// before the wait (a programmatic launch loads them during the combine), the combine's codes after it.
template <class Sg, int Columns, int Stages = Sg::kSegmentK / 128>
__global__ __launch_bounds__(SmallDownSchedule<Sg, Columns, Stages>::kThreads, 1) void down_small(
    const __grid_constant__ Fp8TmaDescriptors maps, float* partials, int columns) {
    if (threadIdx.x == 0) trigger_dependents();
    using S = SmallDownSchedule<Sg, Columns, Stages>;
    constexpr int Rows = S::kBlockRows, K = S::kBlockK;
    constexpr int Steps = Sg::kSegmentK / K;
    static_assert(Sg::kSegmentK % K == 0 && Sg::kRank % Rows == 0);
    extern __shared__ __align__(128) unsigned char storage[];
    auto* x = storage;
    auto* w = x + Stages * Columns * K;
    auto* full = reinterpret_cast<std::uint64_t*>(storage + S::kStorageBytes);
    auto* empty = full + Stages;
    const int row = blockIdx.x / Sg::kSegmentPartitions * Rows;
    const int first_k = blockIdx.x % Sg::kSegmentPartitions * Steps;
    const int token0 = Sg::kTokenMajorPartials ? blockIdx.y * Columns : 0;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Stages; ++stage) {
            cta_mbarrier_init(full + stage, 1);
            cta_mbarrier_init(empty + stage, S::kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    // The weights are loaded before the dependency wait: they are written once at load and never by a kernel this
    // one can overlap.
    constexpr int Ahead = Stages < Steps ? Stages : Steps;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int kt = 0; kt < Ahead; ++kt) {
            cta_mbarrier_arrive_expect_tx(full + kt, (Columns + Rows) * K);
            tma_load_2d(w + kt * Rows * K, maps.weight.get(), (first_k + kt) * K, row, full + kt);
        }
    }
    wait_for_dependencies();
    if (threadIdx.x < S::kProducerThreads) {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int kt = 0; kt < Steps; ++kt) {
                const int stage = kt % Stages;
                if (kt >= Ahead) {
                    cta_mbarrier_wait(empty + stage, 1U ^ ((kt / Stages) & 1U));
                    cta_mbarrier_arrive_expect_tx(full + stage, (Columns + Rows) * K);
                    tma_load_2d(w + stage * Rows * K, maps.weight.get(), (first_k + kt) * K, row, full + stage);
                }
                tma_load_2d(x + stage * Columns * K, maps.activation.get(), (first_k + kt) * K, token0, full + stage);
            }
        }
        return;
    }
    const int warp = (threadIdx.x - S::kProducerThreads) / 32, lane = threadIdx.x % 32;
    float sum[S::kMmaTokens][S::kMmaRows][4]{};
#pragma unroll
    for (int kt = 0; kt < Steps; ++kt) {
        const int stage = kt % Stages;
        cta_mbarrier_wait(full + stage, (kt / Stages) & 1U);
        fp8_mma_compute_stage<S>(x + stage * Columns * K, w + stage * Rows * K, sum, warp, lane);
        cta_fence_reads_before_refill();
        __syncwarp();
        if (lane == 0) cta_mbarrier_arrive(empty + stage);
    }
#pragma unroll
    for (int mt = 0; mt < S::kMmaTokens; ++mt) {
        const int token = warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + lane / 4;
#pragma unroll
        for (int mr = 0; mr < S::kMmaRows; ++mr) {
            const int r = warp % S::kWarpsRows * S::kWarpRows + mr * 8 + 2 * (lane % 4);
            constexpr int TokenStride = Sg::kTokenMajorPartials ? Sg::kSegmentPartitions * Sg::kRank : Rows;
            const int part = blockIdx.x % Sg::kSegmentPartitions;
            auto* out = Sg::kTokenMajorPartials
                            ? partials + ((token0 + token) * Sg::kSegmentPartitions + part) * Sg::kRank + row + r
                            : partials + blockIdx.x * Columns * Rows + token * Rows + r;
            if (token0 + token < columns)
                *reinterpret_cast<float2*>(out) = make_float2(sum[mt][mr][0], sum[mt][mr][1]);
            if (token0 + token + 8 < columns)
                *reinterpret_cast<float2*>(out + 8 * TokenStride) = make_float2(sum[mt][mr][2], sum[mt][mr][3]);
        }
    }
}

template <class Sg>
inline int down_control_elements(int columns, bool injection) {
    return columns * Sg::kSegmentPartitions * (injection ? Sg::kStreams + 1 : 1);
}

// The compact TMA route puts every rank row of a token/partition together.  `injection` takes the raw dots.
template <class Sg, bool Injection, int PartialColumns>
__global__ __launch_bounds__(Sg::kUpGroup) void finish_small_down(const float* partial, const Bf* weights,
                                                                  const float* control, std::uint8_t* codes,
                                                                  float* scales, float* injection, int columns) {
    if (threadIdx.x == 0) trigger_dependents();
    wait_for_dependencies();
    const int tid = threadIdx.x, token = blockIdx.y, group = blockIdx.x;
    const int row = group * Sg::kUpGroup + tid;
    float sum = 0;
#pragma unroll
    for (int part = 0; part < Sg::kSegmentPartitions; ++part) {
        const int index = (token * Sg::kSegmentPartitions + part) * Sg::kRank + row;
        sum = fmaf(partial[index], control[token * Sg::kSegmentPartitions + part], sum);
    }
    const float value = silu(sum * __bfloat162float(weights[row]) * .25F);
    const float maximum = block_max_broadcast<Sg::kUpGroup>(fabsf(value));
    const float scale = maximum > 0 ? maximum / 448.F : 0.F;
    const float inverse = scale > 0 ? 1.F / scale : 0.F;
    codes[token * Sg::kRank + row] = __nv_cvt_float_to_fp8(value * inverse, __NV_SATFINITE, __NV_E4M3);
    if (tid == 0) scales[token * (Sg::kRank / Sg::kUpGroup) + group] = scale;
    if constexpr (Injection) {
        if (group == 0 && tid < Sg::kStreams) {
            float dot = 0;
#pragma unroll
            for (int part = 0; part < Sg::kSegmentPartitions; ++part)
                dot += control[columns * Sg::kSegmentPartitions + (token * Sg::kSegmentPartitions + part) * Sg::kStreams + tid];
            injection[token * Sg::kStreams + tid] = dot;
        }
    }
}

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
        static_assert(Groups == 1 && 2 * Threads == Sg::kRank);
        __shared__ float maxima[Threads / 32];
        for (int t = 0; t < output.columns; ++t) {
            const float v0 = latent[t * Sg::kRank + tid], v1 = latent[t * Sg::kRank + Threads + tid];
            const float m = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
            if (lane == 0) maxima[warp] = m;
            __syncthreads();
            float maximum = maxima[0];
#pragma unroll
            for (int i = 1; i < Threads / 32; ++i) maximum = fmaxf(maximum, maxima[i]);
            const float scale = maximum > 0 ? maximum / 448.F : 0.F;
            const float inverse = scale > 0 ? 1.F / scale : 0.F;
            x[t * Group + fp8_mma_shared_byte<S>(t, tid)] = __nv_cvt_float_to_fp8(v0 * inverse, __NV_SATFINITE, __NV_E4M3);
            x[t * Group + fp8_mma_shared_byte<S>(t, Threads + tid)] =
                __nv_cvt_float_to_fp8(v1 * inverse, __NV_SATFINITE, __NV_E4M3);
            if (tid == 0) scales[t] = scale;
            __syncthreads();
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

// ---- m <= 2: the stream route ---------------------------------------------------------------------------------------
//
// The encoded route's arithmetic at a few tokens in two kernels, so a token's bits do not depend on its window's size:
// its rows, E4M3 codes and segment scales are formed as combine_stream_encode forms them, its down partials are
// down_small's MMA chains (16 k32 steps a K segment; the window's other rows are zero), finish_small_down's reduction
// and SiLU follow in the same CTA, and grouped_up_kernel quantizes the rank vector and runs the up product.

// wider windows than kStreamColumns take the encoded route
using hi::kStreamColumns;
using hi::kDownParts;
constexpr int kDownSegmentK = G::kTotal / kDownParts, kDownSteps = kDownSegmentK / 32;
constexpr int kDownRowsPerCta = 8, kDownWeightBytes = kDownRowsPerCta * G::kTotal;
static_assert(kDownParts == Segment<16, 16>::kSegmentPartitions && G::kRank / kDownRowsPerCta == 32);

template <int Columns>
constexpr int stream_down_shared_bytes() { return kDownWeightBytes + Columns * G::kTotal; }

// One CTA owns eight rank rows and every K segment.  Its 1024 threads form four 256-thread groups, a stream each, that
// repeat combine_stream_encode's CTA for every token; warps 0..15 then run a K segment's MMA chain each.  The staged and
// normalized rows are written by lane `blockIdx.x` of every warp (the 32 CTAs share the writes); the injection dots by
// CTA j for the injection row j.
template <int Columns, Mode M, bool Inject>
__global__ __launch_bounds__(1024, 1) void combine_stream_down(Inputs o, const std::uint8_t* down_codes,
                                                                const Bf* down_scales, const Bf* inject_w, float* staged,
                                                                Bf* normalized, float* values, float* inject_out) {
    constexpr int H = G::kWidth, R = G::kRank, K = G::kTotal, Parts = kDownParts, Rows = kDownRowsPerCta;
    extern __shared__ __align__(16) unsigned char storage[];
    std::uint8_t* weights = storage;                     // [part][k32 step][row][32], then the partials
    std::uint8_t* codes = storage + kDownWeightBytes;    // [Columns][K]
    __shared__ float sums[Columns][4][8], inverse[Columns][4], maxima[Columns][32], dots[Columns][32], scales[Columns][Parts], inject_parts[Columns][Parts];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, s = tid / 256, i = tid % 256;
    const int row0 = blockIdx.x * Rows;
    // the CTA's down rows, before the wait
    for (int c = tid; c < Rows * K / 16; c += 1024) {
        const int g = c / (K / 16), kc = c % (K / 16);   // row, 16-byte chunk of the row
        const int part = kc / (kDownSegmentK / 16), step = kc / 2 % kDownSteps, half = kc % 2;
        cp_async<16, Cache::cg>(weights + ((part * kDownSteps + step) * Rows + g) * 32 + half * 16,
                                down_codes + (std::size_t) (row0 + g) * K + kc * 16);
    }
    cp_commit();
    const bool injects = Inject && blockIdx.x < 4;
    uint4 iw{};
    if (injects) iw = load_ldg<uint4>(inject_w + (blockIdx.x * 4 + s) * H + i * 8);
    if (tid == 0) trigger_dependents();
    wait_for_dependencies();
    const bool writer = lane == (int) blockIdx.x;
    // The routed experts' combine once a feature (the four stream groups read the same block output), every pick's
    // loads in flight together; the stream groups read it from shared memory.
    __shared__ __align__(16) float formed[M == Mode::Parts ? Columns : 1][M == Mode::Parts ? G::kWidth : 4];
    if constexpr (M == Mode::Parts) {
        static_assert(G::kWidth == 2 * 1024);
#pragma unroll
        for (int t = 0; t < Columns; ++t) *reinterpret_cast<float2*>(&formed[t][2 * tid]) = parts2(o, t, 2 * tid);
        __syncthreads();
    }
    // The window's tokens run each phase together (every token's loads in flight at once, three barriers for the whole
    // window); a token's arithmetic is the same chain whatever the window's width.
    float v[Columns][8], sum[Columns];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        sum[t] = 0;
        combine8<M>(o, t, t * 4 + s, i * 8, v[t], sum[t], staged != nullptr && writer ? staged : nullptr,
                    M == Mode::Parts ? formed[t] : nullptr);
        // block_reduce_sum<256> over the stream's group
        sum[t] = warp_reduce_sum(sum[t]);
        if (lane == 0) sums[t][s][i / 32] = sum[t];
    }
    __syncthreads();
    if (i < 32) {
#pragma unroll
        for (int t = 0; t < Columns; ++t) {
            float x = i < 8 ? sums[t][s][i] : 0.0f;
            x = warp_reduce_sum<8>(x);
            if (i == 0) inverse[t][s] = rsqrtf(x * (1.F / H) + o.epsilon);
        }
    }
    __syncthreads();
    Bf16x8Pack xn[Columns];
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const int row = t * 4 + s;
        xn[t] = normalize8(v[t], o.w_norm + s * H + i * 8, inverse[t][s]);
        if (writer) store_vec(normalized + (std::int64_t) row * H + i * 8, load_vec<uint4>(&xn[t]));
        float2 x[4];
        float maximum = 0;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            x[p] = __bfloat1622float2(xn[t].pair[p]);
            maximum = fmaxf(maximum, fmaxf(fabsf(x[p].x), fabsf(x[p].y)));
        }
        if (injects) {
            const auto w = load_vec<Bf16x8Pack>(&iw);
            float a = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                auto y = __bfloat1622float2(w.pair[p]);
                a = fmaf(x[p].x, y.x, a);
                a = fmaf(x[p].y, y.y, a);
            }
            a = warp_reduce_sum(a);
            if (lane == 0) dots[t][warp] = a;
        }
        maximum = warp_max(maximum);
        if (lane == 0) maxima[t][warp] = maximum;
    }
    __syncthreads();
    const int part = warp / 2;   // the stream's segment (two warps a segment)
#pragma unroll
    for (int t = 0; t < Columns; ++t) {
        const float scale = fmaxf(maxima[t][2 * part], maxima[t][2 * part + 1]) / 448.F;
        if (tid == part * 64) {
            scales[t][part] = scale;
            if (injects) inject_parts[t][part] = dots[t][2 * part] + dots[t][2 * part + 1];
        }
        const float inv = scale > 0 ? 1.F / scale : 0;
        alignas(8) std::uint16_t bits[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 x = __bfloat1622float2(xn[t].pair[p]);
            bits[p] = __nv_cvt_float2_to_fp8x2(make_float2(x.x * inv, x.y * inv), __NV_SATFINITE, __NV_E4M3);
        }
        store_vec(codes + t * K + s * H + i * 8, load_vec<uint2>(bits));
    }
    if (injects) __syncthreads();   // inject_parts: written by each segment's first thread above, read by tid < Columns
    if (injects && tid < Columns) {
        float dot = 0;
#pragma unroll
        for (int part = 0; part < Parts; ++part) dot += inject_parts[tid][part];
        inject_out[tid * 4 + blockIdx.x] = dot;
    }
    cp_wait<0>();
    __syncthreads();
    const int g = lane / 4, q = lane % 4;
    float c[4]{};
    if (warp < Parts) {
#pragma unroll
        for (int j = 0; j < kDownSteps; ++j) {
            const std::uint8_t* wf = weights + ((warp * kDownSteps + j) * Rows + g) * 32;
            unsigned a0 = 0, a2 = 0;
            if (g < Columns) {
                const std::uint8_t* xr = codes + g * K + warp * kDownSegmentK + 32 * j;
                a0 = *reinterpret_cast<const unsigned*>(xr + 4 * q);
                a2 = *reinterpret_cast<const unsigned*>(xr + 16 + 4 * q);
            }
            mma_fp8_e4m3(c[0], c[1], c[2], c[3], a0, 0U, a2, 0U, *reinterpret_cast<const unsigned*>(wf + 4 * q),
                         *reinterpret_cast<const unsigned*>(wf + 16 + 4 * q));
        }
    }
    __syncthreads();   // the weights are read: their space takes the partials [part][Columns][Rows]
    float* partial = reinterpret_cast<float*>(storage);
    if (warp < Parts && g < Columns) {
        partial[(warp * Columns + g) * Rows + 2 * q] = c[0];
        partial[(warp * Columns + g) * Rows + 2 * q + 1] = c[1];
    }
    __syncthreads();
    if (tid < Columns * Rows) {
        const int t = tid / Rows, r = tid % Rows;
        float sum = 0;
#pragma unroll
        for (int part = 0; part < Parts; ++part) sum = fmaf(partial[(part * Columns + t) * Rows + r], scales[t][part], sum);
        values[t * R + row0 + r] = silu(sum * __bfloat162float(down_scales[row0 + r]) * .25F);
    }
}

// ---- scratch, registry, dispatch ----------------------------------------------------------------------------------

struct Scratch {
    std::uint8_t* codes;   // [m][4H] down activations, then (aliased) [m][R] up activations
    float* controls;       // segment scales, injection partials, then the up scales
    float* partials;
    Bf* normalized;        // [m][4H]
    float* staged;         // [m][4H] (stream route)
};
constexpr std::size_t kCodesBytes = (std::size_t) kMaxColumns * G::kTotal;
constexpr std::size_t kControlBytes = (std::size_t) kMaxColumns * (16 * 5 + 1) * 4;
constexpr std::size_t kPartialBytes = (std::size_t) G::kRank * 16 * kMaxColumns * sizeof(float);   // 16 K segments
constexpr std::size_t kNormalizedBytes = (std::size_t) kMaxColumns * G::kTotal * 2;
constexpr std::size_t kStagedBytes = (std::size_t) 4 * G::kTotal * 4;
constexpr std::size_t kSlotBytes = kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes + kStagedBytes;
constexpr int kSlots = 2;

struct Fp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};
std::mutex g_mu;
std::unordered_map<const void*, Fp8Copy> g_copies;
std::unordered_map<int, char*> g_scratch;   // by device
int g_slot = 0;

// the current device's scratch, allocated with its first copy (the reads may run inside a graph capture)
char* scratch_base(bool allocate) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(g_mu);
    char*& base = g_scratch[dev];
    if (base == nullptr && allocate && cudaMalloc(&base, kSlots * kSlotBytes) != cudaSuccess) base = nullptr;
    if (base == nullptr) {
        basalt::log::error("basalt", "hc read: no VRAM for the reads' scratch on CUDA%d", dev);
        std::abort();
    }
    return base;
}

Scratch scratch_at(int slot) {
    char* p = scratch_base(false) + (std::size_t) slot * kSlotBytes;
    Scratch s;
    s.codes = reinterpret_cast<std::uint8_t*>(p);
    s.controls = reinterpret_cast<float*>(p + kCodesBytes);
    s.partials = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes);
    s.normalized = reinterpret_cast<Bf*>(p + kCodesBytes + kControlBytes + kPartialBytes);
    s.staged = reinterpret_cast<float*>(p + kCodesBytes + kControlBytes + kPartialBytes + kNormalizedBytes);
    return s;
}

Scratch scratch() {
    const Scratch s = scratch_at(g_slot);
    g_slot = (g_slot + 1) % kSlots;
    return s;
}

// every window width takes the same K segments (an E4M3 scale per 512 values of a stream row): a token's rounding does
// not depend on the window it is in
template <class F>
decltype(auto) with_segments(int m, F f) {
    if (m <= 80) return f.template operator()<Segment<16, 16>, 16, 4>();
    return f.template operator()<Segment<16, 32>, 64, 2>();
}

template <class F>
decltype(auto) with_mode(Mode m, F&& f) {
    switch (m) {
    case Mode::None: return f.template operator()<Mode::None>();
    case Mode::Block: return f.template operator()<Mode::Block>();
    default: return f.template operator()<Mode::Parts>();
    }
}

struct Read {
    Inputs in;
    Fp8Copy down, up;
    const Bf* inject;    // [4][4H] or null
    float* inject_out;   // [m][4] raw dots
    float* mixed;        // [m][H]
};

// whether the stream route stages R' for the up kernel to copy to R_out
bool stream_stages(const Read& r, Mode mode) { return mode != Mode::None || r.in.R_out != r.in.R; }

void launch_stream_down(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    float* values = s.partials;   // [m][R] the SiLU outputs
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<int Columns, bool Inject>() {
            constexpr auto kernel = combine_stream_down<Columns, M, Inject>;
            const int bytes = prepare_shared<stream_down_shared_bytes<Columns>(), kernel, true>();
            // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
            launch_pdl(kernel, dim3(G::kRank / kDownRowsPerCta), dim3(1024), (std::size_t) bytes, stream, r.in,
                       (const std::uint8_t*) r.down.codes, reinterpret_cast<const Bf*>(r.down.scales), r.inject,
                       stage ? s.staged : nullptr, s.normalized, values, r.inject_out);
            FP8_TMA_CUDA_CHECK(cudaGetLastError());
        };
        const auto columns = [&]<bool Inject>() {
            switch (m) {
            case 1: return submit.template operator()<1, Inject>();
            default: return submit.template operator()<2, Inject>();
            }
        };
        if (r.inject != nullptr)
            columns.template operator()<true>();
        else
            columns.template operator()<false>();
    });
}

// a programmatic dependent of the down kernel, or (`plain`) a plain launch
void launch_stream_up(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool plain) {
    const int m = r.in.columns;
    const bool stage = stream_stages(r, mode);
    const float* values = s.partials;
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    constexpr auto kernel = grouped_up_kernel<Sg, 16, true>;
    const int bytes = prepare_shared<S::kSharedBytes, kernel>();
    const dim3 grid(G::kTotal / S::kBlockRows);
    const UpOutput output{s.normalized, r.mixed, m};
    const float* staged = stage ? s.staged : nullptr;
    if (plain)
        kernel<<<grid, S::kThreads, bytes, stream>>>((const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                                     reinterpret_cast<const Bf*>(r.up.scales), output, values, staged,
                                                     r.in.R_out);
    else
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(S::kThreads), std::size_t(bytes), stream}, kernel,
                                            (const std::uint8_t*) nullptr, (const float*) nullptr, r.up.codes,
                                            reinterpret_cast<const Bf*>(r.up.scales), output, values, staged, r.in.R_out));
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
}

void launch_stream(const Read& r, Mode mode, Scratch s, cudaStream_t stream) {
    launch_stream_down(r, mode, s, stream);
    launch_stream_up(r, mode, s, stream, false);
}

// `dependent`: down_small starts during the combine (its weight tiles load while the combine runs); otherwise it is a
// plain launch after it
template <class Sg, int T, int Stages, bool Inject>
void launch_encoded_segments(const Read& r, Scratch s, cudaStream_t stream, bool dependent) {
    const int m = r.in.columns;
    using D = SmallDownSchedule<Sg, T, Stages>;
    const Fp8TmaDescriptors maps{fp8_tma_map(s.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
                                 fp8_tma_map(r.down.codes, G::kRank, G::kTotal, D::kBlockRows, D::kBlockK)};
    constexpr auto kernel = down_small<Sg, T, Stages>;
    const int bytes = prepare_shared<D::kSharedBytes, kernel, true>();
    const dim3 grid(G::kRank / D::kBlockRows * Sg::kSegmentPartitions, div_up(m, T));
    if (dependent)
        FP8_TMA_CUDA_CHECK(launch_dependent({grid, dim3(D::kThreads), std::size_t(bytes), stream}, kernel, maps, s.partials, m));
    else
        kernel<<<grid, D::kThreads, bytes, stream>>>(maps, s.partials, m);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    // The reduction consumes only partials and controls: its output replaces down's codes.
    const int controls = down_control_elements<Sg>(m, Inject);
    FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kRank / Sg::kUpGroup, m), dim3(Sg::kUpGroup), 0, stream},
                                   finish_small_down<Sg, Inject, T>, (const float*) s.partials,
                                   reinterpret_cast<const Bf*>(r.down.scales), (const float*) s.controls, s.codes,
                                   s.controls + controls, r.inject_out, m));
}

void launch_encoded(const Read& r, Mode mode, Scratch s, cudaStream_t stream, bool dependent_down) {
    const int m = r.in.columns;
    const bool inject = r.inject != nullptr;
    with_mode(mode, [&]<Mode M>() {
        const auto submit = [&]<bool Inject>() {
            with_segments(m, [&]<class Sg, int T, int Stages>() {
                // the caller's PdlScope says whether the read follows a kernel (and takes its plain launch here)
                launch_pdl(combine_stream_encode<Sg, M, Inject>, dim3(m * G::kStreams), dim3(256), 0, stream, r.in,
                           r.inject, s.codes, s.controls, s.normalized);
                FP8_TMA_CUDA_CHECK(cudaGetLastError());
                launch_encoded_segments<Sg, T, Stages, Inject>(r, s, stream, dependent_down);
            });
        };
        if (inject)
            submit.template operator()<true>();
        else
            submit.template operator()<false>();
    });
    const int controls = with_segments(m, [&]<class Sg, int, int>() { return down_control_elements<Sg>(m, inject); });
    const std::uint8_t* ucodes = s.codes;
    const float* uscales = s.controls + controls;
    const UpOutput output{s.normalized, r.mixed, m};
    // the up product in tiles of 16 columns (or 4x16 weight-cached for m > 16), for every window width the same bits a column
    using Sg = Segment<16, 16>;
    using S = GroupedUpSchedule<Sg, 16>;
    if (m <= 80) {
        constexpr auto kernel = grouped_up_kernel<Sg, 16, false>;
        const int bytes = prepare_shared<S::kSharedBytes, kernel>();
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16)), dim3(S::kThreads),
                                             std::size_t(bytes), stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output,
                                            (const float*) nullptr, (const float*) nullptr, (float*) nullptr));
    } else if (m <= 160) {
        constexpr int kChunks = 2;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    } else {
        constexpr int kChunks = 4;
        constexpr auto kernel = grouped_up_wide_kernel<Sg, kChunks>;
        FP8_TMA_CUDA_CHECK(launch_dependent({dim3(G::kTotal / S::kBlockRows, (unsigned) div_up(m, 16 * kChunks)), dim3(S::kThreads),
                                             0, stream},
                                            kernel, ucodes, uscales, r.up.codes, reinterpret_cast<const Bf*>(r.up.scales), output));
    }
}

// The read's copies and inputs (false: w_down or w_up has no copy); an invalid read aborts.
bool prepare_read(const HcFusedArgs& a, Read& r, Mode& mode) {
    {
        std::lock_guard<std::mutex> lock(g_mu);
        const auto d = g_copies.find(a.w_down), u = g_copies.find(a.w_up);
        if (d == g_copies.end() || u == g_copies.end()) return false;
        r.down = d->second;
        r.up = u->second;
    }
    if (a.T < 1 || a.T > kMaxColumns || a.n_embd != G::kWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.c_parts != nullptr && (a.c_k < 1 || a.c_k > kMaxParts)) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc read: invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    r.in = Inputs{a.R, a.R_out, a.bo_prev, a.c_parts, a.c_w, a.c_shared, a.c_k, a.inj_prev, a.w_norm, a.eps, a.T};
    r.inject = reinterpret_cast<const Bf*>(a.w_inject);
    r.inject_out = a.w_inject != nullptr ? a.inject_out : nullptr;
    r.mixed = a.mixed;
    mode = !a.apply ? Mode::None : a.c_parts != nullptr ? Mode::Parts : Mode::Block;
    return true;
}

}  // namespace

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    scratch_base(true);
    std::lock_guard<std::mutex> lock(g_mu);
    g_copies[w] = Fp8Copy{codes, scales};
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_mu);
    return g_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (a.T <= kStreamColumns)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, true);
    if (a.xq != nullptr) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

namespace hc_fp8_mix_internal {

bool read_on(const HcFusedArgs& a, Route route, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch();
    if (route == Route::Stream)
        launch_stream(r, mode, s, stream);
    else
        launch_encoded(r, mode, s, stream, route == Route::Encoded);
    FP8_TMA_CUDA_CHECK(cudaGetLastError());
    return true;
}

bool stream_kernel(const HcFusedArgs& a, bool up, void* stream_) {
    const cudaStream_t stream = (cudaStream_t) stream_;
    Read r{};
    Mode mode{};
    if (!prepare_read(a, r, mode)) return false;
    const Scratch s = scratch_at(0);
    if (up)
        launch_stream_up(r, mode, s, stream, true);
    else
        launch_stream_down(r, mode, s, stream);
    return true;
}

}  // namespace hc_fp8_mix_internal

}  // namespace basalt::kernels
