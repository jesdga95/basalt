// src/kernels/cuda/expert_nvf4_small.cu - see include/basalt/kernels/expert_nvf4.hpp (small).
//
// NInfer's small-window MoE for h2048_i512_e256_k8 (src/ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/h2048_shared.cu,
// h2048_small_batch.cuh, h2048_decode.cuh, h2048_activation.cuh and routing/topk.cuh): decode_control_shared dots the
// router's BF16 rows, the shared expert's gate row and its FP8 gate/up row pairs in one launch (the window's input
// quantized to NVFP4 by its first block); decode_select picks the routes and groups them by expert; vector_gate runs
// each expert's gate/up rows over its tokens (W4A4, the product quantized in the epilogue) and vector_down the down
// rows, with the shared expert's FP8 down product and its gate folded into the same sum. One row runs the BF16-input
// decode kernels (decode_vector_gate, decode::vector_down) instead.
//
// Adapted to the pack: an expert is its arena blob (moe_ffn.hpp), rows of in-place NVFP4 blocks (four UE4M3 scales, then
// 32 code bytes where group s keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one), so the
// activations' codes use that order and the BF16 rows are paired the same way; each matrix's scalar is the blob tail's
// multiplier {s_gate, s_up, s_down} where NInfer divides by one divisor. The input rows arrive in FP32 and are rounded
// to BF16 once, in the first kernel.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/expert_nvf4.hpp"

#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdlib>

namespace basalt::kernels::nvf4 {
namespace {

constexpr int H = kHidden, I = kWidth, E = kExperts, K = kTopK;
constexpr int kScoreRows = (E + 4) / 4 * 4;
constexpr int kRowH = H / 64 * 36, kRowI = I / 64 * 36;   // a blob row's bytes: gate/up rows, down rows
static_assert(I == 2 * E);

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "nvf4 small window %s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

// ---- NInfer's ops/common -----------------------------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float x) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) x += __shfl_down_sync(0xffffffff, x, offset);
    return x;
}
template <int Width>
__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) x += __shfl_xor_sync(0xffffffff, x, offset, Width);
    return x;
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rcp_approx_ftz(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float decode_e4m3(uint8_t s) {
    __nv_fp8_e4m3 v;
    v.__x = s;
    return (float) v;
}
__device__ __forceinline__ uint8_t activation_scale(float maximum, float divisor) {
    return __nv_cvt_float_to_fp8(__fdiv_rn(divisor * maximum, 6.0F), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ unsigned activation_pair(float2 x, float divisor, uint8_t scale) {
    if (scale == 0) return 0;
    const float d = decode_e4m3(scale);
    return __nv_cvt_float2_to_fp4x2(make_float2(__fdiv_rn(x.x * divisor, d), __fdiv_rn(x.y * divisor, d)), __NV_E2M1,
                                    cudaRoundNearest);
}
__device__ __forceinline__ unsigned ld_cg(const uint8_t* p) {
    unsigned v;
    asm("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ unsigned ld_u32(const uint8_t* p) { return *reinterpret_cast<const unsigned*>(p); }
__device__ __forceinline__ unsigned fp8x2_to_bf16x2(unsigned packed) {
    unsigned result;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"((uint16_t) packed));
    return result;
}
__device__ __forceinline__ unsigned pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ void mma_nvfp4_e4m3(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                               unsigned a2, unsigned a3, unsigned b0, unsigned b1, unsigned sfa,
                                               unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId), "r"(sfb),
                   "h"(kId), "h"(kId));
}

// ---- the experts in the arena ------------------------------------------------------------------------------------------

struct Bank {
    const uint8_t* base;
    long long unit;
    unsigned tail;
    const int* slots;
};

// An expert's blob and its matrices' multipliers (NInfer's nvfp4::resolve; value = code * scale * multiplier).
struct Expert {
    const uint8_t* blob;
    float gate, up, down;

    __device__ const uint8_t* gate_row(int r) const { return blob + (long long) r * kRowH; }
    __device__ const uint8_t* up_row(int r) const { return blob + (long long) (I + r) * kRowH; }
    __device__ const uint8_t* down_row(int r) const { return blob + (long long) 2 * I * kRowH + (long long) r * kRowI; }
};

__device__ __forceinline__ Expert resolve(const Bank& bank, int expert) {
    const uint8_t* blob = bank.base + (long long) bank.slots[expert] * bank.unit;
    const float4 tail = *reinterpret_cast<const float4*>(blob + bank.tail);
    return {blob, tail.x, tail.y, tail.z};
}

struct SmallExpert {
    int expert;
    unsigned tokens, slots[2];
};
static_assert(sizeof(SmallExpert) == 16);

struct SmallGroups {
    SmallExpert* list;
    int* count;
};

struct PackedRows {
    uint8_t* codes;
    uint8_t* scales;
};

struct Fp8Operands {
    const __nv_bfloat16* x;
    const uint8_t* codes;
    const __nv_bfloat16* scales;
};

struct FloatOut {
    float* data;
    __device__ bool is_live(int) const { return true; }
    __device__ float initial(int, bool) const { return 0.0f; }
    __device__ void store(int index, float value, bool) const { data[index] = value; }
};

// ---- h2048_decode.cuh ----------------------------------------------------------------------------------------------------

struct GroupPair {
    int4 codes;
    uint16_t scales;
};

// groups `group` and `group + 1` (even) of a row: 16 code bytes and their two scales, from the row's block
__device__ __forceinline__ GroupPair load_pairs(const uint8_t* row, int group) {
    GroupPair packed;
    const uint8_t* block = row + (group >> 2) * 36;
    const uint8_t* codes = block + 4 + (group & 3) * 8;
    packed.codes = make_int4((int) ld_cg(codes), (int) ld_cg(codes + 4), (int) ld_cg(codes + 8), (int) ld_cg(codes + 12));
    packed.scales = *reinterpret_cast<const uint16_t*>(block + (group & 3));
    return packed;
}

// x0, x1: the group's 16 BF16 values in order; code byte p holds values p and p + 8
template <int Part>
__device__ __forceinline__ void dot_group(GroupPair packed, uint4 x0, uint4 x1, float& even, float& odd) {
    const unsigned w[]{x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
    const int2 codes = Part == 0 ? make_int2(packed.codes.x, packed.codes.y) : make_int2(packed.codes.z, packed.codes.w);
    const unsigned scale_code = (packed.scales >> (8 * Part)) & 255;
    // An E2M1 times E4M3 product is exactly representable in BF16.
    const unsigned short scale_pair = scale_code * 257;
    unsigned scale;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(scale) : "h"(scale_pair));
    const unsigned words[]{unsigned(codes.x), unsigned(codes.y)};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned code = (words[p / 4] >> (p % 4 * 8)) & 255;
        const unsigned x = __byte_perm(w[p / 2], w[4 + p / 2], (p & 1) ? 0x7632 : 0x5410);
        asm("{ .reg .b8 c; .reg .b16 x0,x1,w0,w1; .reg .b32 w;\n"
            "  cvt.u8.u32 c, %3;\n"
            "  cvt.rn.bf16x2.e2m1x2 w, c;\n"
            "  mul.rn.bf16x2 w, w, %4;\n"
            "  mov.b32 {x0,x1}, %2;\n"
            "  mov.b32 {w0,w1}, w;\n"
            "  fma.rn.f32.bf16 %0, x0, w0, %0;\n"
            "  fma.rn.f32.bf16 %1, x1, w1, %1; }"
            : "+f"(even), "+f"(odd)
            : "r"(x), "r"(code), "r"(scale));
    }
}

// ---- h2048_shared.cu's FP8 helpers -------------------------------------------------------------------------------------

__device__ float dot8(uint4 x, uint4 w, float sum) {
    const unsigned xs[] = {x.x, x.y, x.z, x.w}, ws[] = {w.x, w.y, w.z, w.w};
    float odd = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        asm("{ .reg .b16 x0, x1, w0, w1;\n"
            "  mov.b32 {x0,x1}, %2;\n"
            "  mov.b32 {w0,w1}, %3;\n"
            "  fma.rn.f32.bf16 %0, x0, w0, %0;\n"
            "  fma.rn.f32.bf16 %1, x1, w1, %1; }"
            : "+f"(sum), "+f"(odd)
            : "r"(xs[j]), "r"(ws[j]));
    }
    return sum + odd;
}

__device__ uint4 widen8(uint2 codes) {
    return make_uint4(fp8x2_to_bf16x2(codes.x & 65535), fp8x2_to_bf16x2(codes.x >> 16), fp8x2_to_bf16x2(codes.y & 65535),
                      fp8x2_to_bf16x2(codes.y >> 16));
}

template <class T>
__device__ __forceinline__ T load_vec(const void* p) {
    return *reinterpret_cast<const T*>(p);
}

// ---- routing/topk.cuh ----------------------------------------------------------------------------------------------------

struct RankedExpert {
    float score;
    int id;
};

__device__ __forceinline__ bool better(RankedExpert a, RankedExpert b) {
    return a.score > b.score || (a.score == b.score && a.id < b.id);
}

template <int Count>
__device__ __forceinline__ void merge_ranked(RankedExpert (&run)[Count]) {
#pragma unroll
    for (int partner = 1; partner < 32; partner <<= 1) {
        RankedExpert merged[Count];
#pragma unroll
        for (int rank = 0; rank < Count; ++rank) {
            const auto mirror = run[Count - 1 - rank];
            RankedExpert other{__shfl_xor_sync(0xffffffff, mirror.score, partner),
                               __shfl_xor_sync(0xffffffff, mirror.id, partner)};
            merged[rank] = better(run[rank], other) ? run[rank] : other;
        }
#pragma unroll
        for (int stride = Count / 2; stride; stride >>= 1) {
#pragma unroll
            for (int rank = 0; rank < Count; ++rank) {
                if ((rank & stride) == 0 && !better(merged[rank], merged[rank | stride])) {
                    const auto temporary = merged[rank];
                    merged[rank] = merged[rank | stride];
                    merged[rank | stride] = temporary;
                }
            }
        }
#pragma unroll
        for (int rank = 0; rank < Count; ++rank) run[rank] = merged[rank];
    }
}

// The top K of one token's scores (FixedIndices: the local run sorted in registers), softmax over the picked, and the
// shared expert's sigmoid gate from its logit (score E of NInfer's control rows).
__device__ __forceinline__ void select_experts(const float* scores, int* ids, float* coefficients, float* shared,
                                               float* logits, const float* gate) {
    constexpr int Count = [] {
        int n = 1;
        while (n < K) n *= 2;
        return n;
    }();
    constexpr int Local = (E + 31) / 32;
    static_assert(Local <= Count);
    const int lane = threadIdx.x & 31;
    RankedExpert run[Count];
#pragma unroll
    for (int item = 0; item < Count; ++item) {
        const int id = lane + item * 32;
        run[item] = {id < E ? scores[id] : -INFINITY, id < E ? id : INT_MAX};
    }
    bool ordered = true;
#pragma unroll
    for (int item = 1; item < Count; ++item) ordered &= !better(run[item], run[item - 1]);
    if (!__all_sync(0xffffffff, ordered)) {
#pragma unroll
        for (int width = 2; width <= Count; width *= 2) {
#pragma unroll
            for (int stride = width / 2; stride; stride /= 2) {
#pragma unroll
                for (int item = 0; item < Count; ++item) {
                    if ((item & stride) == 0) {
                        const int other = item | stride;
                        const auto left = run[item], right = run[other];
                        const bool exchange = (item & width) == 0 ? better(right, left) : better(left, right);
                        run[item] = exchange ? right : left;
                        run[other] = exchange ? left : right;
                    }
                }
            }
        }
    }
    merge_ranked(run);
    if (lane == 0) {
#pragma unroll
        for (int rank = 0; rank < K; ++rank) {
            ids[rank] = run[rank].id;
            logits[rank] = run[rank].score;
        }
    }
    __syncwarp();
    const float numerator = lane < K ? expf(logits[lane] - logits[0]) : 0;
    float denominator = warp_reduce_sum(numerator);
    denominator = __shfl_sync(0xffffffff, denominator, 0);
    if (lane < K) coefficients[lane] = numerator / denominator;
    if (lane == 0) *shared = sigmoid(*gate);
}

// ---- grouping.cuh and h2048_small_batch.cuh ------------------------------------------------------------------------------

__device__ int inclusive_expert_scan(int value, int* totals) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
        const int carry = __shfl_up_sync(0xffffffff, value, delta);
        if (lane >= delta) value += carry;
    }
    if (lane == 31) totals[warp] = value;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < E / 32 - 1; ++w)
        if (w < warp) value += totals[w];
    __syncthreads();
    return value;
}

__device__ inline void compact(const int* ids, int tokens, SmallGroups groups) {
    __shared__ unsigned masks[E], slots[2][E];
    __shared__ int scan[E / 32];
    const int tid = threadIdx.x;
    masks[tid] = slots[0][tid] = slots[1][tid] = 0;
    __syncthreads();
    if (tid < tokens * K && ids[tid] >= 0) {
        const int expert = ids[tid], token = tid / K;
        atomicOr(masks + expert, 1u << token);
        atomicOr(&slots[token / 8][expert], unsigned(tid % K) << (3 * (token % 8)));
    }
    __syncthreads();
    const int end = inclusive_expert_scan(masks[tid] != 0, scan);
    if (masks[tid]) groups.list[end - 1] = {tid, masks[tid], {slots[0][tid], slots[1][tid]}};
    if (tid == E - 1) *groups.count = end;
}

// The public routes have at most one slot per expert and token. The mask and packed three-bit slots keep every
// assignment for one expert in one vector load.
__device__ inline int assignment(SmallExpert group, int token) {
    return token * K + ((group.slots[token / 8] >> (3 * (token % 8))) & (K - 1));
}

// Each lane quad supplies a disjoint K64 segment. The eight diagonal MMA outputs are the partial dot products of two
// weight rows with one activation.
template <int Features>
struct PackedRowPair {
    static_assert(Features % 512 == 0);
    static constexpr int chunks = Features / 512;
    uint4 codes[chunks];
    unsigned scales[chunks];

    __device__ void load(const uint8_t* first, const uint8_t* second) {
        const int lane = threadIdx.x % 32;
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            const int k = i * 8 + lane / 4, col = k * 36 + 4 + (lane % 4) * 4;
            const uint8_t* a = first + col;
            const uint8_t* b = second + col;
            codes[i] = {ld_u32(a), ld_u32(b), ld_u32(a + 16), ld_u32(b + 16)};
            scales[i] = ld_u32((lane % 2 ? second : first) + k * 36);
        }
    }

    __device__ float2 dot(PackedRows input, int token) const {
        const int lane = threadIdx.x % 32, segment = lane / 4;
        float c[4]{};
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            const int k = i * 8 + segment;
            const uint8_t* b = input.codes + token * (Features / 2) + k * 32 + (lane % 4) * 4;
            const unsigned bs = ld_u32(input.scales + token * (Features / 16) + k * 4);
            const auto a = codes[i];
            mma_nvfp4_e4m3(c[0], c[1], c[2], c[3], a.x, a.y, a.z, a.w, ld_u32(b), ld_u32(b + 16), scales[i], bs);
        }
        float lo = (segment & 1) ? c[1] : c[0], hi = (segment & 1) ? c[3] : c[2];
        // The diagonal is in lanes 0,4,9,13,18,22,27,31.
#pragma unroll
        for (int delta : {4, 9, 18}) {
            lo += __shfl_xor_sync(0xffffffff, lo, delta);
            hi += __shfl_xor_sync(0xffffffff, hi, delta);
        }
        return {lo, hi};
    }
};

// h2048_activation.cuh's product and its quantizer
struct ExpertProduct {
    __device__ float operator()(float gate, float up) const {
        const float z = exp2_approx(-fabsf(gate) * 1.4426950408889634F);
        return ((gate * (gate >= 0 ? 1.F : z)) * rcp_approx_ftz(1.F + z)) * up;
    }

    struct Quantizer {
        float divisor;

        __device__ uint8_t scale(float maximum) const { return activation_scale(maximum, divisor); }

        __device__ unsigned pair(float2 x, uint8_t scale) const {
            if (!scale) return 0;
            if (divisor >= 0x1p-100F && divisor <= 0x1p100F) {
                const float factor = divisor * rcp_approx_ftz(decode_e4m3(scale));
                return __nv_cvt_float2_to_fp4x2(make_float2(x.x * factor, x.y * factor), __NV_E2M1, cudaRoundNearest);
            }
            return activation_pair(x, divisor, scale);
        }
    };

    __device__ Quantizer quantizer(float divisor) const { return {divisor}; }
};

// v * multiplier / input, through `factor` when it is a usable float
__device__ inline float rescale(float v, float factor, float multiplier, float input, float coefficient = 1.F) {
    return isfinite(factor) && (factor != 0.F || coefficient == 0.F)
               ? v * factor
               : static_cast<float>(double(v) * coefficient * multiplier / input);
}

// ---- kernels -------------------------------------------------------------------------------------------------------------

// Interleaves the router's BF16 rows (then the shared expert's gate row, score E) with pairs of FP8 shared gate/up rows.
template <int Warps, bool Packed, bool KeepRow>
__global__ __launch_bounds__(Warps * 32, 2) void decode_control_shared(const float* x, const __nv_bfloat16* router,
                                                                      const __nv_bfloat16* gate_row, Fp8Operands shared,
                                                                      float* scores, __nv_bfloat16* product,
                                                                      PackedRows input, float divisor,
                                                                      __nv_bfloat16* row_out) {
    constexpr int vectors = H / 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
    if (!threadIdx.x) pdl_launch_dependents();
    const int token = blockIdx.y;
    __shared__ __align__(16) __nv_bfloat16 activations[H];
    for (int i = threadIdx.x; i < vectors; i += Warps * 32) {
        const float4 a = load_vec<float4>(x + token * H + i * 8), b = load_vec<float4>(x + token * H + i * 8 + 4);
        const uint4 v = make_uint4(pack_bf16x2(a.x, a.y), pack_bf16x2(a.z, a.w), pack_bf16x2(b.x, b.y), pack_bf16x2(b.z, b.w));
        *reinterpret_cast<uint4*>(activations + i * 8) = v;
        if (KeepRow && !blockIdx.x) *reinterpret_cast<uint4*>(row_out + token * H + i * 8) = v;
    }
    __syncthreads();
    const __nv_bfloat16* xs = activations;
    scores += token * kScoreRows;
    product += token * I;
    if constexpr (Packed) {
        if (!blockIdx.x && threadIdx.x < H / 16) {
            // the group's 16 values, byte j holding values j and j + 8
            float v[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(xs[threadIdx.x * 16 + i]);
            float maximum = 0.0F;
#pragma unroll
            for (int i = 0; i < 16; ++i) maximum = fmaxf(maximum, fabsf(v[i]));
            const uint8_t scale = activation_scale(maximum, divisor);
            unsigned b[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) b[j] = activation_pair(make_float2(v[j], v[j + 8]), divisor, scale);
            *reinterpret_cast<uint2*>(input.codes + token * (H / 2) + threadIdx.x * 8) =
                make_uint2(b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24), b[4] | (b[5] << 8) | (b[6] << 16) | (b[7] << 24));
            input.scales[token * (H / 16) + threadIdx.x] = scale;
        }
    }
    const int task = blockIdx.x * Warps + warp;
    if (task >= E + I + 1) return;
    const int group = task / 3, route = task % 3;
    if (route == 0) {
        const int row = group;
        const __nv_bfloat16* control = row < E ? router + row * H : gate_row;
        float dot = 0;
#pragma unroll
        for (int v = lane; v < vectors; v += 32)
            dot = dot8(load_vec<uint4>(xs + v * 8), load_vec<uint4>(control + v * 8), dot);
        dot = warp_reduce_sum(dot);
        if (!lane) scores[row] = dot;
    } else {
        const int row = group * 2 + route - 1;
        float gate = 0, up = 0;
#pragma unroll
        for (int v = lane; v < vectors; v += 32) {
            const auto values = load_vec<uint4>(xs + v * 8);
            const auto g = load_vec<uint2>(shared.codes + row * H + v * 8);
            const auto u = load_vec<uint2>(shared.codes + (row + I) * H + v * 8);
            gate = dot8(values, widen8(g), gate);
            up = dot8(values, widen8(u), up);
        }
        gate = warp_reduce_sum(gate);
        up = warp_reduce_sum(up);
        if (!lane)
            product[row] = __float2bfloat16_rn(silu(gate * __bfloat162float(shared.scales[row])) *
                                               (up * __bfloat162float(shared.scales[row + I])));
    }
}

template <bool Group>
__global__ void decode_select(const float* scores, int* ids, float* coefficients, float* beta, int tokens,
                              SmallGroups groups) {
    __shared__ float logits[Group ? E / 32 : 1][K];
    if (!threadIdx.x) pdl_launch_dependents();
    pdl_wait();
    if constexpr (Group) {
        const int warp = threadIdx.x / 32;
        for (int t = warp; t < tokens; t += blockDim.x / 32)
            select_experts(scores + t * kScoreRows, ids + t * K, coefficients + t * K, beta + t, logits[warp],
                           scores + t * kScoreRows + E);
        __syncthreads();
        compact(ids, tokens, groups);
    } else {
        select_experts(scores, ids, coefficients, beta, logits[0], scores + E);
    }
}

struct DecodeSharedDown {
    Fp8Operands p;
    const float* beta;

    template <int Rows, int Warps>
    __device__ void batch(int warp, int tokens, int first, float (&dense)[kSmallBatch][Rows]) const {
        const int lane = threadIdx.x % 32;
        for (int r = warp; r < Rows; r += Warps) {
            const auto* w = p.codes + (first + r) * I + lane * 8;
            const auto a = widen8(load_vec<uint2>(w)), b = widen8(load_vec<uint2>(w + 256));
            const float scale = __bfloat162float(p.scales[first + r]);
            for (int t = 0; t < tokens; ++t) {
                const auto* x = p.x + t * I + lane * 8;
                const float v =
                    warp_reduce_sum(dot8(load_vec<uint4>(x + 256), b, dot8(load_vec<uint4>(x), a, 0))) * beta[t] * scale;
                if (!lane) dense[t][r] = v;
            }
        }
    }

    template <int Rows>
    __device__ __forceinline__ void accumulate(int token, int first_row, float (&total)[Rows]) const {
        const int lane = threadIdx.x & 31;
        const auto x0 = load_vec<uint4>(p.x + token * I + lane * 8);
        const auto x1 = load_vec<uint4>(p.x + token * I + lane * 8 + 256);
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const int row = first_row + r;
            const auto* w = p.codes + row * I + lane * 8;
            const float dot = dot8(x1, widen8(load_vec<uint2>(w + 256)), dot8(x0, widen8(load_vec<uint2>(w)), 0));
            total[r] = warp_reduce_sum(dot) * __bfloat162float(p.scales[row]) * beta[token];
        }
    }
};

// One row: each warp a (route, gate/up row pair) task over the BF16 row.
template <int Warps>
__global__ __launch_bounds__(Warps * 32, 2) void decode_vector_gate(const __nv_bfloat16* x, Bank bank, const int* ids,
                                                                   __nv_bfloat16* product) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (!threadIdx.x) pdl_launch_dependents();
    pdl_wait();
    for (int task = blockIdx.x * Warps + warp; task < K * I; task += gridDim.x * Warps) {
        const int route = task / I, row = task % I;
        const Expert weight = resolve(bank, ids[route]);
        float gate = 0, up = 0, gate_odd = 0, up_odd = 0;
        const uint8_t *gr = weight.gate_row(row), *ur = weight.up_row(row);
#pragma unroll
        for (int group = lane * 2; group < H / 16; group += 64) {
            const auto g = load_pairs(gr, group);
            const auto u = load_pairs(ur, group);
            const auto* input = x + group * 16;
            const auto x0 = load_vec<uint4>(input);
            const auto x1 = load_vec<uint4>(input + 8);
            const auto x2 = load_vec<uint4>(input + 16);
            const auto x3 = load_vec<uint4>(input + 24);
            dot_group<0>(g, x0, x1, gate, gate_odd);
            dot_group<1>(g, x2, x3, gate, gate_odd);
            dot_group<0>(u, x0, x1, up, up_odd);
            dot_group<1>(u, x2, x3, up, up_odd);
        }
        gate = warp_reduce_sum(gate + gate_odd) * weight.gate;
        up = warp_reduce_sum(up + up_odd) * weight.up;
        if (!lane) product[route * I + row] = __float2bfloat16_rn(silu(gate) * up);
    }
}

// One row: a warp per route over the tile's down rows, one more for the shared expert's.
template <int Rows, class Output, class Shared>
__global__ __launch_bounds__((K + 1) * 32, 2) void decode_vector_down(const __nv_bfloat16* product, Bank bank,
                                                                     const int* ids, const float* coefficients,
                                                                     Output output, Shared shared) {
    __shared__ float partials[K + 1][Rows];
    const int lane = threadIdx.x % 32, route = threadIdx.x / 32, half = lane / 16;
    const int group = 2 * (lane % 16);
    pdl_wait();
    Expert weight{};
    if (route < K) weight = resolve(bank, ids[route]);
    const auto* x = product + (route % K) * I + group * 16;
    uint4 x0{}, x1{}, x2{}, x3{};
    float coefficient = 0;
    if (route < K) {
        x0 = load_vec<uint4>(x);
        x1 = load_vec<uint4>(x + 8);
        x2 = load_vec<uint4>(x + 16);
        x3 = load_vec<uint4>(x + 24);
        coefficient = coefficients[route] * weight.down;
    }
    for (int tile = blockIdx.x; tile < H / Rows; tile += gridDim.x) {
        const int first_row = tile * Rows;
        if (route < K) {
#pragma unroll
            for (int r = 0; r < Rows; r += 2) {
                const auto encoded = load_pairs(weight.down_row(first_row + r + half), group);
                float even = 0, odd = 0;
                dot_group<0>(encoded, x0, x1, even, odd);
                dot_group<1>(encoded, x2, x3, even, odd);
                const float value = warp_sum<16>(even + odd) * coefficient;
                if (lane % 16 == 0) partials[route][r + half] = value;
            }
        } else {
            float tail[Rows]{};
            shared.template accumulate<Rows>(0, first_row, tail);
            if (!lane) {
#pragma unroll
                for (int r = 0; r < Rows; ++r) partials[K][r] = tail[r];
            }
        }
        __syncthreads();
        if (threadIdx.x < Rows) {
            const int index = first_row + threadIdx.x;
            const bool live = output.is_live(0);
            float value = 0;
#pragma unroll
            for (int j = 0; j < K + 1; ++j) value += partials[j][threadIdx.x];
            output.store(index, output.initial(index, live) + value, live);
        }
        __syncthreads();
    }
}

// A warp holds its pair of weight rows across all tokens in the group (the W4A4 route: the product quantized here).
__global__ __launch_bounds__(256, 2) void vector_gate(Bank bank, SmallGroups groups, PackedRows input,
                                                      PackedRows packed_product, float gu, float dn) {
    constexpr int warps = 8, rows = 16;
    __shared__ float values[kSmallBatch][rows];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (!threadIdx.x) pdl_launch_dependents();
    pdl_wait();
    const int count = *groups.count;
    for (int tile = blockIdx.x; tile < count * (I / rows); tile += gridDim.x) {
        const int first = tile % (I / rows) * rows;
        const auto group = groups.list[tile / (I / rows)];
        const Expert w = resolve(bank, group.expert);
        const float gate_factor = __fdiv_rn(w.gate, gu), up_factor = __fdiv_rn(w.up, gu);
#pragma unroll
        for (int panel = 0; panel < rows / warps; ++panel) {
            const int row = first + panel * warps + warp;
            PackedRowPair<H> packed;
            packed.load(w.gate_row(row), w.up_row(row));
            for (unsigned live = group.tokens; live; live &= live - 1) {
                const int t = __ffs(live) - 1;
                const auto dot = packed.dot(input, t);
                const float gate = rescale(dot.x, gate_factor, w.gate, gu);
                const float up = rescale(dot.y, up_factor, w.up, gu);
                const float v = ExpertProduct{}(gate, up);
                if (!lane) values[t][panel * warps + warp] = v;
            }
        }
        __syncthreads();
        const int t = threadIdx.x / 8, pair = threadIdx.x % 8;
        const bool live = t < kSmallBatch && ((group.tokens >> t) & 1);
        const unsigned peers = __ballot_sync(0xffffffff, live);
        if (live) {
            // byte `pair` holds values pair and pair + 8 of the group of 16
            const float2 v = make_float2(values[t][pair], values[t][pair + 8]);
            float m = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
            for (int d = 1; d < 8; d *= 2) m = fmaxf(m, __shfl_xor_sync(peers, m, d, 8));
            const auto q = ExpertProduct{}.quantizer(dn);
            const auto sc = q.scale(m);
            const int a = assignment(group, t);
            packed_product.codes[a * (I / 2) + first / 2 + pair] = (uint8_t) q.pair(v, sc);
            if (!pair) packed_product.scales[a * (I / 16) + first / 16] = sc;
        }
        __syncthreads();
    }
}

template <int Rows, int Stripes, class Output, class Shared>
__global__ __launch_bounds__((8 + 2) * 32 * Stripes, 1) void vector_down(PackedRows packed_product, Bank bank,
                                                                        SmallGroups groups, const float* alpha,
                                                                        int tokens, float divisor, Output out,
                                                                        Shared shared) {
    __shared__ float partial[kSmallBatch * K][Rows], dense[kSmallBatch][Rows];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, first = blockIdx.x * Rows;
    for (int i = threadIdx.x; i < tokens * K * Rows; i += blockDim.x) partial[i / Rows][i % Rows] = 0;
    pdl_wait();
    __syncthreads();
    constexpr int stripe_rows = Rows / Stripes;
    const int stripe = (warp / 8) * stripe_rows;
    if (warp < 8 * Stripes) {
        const int count = *groups.count;
        for (int i = warp % 8; i < count; i += 8) {
            const auto group = groups.list[i];
            const Expert w = resolve(bank, group.expert);
            PackedRowPair<I> packed[stripe_rows / 2];
#pragma unroll
            for (int r = 0; r < stripe_rows; r += 2)
                packed[r / 2].load(w.down_row(first + stripe + r), w.down_row(first + stripe + r + 1));
            for (unsigned live = group.tokens; live; live &= live - 1) {
                const int a = assignment(group, __ffs(live) - 1);
                const float coefficient = alpha[a], factor = __fdiv_rn(coefficient * w.down, divisor);
#pragma unroll
                for (int r = 0; r < stripe_rows; r += 2) {
                    const auto v = packed[r / 2].dot(packed_product, a);
                    if (!lane)
                        *reinterpret_cast<float2*>(&partial[a][stripe + r]) =
                            make_float2(rescale(v.x, factor, w.down, divisor, coefficient),
                                        rescale(v.y, factor, w.down, divisor, coefficient));
                }
            }
        }
    } else
        shared.template batch<Rows, 2 * Stripes>(warp - 8 * Stripes, tokens, first, dense);
    __syncthreads();
    for (int i = threadIdx.x; i < tokens * Rows; i += blockDim.x) {
        const int t = i / Rows, r = i % Rows, index = t * H + first + r;
        const bool live = out.is_live(t);
        float v = out.initial(index, live);
        v += dense[t][r];
#pragma unroll
        for (int j = 0; j < K; ++j) v += partial[t * K + j][r];
        out.store(index, v, live);
    }
}

// The routes of a wide window: a warp per row (the router's logits in rows of `ld`, the shared gate's logit apart).
__global__ void select_rows(const float* logits, int ld, const float* gate, int tokens, int* ids, float* coefficients,
                            float* beta) {
    __shared__ float picked[8][K];
    const int warp = threadIdx.x / 32, t = blockIdx.x * 8 + warp;
    if (t >= tokens) return;
    select_experts(logits + (long long) t * ld, ids + t * K, coefficients + t * K, beta + t, picked[warp], gate + t);
}

// ---- scratch -------------------------------------------------------------------------------------------------------------

struct Scratch {
    size_t scores, shared_product, beta, list, count, decode_product, row, input_codes, input_scales, product_codes,
        product_scales, total;
    Scratch() {
        size_t at = 0;
        const auto take = [&at](size_t bytes) {
            const size_t here = at;
            at = (at + bytes + 255) / 256 * 256;
            return here;
        };
        scores = take(sizeof(float) * kSmallBatch * kScoreRows);
        shared_product = take(2 * kSmallBatch * I);
        beta = take(sizeof(float) * kSmallBatch);
        list = take(sizeof(SmallExpert) * K * kSmallBatch);
        count = take(sizeof(int));
        decode_product = take(2 * K * I);
        row = take(2 * H);
        input_codes = take(kSmallBatch * (H / 2));
        input_scales = take(kSmallBatch * (H / 16));
        product_codes = take(K * kSmallBatch * (I / 2));
        product_scales = take(K * kSmallBatch * (I / 16));
        total = at;
    }
};

}  // namespace

size_t small_scratch_bytes() { return Scratch().total; }

void select(const float* logits, int ld, const float* gate, int tokens, int32_t* ids, float* weight, float* beta,
            void* stream) {
    select_rows<<<(tokens + 7) / 8, 256, 0, static_cast<cudaStream_t>(stream)>>>(logits, ld, gate, tokens, ids, weight,
                                                                                 beta);
    check("select");
}

void small(const Arena& arena, const SmallLayer& layer, const float* x, int tokens, int32_t* ids, float* weight,
           float* out, void* scratch, int multiprocessors, void* stream) {
    if (tokens < 1 || tokens > kSmallBatch) {
        basalt::log::error("basalt", "nvf4 small window: %d rows (1 to %d)", tokens, kSmallBatch);
        std::abort();
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const Scratch L;
    uint8_t* b = static_cast<uint8_t*>(scratch);
    float* scores = reinterpret_cast<float*>(b + L.scores);
    auto* shared_product = reinterpret_cast<__nv_bfloat16*>(b + L.shared_product);
    float* beta = reinterpret_cast<float*>(b + L.beta);
    const SmallGroups groups{reinterpret_cast<SmallExpert*>(b + L.list), reinterpret_cast<int*>(b + L.count)};
    const Bank bank{arena.base, (long long) arena.unit, (unsigned) basalt::kernels::moe::tail_offset(H, I), layer.slot};
    const Fp8Operands gate_up{nullptr, layer.shared_gate_up,
                              reinterpret_cast<const __nv_bfloat16*>(layer.shared_gate_up_scales)};
    const DecodeSharedDown down{{shared_product, layer.shared_down,
                                 reinterpret_cast<const __nv_bfloat16*>(layer.shared_down_scales)},
                                beta};
    const auto* router = reinterpret_cast<const __nv_bfloat16*>(layer.router);
    const auto* gate_row = reinterpret_cast<const __nv_bfloat16*>(layer.shared_gate);
    constexpr int warps = 5;
    const int blocks = (E + I + 1 + warps - 1) / warps;
    const FloatOut output{out};
    PdlScope pdl(true);
    if (tokens == 1) {
        auto* row = reinterpret_cast<__nv_bfloat16*>(b + L.row);
        auto* product = reinterpret_cast<__nv_bfloat16*>(b + L.decode_product);
        decode_control_shared<warps, false, true><<<dim3(blocks, 1), warps * 32, 0, st>>>(
            x, router, gate_row, gate_up, scores, shared_product, PackedRows{nullptr, nullptr}, 1.0F, row);
        check("control");
        launch_pdl(decode_select<false>, dim3(1), dim3(32), 0, st, (const float*) scores, ids, weight, beta, 1, groups);
        check("select");
        constexpr int gate_warps = 8;
        launch_pdl(decode_vector_gate<gate_warps>, dim3(std::min(K * I / gate_warps, multiprocessors * 3)),
                   dim3(gate_warps * 32), 0, st, (const __nv_bfloat16*) row, bank, (const int*) ids, product);
        check("gate");
        constexpr int rows = 8;
        launch_pdl(decode_vector_down<rows, FloatOut, DecodeSharedDown>, dim3(H / rows), dim3((K + 1) * 32), 0, st,
                   (const __nv_bfloat16*) product, bank, (const int*) ids, (const float*) weight, output, down);
        check("down");
        return;
    }
    const PackedRows input{b + L.input_codes, b + L.input_scales};
    const PackedRows product{b + L.product_codes, b + L.product_scales};
    decode_control_shared<warps, true, false><<<dim3(blocks, tokens), warps * 32, 0, st>>>(
        x, router, gate_row, gate_up, scores, shared_product, input, layer.gate_up_divisor, nullptr);
    check("control");
    launch_pdl(decode_select<true>, dim3(1), dim3(E), 0, st, (const float*) scores, ids, weight, beta, tokens, groups);
    check("select");
    launch_pdl(vector_gate, dim3(std::min(tokens * K * (I / 16), multiprocessors * 6)), dim3(256), 0, st, bank, groups,
               input, product, layer.gate_up_divisor, layer.down_divisor);
    check("gate");
    constexpr int stripes = 2, down_rows = 8 * stripes;
    launch_pdl(vector_down<down_rows, stripes, FloatOut, DecodeSharedDown>, dim3(H / down_rows),
               dim3((8 + 2) * 32 * stripes), 0, st, product, bank, groups, (const float*) weight, tokens,
               layer.down_divisor, output, down);
    check("down");
}

}  // namespace basalt::kernels::nvf4
