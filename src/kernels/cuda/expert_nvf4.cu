// src/kernels/cuda/expert_nvf4.cu - see include/basalt/kernels/expert_nvf4.hpp.
//
// NInfer's grouped W4A4 expert path for h2048_i512_e256_k8 (src/ops/moe/kernels/cuda/block_scaled/grouping.cuh,
// nvfp4/rtx5090/h2048_i512_e256_k8.cu, h2048_tma.cu and tma.cuh): the routes grouped by expert into jobs of up to 32 or
// 64 assignments, the window's rows quantized to NVFP4 once (prepare_a4_input), then one producer warp feeding consumer
// warps through mbarrier stages by TMA, the gate/up kernel's epilogue quantizing the SwiGLU product to NVFP4 for the down
// kernel, whose epilogue adds the weighted rows into the routed sum (red.global.add.v4.f32).
//
// Adapted to the pack: a weight row's stage is four in-place NVFP4 blocks (four UE4M3 scales, then 32 code bytes where
// group s keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one), 144 bytes at K 256, loaded by
// one 3D tensor map over the arena's blobs; the B fragments and scales are read from those blocks, so the activations'
// and the product's codes use the same order inside each group of 16 (byte j: values j and j + 8). Every stage is K 256.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/expert_nvf4.hpp"

#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/log.hpp"

#include <cuda.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::kernels::nvf4 {
namespace {

constexpr int H = kHidden, I = kWidth, E = kExperts, K = kTopK;
constexpr int kSingleBlock = 32, kWide = 128;
constexpr int kHistogramAssignments = 1024;
constexpr int kStepK = 256, kCodeBytes = kStepK / 2, kWeightStep = kStepK / 64 * 36;
constexpr int kProductScaleStride = I / 16;

int job_columns(int tokens) { return tokens < kWide ? 32 : 64; }
int histogram_tiles(int assignments) { return (assignments + kHistogramAssignments - 1) / kHistogramAssignments; }

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "nvf4 experts %s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

// ---- device helpers (NInfer's ops/common) ----------------------------------------------------------------------------

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }

__device__ __forceinline__ void mbar_init(uint64_t* b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, uint32_t phase) {
    asm volatile("{\n.reg .pred done;\nwait_loop_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done_%=;\nbra wait_loop_%=;\nwait_done_%=:\n}\n" ::"r"(smem_addr(b)),
                 "r"(phase), "r"(0x989680u)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
}
__device__ __forceinline__ void mbar_arrive_expect_tx(uint64_t* b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_fence_init() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }

__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
                     smem_addr(dst)),
                 "l"(map), "r"(c0), "r"(c1), "r"(smem_addr(bar))
                 : "memory");
}
__device__ __forceinline__ void tma_load_3d(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar) {
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
            smem_addr(dst)),
        "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(smem_addr(bar))
        : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_nvfp4_e4m3(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sfa,
                                               unsigned sfb) {
    constexpr unsigned short kId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "h"(kId), "h"(kId), "r"(sfb),
                   "h"(kId), "h"(kId));
}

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

// Calibrated activation profile: the group's UE4M3 scale e4m3(divisor * max / 6).
__device__ __forceinline__ uint8_t activation_scale(float maximum, float divisor) {
    return __nv_cvt_float_to_fp8(__fdiv_rn(divisor * maximum, 6.0F), __NV_SATFINITE, __NV_E4M3);
}

// two values as one E2M1 byte: `lo` in the low nibble
__device__ __forceinline__ unsigned e2m1x2(float lo, float hi) {
    return (unsigned) __nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest);
}

struct Quantized16 {
    uint32_t lo, hi;
    uint8_t scale;
};

// FP32 input, one group of 16 with the tensor divisor (NInfer's quantize_nvfp4_k16): byte j holds values j and j + 8.
__device__ __forceinline__ Quantized16 quantize16(const float* source, float divisor) {
    const float4 v0 = *reinterpret_cast<const float4*>(source), v1 = *reinterpret_cast<const float4*>(source + 4);
    const float4 v2 = *reinterpret_cast<const float4*>(source + 8), v3 = *reinterpret_cast<const float4*>(source + 12);
    float x[16] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w, v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w};
    float maximum = 0.0F;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = fmaxf(maximum, fabsf(x[i]));
    Quantized16 r{0, 0, 0};
    r.scale = activation_scale(maximum, divisor);
    if (r.scale == 0) return r;
    const float decoded = decode_e4m3(r.scale);
#pragma unroll
    for (int i = 0; i < 16; ++i) x[i] = __fdiv_rn(x[i] * divisor, decoded);
    uint32_t b[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) b[j] = e2m1x2(x[j], x[j + 8]);
    r.lo = b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24);
    r.hi = b[4] | (b[5] << 8) | (b[6] << 16) | (b[7] << 24);
    return r;
}

// ---- grouping (NInfer's grouping.cuh and the h2048 publish) ------------------------------------------------------------

struct Groups {
    int* counts;
    int* offsets;
    int* cursors;
    int* job_experts;
    int* job_columns;
    int* jobs;
    int* assignments;
    int* load_range;
};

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

// [minimum nonempty load, maximum load, active experts]
__device__ void publish_load_range(int* range, int count) {
    constexpr int warps = E / 32;
    __shared__ int minima[warps], maxima[warps], actives[warps];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int low = count ? count : INT_MAX, high = count;
    int active = __popc(__ballot_sync(0xffffffff, count > 0));
#pragma unroll
    for (int d = 16; d; d /= 2) {
        low = min(low, __shfl_down_sync(0xffffffff, low, d));
        high = max(high, __shfl_down_sync(0xffffffff, high, d));
    }
    if (!lane) {
        minima[warp] = low;
        maxima[warp] = high;
        actives[warp] = active;
    }
    __syncthreads();
    if (!warp) {
        low = lane < warps ? minima[lane] : INT_MAX;
        high = lane < warps ? maxima[lane] : 0;
        active = lane < warps ? actives[lane] : 0;
#pragma unroll
        for (int d = 16; d; d /= 2) {
            low = min(low, __shfl_down_sync(0xffffffff, low, d));
            high = max(high, __shfl_down_sync(0xffffffff, high, d));
            active += __shfl_down_sync(0xffffffff, active, d);
        }
        if (!lane) {
            range[0] = low;
            range[1] = high;
            range[2] = active;
        }
    }
}

__device__ void publish(Groups g, int count, int columns) {
    __shared__ int scan[E / 32];
    const int expert = threadIdx.x;
    g.counts[expert] = count;
    publish_load_range(g.load_range, count);
    const int end = inclusive_expert_scan(count, scan);
    g.offsets[expert] = end - count;
    if (g.cursors) g.cursors[expert] = end - count;
    if (expert == E - 1) g.offsets[E] = end;
    const int jobs = (count + columns - 1) / columns;
    const int end_job = inclusive_expert_scan(jobs, scan);
    for (int j = 0; j < jobs; ++j) {
        g.job_experts[end_job - jobs + j] = expert;
        g.job_columns[end_job - jobs + j] = j * columns;
    }
    if (expert == E - 1) *g.jobs = end_job;
}

__global__ __launch_bounds__(E) void group_small(const int* ids, Groups g, int tokens, int columns, int* packed_routes) {
    __shared__ int counts[E], ranks[K * kSingleBlock];
    const int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();
    for (int a = tid; a < K * tokens; a += E) ranks[a] = atomicAdd(counts + ids[a], 1);
    __syncthreads();
    publish(g, counts[tid], columns);
    __syncthreads();
    for (int a = tid; a < K * tokens; a += E) {
        const int e = ids[a];
        const int rank = counts[e] == tokens ? a / K : ranks[a];
        const int packed = g.offsets[e] + rank;
        g.assignments[packed] = a;
        packed_routes[a] = packed;
    }
}

// Each CTA overwrites its own histogram; the following scan owns the global counts.
__global__ __launch_bounds__(E) void count_tiles(const int* ids, int* histograms, int assignments) {
    __shared__ int counts[E];
    const int tid = threadIdx.x;
    const int begin = blockIdx.x * kHistogramAssignments;
    counts[tid] = 0;
    __syncthreads();
    for (int a = begin + tid; a < min(begin + kHistogramAssignments, assignments); a += E) atomicAdd(counts + ids[a], 1);
    __syncthreads();
    histograms[blockIdx.x * E + tid] = counts[tid];
}

__global__ __launch_bounds__(E) void scan_routes(Groups g, const int* histograms, int tiles, int columns) {
    int count = 0;
    for (int i = 0; i < tiles; ++i) count += histograms[i * E + threadIdx.x];
    publish(g, count, columns);
}

__global__ void pack_routes(const int* ids, Groups g, int tokens, int* packed_routes) {
    const int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= K * tokens) return;
    const int e = ids[a];
    // Full-load experts have one assignment per token: pack them in token order.
    const int packed = g.counts[e] == tokens ? g.offsets[e] + a / K : atomicAdd(g.cursors + e, 1);
    g.assignments[packed] = a;
    packed_routes[a] = packed;
}

// One token: its rows' NVFP4 codes and scales at each of its packed assignments (once when every active expert
// takes every token), and its routed sum cleared.
__global__ __launch_bounds__(H / 16) void prepare_a4_input(const float* x, float* routed_sum, uint8_t* codes, uint8_t* scales,
                                                          const int* packed_routes, const int* load_range, float divisor,
                                                          int tokens) {
    const int token = blockIdx.x, group = threadIdx.x;
    auto* sums = reinterpret_cast<float4*>(routed_sum + (size_t) token * H);
#pragma unroll
    for (int i = 0; i < 4; ++i) sums[group + i * (H / 16)] = make_float4(0.f, 0.f, 0.f, 0.f);
    const bool broadcast = load_range[0] == tokens;
    const Quantized16 q = quantize16(x + (size_t) token * H + group * 16, divisor);
    const auto store = [&](int packed) {
        const size_t index = (size_t) packed * (H / 16) + group;
        *reinterpret_cast<uint2*>(codes + index * 8) = make_uint2(q.lo, q.hi);
        scales[index] = q.scale;
    };
    if (broadcast) {
        store(token);
    } else {
#pragma unroll
        for (int slot = 0; slot < K; ++slot) store(packed_routes[token * K + slot]);
    }
}

__global__ void add_rows(const float4* routed, const float4* shared, float4* out, int n4) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 r = routed[i], s = shared[i];
    out[i] = make_float4(r.x + s.x, r.y + s.y, r.z + s.z, r.w + s.w);
}

// ---- the TMA contraction (NInfer's nvfp4/rtx5090/tma.cuh at K 256) ----------------------------------------------------

struct alignas(128) Maps {
    CUtensorMap codes, weights, input_scales;
};

template <bool Gate, int Columns, int Features, int Stages, int RowWarps, int TokenWarps, bool Persistent = false>
struct Shape {
    static constexpr bool gate = Gate, persistent = Persistent;
    static constexpr int columns = Columns, features = Features, stages = Stages;
    static constexpr int k = Gate ? H : I, steps = k / kStepK;
    static_assert(!Persistent || steps % 2 == 0);
    static constexpr int rows = Gate ? I : H;
    static constexpr int branches = Gate ? 2 : 1, row_warps = RowWarps;
    static constexpr int warps = RowWarps * TokenWarps;
    static constexpr int threads = (warps + 1) * 32;
    static constexpr int warp_columns = Columns / TokenWarps, warp_features = Features / RowWarps;
    static constexpr int mmas_tokens = warp_columns / 16, mmas_rows = warp_features / 8;
    static_assert(rows % Features == 0 && warp_columns % 16 == 0);
    static_assert(warp_features % (Gate ? 32 : 8) == 0);
};

template <class S>
struct alignas(1024) Tile {
    alignas(1024) uint8_t input[S::stages][S::columns * kCodeBytes];
    alignas(128) uint8_t weights[S::stages][S::branches][S::features * kWeightStep];
    alignas(128) unsigned input_scales[S::stages][S::columns][4];
    uint64_t full[S::stages], empty[S::stages];
};

template <class S>
struct Destinations {
    int tokens[S::gate ? 1 : S::columns];
    float coefficients[S::gate ? 1 : S::columns];
};

// the K 256 schedule's 128-byte TMA swizzle
__device__ __forceinline__ int swizzle(int row, int column) { return row * 128 + (((column / 16) ^ (row & 7)) * 16); }

template <class S>
__device__ void produce(Tile<S>& tile, const Maps& maps, int input_begin, int slot, int row_begin, int epoch) {
    constexpr int bytes = S::columns * (kCodeBytes + 16) + S::branches * S::features * kWeightStep;
#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage = step % S::stages;
        const int phase = 1 ^ ((step / S::stages) & 1);
        mbar_wait(&tile.empty[stage], phase);
        auto* full = &tile.full[stage];
        mbar_arrive_expect_tx(full, bytes);
        tma_load_2d(tile.input[stage], &maps.codes, kt * kCodeBytes, input_begin, full);
#pragma unroll
        for (int b = 0; b < S::branches; ++b)
            tma_load_3d(tile.weights[stage][b], &maps.weights, kt * kWeightStep, row_begin + b * S::rows, slot, full);
        tma_load_2d(tile.input_scales[stage], &maps.input_scales, kt * 16, input_begin, full);
    }
}

template <class S>
__device__ void consume(Tile<S>& tile, int lane, int warp, int columns, float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4],
                        int epoch) {
    const int warp_m = warp / S::row_warps, warp_n = warp % S::row_warps;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) * 8);
    const int a_byte = (lane >> 4) * 16;
    const int a_scale_row = ((lane & 1) * 8) + (lane >> 2);
    const int b_row = lane >> 2, tig = lane & 3;
    const int column_begin = warp_m * S::warp_columns;
#pragma unroll 1
    for (int kt = 0; kt < S::steps; ++kt) {
        const int step = (S::persistent ? epoch * S::steps : 0) + kt;
        const int stage = step % S::stages;
        mbar_wait(&tile.full[stage], (step / S::stages) & 1);
        if (column_begin >= columns) {
            if (!lane) mbar_arrive(&tile.empty[stage]);
            continue;
        }
#pragma unroll
        for (int half = 0; half < kStepK / 64; ++half) {
            unsigned a[S::mmas_tokens][4], ax[S::mmas_tokens];
#pragma unroll
            for (int m = 0; m < S::mmas_tokens; ++m) {
                const int base = column_begin + m * 16;
                if (base >= columns) continue;
                const auto* ptr = tile.input[stage] + swizzle(base + a_row, half * 32 + a_byte);
                ldmatrix_x4(a[m][0], a[m][1], a[m][2], a[m][3], smem_addr(ptr));
                ax[m] = tile.input_scales[stage][base + a_scale_row][half];
            }
#pragma unroll
            for (int b = 0; b < S::branches; ++b) {
                const auto load_weight = [&](int n) {
                    const uint8_t* p =
                        tile.weights[stage][b] + (warp_n * S::warp_features + n * 8 + b_row) * kWeightStep + half * 36;
                    uint3 fragment;
                    fragment.x = *reinterpret_cast<const uint32_t*>(p + 4 + 4 * tig);
                    fragment.y = *reinterpret_cast<const uint32_t*>(p + 20 + 4 * tig);
                    // the pack's scale bytes: bit 7 ignored, 0x7F (NaN in hardware) as 0
                    const unsigned v = *reinterpret_cast<const uint32_t*>(p) & 0x7f7f7f7fu;
                    fragment.z = v & ~__vcmpeq4(v, 0x7f7f7f7fu);
                    return fragment;
                };
                auto weight = load_weight(0);
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) {
                    const auto current = weight;
                    if (n + 1 < S::mmas_rows) weight = load_weight(n + 1);
#pragma unroll
                    for (int m = 0; m < S::mmas_tokens; ++m) {
                        if (column_begin + m * 16 >= columns) continue;
                        mma_nvfp4_e4m3(acc[m][b][n], a[m], current.x, current.y, ax[m], current.z);
                    }
                }
            }
        }
        __syncwarp();
        if (!lane) mbar_arrive(&tile.empty[stage]);
    }
}

struct ProductGroup {
    uint2 codes;
    uint8_t scale;
};

// One group of 16 product features over a quad: this lane's features 2 c, 2 c + 1 (in `a`) and 2 c + 8, 2 c + 9 (in
// `b`) are the pack order's bytes 2 c and 2 c + 1. NInfer's ExpertProduct quantizer.
__device__ __forceinline__ ProductGroup encode_product(float2 a, float2 b, float divisor, int lane) {
    float largest = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, 1));
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffff, largest, 2));
    const uint8_t scale = activation_scale(largest, divisor);
    unsigned v = 0;
    if (scale) {
        const float factor = divisor * rcp_approx_ftz(decode_e4m3(scale));
        v = e2m1x2(a.x * factor, b.x * factor) | (e2m1x2(a.y * factor, b.y * factor) << 8);
    }
    unsigned word = v << ((lane & 1) * 16);
    word |= __shfl_xor_sync(0xffffffff, word, 1);
    const unsigned other = __shfl_xor_sync(0xffffffff, word, 2);
    return {(lane & 2) ? make_uint2(other, word) : make_uint2(word, other), scale};
}

__device__ __forceinline__ void add_output(float* destination, float x, float y, float z, float w) {
    asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" ::"l"(destination), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}

struct Job {
    int expert, relative, packed, columns, row_begin, slot;
};

template <class S>
__device__ __forceinline__ Job get_job(const Groups& groups, const int* slots, int task) {
    constexpr int row_tiles = S::rows / S::features;
    const int j = task / row_tiles;
    const int e = groups.job_experts[j], count = groups.counts[e];
    int relative = groups.job_columns[j], row = task % row_tiles;
    if constexpr (S::persistent) {
        // Within an expert, let adjacent work share a weight row tile.
        const int grouped_tiles = (count + S::columns - 1) / S::columns;
        const int index = (relative / S::columns) * row_tiles + row;
        row = index / grouped_tiles;
        relative = index % grouped_tiles * S::columns;
    }
    return {e, relative, groups.offsets[e] + relative, min(S::columns, count - relative), row * S::features, slots[e]};
}

struct Bank {
    const uint8_t* base;
    long long unit;
    unsigned tail;
    const int* slots;
};

template <class S>
__device__ __forceinline__ void emit_tile(const Job job, const Bank& bank, const Destinations<S>& destinations, float input_divisor,
                                          float product_divisor, uint8_t* product, uint8_t* scales, float* output, int lane,
                                          int warp, const float (&acc)[S::mmas_tokens][S::branches][S::mmas_rows][4]) {
    const int warp_column = (warp / S::row_warps) * S::warp_columns + lane / 4;
    const int warp_row = job.row_begin + (warp % S::row_warps) * S::warp_features;
    if ((warp / S::row_warps) * S::warp_columns >= job.columns) return;
    const float4 tail = *reinterpret_cast<const float4*>(bank.base + (long long) job.slot * bank.unit + bank.tail);
    if constexpr (S::gate) {
        const float gate_factor = __fdiv_rn(tail.x, input_divisor), up_factor = __fdiv_rn(tail.y, input_divisor);
        const auto product_of = [](float gate, float up) {   // NInfer's ExpertProduct
            const float z = exp2_approx(-fabsf(gate) * 1.4426950408889634F);
            return ((gate * (gate >= 0 ? 1.F : z)) * rcp_approx_ftz(1.F + z)) * up;
        };
#pragma unroll
        for (int m = 0; m < S::mmas_tokens; ++m)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int column = warp_column + m * 16 + p * 8;
#pragma unroll
                for (int n = 0; n < S::mmas_rows; n += 4) {
                    const auto pair = [&](int row) {
                        const auto& gate = acc[m][0][row];
                        const auto& up = acc[m][1][row];
                        return make_float2(product_of(gate[2 * p] * gate_factor, up[2 * p] * up_factor),
                                           product_of(gate[2 * p + 1] * gate_factor, up[2 * p + 1] * up_factor));
                    };
                    const auto a = encode_product(pair(n), pair(n + 1), product_divisor, lane);
                    const auto b = encode_product(pair(n + 2), pair(n + 3), product_divisor, lane);
                    if (!(lane & 3) && column < job.columns) {
                        const int out = job.packed + column;
                        const int row = warp_row + n * 8;
                        *reinterpret_cast<uint4*>(product + (size_t) out * (I / 2) + row / 2) =
                            make_uint4(a.codes.x, a.codes.y, b.codes.x, b.codes.y);
                        *reinterpret_cast<uint16_t*>(scales + (size_t) out * kProductScaleStride + row / 16) =
                            (uint16_t) (a.scale | (b.scale << 8));
                    }
                }
            }
    } else {
        const float factor = __fdiv_rn(tail.z, input_divisor);
#pragma unroll
        for (int m = 0; m < S::mmas_tokens; ++m)
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int column = warp_column + m * 16 + p * 8;
                const bool live = column < job.columns;
                const int token = live ? destinations.tokens[column] : 0;
                const float weighted = live ? destinations.coefficients[column] * factor : 0.f;
#pragma unroll
                for (int n = 0; n < S::mmas_rows; ++n) {
                    const float x = acc[m][0][n][2 * p] * weighted;
                    const float y = acc[m][0][n][2 * p + 1] * weighted;
                    const int row = warp_row + n * 8 + (lane & 3) * 2;
                    const float z = __shfl_xor_sync(0xffffffff, x, 1);
                    const float w = __shfl_xor_sync(0xffffffff, y, 1);
                    if (live && !(lane & 1)) add_output(output + (size_t) token * H + row, x, y, z, w);
                }
            }
    }
}

template <class S>
__global__ __launch_bounds__(S::threads, 1) void kernel(const __grid_constant__ Maps maps, const __grid_constant__ Groups groups,
                                                        const __grid_constant__ Bank bank, float input_divisor,
                                                        float product_divisor, const float* coefficients, uint8_t* product,
                                                        uint8_t* scales, float* output, int tokens, bool broadcast) {
    constexpr int row_tiles = S::rows / S::features;
    const int tasks = *groups.jobs * row_tiles;
    constexpr int chunk = S::persistent ? 2 : 1;
    const auto task_at = [=](int item) { return (blockIdx.x + item / chunk * gridDim.x) * chunk + item % chunk; };
    if (task_at(0) >= tasks) return;
    // The fragment addresses require a zero-phase TMA swizzle base.
    extern __shared__ __align__(1024) uint8_t buffer[];
    auto& tile = *reinterpret_cast<Tile<S>*>(buffer);
    __shared__ Destinations<S> destinations;
    if constexpr (!S::gate && !S::persistent) {
        const auto job = get_job<S>(groups, bank.slots, task_at(0));
        if (threadIdx.x < job.columns) {
            const int assignment = groups.assignments[job.packed + threadIdx.x];
            destinations.tokens[threadIdx.x] = assignment / K;
            destinations.coefficients[threadIdx.x] = coefficients[assignment];
        }
    }
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < S::stages; ++stage) {
            mbar_init(&tile.full[stage], 1);
            mbar_init(&tile.empty[stage], S::warps);
        }
        mbar_fence_init();
    }
    __syncthreads();
    const bool shared_input = broadcast && groups.load_range[0] == tokens;
    if (threadIdx.x < 32) {
        if (threadIdx.x != 0) return;
        int epoch = 0;
        // Keep the stage phase across jobs so this warp can fill the next tile as soon as a consumer frees a stage,
        // including during the epilogue.
        for (int i = 0, task; (task = task_at(i)) < tasks; ++i) {
            const auto job = get_job<S>(groups, bank.slots, task);
            produce<S>(tile, maps, shared_input ? job.relative : job.packed, job.slot, job.row_begin, epoch++);
            if constexpr (!S::persistent) break;
        }
        return;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32 - 1;
    int epoch = 0;
    for (int i = 0, task; (task = task_at(i)) < tasks; ++i) {
        const auto job = get_job<S>(groups, bank.slots, task);
        float acc[S::mmas_tokens][S::branches][S::mmas_rows][4]{};
        if constexpr (!S::gate && S::persistent) {
            constexpr int consumers = S::warps * 32;
            const int tid = threadIdx.x - 32;
            for (int col = tid; col < job.columns; col += consumers) {
                const int a = groups.assignments[job.packed + col];
                destinations.tokens[col] = a / K;
                destinations.coefficients[col] = coefficients[a];
            }
            asm volatile("bar.sync 1, %0;" ::"r"(consumers) : "memory");
        }
        consume<S>(tile, lane, warp, job.columns, acc, epoch++);
        emit_tile<S>(job, bank, destinations, input_divisor, product_divisor, product, scales, output, lane, warp, acc);
        if constexpr (!S::gate && S::persistent) asm volatile("bar.sync 1, %0;" ::"r"(S::warps * 32) : "memory");
        if constexpr (!S::persistent) break;
    }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                              const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                              CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeFn encode_fn() {
    static const EncodeFn f = [] {
        void* q = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &q, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess) {
            cudaGetLastError();
            return (EncodeFn) nullptr;
        }
        return reinterpret_cast<EncodeFn>(q);
    }();
    return f;
}

bool make_map(CUtensorMap& map, const void* storage, uint64_t columns, uint64_t rows, uint32_t box_columns, uint32_t box_rows,
              CUtensorMapSwizzle swizzle) {
    const cuuint64_t dimensions[]{columns, rows}, strides[]{columns};
    const cuuint32_t box[]{box_columns, box_rows}, steps[]{1, 1};
    return encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(storage), dimensions, strides, box, steps,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// a matrix of every blob in the arena: rows of `row_bytes` (K 256 stages of 144 bytes), `rows` of them an expert, the
// expert at its start in units
bool make_bank_map(CUtensorMap& map, const uint8_t* base, uint64_t row_bytes, uint64_t rows, uint64_t unit, uint64_t units,
                   uint32_t box_rows) {
    const cuuint64_t dimensions[]{row_bytes, rows, units}, strides[]{row_bytes, unit};
    const cuuint32_t box[]{(cuuint32_t) kWeightStep, box_rows, 1}, steps[]{1, 1, 1};
    return encode_fn()(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<uint8_t*>(base), dimensions, strides, box, steps,
                       CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

// NInfer's h2048 schedules, at K 256
using Gate32 = Shape<true, 32, 64, 2, 2, 1>;
using Down32 = Shape<false, 32, 128, 2, 4, 1>;
using Gate64 = Shape<true, 64, 64, 3, 2, 2, true>;
using Down64 = Shape<false, 64, 128, 2, 4, 2>;

template <class S>
int prepare_shared() {
    constexpr int bytes = (int) sizeof(Tile<S>);
    static_assert(bytes <= 99 * 1024);
    static thread_local int set_dev = -1;
    int dev = 0;
    cudaGetDevice(&dev);
    if (set_dev != dev) {
        cudaFuncSetAttribute(kernel<S>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        set_dev = dev;
    }
    return bytes;
}

size_t align_up(size_t v) { return (v + 1023) & ~(size_t) 1023; }

struct Layout {
    size_t counts, offsets, cursors, job_experts, job_columns, jobs, assignments, load_range, histograms, packed_routes;
    size_t input_codes, input_scales, product_codes, product_scales, routed_sum, total;
    explicit Layout(int max_tokens) {
        const size_t cap = (size_t) max_tokens * K, jobs_cap = cap / 32 + E, tiles = (size_t) histogram_tiles((int) cap);
        size_t at = 0;
        const auto take = [&](size_t bytes) {
            const size_t r = at;
            at = align_up(at + bytes);
            return r;
        };
        counts = take(E * 4);
        offsets = take((E + 1) * 4);
        cursors = take(E * 4);
        job_experts = take(jobs_cap * 4);
        job_columns = take(jobs_cap * 4);
        jobs = take(16);
        assignments = take(cap * 4);
        load_range = take(16);
        histograms = take(tiles * E * 4);
        packed_routes = take(cap * 4);
        input_codes = take(cap * (H / 2));
        input_scales = take(cap * (H / 16));
        product_codes = take(cap * (I / 2));
        product_scales = take(cap * kProductScaleStride);
        routed_sum = take((size_t) max_tokens * H * 4);
        total = at;
    }
};

}  // namespace

struct Experts::State {
    Arena arena;
    int max_tokens = 0;
    uint8_t* scratch = nullptr;
    Groups groups{};
    int* histograms = nullptr;
    int* packed_routes = nullptr;
    uint8_t *input_codes = nullptr, *input_scales = nullptr, *product_codes = nullptr, *product_scales = nullptr;
    float* routed_sum = nullptr;
    Maps gate[2], down[2];   // [0]: 32-column jobs, [1]: 64
};

size_t scratch_bytes(int max_tokens) { return Layout(max_tokens).total; }

Experts::~Experts() { delete state_; }

bool Experts::init(const Arena& arena, void* scratch, int max_tokens) {
    if (encode_fn() == nullptr || arena.base == nullptr || arena.unit % 16 != 0 || arena.units <= 0) return false;
    auto* s = new State;
    s->arena = arena;
    s->max_tokens = max_tokens;
    s->scratch = static_cast<uint8_t*>(scratch);
    const Layout L(max_tokens);
    uint8_t* b = s->scratch;
    const auto ints = [&](size_t off) { return reinterpret_cast<int*>(b + off); };
    s->groups = {ints(L.counts), ints(L.offsets),     ints(L.cursors), ints(L.job_experts),
                 ints(L.job_columns), ints(L.jobs), ints(L.assignments), ints(L.load_range)};
    s->histograms = ints(L.histograms);
    s->packed_routes = ints(L.packed_routes);
    s->input_codes = b + L.input_codes;
    s->input_scales = b + L.input_scales;
    s->product_codes = b + L.product_codes;
    s->product_scales = b + L.product_scales;
    s->routed_sum = reinterpret_cast<float*>(b + L.routed_sum);
    const uint64_t cap = (uint64_t) max_tokens * K;
    const uint64_t gu_row = H / 64 * 36, dn_row = I / 64 * 36;
    const size_t down_off = 2 * (size_t) I * gu_row;
    bool ok = true;
    for (int v = 0; v < 2; ++v) {
        const uint32_t cols = v ? 64 : 32;
        ok = ok && make_map(s->gate[v].codes, s->input_codes, H / 2, cap, kCodeBytes, cols, CU_TENSOR_MAP_SWIZZLE_128B) &&
             make_map(s->gate[v].input_scales, s->input_scales, H / 16, cap, 16, cols, CU_TENSOR_MAP_SWIZZLE_NONE) &&
             make_bank_map(s->gate[v].weights, arena.base, gu_row, 2 * I, arena.unit, arena.units, 64) &&
             make_map(s->down[v].codes, s->product_codes, I / 2, cap, kCodeBytes, cols, CU_TENSOR_MAP_SWIZZLE_128B) &&
             make_map(s->down[v].input_scales, s->product_scales, kProductScaleStride, cap, 16, cols,
                      CU_TENSOR_MAP_SWIZZLE_NONE) &&
             make_bank_map(s->down[v].weights, arena.base + down_off, dn_row, H, arena.unit, arena.units, 128);
    }
    if (!ok) {
        delete s;
        return false;
    }
    delete state_;
    state_ = s;
    return true;
}

void Experts::run(const Layer& layer, const float* x, int tokens, const int32_t* ids, const float* weight,
                  void* stream) const {
    const State& s = *state_;
    const cudaStream_t st = (cudaStream_t) stream;
    if (tokens <= kMinTokens || tokens > s.max_tokens) {
        basalt::log::error("basalt", "nvf4 experts: %d rows (built for %d..%d)", tokens, kMinTokens + 1, s.max_tokens);
        std::abort();
    }
    const int assignments = K * tokens;
    const int columns = job_columns(tokens);
    const Groups& g = s.groups;
    if (tokens <= kSingleBlock) {
        group_small<<<1, E, 0, st>>>(ids, g, tokens, columns, s.packed_routes);
    } else {
        const int tiles = histogram_tiles(assignments);
        count_tiles<<<tiles, E, 0, st>>>(ids, s.histograms, assignments);
        scan_routes<<<1, E, 0, st>>>(g, s.histograms, tiles, columns);
        pack_routes<<<(assignments + E - 1) / E, E, 0, st>>>(ids, g, tokens, s.packed_routes);
    }
    prepare_a4_input<<<tokens, H / 16, 0, st>>>(x, s.routed_sum, s.input_codes, s.input_scales, s.packed_routes,
                                               g.load_range, layer.gate_up_divisor, tokens);
    const int jobs = assignments / columns + std::min(E, assignments);
    const Bank bank{s.arena.base, (long long) s.arena.unit, (unsigned) basalt::kernels::moe::tail_offset(H, I), layer.slot};
    const auto run = [&]<class S>(const Maps& maps, bool broadcast, float input_divisor) {
        const int shared_bytes = prepare_shared<S>();
        const int tasks = jobs * (S::rows / S::features);
        int blocks = tasks;
        if constexpr (S::persistent) {
            static thread_local int sms = 0;
            if (sms == 0) {
                int dev = 0;
                cudaGetDevice(&dev);
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            }
            blocks = std::min((tasks + 1) / 2, 2 * sms);
        }
        kernel<S><<<blocks, S::threads, shared_bytes, st>>>(maps, g, bank, input_divisor, layer.down_divisor, weight,
                                                            s.product_codes, s.product_scales, s.routed_sum, tokens,
                                                            broadcast);
    };
    if (columns == 64) {
        run.template operator()<Gate64>(s.gate[1], true, layer.gate_up_divisor);
        run.template operator()<Down64>(s.down[1], false, layer.down_divisor);
    } else {
        run.template operator()<Gate32>(s.gate[0], true, layer.gate_up_divisor);
        run.template operator()<Down32>(s.down[0], false, layer.down_divisor);
    }
    check("run");
}

void Experts::finish(const float* shared, float* out, int tokens, void* stream) const {
    const int n4 = tokens * H / 4;
    add_rows<<<(n4 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const float4*>(state_->routed_sum),
                                                                  reinterpret_cast<const float4*>(shared),
                                                                  reinterpret_cast<float4*>(out), n4);
    check("finish");
}

}  // namespace basalt::kernels::nvf4
