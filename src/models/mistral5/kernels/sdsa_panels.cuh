// src/models/mistral5/kernels/sdsa_panels.cuh - paired-head SM120 FP8 Tensor Core SDSA indexer panels and scorer.
// Included inside namespace basalt::models::mistral5's anonymous namespace in sdsa.cu.
#pragma once

constexpr int kKeyPanel = 128;
constexpr int kPanelWords = kKeyPanel * kIdxRowBytes / sizeof(uint32_t);
static_assert(kPanelWords == 4224 && kIdxDim == 128 && kIdxHeads == 4);

// A 128-key tile stores eight 16-byte panels in MMA B-operand order,
// followed by the original 128 fp32 scales. Out-of-bounds tail rows are zero.
__global__ void idx_key_panels_kernel(const uint8_t* __restrict__ src, int64_t stride, uint32_t* __restrict__ panels,
                                      int count) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int tile = (int) blockIdx.x;
    uint32_t* dst = panels + (size_t) tile * kPanelWords;
    const int base = tile * kKeyPanel;
#pragma unroll 4
    for (int j = threadIdx.x >> 5; j < kKeyPanel; j += 8) {
        const int row = base + j;
        const auto* q = reinterpret_cast<const uint32_t*>(src + (int64_t) min(row, count - 1) * stride);
        dst[((lane >> 2) * kKeyPanel + j) * 4 + (lane & 3)] = row < count ? q[lane] : 0u;
        if (!lane) dst[4096 + j] = row < count ? q[32] : 0u;
    }
}

__device__ __forceinline__ uint32_t idx_panel_four(const float4& v) {
    return (uint32_t) to_e4m3(v.x) | (uint32_t) to_e4m3(v.y) << 8 | (uint32_t) to_e4m3(v.z) << 16 |
           (uint32_t) to_e4m3(v.w) << 24;
}

// One warp prepares four positions for all four MMA k-steps (k=32 each).
// Every lane pairs the two heads it adds first across the two MMA rows (0+1 or 2+3).
__global__ void idx_query_panels_kernel(const float4* __restrict__ src, uint4* __restrict__ panel) {
    bk::pdl_wait();
    const int w = (int) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const float4* q = src + ((size_t) w * 16 + 2 * g) * 32 + step * 8 + t;
        panel[((size_t) w * 4 + step) * 32 + lane] =
            make_uint4(idx_panel_four(q[0]), idx_panel_four(q[32]), idx_panel_four(q[4]), idx_panel_four(q[32 + 4]));
    }
}

// Paired-head dot products in exact original rounding order (matching idx_scores_wide_stage):
// fold head pairs (0+1, 2+3) in registers, exchange one partial via __shfl_xor_sync(..., 4),
// split adjacent key stripes evenly between the two lane groups, and emit float2 stores
// (using st.global.cs.v2.f32 / st.global.cs.f32 when kStream is true so >32 MiB outputs don't thrash L2).
template <bool kStream>
__global__ void __launch_bounds__(256) idx_panel_scores_kernel(
    const uint4* __restrict__ query, const float* __restrict__ qw, const int32_t* __restrict__ pos, int top_k,
    const uint32_t* __restrict__ panel, float* __restrict__ scores, int64_t ld) {
    bk::pdl_wait();
    const int r0 = (int) blockIdx.y * 32;
    const int k0 = (int) blockIdx.x * kKeyPanel;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    // Max live key across all 32 rows (handles both monotonic and non-monotonic pos arrays).
    const int last = __reduce_max_sync(0xffffffffu, pos[r0 + lane]) + 1;
    if (k0 >= last || last <= top_k) return;
    const int g = lane >> 2, t = lane & 3;
    const uint32_t* keys = panel + (size_t) blockIdx.x * kPanelWords;
    __shared__ __align__(16) uint32_t key[4096];
    __shared__ float scale[kKeyPanel];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = i * 256 + threadIdx.x;
        reinterpret_cast<uint4*>(key)[j] = reinterpret_cast<const uint4*>(keys)[j];
    }
    if (threadIdx.x < kKeyPanel) scale[threadIdx.x] = __uint_as_float(keys[4096 + threadIdx.x]);
    uint4 packed[4];
#pragma unroll
    for (int step = 0; step < 4; ++step)
        packed[step] = query[(((size_t) blockIdx.y * 8 + warp) * 4 + step) * 32 + lane];
    __syncthreads();
    float acc[16][4] = {};
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        uint32_t a[4] = {packed[step].x, packed[step].y, packed[step].z, packed[step].w};
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int i = step * 1024 + j * 32 + lane;
            mma_e4m3(acc[j], a, key[i], key[i + 512]);
        }
    }
    // Consecutive heads share the low and high rows of each MMA result.
    // Fold 0+1 and 2+3 in registers with explicit non-fused rounding (__fmul_rn / __fadd_rn).
    const int h = (g & 1) * 2;
    const int r = r0 + warp * 4 + (g >> 1);
    const int n = pos[r] + 1;
    const float w0 = qw[(size_t) r * 4 + h], w1 = qw[(size_t) r * 4 + h + 1];
    const bool pair_ok = ((reinterpret_cast<uintptr_t>(scores) | (uintptr_t) ((size_t) ld * 4)) & 7u) == 0;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
        const int kk = j * 8 + (g & 1) * 8 + 2 * t;
        float v[2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float first = __fadd_rn(__fmul_rn(w0, fmaxf(acc[j][e], 0.f)),
                                          __fmul_rn(w1, fmaxf(acc[j][2 + e], 0.f)));
            const float next = __fadd_rn(__fmul_rn(w0, fmaxf(acc[j + 1][e], 0.f)),
                                         __fmul_rn(w1, fmaxf(acc[j + 1][2 + e], 0.f)));
            // Adjacent groups of four lanes exchange one partial each.
            // The group writing the even key stripe takes the left result.
            const float other = __shfl_xor_sync(0xffffffffu, h ? first : next, 4);
            v[e] = __fmul_rn(__fadd_rn(h ? next : first, other), scale[kk + e]);
        }
        if (n > top_k && k0 + kk < n) {
            float* dest = scores + (size_t) r * (size_t) ld + (k0 + kk);
            if (pair_ok && k0 + kk + 1 < n) {
                if constexpr (kStream) __stcs(reinterpret_cast<float2*>(dest), make_float2(v[0], v[1]));
                else *reinterpret_cast<float2*>(dest) = make_float2(v[0], v[1]);
            } else {
                st_score<kStream>(dest, v[0]);
                if (k0 + kk + 1 < n) st_score<kStream>(dest + 1, v[1]);
            }
        }
    }
}
