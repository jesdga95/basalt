// The four-tap convolution and the short Gram products of a prompt tile.
#pragma once

namespace basalt::models::mistral5 {
namespace {
// For one channel, slide a four-tap convolution through consecutive rows.
namespace four_tap {
constexpr int H = 24, P = 18432, QK = H * 4 * 128, COLS = QK + H * 3 * 64, AB = H * 20;
constexpr int R = 16;
struct Tap {
    float4 weight;
    float a, b, c;
    __device__ __forceinline__ void begin(const float* proj, const float* w, const float* state, int row, int i) {
        weight = reinterpret_cast<const float4*>(w)[i];
        const float* history = row ? proj + (row - 3) * P + i : state + i;
        const int stride = row ? P : COLS;
        a = history[0], b = history[stride], c = history[2 * stride];
    }
    __device__ __forceinline__ float next(float x) {
        float s = 0.f;
        s += weight.x * a;
        s += weight.y * b;
        s += weight.z * c;
        s += weight.w * x;
        a = b, b = c, c = x;
        return s / (1.0f + expf(-s));
    }
};
__device__ __forceinline__ int channel(int h, int j, int lane) {
    return (j == 0 ? h : H + 3 * h + j - 1) * 128 + lane;
}
__device__ __forceinline__ void normalize(float (&x)[4]) {
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss += x[i] * x[i];
    const float inv = 1.f / sqrtf(warp_sum(ss) + 1e-6f);
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= inv;
}
// One thread for each unnormalized value channel. The last block prepares the first four
// fields of the per-head records, leaving fields 4 through 15 to the query and key kernel.
__global__ void __launch_bounds__(128) gdp_tail_kernel(const float* __restrict__ proj, const float* __restrict__ w,
                                                       const float* __restrict__ state, float* __restrict__ out,
                                                       float* __restrict__ ab, const float* __restrict__ a_log,
                                                       const float* __restrict__ dt_bias, int rows) {
    bk::pdl_wait();
    const int start = blockIdx.y * R, end = min(start + R, rows), t = threadIdx.x;
    const int i = QK + blockIdx.x * 128 + t;
    if (i >= COLS) {
        if (t >= 4 * H) return;
        const int h = t / 4, j = t % 4, src = j ? H + h * 3 + j - 1 : h;
        for (int r = start; r < end; ++r) {
            float* row = ab + r * AB;
            const float x = row[src];
            const float v = j ? 1.0f / (1.0f + expf(-x)) : expf(-expf(a_log[h]) * softplusf(x + dt_bias[h]));
            row[src] = v;
            row[4 * H + 16 * h + j] = v;
        }
        return;
    }
    Tap p;
    p.begin(proj, w, state, start, i);
#pragma unroll 4
    for (int r = start; r < end; ++r) out[r * COLS + i] = p.next(proj[r * P + i]);
}
// One head per block. Each warp normalizes one vector, then exchanges its elements
// with its neighbors. Two shared slices allow one barrier per row.
__global__ void __launch_bounds__(128) gdp_edges_kernel(const float* __restrict__ proj, const float* __restrict__ w,
                                                        const float* __restrict__ state, float* __restrict__ out,
                                                        float* __restrict__ ab, int rows) {
    bk::pdl_wait();
    __shared__ float vec[2][4][128];
    const int lane = threadIdx.x & 31, j = threadIdx.x >> 5, h = blockIdx.x;
    const int start = blockIdx.y * R, end = min(start + R, rows);
    const int base = channel(h, j, lane);
    Tap p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) p[i].begin(proj, w, state, start, base + 32 * i);
    const int primary = j == 0 ? 7 : j == 1 ? 4 : j == 2 ? 6 : 9;
    const int secondary = j == 0 ? 8 : 5;
    for (int r = start; r < end; ++r) {
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = p[i].next(proj[r * P + base + 32 * i]);
        normalize(x);
        float (*tile)[128] = vec[r & 1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            tile[j][32 * i + lane] = x[i];
            out[r * COLS + base + 32 * i] = x[i];
        }
        __syncthreads();
        // Six dots: k0.k1, k0.k2, k1.k2, k0.q, k1.q and k2.q.
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a += x[i] * tile[(j + 1) & 3][32 * i + lane];
            b += x[i] * tile[(j + 2) & 3][32 * i + lane];
        }
        a = warp_sum(a);
        b = warp_sum(b);
        float* rec = ab + r * AB + 4 * H + 16 * h;
        if (lane == 0) rec[primary] = a;
        if (lane == 1 && j < 2) rec[secondary] = b;
        if (j == 0 && lane < 6) rec[10 + lane] = 0.f;
    }
}
}  // namespace four_tap

}  // namespace

void gdp_prepare_prompt(const float* proj, int64_t ld, const float* w, float* state, int rows, const GdpShape& s,
                        float* conv, float* ab, int64_t ld_ab, const float* a_log, const float* dt_bias, void* stream) {
    if (s.heads == four_tap::H && s.n == 3 && s.conv == 4 && ld == four_tap::P && ld_ab == four_tap::AB &&
        rows >= 2048 && rows <= 16384 && (reinterpret_cast<uintptr_t>(w) & 15) == 0) {
        constexpr unsigned tails = (four_tap::COLS - four_tap::QK) / 128;
        const unsigned groups = (rows + four_tap::R - 1) / four_tap::R;
        const auto st = static_cast<cudaStream_t>(stream);
        bk::launch_pdl(four_tap::gdp_edges_kernel, dim3(four_tap::H, groups), dim3(128), 0, st,
                       proj, w, state, conv, ab, rows);
        bk::launch_pdl(four_tap::gdp_tail_kernel, dim3(tails + 1, groups), dim3(128), 0, st,
                       proj, w, state, conv, ab, a_log, dt_bias, rows);
        check("gdp_prepare_prompt");
        gdp_conv_commit(proj, ld, 0, state, 1, rows, s, stream);
    } else {
        gdp_conv_prep(proj, ld, w, state, rows, s, conv, nullptr, ab, ld_ab, a_log, dt_bias, stream);
        gdp_conv_commit(proj, ld, 0, state, 1, rows, s, stream);
        gdp_gram(conv, s.conv_cols(), ab, ld_ab, rows, s, stream);
    }
}

}  // namespace basalt::models::mistral5
