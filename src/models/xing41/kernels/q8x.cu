// src/models/xing41/kernels/q8x.cu - fused multi-matrix Q8_0 decode GEMV (1..8 columns, n_in multiple of 1024).
//
// Combines up to kQ8xMats Q8_0 projections reading the same quantized Q8_1 activation into one PDL-enabled launch
// (e.g. q_a + kv_a + indexer.wk, ffn_gate + ffn_up, ffn_gate_shexp + ffn_up_shexp) with exact native_q8_0_mmvq bits.
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::models::xing41 {
namespace {

namespace bk = basalt::kernels;

struct Q80B {
    half d;
    int8_t qs[32];
};
struct Q81B {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && sizeof(Q81B) == 36);

struct Q8xArgs {
    const Q80B* w[kQ8xMats];
    const Q81B* x[kQ8xMats];
    float* y[kQ8xMats];
    int n_out[kQ8xMats];
    int end[kQ8xMats];
    int n;
};

__device__ __forceinline__ void load_q80_pair(const Q80B* __restrict__ b, int kqs, int& v0, int& v1, float& d0) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(b->qs + 4 * kqs);
    if ((p & 2u) == 0u) {
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(p);
        v0 = (int) wp[0];
        v1 = (int) wp[1];
        d0 = __half2float(b->d);
    } else {
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(p - 2u);
        const uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
        v0 = (int) __byte_perm(w0, w1, 0x5432);
        v1 = (int) __byte_perm(w1, w2, 0x5432);
        d0 = (kqs == 0) ? __half2float(__ushort_as_half((unsigned short) (w0 & 0xffffu))) : __half2float(b->d);
    }
}

__device__ __forceinline__ float bfly(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

template <int NC, int R, int IT>
__global__ void __launch_bounds__(128) q8x_kernel(Q8xArgs a) {
    int m = 0;
    while (m < a.n - 1 && (int) blockIdx.x >= a.end[m]) ++m;
    const int bx = (int) blockIdx.x - (m ? a.end[m - 1] : 0);
    const Q80B* __restrict__ w = a.w[m];
    const int n_out = a.n_out[m], row0 = bx * R;
    const int tid = 32 * (int) threadIdx.y + (int) threadIdx.x;
    const int kbx0 = tid >> 2, kqs = 2 * (tid & 3);
    constexpr int bpr = IT * 32;
    int v0[R][IT], v1[R][IT];
    float d0[R][IT];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(row0 + r, n_out - 1);
#pragma unroll
        for (int it = 0; it < IT; ++it) {
            const Q80B* b = w + (size_t) row * bpr + kbx0 + 32 * it;
            load_q80_pair(b, kqs, v0[r][it], v1[r][it], d0[r][it]);
        }
    }
    bk::pdl_launch_dependents();
    bk::pdl_wait();
    const Q81B* __restrict__ x = a.x[m];
    float tmp[NC][R];
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) tmp[j][r] = 0.0f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int kbx = kbx0 + 32 * it;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            const Q81B* xj = x + (size_t) j * bpr + kbx;
            const int* u = reinterpret_cast<const int*>(xj->qs);
            const int u0 = u[kqs], u1 = u[kqs + 1];
            const float d1 = __low2float(xj->ds);
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int sumi = 0;
                sumi = DP4A(v0[r][it], u0, sumi);
                sumi = DP4A(v1[r][it], u1, sumi);
                tmp[j][r] += d0[r][it] * d1 * float(sumi);
            }
        }
    }
    __shared__ float part[3][NC * R][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int r = 0; r < R; ++r) part[threadIdx.y - 1][j * R + r][threadIdx.x] = tmp[j][r];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
    float* __restrict__ y = a.y[m];
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = tmp[j][r];
#pragma unroll
            for (int l = 0; l < 3; ++l) v += part[l][j * R + r][threadIdx.x];
            v = bfly(v);
            if (threadIdx.x == 0 && row0 + r < n_out) y[(size_t) j * n_out + row0 + r] = v;
        }
}

constexpr int q8x_rows(int nc, int it) {
    const int r = it >= 8 ? 1 : 8 / it;
    return nc * r <= 16 ? r : (16 / nc > 0 ? 16 / nc : 1);
}

template <int NC, int IT>
void launch_it(const Q8xArgs& a, int blocks, cudaStream_t s) {
    bk::launch_pdl(q8x_kernel<NC, q8x_rows(NC, IT), IT>, dim3((unsigned) blocks), dim3(32, 4), 0, s, a);
}

template <int IT>
void launch_nc(Q8xArgs a, const Q8xMat* mats, int n, int ncols, cudaStream_t s) {
    const int R = q8x_rows(ncols, IT);
    int end = 0;
    for (int i = 0; i < n; ++i) {
        end += (mats[i].n_out + R - 1) / R;
        a.end[i] = end;
    }
    switch (ncols) {
    case 1: launch_it<1, IT>(a, end, s); break;
    case 2: launch_it<2, IT>(a, end, s); break;
    case 3: launch_it<3, IT>(a, end, s); break;
    case 4: launch_it<4, IT>(a, end, s); break;
    case 5: launch_it<5, IT>(a, end, s); break;
    case 6: launch_it<6, IT>(a, end, s); break;
    case 7: launch_it<7, IT>(a, end, s); break;
    default: launch_it<8, IT>(a, end, s); break;
    }
}

}  // namespace

bool q8x_mmvq_supported(int n_in) {
    return n_in == 1024 || n_in == 2048 || n_in == 4096 || n_in == 8192;
}

void q8x_mmvq(const Q8xMat* mats, int n, int n_in, int ncols, void* stream) {
    if (n < 1 || n > kQ8xMats || ncols < 1 || ncols > 8 || !q8x_mmvq_supported(n_in)) {
        for (int i = 0; i < n; ++i) {
            kernels::native_q8_0_mmvq(mats[i].w, mats[i].x, mats[i].y, n_in, mats[i].n_out, ncols, stream);
        }
        return;
    }
    Q8xArgs a{};
    a.n = n;
    for (int i = 0; i < n; ++i) {
        a.w[i] = static_cast<const Q80B*>(mats[i].w);
        a.x[i] = static_cast<const Q81B*>(mats[i].x);
        a.y[i] = mats[i].y;
        a.n_out[i] = mats[i].n_out;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    bk::PdlScope pdl(true);
    switch (n_in / 1024) {
    case 1: launch_nc<1>(a, mats, n, ncols, s); break;
    case 2: launch_nc<2>(a, mats, n, ncols, s); break;
    case 4: launch_nc<4>(a, mats, n, ncols, s); break;
    case 8: launch_nc<8>(a, mats, n, ncols, s); break;
    default: break;
    }
}

}  // namespace basalt::models::xing41
