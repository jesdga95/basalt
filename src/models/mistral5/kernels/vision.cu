// src/models/mistral5/kernels/vision.cu - the image encoder's glue between its cuBLAS products
// (basalt/models/mistral5/kernels.hpp). A block per row where a row reduces, its sums in a fixed order.
#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ uint16_t to_bf16(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

// A block's sum, the warps' partial sums added in warp order.
__device__ float block_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) red[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) t += red[i];
    __syncthreads();
    return t;
}

__global__ void patches_kernel(const float* planar, int gx, int gy, int patch, float* out) {
    const int r = blockIdx.x, py = r / gx, px = r % gx;
    const int W = gx * patch, H = gy * patch, per = patch * patch;
    for (int i = threadIdx.x; i < 3 * per; i += blockDim.x) {
        const int c = i / per, ky = (i % per) / patch, kx = i % patch;
        out[(size_t) r * 3 * per + i] = planar[((size_t) c * H + py * patch + ky) * W + px * patch + kx];
    }
}

__global__ void rms_bf16_kernel(const float* x, const float* w, int n, float eps, uint16_t* out) {
    __shared__ float red[32];
    const float* xr = x + (size_t) blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum(ss, red) / (float) n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) blockIdx.x * n + i] = to_bf16(xr[i] * inv * w[i]);
}

// the 2D rotary table: table[pos][pair] = (cos, sin) of angle pos * f(pair), the same for every row sharing x or y
__global__ void rope_table_kernel(float* table, int positions, int half, int hd, float theta) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= positions * half) return;
    const int pos = i / half, pair = i % half;
    const int m = pair < half / 2 ? 2 * pair : 2 * (pair - half / 2) + 1;   // freqs[::2] rows, freqs[1::2] columns
    const float f = (float) pow((double) theta, -2.0 * m / hd);
    float sn, cs;
    sincosf((float) pos * f, &sn, &cs);
    table[(size_t) pos * half * 2 + 2 * pair] = cs;
    table[(size_t) pos * half * 2 + 2 * pair + 1] = sn;
}

// grid (rows, 3): y 0 q, 1 k, 2 v
__global__ void qkv_rope_kernel(const float* qkv, int gx, int heads, int hd, const float* table, uint16_t* q, uint16_t* k,
                                uint16_t* v) {
    const int r = blockIdx.x, part = blockIdx.y, W = heads * hd;
    const float* src = qkv + (size_t) r * 3 * W + (size_t) part * W;
    uint16_t* dst = (part == 0 ? q : part == 1 ? k : v) + (size_t) r * W;
    if (part == 2) {
        for (int i = threadIdx.x; i < W; i += blockDim.x) dst[i] = to_bf16(src[i]);
        return;
    }
    const int y = r / gx, x = r % gx;
    const int half = hd / 2;
    for (int j = threadIdx.x; j < W / 2; j += blockDim.x) {
        const int i = j % half;   // the pair within its head
        const int pos = i < half / 2 ? y : x;
        const float2 cs = *reinterpret_cast<const float2*>(table + ((size_t) pos * half + i) * 2);
        const float a = src[2 * j], b = src[2 * j + 1];
        dst[2 * j] = to_bf16(a * cs.x - b * cs.y);
        dst[2 * j + 1] = to_bf16(a * cs.y + b * cs.x);
    }
}

__global__ void swiglu_kernel(const float* gu, int f, uint16_t* out) {
    const float* row = gu + (size_t) blockIdx.x * 2 * f;
    for (int i = threadIdx.x; i < f; i += blockDim.x) {
        const float g = row[i];
        out[(size_t) blockIdx.x * f + i] = to_bf16(g / (1.f + __expf(-g)) * row[f + i]);
    }
}

__global__ void unfold2_kernel(const uint16_t* x, int gx, int w, uint16_t* out) {
    const int mr = blockIdx.x, mx = gx / 2, by = mr / mx, bx = mr % mx;
    for (int i = threadIdx.x; i < 4 * w; i += blockDim.x) {
        const int c = i / 4, ky = (i % 4) / 2, kx = i % 2;
        out[(size_t) mr * 4 * w + i] = x[((size_t) (2 * by + ky) * gx + 2 * bx + kx) * w + c];
    }
}

__global__ void gelu_kernel(const float* x, int64_t count, uint16_t* out) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < count; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = x[i];
        const float t = tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v));
        out[i] = to_bf16(0.5f * v * (1.f + t));
    }
}

// ---- full attention (flash pass) over token-major BF16 q, k, v [n][heads * 128] -> out [n][heads * 128]
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void mma16816_bf16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// one head, 64 queries a block (4 warps, 16 rows each), keys in 32-token tiles; scores and softmax state fp32 in
// registers, probabilities BF16 for the P.V product.
constexpr int kHD = 128, kDS = kHD + 8, kBQ = 64, kBK = 32, kNT = kBK / 8, kKS = kHD / 16;
__global__ void __launch_bounds__(128) flash_attn_kernel(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K,
                                                         const uint16_t* __restrict__ V, uint16_t* __restrict__ O, int n,
                                                         int width, float scale_log2) {
    __shared__ __align__(16) uint16_t sQ[kBQ * kDS], sK[kBK * kDS], sV[kBK * kDS];
    constexpr int CH = kHD / 8;   // uint4 (8 halves) chunks a 128-wide row
    const int h = blockIdx.y, q0 = blockIdx.x * kBQ, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3, hoff = h * kHD;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < kBQ * CH; i += 128) {
        const int r = i / CH, c = i % CH, row = q0 + r;
        *reinterpret_cast<uint4*>(&sQ[r * kDS + c * 8]) =
            row < n ? *reinterpret_cast<const uint4*>(Q + (size_t) row * width + hoff + c * 8) : zero4;
    }
    __syncthreads();
    uint32_t qa[kKS][4];
    const int r0 = warp * 16 + gq;
#pragma unroll
    for (int kk = 0; kk < kKS; ++kk) {
        qa[kk][0] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * kDS + kk * 16 + tg * 2]);
        qa[kk][1] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * kDS + kk * 16 + tg * 2]);
        qa[kk][2] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * kDS + kk * 16 + tg * 2 + 8]);
        qa[kk][3] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * kDS + kk * 16 + tg * 2 + 8]);
    }
    float o[kHD / 8][4], m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int dt = 0; dt < kHD / 8; ++dt) o[dt][0] = o[dt][1] = o[dt][2] = o[dt][3] = 0.f;
    for (int k0 = 0; k0 < n; k0 += kBK) {
        __syncthreads();
        for (int i = tid; i < kBK * CH; i += 128) {
            const int r = i / CH, c = i % CH, row = k0 + r;
            const bool ok = row < n;
            *reinterpret_cast<uint4*>(&sK[r * kDS + c * 8]) =
                ok ? *reinterpret_cast<const uint4*>(K + (size_t) row * width + hoff + c * 8) : zero4;
            *reinterpret_cast<uint4*>(&sV[r * kDS + c * 8]) =
                ok ? *reinterpret_cast<const uint4*>(V + (size_t) row * width + hoff + c * 8) : zero4;
        }
        __syncthreads();
        float s[kNT][4];
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < kKS; ++kk)
#pragma unroll
            for (int nt = 0; nt < kNT; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * kDS + kk * 16 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * kDS + kk * 16 + tg * 2 + 8]);
                mma16816_bf16(s[nt], qa[kk], b0, b1);
            }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = k0 + nt * 8 + tg * 2 + (e & 1);
                s[nt][e] = key < n ? s[nt][e] * scale_log2 : -INFINITY;
                if (e < 2) mx0 = fmaxf(mx0, s[nt][e]); else mx1 = fmaxf(mx1, s[nt][e]);
            }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o2));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < kNT; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0);
            s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1);
            s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
#pragma unroll
        for (int dt = 0; dt < kHD / 8; ++dt) {
            o[dt][0] *= al0; o[dt][1] *= al0;
            o[dt][2] *= al1; o[dt][3] *= al1;
        }
#pragma unroll
        for (int kt = 0; kt < kBK / 16; ++kt) {
            uint32_t a[4];
            a[0] = pack_bf16x2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_bf16x2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_bf16x2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_bf16x2(s[2 * kt + 1][2], s[2 * kt + 1][3]);
#pragma unroll
            for (int dt = 0; dt < kHD / 8; ++dt) {
                uint32_t b0, b1;
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sV[(kt * 16 + (lane & 15)) * kDS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
                mma16816_bf16(o[dt], a, b0, b1);
            }
        }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, o2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, o2);
    }
    const float i0 = 1.f / l0, i1 = 1.f / l1;
    const int ra = q0 + warp * 16 + gq, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < kHD / 8; ++dt) {
        const int col = hoff + dt * 8 + tg * 2;
        if (ra < n)
            *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) ra * width + col]) = __floats2bfloat162_rn(o[dt][0] * i0, o[dt][1] * i0);
        if (rb < n)
            *reinterpret_cast<__nv_bfloat162*>(&O[(size_t) rb * width + col]) = __floats2bfloat162_rn(o[dt][2] * i1, o[dt][3] * i1);
    }
}

}  // namespace

void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream) {
    patches_kernel<<<gx * gy, kThreads, 0, (cudaStream_t) stream>>>(planar, gx, gy, patch, out);
    check("v_patches");
}

void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream) {
    rms_bf16_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, n, eps, out);
    check("v_rms_bf16");
}

void v_rope_table(float* table, int positions, int half, int hd, float theta, void* stream) {
    const int count = positions * half;
    rope_table_kernel<<<(count + kThreads - 1) / kThreads, kThreads, 0, (cudaStream_t) stream>>>(table, positions, half, hd,
                                                                                                theta);
    check("v_rope_table");
}

void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, const float* rope_table, uint16_t* q, uint16_t* k,
                uint16_t* v, void* stream) {
    qkv_rope_kernel<<<dim3(rows, 3), kThreads, 0, (cudaStream_t) stream>>>(qkv, gx, heads, hd, rope_table, q, k, v);
    check("v_qkv_rope");
}

void v_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out, int rows, int width, int heads,
                 float scale, void* stream) {
    const float scale_log2 = scale * 1.4426950408889634f;
    const dim3 grid((rows + kBQ - 1) / kBQ, heads);
    flash_attn_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(q, k, v, out, rows, width, scale_log2);
    check("v_attention");
}

void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream) {
    swiglu_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(gu, f, out);
    check("v_swiglu");
}

void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream) {
    unfold2_kernel<<<(gx / 2) * (gy / 2), kThreads, 0, (cudaStream_t) stream>>>(x, gx, w, out);
    check("v_unfold2");
}

void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream) {
    gelu_kernel<<<(unsigned) std::min<int64_t>((count + kThreads - 1) / kThreads, 4096), kThreads, 0, (cudaStream_t) stream>>>(
        x, count, out);
    check("v_gelu_bf16");
}

}  // namespace basalt::models::mistral5
