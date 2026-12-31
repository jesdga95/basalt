// src/kernels/cuda/native_mmvq_mx_ext.cuh - paired-row sparse MXFP8 down projection (skipping ReLU^2 zero pairs)
// and 32-column packed-activation MXFP8 GEMV (single weight read across all 32 verify columns).
// Included inside basalt::kernels' anonymous namespace in native_mmvq_mx.cu.
#pragma once

// A 16-output tile holds 512 code bytes per 32 inputs followed by 16 scale bytes per 32 inputs.
// Each 32-bit word pairs two inputs for output g (low 16) and output g+8 (high 16).
__global__ void pair_layout(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int n_in, unsigned* invalid) {
    const int nb = n_in / 32;
    const int row = 16 * blockIdx.x;
    const int u = 8 * blockIdx.y + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane % 8, t = lane / 8;
    const int stride = (n_in / 128) * kMxBlock;
    const uint8_t* a = src + (size_t) (row + g) * stride + (size_t) (u >> 2) * kMxBlock;
    const uint8_t* b = a + (size_t) 8 * stride;
    uint8_t* tile = dst + (size_t) row * stride;
    if (t == 0)
        reinterpret_cast<uint16_t*>(tile + (size_t) 512 * nb)[8 * u + g] = (uint16_t) (a[u & 3] | (b[u & 3] << 8));
    uint32_t* word = reinterpret_cast<uint32_t*>(tile + (size_t) 512 * u) + lane;
    unsigned bad = 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int k = 4 + 32 * (u & 3) + 4 * t + 16 * j;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(a + k);
        const uint32_t hi = *reinterpret_cast<const uint32_t*>(b + k);
        // Reject any matrix containing non-finite E4M3 codes (0x7f / 0xff) so skipping zero * weight stays exact.
        bad |= __vcmpeq4(lo & 0x7f7f7f7fu, 0x7f7f7f7fu);
        bad |= __vcmpeq4(hi & 0x7f7f7f7fu, 0x7f7f7f7fu);
        word[64 * j] = __byte_perm(lo, hi, 0x5410);
        word[64 * j + 32] = __byte_perm(lo, hi, 0x7632);
    }
    if (bad) atomicOr(invalid, 1u);
}

__device__ __forceinline__ unsigned conditional_word(const unsigned* p, unsigned mask) {
    unsigned value = 0;
    asm("{ .reg .pred active; setp.ne.b32 active,%1,0; @active ld.global.cg.b32 %0,[%2]; }"
        : "+r"(value) : "r"(mask), "l"(p));
    return value;
}

__device__ __forceinline__ unsigned all_columns(unsigned word) {
    word |= __shfl_xor_sync(0xffffffffu, word, 4);
    return word | __shfl_xor_sync(0xffffffffu, word, 8);
}

// Sparse paired MXFP8 GEMV for 1..4 columns (K a multiple of 512, M = 3072): skips every weight pair whose
// Q8_1 activation bytes are zero across all live columns while preserving exact dense accumulation order.
// Two adjacent tiles share activation fragments and masks. One physical warp then owns
// each of the 32 chains, with one accumulator per tile instead of two chains for one tile.
template <int K, int Tiles = 1>
__global__ void __launch_bounds__(512 * Tiles, 2 / Tiles)
pair_down(const unsigned char* __restrict__ w, const unsigned* __restrict__ x, float* __restrict__ y, int t_count) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(Tiles == 1 || Tiles == 2);
    constexpr int warps = 16 * Tiles, pitch = Tiles == 2 ? 132 : 128;
    static_assert(K % (32 * warps) == 0);
    __shared__ __align__(16) float partial[warps * pitch];
    pdl_launch_dependents();
    pdl_wait();
    constexpr int nb = K / 32;
    constexpr int M = 3072;
    const int r = blockIdx.x;
    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32, g = lane / 4, t = lane % 4;
    const int c = g % 4 < t_count ? g % 4 : 0;
    const unsigned* xg = x + 9 * nb * c;
    const unsigned* x0 = x + 9 * nb * (t * 2 < t_count ? t * 2 : 0);
    const unsigned* x1 = x + 9 * nb * (t * 2 + 1 < t_count ? t * 2 + 1 : 0);
    constexpr int tile_bytes = nb * 528;
    const unsigned char* base = w + (size_t) r * Tiles * tile_bytes;
    const unsigned* tile = reinterpret_cast<const unsigned*>(base) + 8 * t + g;
    const unsigned short* sc = reinterpret_cast<const unsigned short*>(base + (size_t) nb * 512) + g;
    constexpr float zero[4] = {};
    float acc[2][4] = {};
#pragma unroll 2
    for (int i = 0; i < nb / warps; ++i) {
        const int u = wp + warps * i;
        const unsigned lo = mx_input<Tiles == 2>(xg + u * 9 + 1 + t);
        const unsigned hi = mx_input<Tiles == 2>(xg + u * 9 + 5 + t);
        const unsigned ml = all_columns(lo), mh = all_columns(hi);
        const float dx0 = __half2float(__ushort_as_half(mx_input<Tiles == 2>(reinterpret_cast<const uint16_t*>(x0 + u * 9))));
        const float dx1 = __half2float(__ushort_as_half(mx_input<Tiles == 2>(reinterpret_cast<const uint16_t*>(x1 + u * 9))));
        unsigned b00, b01, b10, b11;
        mxmma::s8x4_half2(lo, b00, b01);
        mxmma::s8x4_half2(hi, b10, b11);
#pragma unroll
        for (int h = 0; h < Tiles; ++h) {
            const unsigned s = __ldg(sc + h * (tile_bytes / 2) + 8 * u);
            const unsigned* p = tile + h * (tile_bytes / 4) + 128 * u;
            const unsigned a = conditional_word(p, ml & 65535u);
            const unsigned b = conditional_word(p + 32, ml >> 16);
            const unsigned d = conditional_word(p + 64, mh & 65535u);
            const unsigned e = conditional_word(p + 96, mh >> 16);
            const float dw0 = mxmma::ue8m0_f32(s & 255u), dw1 = mxmma::ue8m0_f32(s >> 8);
            unsigned a0[4] = {mxmma::e4m3x2_half2(a), mxmma::e4m3x2_half2(a >> 16), mxmma::e4m3x2_half2(b),
                              mxmma::e4m3x2_half2(b >> 16)};
            unsigned a1[4] = {mxmma::e4m3x2_half2(d), mxmma::e4m3x2_half2(d >> 16), mxmma::e4m3x2_half2(e),
                              mxmma::e4m3x2_half2(e >> 16)};
            float dot[4];
            mxmma::mma_f16_k16(dot, a0, b00, b01, zero);
            mxmma::mma_f16_k16(dot, a1, b10, b11, dot);
            float* v = acc[Tiles == 2 ? h : i % 2];
            v[0] = __fmaf_rn(__fmul_rn(dx0, dw0), dot[0], v[0]);
            v[1] = __fmaf_rn(__fmul_rn(dx1, dw0), dot[1], v[1]);
            v[2] = __fmaf_rn(__fmul_rn(dx0, dw1), dot[2], v[2]);
            v[3] = __fmaf_rn(__fmul_rn(dx1, dw1), dot[3], v[3]);
        }
    }
    if constexpr (Tiles == 2) {
        // Four outputs per store. The second column pair swaps the two groups of four
        // so the active lanes write disjoint banks. The extra four words skew warp reads.
        if (t < 2) {
            auto* p = reinterpret_cast<float4*>(partial + wp * pitch + t * 64 + 4 * (g ^ (t * 4)));
            p[0] = make_float4(acc[0][0], acc[0][2], acc[1][0], acc[1][2]);
            p[8] = make_float4(acc[0][1], acc[0][3], acc[1][1], acc[1][3]);
        }
        __syncthreads();
        const int idx = tid / 8, col = idx / 32;
        if (col < t_count) {
            // Eight lanes per result. Fold (0+2)+(1+3) before the logical warp tree.
            const float* p = partial + (tid % 8) * pitch + idx;
            const float even = __fadd_rn(p[0], p[16 * pitch]);
            const float odd = __fadd_rn(p[8 * pitch], p[24 * pitch]);
            float v = __fadd_rn(even, odd);
#pragma unroll
            for (int d = 4; d; d >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
            const int row = (idx % 4) * 8 + ((idx / 4 % 8) ^ (col / 2 * 4));
            if (tid % 8 == 0) y[col * M + 32 * r + row] = v;
        }
    } else {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = (t * 2 + (q & 1)) * 16 + (q / 2) * 8 + g;
            partial[wp * 128 + (idx ^ ((idx >> 2) & 24))] = __fadd_rn(acc[0][q], acc[1][q]);
        }
        __syncthreads();
        if (tid < t_count * 16) {
            const float* p = partial + (tid ^ ((tid >> 2) & 24));
            float z[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) z[j] = __fadd_rn(p[j * 128], p[(j + 8) * 128]);
            const float l = __fadd_rn(__fadd_rn(z[0], z[4]), __fadd_rn(z[2], z[6]));
            const float h = __fadd_rn(__fadd_rn(z[1], z[5]), __fadd_rn(z[3], z[7]));
            y[(size_t) (tid / 16) * M + 16 * r + (tid % 16)] = __fadd_rn(l, h);
        }
    }
#else
    (void) w; (void) x; (void) y; (void) t_count;
    __trap();
#endif
}

// 32 consecutive Q8_1 columns packed into MMA-aligned fragments (K * 36 bytes total).
template <int K>
struct alignas(128) Set32 {
    uint2 values[K / 32][4][32];
    float2 scales[K / 32][4][4];
};

template <int K>
__global__ void __launch_bounds__(128) pack_columns(const uint32_t* __restrict__ X, Set32<K>* __restrict__ dst) {
    pdl_launch_dependents();
    pdl_wait();
    const int u = blockIdx.x, ct = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    constexpr int col = 9 * (K / 32);
    const uint32_t* x = X + (size_t) 8 * ct * col + 9 * u;
    const uint32_t lo = x[(size_t) g * col + 1 + t], hi = x[(size_t) g * col + 5 + t];
    dst->values[u][ct][lane] = make_uint2(lo, hi);
    if (g == 0) {
        const float a = __half2float(__ushort_as_half(x[(size_t) (2 * t) * col] & 65535u));
        const float b = __half2float(__ushort_as_half(x[(size_t) (2 * t + 1) * col] & 65535u));
        dst->scales[u][ct][t] = make_float2(a, b);
    }
}

// Single-pass 32-column MXFP8 GEMV (one weight read for all 32 columns, bit-identical reduction order).
template <int K, bool PAIRS, int WPB>
__global__ void __launch_bounds__(WPB * 32, 16 / WPB)
mx_packed32_kernel(const uint8_t* __restrict__ w, const Set32<K>* __restrict__ x, float* __restrict__ y, int M) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WPB == 8 || WPB == 16);
    constexpr int C = 32 / WPB, rb = (K / 128) * kMxBlock;
    __shared__ float partial[4 * WPB * 128];
    const int tid = threadIdx.x, wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * 16;
    const uint8_t* w0 = w + (size_t) (row0 + g) * rb;
    float sums[4][C][4] = {};
    constexpr float zero[4] = {};
    pdl_launch_dependents();
    pdl_wait();
#pragma unroll 1
    for (int k = 0; k < K / 32; k += 32) {
#pragma unroll
        for (int s = 0; s < C; ++s) {
            const int u = k + s * WPB + wp;
            if constexpr (K % 1024 != 0) {
                if (u >= K / 32) break;
            }
            uint32_t a[2][4];
            float d0, d1;
            if constexpr (PAIRS) {
                const uint8_t* tile = w + (size_t) row0 * rb;
                const uint32_t* p = reinterpret_cast<const uint32_t*>(tile + (size_t) u * 512) + t * 8 + g;
                const uint32_t h = __ldg(reinterpret_cast<const uint16_t*>(tile + (size_t) 512 * (K / 32)) + u * 8 + g);
                d0 = mxmma::ue8m0_f32(h & 255u);
                d1 = mxmma::ue8m0_f32(h >> 8);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t lo = __ldg(p + j * 32), hi = __ldg(p + j * 32 + 64);
                    a[0][2 * j] = mxmma::e4m3x2_half2(lo);
                    a[0][2 * j + 1] = mxmma::e4m3x2_half2(lo >> 16);
                    a[1][2 * j] = mxmma::e4m3x2_half2(hi);
                    a[1][2 * j + 1] = mxmma::e4m3x2_half2(hi >> 16);
                }
            } else {
                const uint8_t* block = w0 + (size_t) (u >> 2) * kMxBlock;
                const uint8_t* q = block + 4 + (u & 3) * 32 + 4 * t;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t lo = ld_mx_u32<WPB>(q + 16 * j);
                    const uint32_t hi = ld_mx_u32<WPB>(q + 16 * j + (size_t) 8 * rb);
                    a[j][0] = mxmma::e4m3x2_half2(lo);
                    a[j][2] = mxmma::e4m3x2_half2(lo >> 16);
                    a[j][1] = mxmma::e4m3x2_half2(hi);
                    a[j][3] = mxmma::e4m3x2_half2(hi >> 16);
                }
                d0 = mxmma::ue8m0_f32(__ldg(block + (u & 3)));
                d1 = mxmma::ue8m0_f32(__ldg(block + (size_t) 8 * rb + (u & 3)));
            }
#pragma unroll
            for (int ct = 0; ct < 4; ++ct) {
                const float2 d = __ldg(&x->scales[u][ct][t]);
                uint4 b;
                const uint2 r = __ldg(&x->values[u][ct][lane]);
                mxmma::s8x4_half2(r.x, b.x, b.y);
                mxmma::s8x4_half2(r.y, b.z, b.w);
                float z[4];
                mxmma::mma_f16_k16(z, a[0], b.x, b.y, zero);
                mxmma::mma_f16_k16(z, a[1], b.z, b.w, z);
                sums[ct][s][0] = __fmaf_rn(__fmul_rn(d.x, d0), z[0], sums[ct][s][0]);
                sums[ct][s][1] = __fmaf_rn(__fmul_rn(d.y, d0), z[1], sums[ct][s][1]);
                sums[ct][s][2] = __fmaf_rn(__fmul_rn(d.x, d1), z[2], sums[ct][s][2]);
                sums[ct][s][3] = __fmaf_rn(__fmul_rn(d.y, d1), z[3], sums[ct][s][3]);
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < 4; ++ct) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = (2 * t + (j & 1)) * 16 + (j >> 1) * 8 + g;
            float l = sums[ct][0][j], h = sums[ct][1][j];
            if constexpr (WPB == 8) {
                l = __fadd_rn(l, sums[ct][2][j]);
                h = __fadd_rn(h, sums[ct][3][j]);
            }
            partial[(ct * WPB + wp) * 128 + (i ^ ((i >> 2) & 24))] = __fadd_rn(l, h);
        }
    }
    __syncthreads();
#pragma unroll
    for (int step = 0; step < 16 / WPB; ++step) {
        const int k = tid + step * 32 * WPB;
        const int i = k & 127;
        const float* p = partial + (k >> 7) * WPB * 128 + (i ^ ((i >> 2) & 24));
        float z[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (WPB == 8) z[j] = p[j * 128];
            else z[j] = __fadd_rn(p[j * 128], p[(j + 8) * 128]);
        }
        const float l = __fadd_rn(__fadd_rn(z[0], z[4]), __fadd_rn(z[2], z[6]));
        const float h = __fadd_rn(__fadd_rn(z[1], z[5]), __fadd_rn(z[3], z[7]));
        y[(size_t) (k >> 4) * M + row0 + (k & 15)] = __fadd_rn(l, h);
    }
#else
    (void) w; (void) x; (void) y; (void) M;
    __trap();
#endif
}

template <int K, bool PAIRS, int WPB>
void product32(const uint8_t* w, const uint32_t* x, float* y, int rows, void* scratch, cudaStream_t s) {
    static_assert(sizeof(Set32<K>) == (size_t) K * 36 && alignof(Set32<K>) == 128);
    auto* input = static_cast<Set32<K>*>(scratch);
    launch_pdl(pack_columns<K>, dim3(K / 32), dim3(128), 0, s, x, input);
    launch_pdl(mx_packed32_kernel<K, PAIRS, WPB>, dim3(rows / 16), dim3(32 * WPB), 0, s, w, input, y, rows);
}
