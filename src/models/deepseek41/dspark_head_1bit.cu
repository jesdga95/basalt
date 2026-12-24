// src/models/deepseek41/dspark_head_1bit.cu - 1-bit RMS-scaled int8 tensor-core DSpark head proxy pack and score
// kernels (see dspark_head_1bit.hpp).
#include "models/deepseek41/dspark_head_1bit.hpp"

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kNIn = kDsparkHead1BitNIn;        // 5120
constexpr int kXBlk = kNIn / 32;                // 160 q8_1 blocks per row
constexpr int kOcts = kNIn / 256;               // 20 octs of 8 k=32 groups (1 uint4 per lane per oct)
constexpr int kScoreWarps = 10;                 // 10 warps x 2 octs = 20 octs; 16 k=32 groups per warp
constexpr int kScoreOpw = kOcts / kScoreWarps;  // 2
constexpr int kScoreGpw = kScoreOpw * 8;        // 16
constexpr int kScoreThreads = kScoreWarps * 32;

struct Q81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

__host__ __device__ inline size_t bits_bytes(int64_t n_vocab) {
    return (size_t) (n_vocab / 16) * (size_t) kOcts * 32u * 16u;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_s8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
#endif

__device__ __forceinline__ void pack_1bit_tile_dev(const uint16_t* __restrict__ w_bf16, int tile,
                                                   uint4* __restrict__ bits, float* __restrict__ scales) {
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row_a = tile * 16 + g, row_b = row_a + 8;
    const uint16_t* wa = w_bf16 + (size_t) row_a * kNIn;
    const uint16_t* wb = w_bf16 + (size_t) row_b * kNIn;

    float sum_sq_a = 0.0f, sum_sq_b = 0.0f;
    for (int oct = warp; oct < kOcts; oct += 8) {
        uint32_t words[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t word = 0u;
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int kbase = (oct * 8 + 2 * k + sub) * 32;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int koff = kbase + half * 16 + 4 * t;
#pragma unroll
                    for (int bb = 0; bb < 4; ++bb) {
                        const uint16_t ba = wa[koff + bb];
                        const uint16_t b_b = wb[koff + bb];
                        const float fa = __uint_as_float((uint32_t) ba << 16);
                        const float fb = __uint_as_float((uint32_t) b_b << 16);
                        sum_sq_a += fa * fa;
                        sum_sq_b += fb * fb;
                        const uint32_t bita = (ba & 0x8000u) ? 0u : 1u;
                        const uint32_t bitb = (b_b & 0x8000u) ? 0u : 1u;
                        word |= bita << (8 * bb + 4 * sub + 2 * half);
                        word |= bitb << (8 * bb + 4 * sub + 2 * half + 1);
                    }
                }
            }
            words[k] = word;
        }
        bits[((size_t) tile * kOcts + oct) * 32 + lane] = make_uint4(words[0], words[1], words[2], words[3]);
    }
    __shared__ float s_sq[16][8];
    for (int o = 2; o >= 1; o >>= 1) {
        sum_sq_a += __shfl_xor_sync(0xffffffffu, sum_sq_a, o);
        sum_sq_b += __shfl_xor_sync(0xffffffffu, sum_sq_b, o);
    }
    if (t == 0) {
        s_sq[g][warp] = sum_sq_a;
        s_sq[g + 8][warp] = sum_sq_b;
    }
    __syncthreads();
    if (tid < 16) {
        float sq = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sq += s_sq[tid][w];
        scales[(size_t) tile * 16 + tid] = sqrtf(sq / (float) kNIn);
    }
}

__global__ void __launch_bounds__(256)
k_pack_1bit(const uint16_t* __restrict__ w_bf16, uint4* __restrict__ bits, float* __restrict__ scales) {
    pack_1bit_tile_dev(w_bf16, (int) blockIdx.x, bits, scales);
}

template <int NC, bool KEEP_L2 = false>
__device__ __forceinline__ void score_1bit_narrow_dev(const uint4* __restrict__ bits, const float* __restrict__ scales,
                                                      const Q81Block* x, float* __restrict__ y, int n_vocab) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ float xd[kXBlk][8];
    __shared__ float xsum[8];
    __shared__ float wsum[kScoreWarps][8];
    __shared__ float red[kScoreWarps][16][9];

    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int n_tiles = n_vocab / 16;
    const auto load_bits = [&](size_t idx) -> uint4 {
        if constexpr (KEEP_L2) return __ldg(bits + idx);
        else return __ldcs(bits + idx);
    };
    int tile = (int) blockIdx.x;
    uint4 cw[kScoreOpw];
    if (tile < n_tiles) {
#pragma unroll
        for (int j = 0; j < kScoreOpw; ++j)
            cw[j] = load_bits(((size_t) tile * kOcts + warp * kScoreOpw + j) * 32 + lane);
    }
    kernels::pdl_wait();
    asm volatile("" ::: "memory");

    float my_sum[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) my_sum[c] = 0.0f;
    for (int grp = tid; grp < kXBlk; grp += kScoreThreads) {
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const Q81Block& b = x[(size_t) c * kXBlk + grp];
            const int* q = reinterpret_cast<const int*>(b.qs);
            int qsum = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) qsum = DP4A(0x01010101, q[k], qsum);
            const float d = __low2float(b.ds);
            xd[grp][c] = 2.0f * d;
            my_sum[c] += d * (float) qsum;
        }
#pragma unroll
        for (int c = NC; c < 8; ++c) xd[grp][c] = 0.0f;
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float s = warp_sum(my_sum[c]);
        if (lane == 0) wsum[warp][c] = s;
    }
    uint32_t bf[kScoreGpw][2];
#pragma unroll
    for (int j = 0; j < kScoreGpw; ++j) {
        const int grp = warp * kScoreGpw + j;
        if (g < NC) {
            const int* q = reinterpret_cast<const int*>(x[(size_t) g * kXBlk + grp].qs);
            bf[j][0] = (uint32_t) q[t];
            bf[j][1] = (uint32_t) q[4 + t];
        } else {
            bf[j][0] = bf[j][1] = 0u;
        }
    }
    __syncthreads();
    if (tid < 8) {
        float s = 0.0f;
        if (tid < NC) {
#pragma unroll
            for (int w = 0; w < kScoreWarps; ++w) s += wsum[w][tid];
        }
        xsum[tid] = s;
    }
    __syncthreads();

    const int orow = tid & 15, ocol = tid >> 4;
    for (; tile < n_tiles; tile += (int) gridDim.x) {
        const int nt = tile + (int) gridDim.x;
        uint4 nw[kScoreOpw];
        if (nt < n_tiles) {
#pragma unroll
            for (int j = 0; j < kScoreOpw; ++j)
                nw[j] = load_bits(((size_t) nt * kOcts + warp * kScoreOpw + j) * 32 + lane);
        }
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < kScoreOpw; ++j) {
            const uint32_t ww[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t w = ww[k];
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int jj = j * 8 + 2 * k + sub;
                    const int sh = sub * 4;
                    const uint32_t a[4] = {(w >> sh) & 0x01010101u, (w >> (sh + 1)) & 0x01010101u,
                                           (w >> (sh + 2)) & 0x01010101u, (w >> (sh + 3)) & 0x01010101u};
                    int c[4];
                    mma_s8(c, a, bf[jj][0], bf[jj][1]);
                    const float d0 = xd[warp * kScoreGpw + jj][2 * t];
                    const float d1 = xd[warp * kScoreGpw + jj][2 * t + 1];
                    acc[0] = fmaf(d0, (float) c[0], acc[0]);
                    acc[1] = fmaf(d1, (float) c[1], acc[1]);
                    acc[2] = fmaf(d0, (float) c[2], acc[2]);
                    acc[3] = fmaf(d1, (float) c[3], acc[3]);
                }
            }
        }
        red[warp][g][2 * t] = acc[0];
        red[warp][g][2 * t + 1] = acc[1];
        red[warp][g + 8][2 * t] = acc[2];
        red[warp][g + 8][2 * t + 1] = acc[3];
        __syncthreads();
        if (ocol < NC) {
            float v = red[0][orow][ocol];
#pragma unroll
            for (int w = 1; w < kScoreWarps; ++w) v += red[w][orow][ocol];
            const float sv = __ldg(scales + (size_t) tile * 16 + orow);
            y[(size_t) ocol * n_vocab + (size_t) tile * 16 + orow] = sv * (v - xsum[ocol]);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kScoreOpw; ++j) cw[j] = nw[j];
    }
#else
    (void) bits; (void) scales; (void) x; (void) y; (void) n_vocab;
    __trap();
#endif
}

template <int NC, bool KEEP_L2 = false>
__global__ void __launch_bounds__(kScoreThreads)
k_score_1bit_narrow(const uint4* __restrict__ bits, const float* __restrict__ scales, const Q81Block* x,
                    float* __restrict__ y, int n_vocab) {
    score_1bit_narrow_dev<NC, KEEP_L2>(bits, scales, x, y, n_vocab);
}

int stream_device(cudaStream_t stream) {
    int dev = -1;
#if CUDART_VERSION >= 12080
    if (stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        // cudaStreamGetDevice is disallowed on a capturing stream (even under Relaxed mode) and invalidates the
        // capture; fall through to cudaGetDevice while capturing.
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        const cudaError_t ce = cudaStreamIsCapturing(stream, &cap);
        if (ce == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            if (cudaStreamGetDevice(stream, &dev) != cudaSuccess) {
                (void) cudaGetLastError();
                dev = -1;
            }
        } else if (ce != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
#else
    (void) stream;
#endif
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    return (dev >= 0 && dev < 64) ? dev : 0;
}

int score_grid_of(cudaStream_t s, int n_vocab) {
    static std::atomic<int> gm[64];
    const int dev = stream_device(s);
    int g = gm[dev].load(std::memory_order_acquire);
    if (g == 0) {
        int sms = 0, per_sm = 0;
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) (void) cudaGetLastError();
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_score_1bit_narrow<5>, kScoreThreads, 0) !=
            cudaSuccess)
            (void) cudaGetLastError();
        g = (sms > 0 ? sms : 1) * std::max(1, per_sm);
        gm[dev].store(g, std::memory_order_release);
    }
    const int tiles = n_vocab / 16;
    return tiles < g ? tiles : g;
}

void check_cuda(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

template <int NC, bool KEEP_L2 = false>
void launch_narrow(const uint4* bits, const float* scales, const Q81Block* x, float* y, int n_vocab, unsigned grid,
                   cudaStream_t st) {
    kernels::launch_pdl(k_score_1bit_narrow<NC, KEEP_L2>, dim3(grid), dim3(kScoreThreads), 0, st, bits, scales, x, y,
                        n_vocab);
}

}  // namespace

size_t dspark_head_1bit_bytes(int n_in, int64_t n_vocab) {
    if (n_in != kNIn || n_vocab <= 0 || n_vocab % 16 != 0) return 0;
    return bits_bytes(n_vocab) + (size_t) n_vocab * sizeof(float);
}

bool dspark_head_1bit_supported(int n_in, int n_vocab, int ncols) {
    return n_in == kNIn && n_vocab > 0 && n_vocab % 16 == 0 && ncols >= 1 && ncols <= kDsparkHead1BitMaxCols;
}

void dspark_head_1bit_pack(const void* bf16_w, int n_in, int64_t n_vocab, void* proxy, void* stream) {
    if (n_in != kNIn || n_vocab <= 0 || n_vocab % 16 != 0 || !bf16_w || !proxy)
        throw std::invalid_argument("dspark_head_1bit_pack: shape");
    auto* bits = static_cast<uint4*>(proxy);
    auto* scales = reinterpret_cast<float*>(static_cast<char*>(proxy) + bits_bytes(n_vocab));
    k_pack_1bit<<<(unsigned) (n_vocab / 16), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint16_t*>(bf16_w),
                                                                              bits, scales);
    check_cuda("dspark_head_1bit_pack");
}

void dspark_head_1bit_score(const void* proxy, const void* x_q8_1, float* y, int n_in, int n_vocab, int ncols,
                            void* stream) {
    if (!dspark_head_1bit_supported(n_in, n_vocab, ncols) || !proxy || !x_q8_1 || !y)
        throw std::invalid_argument("dspark_head_1bit_score: shape");
    auto st = (cudaStream_t) stream;
    const unsigned grid = (unsigned) score_grid_of(st, n_vocab);
    const auto* bits = static_cast<const uint4*>(proxy);
    const auto* scales = reinterpret_cast<const float*>(static_cast<const char*>(proxy) + bits_bytes(n_vocab));
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int sc = std::min(8, ncols - c0);
        const bool more = (c0 + sc) < ncols;
        const Q81Block* xs = x + (size_t) c0 * kXBlk;
        float* ys = y + (size_t) c0 * n_vocab;
        if (sc == 8 && more) {
            launch_narrow<8, true>(bits, scales, xs, ys, n_vocab, grid, st);
        } else {
            switch (sc) {
                case 1: launch_narrow<1>(bits, scales, xs, ys, n_vocab, grid, st); break;
                case 2: launch_narrow<2>(bits, scales, xs, ys, n_vocab, grid, st); break;
                case 3: launch_narrow<3>(bits, scales, xs, ys, n_vocab, grid, st); break;
                case 4: launch_narrow<4>(bits, scales, xs, ys, n_vocab, grid, st); break;
                case 5: launch_narrow<5>(bits, scales, xs, ys, n_vocab, grid, st); break;
                case 6: launch_narrow<6>(bits, scales, xs, ys, n_vocab, grid, st); break;
                case 7: launch_narrow<7>(bits, scales, xs, ys, n_vocab, grid, st); break;
                default: launch_narrow<8>(bits, scales, xs, ys, n_vocab, grid, st); break;
            }
        }
    }
    check_cuda("dspark_head_1bit_score");
}

}  // namespace basalt::models::deepseek41
