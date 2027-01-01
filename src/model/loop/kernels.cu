// src/model/loop/kernels.cu - the looped adapter's shared kernels.  See include/basalt/model/loop/kernels.hpp.
//
// The products have four launch shapes with one arithmetic.  At most 32 rows (a decode window): a block per (chunk, 8
// outputs) that stages them in shared memory, a warp per output and a lane per row, or, over several chunks without the
// scratch for their sums, a warp per output whose lanes each sum a chunk.  More rows (a prompt chunk, a batch window): 64 x 64 tiles, with a
// block per chunk when they
// are too few to fill the card (a low-rank down projection: a few outputs over a long inner dimension).  All sum chunk c
// (inner indices
// [c * kLoopChunk, (c + 1) * kLoopChunk)) in order with fmaf from 0, then add the chunks' sums in order to 0, then add
// that to y when accumulating.
#include "basalt/model/loop/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr float kEps = 1e-6f;
constexpr int kWarpRows = 32;   // a launch of at most this many rows takes the rows kernel or a warp per output
constexpr int kRowsWarps = 8;   // the outputs of a rows-kernel block, a warp each
constexpr int kLaneChunks = (int) (kLoopMaxInner / kLoopChunk + 31) / 32;
constexpr int BM = 64, BN = 64, BK = 16, TM = BM / 16, TN = BN / 16;
constexpr int64_t kSplitTiles = 256;   // a tile launch of fewer tiles takes a block per chunk (given the scratch)
static_assert(kLoopChunk % BK == 0, "a tile step never crosses a chunk");

bool launched(const char* what, std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

bool fits(int64_t n, const char* what, std::string& err) {
    if (n <= (int64_t) 0x7fffffff) return true;
    err = std::string(what) + ": too many rows";
    return false;
}

__device__ __forceinline__ float block_sum(float v, float* sm) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        v = lane < THREADS / 32 ? sm[lane] : 0.0f;
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();
    const float r = sm[0];
    __syncthreads();
    return r;
}

// one warp per (row, output)
__global__ void __launch_bounds__(THREADS) gemm_warp_kernel(const float* __restrict__ x, int64_t ldx, const float* __restrict__ w,
                                                            int64_t ldw, float* __restrict__ y, int64_t ldy, int64_t n, int64_t out,
                                                            int64_t in, bool accumulate) {
    const int64_t id = (int64_t) blockIdx.x * (THREADS / 32) + (threadIdx.x >> 5);
    if (id >= n * out) return;
    const int lane = threadIdx.x & 31;
    const int64_t t = id / out, o = id % out;
    const float* xr = x + t * ldx;
    const float* wr = w + o * ldw;
    const int chunks = (int) ((in + kLoopChunk - 1) / kLoopChunk);
    float part[kLaneChunks];
#pragma unroll
    for (int i = 0; i < kLaneChunks; ++i) {
        float c = 0.0f;
        const int64_t k0 = (int64_t) (i * 32 + lane) * kLoopChunk;
        const int64_t k1 = k0 + kLoopChunk < in ? k0 + kLoopChunk : in;
        for (int64_t k = k0; k < k1; ++k) c = fmaf(xr[k], wr[k], c);
        part[i] = c;
    }
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < kLaneChunks; ++i)
        for (int l = 0; l < 32; ++l) {
            const float v = __shfl_sync(0xffffffffu, part[i], l);
            if (i * 32 + l < chunks) total = __fadd_rn(total, v);
        }
    if (lane == 0) y[t * ldy + o] = accumulate ? __fadd_rn(y[t * ldy + o], total) : total;
}

// a block per (chunk blockIdx.y, kRowsWarps outputs), warp i output o0 + i, lane t row t (n <= R rows): the chunk's x rows
// and the block's weight rows staged in shared memory with coalesced loads, then lane t sums chunk c of row t in order
// with fmaf from 0.  One chunk is the whole product (0 + the sum, then y + that when accumulating); with `part` the sums
// go to part[chunk][row][output] for chunk_sum_kernel.
template <int R>
__global__ void __launch_bounds__(kRowsWarps * 32) gemm_rows_kernel(const float* __restrict__ x, int64_t ldx,
                                                                    const float* __restrict__ w, int64_t ldw, float* __restrict__ y,
                                                                    int64_t ldy, int n, int64_t out, int64_t in, bool accumulate,
                                                                    float* __restrict__ part) {
    __shared__ float xs[R][kLoopChunk + 1];
    __shared__ float ws[kRowsWarps][kLoopChunk];
    const int tid = threadIdx.x, wi = tid >> 5, t = tid & 31;
    const int64_t c = blockIdx.y, o0 = (int64_t) blockIdx.x * kRowsWarps, o = o0 + wi;
    const int64_t k0 = c * kLoopChunk;
    const int len = (int) (k0 + kLoopChunk < in ? kLoopChunk : in - k0);
    for (int e = tid; e < R * kLoopChunk; e += kRowsWarps * 32) {
        const int r = e / kLoopChunk, kk = e % kLoopChunk;
        xs[r][kk] = r < n && kk < len ? x[(int64_t) r * ldx + k0 + kk] : 0.0f;
    }
    for (int e = tid; e < kRowsWarps * kLoopChunk; e += kRowsWarps * 32) {
        const int oo = e / kLoopChunk, kk = e % kLoopChunk;
        ws[oo][kk] = o0 + oo < out && kk < len ? w[(o0 + oo) * ldw + k0 + kk] : 0.0f;
    }
    __syncthreads();
    if (t >= n || o >= out) return;
    float s = 0.0f;
#pragma unroll 8
    for (int kk = 0; kk < len; ++kk) s = fmaf(xs[t][kk], ws[wi][kk], s);
    if (part != nullptr) {
        part[(c * n + t) * out + o] = s;
        return;
    }
    const float total = __fadd_rn(0.0f, s);
    float* d = y + (int64_t) t * ldy + o;
    *d = accumulate ? __fadd_rn(*d, total) : total;
}

// one 64 x 64 tile of (rows, outputs); thread (ty, tx) holds rows ty + 16 i and outputs tx + 16 j.  With `part` the
// block sums only chunk blockIdx.z and writes that sum to part[chunk][row][output]; chunk_sum_kernel adds them.
__global__ void __launch_bounds__(THREADS) gemm_tile_kernel(const float* __restrict__ x, int64_t ldx, const float* __restrict__ w,
                                                            int64_t ldw, float* __restrict__ y, int64_t ldy, int64_t n, int64_t out,
                                                            int64_t in, bool accumulate, float* __restrict__ part) {
    __shared__ float xs[BK][BM + 1];
    __shared__ float ws[BK][BN + 1];
    const int tx = threadIdx.x & 15, ty = threadIdx.x >> 4;
    const int64_t m0 = (int64_t) blockIdx.x * BM, n0 = (int64_t) blockIdx.y * BN;
    float chunk[TM][TN], total[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) chunk[i][j] = total[i][j] = 0.0f;
    const int64_t kb = part != nullptr ? (int64_t) blockIdx.z * kLoopChunk : 0;
    const int64_t ke = part != nullptr && kb + kLoopChunk < in ? kb + kLoopChunk : in;
    for (int64_t k0 = kb; k0 < ke; k0 += BK) {
        for (int e = threadIdx.x; e < BM * BK; e += THREADS) {
            const int r = e / BK, kk = e % BK;
            const int64_t row = m0 + r, k = k0 + kk;
            xs[kk][r] = row < n && k < ke ? x[row * ldx + k] : 0.0f;
            const int64_t col = n0 + r;
            ws[kk][r] = col < out && k < ke ? w[col * ldw + k] : 0.0f;
        }
        __syncthreads();
        const int steps = ke - k0 < BK ? (int) (ke - k0) : BK;
        for (int kk = 0; kk < steps; ++kk) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = xs[kk][ty + 16 * i];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = ws[kk][tx + 16 * j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) chunk[i][j] = fmaf(a[i], b[j], chunk[i][j]);
        }
        __syncthreads();
        if ((k0 + BK) % kLoopChunk == 0 || k0 + BK >= ke) {
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    total[i][j] = __fadd_rn(total[i][j], chunk[i][j]);
                    chunk[i][j] = 0.0f;
                }
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int64_t row = m0 + ty + 16 * i, col = n0 + tx + 16 * j;
            if (row < n && col < out) {
                if (part != nullptr) {
                    part[((int64_t) blockIdx.z * n + row) * out + col] = total[i][j];
                    continue;
                }
                float* d = y + row * ldy + col;
                *d = accumulate ? __fadd_rn(*d, total[i][j]) : total[i][j];
            }
        }
}

// one output: the chunks' sums of a split tile launch added in order to 0, then to y when accumulating.  A block wrote
// 0 + its chunk's sum, which is that sum (an fmaf chain from +0 is never -0), so this is the tiles' addition.
__global__ void __launch_bounds__(THREADS) chunk_sum_kernel(const float* __restrict__ part, float* __restrict__ y, int64_t ldy,
                                                            int64_t n, int64_t out, int chunks, bool accumulate) {
    const int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= n * out) return;
    const int64_t r = i / out, c = i % out;
    float total = 0.0f;
    for (int k = 0; k < chunks; ++k) total = __fadd_rn(total, part[((int64_t) k * n + r) * out + c]);
    float* d = y + r * ldy + c;
    *d = accumulate ? __fadd_rn(*d, total) : total;
}

// The row kernels run a block per (row, stream): row blockIdx.x, stream c = blockIdx.y.  A stream's sums take the same
// per-thread order and block_sum whatever the launch holds.

// stream c's y = x rsqrt(mean(x^2) + eps) w; rms = sqrt(mean(x^2) + eps)
__global__ void __launch_bounds__(THREADS) grms_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                                                       float* __restrict__ rms, int n_embd, int hc) {
    __shared__ float sm[THREADS / 32];
    const int64_t t = blockIdx.x;
    const int c = (int) blockIdx.y;
    const int64_t base = (t * hc + c) * (int64_t) n_embd;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += THREADS) s += x[base + i] * x[base + i];
    const float ms = block_sum(s, sm) / (float) n_embd + kEps;
    const float inv = rsqrtf(ms);
    if (rms != nullptr && threadIdx.x == 0) rms[t * hc + c] = sqrtf(ms);
    for (int i = threadIdx.x; i < n_embd; i += THREADS) {
        const float v = x[base + i] * inv;
        y[base + i] = w != nullptr ? v * w[(int64_t) c * n_embd + i] : v;
    }
}

// stream c: R = anchor + gs (ns a_rms / s_rms - anchor) + gm d, d = delta (a_rms / d_rms when matched)
__global__ void __launch_bounds__(THREADS) entry_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                                        const float* __restrict__ rms_a, const float* __restrict__ delta,
                                                        const float* __restrict__ gs, const float* __restrict__ gm, float* __restrict__ R,
                                                        int n_embd, int hc, bool match) {
    __shared__ float sm[THREADS / 32];
    const int64_t t = blockIdx.x, hcd = (int64_t) hc * n_embd;
    const int c = (int) blockIdx.y;
    const int64_t j0 = (int64_t) c * n_embd, base = t * hcd + j0;
    float ss = 0.0f, ds = 0.0f;
    for (int j = threadIdx.x; j < n_embd; j += THREADS) {
        ss += ns[base + j] * ns[base + j];
        ds += delta[base + j] * delta[base + j];
    }
    const float s_rms = sqrtf(block_sum(ss, sm) / n_embd + kEps);
    const float d_rms = sqrtf(block_sum(ds, sm) / n_embd + kEps);
    const float a_rms = rms_a[t * hc + c];
    for (int j = threadIdx.x; j < n_embd; j += THREADS) {
        const float a = anchor[base + j];
        const float s_hat = ns[base + j] * (a_rms / s_rms);
        const float d = match ? delta[base + j] * (a_rms / d_rms) : delta[base + j];
        R[base + j] = a + gs[j0 + j] * (s_hat - a) + gm[j0 + j] * d;
    }
}

// stream c: R = R + dk R + g d, d = delta (x_rms / d_rms when matched)
__global__ void __launch_bounds__(THREADS) mixer_kernel(float* __restrict__ R, const float* __restrict__ delta, const float* __restrict__ g,
                                                        const float* __restrict__ dk, int n_embd, int hc, bool match) {
    __shared__ float sm[THREADS / 32];
    const int64_t t = blockIdx.x, hcd = (int64_t) hc * n_embd;
    const int c = (int) blockIdx.y;
    const int64_t j0 = (int64_t) c * n_embd, base = t * hcd + j0;
    float xs = 0.0f, ds = 0.0f;
    for (int j = threadIdx.x; j < n_embd; j += THREADS) {
        xs += R[base + j] * R[base + j];
        ds += delta[base + j] * delta[base + j];
    }
    const float x_rms = sqrtf(block_sum(xs, sm) / n_embd + kEps);
    const float d_rms = sqrtf(block_sum(ds, sm) / n_embd + kEps);
    for (int j = threadIdx.x; j < n_embd; j += THREADS) {
        const float x = R[base + j];
        const float d = match ? delta[base + j] * (x_rms / d_rms) : delta[base + j];
        R[base + j] = x + dk[j0 + j] * x + g[j0 + j] * d;
    }
}

__global__ void __launch_bounds__(THREADS) f16_rows_kernel(const __half* src, int64_t lds, float* dst, int64_t cols, int64_t rows) {
    const int64_t i = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (i >= rows * cols) return;
    const int64_t r = i / cols, c = i % cols;
    dst[i] = __half2float(src[r * lds + c]);
}

}  // namespace

LoopScratchFloats loop_scratch_floats(int64_t rows, int64_t hc, int64_t n_embd, int max_rank) {
    LoopScratchFloats f;
    f.ns = f.na = (size_t) (rows * hc * n_embd);
    f.rms = (size_t) (rows * hc);
    f.tmp = (size_t) rows * (size_t) max_rank;
    f.part = f.tmp * (size_t) ((hc * n_embd + kLoopChunk - 1) / kLoopChunk);
    return f;
}

LoopScratch loop_scratch_at(float* base, int64_t rows, int64_t hc, int64_t n_embd, int max_rank) {
    const LoopScratchFloats f = loop_scratch_floats(rows, hc, n_embd, max_rank);
    LoopScratch s;
    s.ns = base;
    s.na = s.ns + f.ns;
    s.rms = s.na + f.na;
    s.tmp = s.rms + f.rms;
    s.part = s.tmp + f.tmp;
    s.part_floats = f.part;
    return s;
}

bool loop_gemm(const float* x, int64_t ldx, const float* w, int64_t ldw, float* y, int64_t ldy, int64_t n, int64_t out,
               int64_t in, bool accumulate, float* part, size_t part_floats, void* stream, std::string& err) {
    if (n <= 0 || out <= 0) return true;
    if (in <= 0 || in > kLoopMaxInner) {
        err = "loop_gemm: inner dimension " + std::to_string((long long) in) + " is out of range";
        return false;
    }
    const int64_t chunks = (in + kLoopChunk - 1) / kLoopChunk;
    const bool can_split = part != nullptr && chunks > 1 && (size_t) (n * out * chunks) <= part_floats;
    if (n <= kWarpRows && (chunks == 1 || can_split)) {
        const int64_t ob = (out + kRowsWarps - 1) / kRowsWarps;
        if (!fits(ob, "loop_gemm", err)) return false;
        const dim3 grid((unsigned) ob, (unsigned) chunks);
        cudaStream_t cs = (cudaStream_t) stream;
        float* const pp = chunks > 1 ? part : nullptr;
        const int ni = (int) n;
        if (n <= 1) gemm_rows_kernel<1><<<grid, kRowsWarps * 32, 0, cs>>>(x, ldx, w, ldw, y, ldy, ni, out, in, accumulate, pp);
        else if (n <= 2) gemm_rows_kernel<2><<<grid, kRowsWarps * 32, 0, cs>>>(x, ldx, w, ldw, y, ldy, ni, out, in, accumulate, pp);
        else if (n <= 4) gemm_rows_kernel<4><<<grid, kRowsWarps * 32, 0, cs>>>(x, ldx, w, ldw, y, ldy, ni, out, in, accumulate, pp);
        else if (n <= 8) gemm_rows_kernel<8><<<grid, kRowsWarps * 32, 0, cs>>>(x, ldx, w, ldw, y, ldy, ni, out, in, accumulate, pp);
        else if (n <= 16) gemm_rows_kernel<16><<<grid, kRowsWarps * 32, 0, cs>>>(x, ldx, w, ldw, y, ldy, ni, out, in, accumulate, pp);
        else gemm_rows_kernel<32><<<grid, kRowsWarps * 32, 0, cs>>>(x, ldx, w, ldw, y, ldy, ni, out, in, accumulate, pp);
        if (chunks > 1) {
            if (!launched("loop_gemm", err)) return false;
            chunk_sum_kernel<<<(unsigned) ((n * out + THREADS - 1) / THREADS), THREADS, 0, (cudaStream_t) stream>>>(part, y, ldy, n, out,
                                                                                                                (int) chunks, accumulate);
        }
    } else if (n <= kWarpRows) {
        const int64_t blocks = (n * out + THREADS / 32 - 1) / (THREADS / 32);
        if (!fits(blocks, "loop_gemm", err)) return false;
        gemm_warp_kernel<<<(unsigned) blocks, THREADS, 0, (cudaStream_t) stream>>>(x, ldx, w, ldw, y, ldy, n, out, in, accumulate);
    } else {
        const int64_t mb = (n + BM - 1) / BM, nb = (out + BN - 1) / BN;
        if (!fits(mb, "loop_gemm", err)) return false;
        if (nb > 65535) {
            err = "loop_gemm: too many outputs";
            return false;
        }
        // a few tiles over a long inner dimension leave most of the card idle: a block per chunk, then their sums in order
        const bool split = can_split && mb * nb < kSplitTiles;
        gemm_tile_kernel<<<dim3((unsigned) mb, (unsigned) nb, split ? (unsigned) chunks : 1u), THREADS, 0, (cudaStream_t) stream>>>(
            x, ldx, w, ldw, y, ldy, n, out, in, accumulate, split ? part : nullptr);
        if (split) {
            if (!launched("loop_gemm", err)) return false;
            const int64_t blocks = (n * out + THREADS - 1) / THREADS;
            if (!fits(blocks, "loop_gemm", err)) return false;
            chunk_sum_kernel<<<(unsigned) blocks, THREADS, 0, (cudaStream_t) stream>>>(part, y, ldy, n, out, (int) chunks, accumulate);
        }
    }
    return launched("loop_gemm", err);
}

bool loop_grms(const float* x, const float* w, float* y, float* rms, int64_t n, int64_t hc, int64_t n_embd, void* stream,
               std::string& err) {
    if (n <= 0) return true;
    if (!fits(n, "loop_grms", err)) return false;
    grms_kernel<<<dim3((unsigned) n, (unsigned) hc), THREADS, 0, (cudaStream_t) stream>>>(x, w, y, rms, (int) n_embd, (int) hc);
    return launched("loop_grms", err);
}

bool loop_entry_rows(const LoopEntry& e, const float* anchor, const float* mprev, float* R, int64_t n, int64_t hc, int64_t n_embd,
                     const LoopScratch& s, void* stream, std::string& err) {
    if (n <= 0) return true;
    const int64_t hcd = hc * n_embd;
    if (!loop_grms(mprev, e.norm_s, s.ns, nullptr, n, hc, n_embd, stream, err) ||
        !loop_grms(anchor, e.norm_a, s.na, s.rms, n, hc, n_embd, stream, err) ||
        !loop_gemm(s.ns, hcd, e.a, 2 * hcd, s.tmp, e.rank, n, e.rank, hcd, false, s.part, s.part_floats, stream, err) ||
        !loop_gemm(s.na, hcd, e.a + hcd, 2 * hcd, s.tmp, e.rank, n, e.rank, hcd, true, s.part, s.part_floats, stream, err) ||
        !loop_gemm(s.tmp, e.rank, e.b, e.rank, s.na, hcd, n, hcd, e.rank, false, s.part, s.part_floats, stream, err))
        return false;
    entry_kernel<<<dim3((unsigned) n, (unsigned) hc), THREADS, 0, (cudaStream_t) stream>>>(anchor, s.ns, s.rms, s.na, e.gs, e.gm, R,
                                                                                            (int) n_embd, (int) hc, e.delta_rms_match);
    return launched("loop_entry_rows", err);
}

bool loop_mixer_rows(const LoopMixer& m, const float* mprev, float* R, int64_t n, int64_t hc, int64_t n_embd,
                     const LoopScratch& s, void* stream, std::string& err) {
    if (n <= 0) return true;
    const int64_t hcd = hc * n_embd;
    if (!loop_grms(mprev, m.norm, s.ns, nullptr, n, hc, n_embd, stream, err) ||
        !loop_gemm(s.ns, hcd, m.a, hcd, s.tmp, m.rank, n, m.rank, hcd, false, s.part, s.part_floats, stream, err) ||
        !loop_gemm(s.tmp, m.rank, m.b, m.rank, s.na, hcd, n, hcd, m.rank, false, s.part, s.part_floats, stream, err))
        return false;
    mixer_kernel<<<dim3((unsigned) n, (unsigned) hc), THREADS, 0, (cudaStream_t) stream>>>(R, s.na, m.g, m.dk, (int) n_embd, (int) hc,
                                                                                            m.delta_rms_match);
    return launched("loop_mixer_rows", err);
}

bool loop_lora_rows(const LoopLora& w, const float* x, int64_t ldx, float* y, int64_t ldy, int64_t n, float* tmp, void* stream,
                    std::string& err) {
    if (n <= 0) return true;
    return loop_gemm(x, ldx, w.a, w.in, tmp, w.rank, n, w.rank, w.in, false, nullptr, 0, stream, err) &&
           loop_gemm(tmp, w.rank, w.b, w.rank, y, ldy, n, w.out, w.rank, true, nullptr, 0, stream, err);
}

bool loop_f16_rows(const uint16_t* src, int64_t lds, float* dst, int64_t cols, int64_t rows, void* stream, std::string& err) {
    if (rows <= 0 || cols <= 0) return true;
    const int64_t blocks = (rows * cols + THREADS - 1) / THREADS;
    if (!fits(blocks, "loop_f16_rows", err)) return false;
    f16_rows_kernel<<<(unsigned) blocks, THREADS, 0, (cudaStream_t) stream>>>((const __half*) src, lds, dst, cols, rows);
    return launched("loop_f16_rows", err);
}

}  // namespace basalt::kernels
