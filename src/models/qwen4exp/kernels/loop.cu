// src/models/qwen4exp/kernels/loop.cu - the looped adapter's kernels: grouped RMSNorm, the low-rank projections, the
// workspace entry's and the mixers' combines, and the rank-16 LoRA.  See include/basalt/models/qwen4exp/kernels/loop.hpp.
//
// One block per (row, output) with a fixed reduction order: a row's result does not depend on how many rows the
// launch has or where the row sits, so a decode window and the token alone give the same bits.
#include "basalt/models/qwen4exp/kernels/loop.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr float kEps = 1e-6f;

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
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

// one (stream c, row t): y = x rsqrt(mean(x^2) + eps) w; rms = sqrt(mean(x^2) + eps)
__device__ void grms_stage(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ y,
                           float* __restrict__ rms, int n_embd, int hc, int c, int64_t t) {
    __shared__ float sm[THREADS / 32];
    const int64_t base = (t * hc + c) * (int64_t) n_embd;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += THREADS) s += x[base + i] * x[base + i];
    const float ms = block_sum(s, sm) / (float) n_embd + kEps;
    const float inv = rsqrtf(ms);
    if (rms != nullptr && threadIdx.x == 0) rms[t * hc + c] = sqrtf(ms);
    for (int i = threadIdx.x; i < n_embd; i += THREADS) y[base + i] = x[base + i] * inv * w[(int64_t) c * n_embd + i];
}

__global__ void __launch_bounds__(THREADS) grms_kernel(const float* x, const float* w, float* y, float* rms, int n_embd, int hc) {
    grms_stage(x, w, y, rms, n_embd, hc, blockIdx.x, blockIdx.y);
}

// one (rank r, row t): tmp[t][r] = x1[t] . a[r][0, k1) + x2[t] . a[r][k1, 2 k1)
__device__ void rows_a_stage(const float* __restrict__ x1, const float* __restrict__ x2, int64_t ldx, int64_t k1,
                             const float* __restrict__ a, int64_t lda, int rank, float* __restrict__ tmp, int r, int64_t t) {
    __shared__ float sm[THREADS / 32];
    const float* ar = a + (int64_t) r * lda;
    const float* xr = x1 + t * ldx;
    float s = 0.0f;
    for (int64_t k = threadIdx.x; k < k1; k += THREADS) s += xr[k] * ar[k];
    if (x2 != nullptr) {
        const float* zr = x2 + t * ldx;
        for (int64_t k = threadIdx.x; k < k1; k += THREADS) s += zr[k] * ar[k1 + k];
    }
    s = block_sum(s, sm);
    if (threadIdx.x == 0) tmp[t * rank + r] = s;
}

__global__ void __launch_bounds__(THREADS) rows_a_kernel(const float* x1, const float* x2, int64_t ldx, int64_t k1,
                                                         const float* a, int64_t lda, int rank, float* tmp) {
    rows_a_stage(x1, x2, ldx, k1, a, lda, rank, tmp, blockIdx.x, blockIdx.y);
}

__device__ __forceinline__ float low_rank(const float* __restrict__ tmp, const float* __restrict__ b, int rank, int64_t t, int64_t j) {
    const float* tr = tmp + t * rank;
    const float* br = b + j * rank;
    float d = 0.0f;
    for (int r = 0; r < rank; ++r) d += tr[r] * br[r];
    return d;
}

__device__ void rows_b_stage(const float* tmp, const float* b, int rank, float* delta, int64_t hcd, int64_t j, int64_t t) {
    if (j < hcd) delta[t * hcd + j] = low_rank(tmp, b, rank, t, j);
}

__global__ void __launch_bounds__(THREADS) rows_b_kernel(const float* tmp, const float* b, int rank, float* delta, int64_t hcd) {
    rows_b_stage(tmp, b, rank, delta, hcd, (int64_t) blockIdx.x * THREADS + threadIdx.x, blockIdx.y);
}

// One (stream, row), with the same RMS match for projected and precomputed deltas.
__device__ void entry_stage(const float* __restrict__ anchor, const float* __restrict__ ns, const float* __restrict__ rms_a,
                            const float* __restrict__ tmp, const float* __restrict__ b, const float* __restrict__ delta,
                            const float* __restrict__ gs, const float* __restrict__ gm, float* __restrict__ R, int rank,
                            int n_embd, int hc, int c, int64_t t, float* projected) {
    __shared__ float sm[THREADS / 32];
    const int64_t hcd = (int64_t) hc * n_embd;
    const int64_t j0 = (int64_t) c * n_embd, base = t * hcd + j0;
    float ss = 0.0f, ds = 0.0f;
    for (int j = threadIdx.x; j < n_embd; j += THREADS) {
        const float d = delta != nullptr ? delta[base + j] : low_rank(tmp, b, rank, t, j0 + j);
        projected[j] = d;
        ss += ns[base + j] * ns[base + j];
        ds += d * d;
    }
    const float s_rms = sqrtf(block_sum(ss, sm) / n_embd + kEps);
    const float d_rms = sqrtf(block_sum(ds, sm) / n_embd + kEps);
    const float a_rms = rms_a[t * hc + c];
    for (int j = threadIdx.x; j < n_embd; j += THREADS) {
        const float a = anchor[base + j];
        const float s_hat = ns[base + j] * (a_rms / s_rms);
        const float d = projected[j] * (a_rms / d_rms);
        R[base + j] = a + gs[j0 + j] * (s_hat - a) + gm[j0 + j] * d;
    }
}

__global__ void __launch_bounds__(THREADS) entry_kernel(const float* anchor, const float* ns, const float* rms_a, const float* tmp,
                                                        const float* b, const float* delta, const float* gs, const float* gm,
                                                        float* R, int rank, int n_embd, int hc) {
    extern __shared__ float projected[];
    entry_stage(anchor, ns, rms_a, tmp, b, delta, gs, gm, R, rank, n_embd, hc, blockIdx.x, blockIdx.y, projected);
}

// R = R + dk R + g delta, delta = b . tmp (or given)
__device__ void mixer_stage(float* __restrict__ R, const float* __restrict__ tmp, const float* __restrict__ b,
                            const float* __restrict__ delta, const float* __restrict__ g, const float* __restrict__ dk,
                            int rank, int64_t hcd, int n_embd, int c, int64_t t, float* projected) {
    __shared__ float sm[THREADS / 32];
    const int64_t j0 = (int64_t) c * n_embd, base = t * hcd + j0;
    float xs = 0.0f, ds = 0.0f;
    for (int j = threadIdx.x; j < n_embd; j += THREADS) {
        const float x = R[base + j];
        const float d = delta != nullptr ? delta[base + j] : low_rank(tmp, b, rank, t, j0 + j);
        projected[j] = d;
        xs += x * x;
        ds += d * d;
    }
    const float x_rms = sqrtf(block_sum(xs, sm) / n_embd + kEps);
    const float d_rms = sqrtf(block_sum(ds, sm) / n_embd + kEps);
    for (int j = threadIdx.x; j < n_embd; j += THREADS) {
        const float x = R[base + j];
        const float d = projected[j] * (x_rms / d_rms);
        R[base + j] = x + dk[j0 + j] * x + g[j0 + j] * d;
    }
}

__global__ void __launch_bounds__(THREADS) mixer_kernel(float* R, const float* tmp, const float* b, const float* delta,
                                                        const float* g, const float* dk, int rank, int64_t hcd, int n_embd) {
    extern __shared__ float projected[];
    mixer_stage(R, tmp, b, delta, g, dk, rank, hcd, n_embd, blockIdx.x, blockIdx.y, projected);
}

// y[t][o] += b[o] . tmp[t]
__device__ void lora_b_stage(const float* __restrict__ tmp, const float* __restrict__ b, int rank, float* __restrict__ y,
                             int64_t ldy, int out, int64_t o, int64_t t) {
    if (o >= out) return;
    y[t * ldy + o] += low_rank(tmp, b, rank, t, o);
}

__global__ void __launch_bounds__(THREADS) lora_b_kernel(const float* tmp, const float* b, int rank, float* y, int64_t ldy, int out) {
    lora_b_stage(tmp, b, rank, y, ldy, out, (int64_t) blockIdx.x * THREADS + threadIdx.x, blockIdx.y);
}

__global__ void __launch_bounds__(THREADS) f16_rows_kernel(const __half* src, int64_t lds, float* dst, int64_t cols) {
    const int64_t c = (int64_t) blockIdx.x * THREADS + threadIdx.x;
    if (c < cols) dst[(int64_t) blockIdx.y * cols + c] = __half2float(src[(int64_t) blockIdx.y * lds + c]);
}

unsigned cols_blocks(int64_t cols) { return (unsigned) ((cols + THREADS - 1) / THREADS); }

void rows_b(const float* tmp, const float* b, int rank, float* delta, int64_t n, int64_t hcd, void* stream) {
    if (n <= 0) return;
    rows_b_kernel<<<dim3(cols_blocks(hcd), (unsigned) n), THREADS, 0, (cudaStream_t) stream>>>(tmp, b, rank, delta, hcd);
    check_launch("loop_rows_b");
}

}  // namespace

void loop_grms(const float* x, const float* w, float* y, float* rms, int64_t n, int64_t hc, int64_t n_embd, void* stream) {
    if (n <= 0) return;
    grms_kernel<<<dim3((unsigned) hc, (unsigned) n), THREADS, 0, (cudaStream_t) stream>>>(x, w, y, rms, (int) n_embd, (int) hc);
    check_launch("loop_grms");
}

void loop_rows_a(const float* x1, const float* x2, int64_t ldx, int64_t k1, const float* a, int64_t lda, int rank, float* tmp,
                 int64_t n, void* stream) {
    if (n <= 0) return;
    rows_a_kernel<<<dim3((unsigned) rank, (unsigned) n), THREADS, 0, (cudaStream_t) stream>>>(x1, x2, ldx, k1, a, lda, rank, tmp);
    check_launch("loop_rows_a");
}

void loop_entry_combine(const LoopEntry& e, const float* anchor, const float* ns, const float* rms_a, const float* tmp,
                        const float* delta, float* R, int64_t n, int64_t hc, int64_t n_embd, void* stream) {
    if (n <= 0) return;
    entry_kernel<<<dim3((unsigned) hc, (unsigned) n), THREADS, (size_t) n_embd * sizeof(float), (cudaStream_t) stream>>>(
        anchor, ns, rms_a, tmp, e.b, delta, e.gs, e.gm, R, e.rank, (int) n_embd, (int) hc);
    check_launch("loop_entry_combine");
}

void loop_mixer_combine(const LoopMixer& m, float* R, const float* tmp, const float* delta, int64_t n, int64_t hcd, void* stream) {
    if (n <= 0) return;
    if (m.n_embd <= 0 || hcd % m.n_embd != 0) throw std::runtime_error("loop_mixer_combine: invalid stream width");
    mixer_kernel<<<dim3((unsigned) (hcd / m.n_embd), (unsigned) n), THREADS, (size_t) m.n_embd * sizeof(float), (cudaStream_t) stream>>>(
        R, tmp, m.b, delta, m.g, m.dk, m.rank, hcd, m.n_embd);
    check_launch("loop_mixer_combine");
}

void loop_entry_rows(const LoopEntry& e, const float* anchor, const float* mprev, float* R, int64_t n, int64_t hc, int64_t n_embd,
                     const LoopScratch& s, void* stream) {
    const int64_t hcd = hc * n_embd;
    loop_grms(mprev, e.norm_s, s.ns, nullptr, n, hc, n_embd, stream);
    loop_grms(anchor, e.norm_a, s.na, s.rms, n, hc, n_embd, stream);
    loop_rows_a(s.ns, s.na, hcd, hcd, e.a, 2 * hcd, e.rank, s.tmp, n, stream);
    rows_b(s.tmp, e.b, e.rank, s.na, n, hcd, stream);
    loop_entry_combine(e, anchor, s.ns, s.rms, nullptr, s.na, R, n, hc, n_embd, stream);
}

void loop_mixer_rows(const LoopMixer& m, const float* mprev, float* R, int64_t n, int64_t hc, int64_t n_embd,
                     const LoopScratch& s, void* stream) {
    const int64_t hcd = hc * n_embd;
    loop_grms(mprev, m.norm, s.ns, nullptr, n, hc, n_embd, stream);
    loop_rows_a(s.ns, nullptr, hcd, hcd, m.a, hcd, m.rank, s.tmp, n, stream);
    rows_b(s.tmp, m.b, m.rank, s.na, n, hcd, stream);
    LoopMixer table = m;
    table.n_embd = (int) n_embd;
    loop_mixer_combine(table, R, nullptr, s.na, n, hcd, stream);
}

void loop_lora_rows(const LoopLora& w, const float* x, int64_t ldx, float* y, int64_t ldy, int64_t n, float* tmp, void* stream) {
    if (n <= 0) return;
    loop_rows_a(x, nullptr, ldx, w.in, w.a, w.in, w.rank, tmp, n, stream);
    lora_b_kernel<<<dim3(cols_blocks(w.out), (unsigned) n), THREADS, 0, (cudaStream_t) stream>>>(tmp, w.b, w.rank, y, ldy, w.out);
    check_launch("loop_lora_rows");
}

void loop_f16_rows(const uint16_t* src, int64_t lds, float* dst, int64_t cols, int64_t rows, void* stream) {
    if (rows <= 0) return;
    f16_rows_kernel<<<dim3(cols_blocks(cols), (unsigned) rows), THREADS, 0, (cudaStream_t) stream>>>((const __half*) src, lds, dst, cols);
    check_launch("loop_f16_rows");
}

}  // namespace basalt::kernels
