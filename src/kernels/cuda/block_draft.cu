// src/kernels/cuda/block_draft.cu - see include/basalt/kernels/block_draft.hpp.
#include "basalt/kernels/block_draft.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int S = 128;          // state size
constexpr int NT = 2 * S;       // threads of a head's block: half 0 and half 1, a thread per column in each
constexpr int NW = NT / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The loops over a block's rows run to MAXT with a test against T, so they unroll and a thread's row arrays (x, y, o) stay
// in registers: an index the compiler cannot see would put them on the stack.

// row t of a channel: the causal conv over [hist | x] plus the rows to its right, then SiLU
template <int MAXT>
__device__ __forceinline__ float conv_block(const float (&h)[3], const float (&w)[4], const float (&r)[3], const float (&x)[MAXT],
                                            int t, int T) {
    float sum = x[t] * w[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;
        sum = fmaf(src < 3 ? h[src] : x[src - 3], w[j], sum);
        if (t + 1 + j < MAXT && t + 1 + j < T) sum = fmaf(x[t + 1 + j], r[j], sum);
    }
    return sum / (1.0f + __expf(-sum));
}

template <int MAXT>
struct DraftSmem {
    float qn[MAXT][S], kn[MAXT][S], v[MAXT][S];
    float part[2][MAXT][S];     // the state readout's two halves
    float red[NW][MAXT];
    float decay[MAXT];
    float wl[MAXT][MAXT + 1];   // logits, then weights: the block's keys, then the history entry
};

template <int MAXT>
__global__ void __launch_bounds__(NT) block_draft_kernel(DecRecArgs a, const GdnBlockWeights bw, int T, float log_ratio, const SegRow* segs,
                                                               size_t state_off) {
    __shared__ DraftSmem<MAXT> sm;
    pdl_wait();
    pdl_launch_dependents();
    // a segment's rows and state; `a` itself is only read (a written argument block would be copied to the stack)
    const size_t r0 = segs ? (size_t) blockIdx.y * T : 0, v0 = r0 * a.h_v * S;
    const float* const state = segs ? segs[blockIdx.y].gdn + state_off : a.state;
    const float* const xn = a.x + r0 * a.n_embd;
    const float* const qkv = a.qkv + r0 * a.C;
    const float* const zg = a.z + v0;
    float* const out = a.y ? a.y + v0 : nullptr;
    uint16_t* const out16 = a.y16 ? a.y16 + v0 : nullptr;
    const int head = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, col = tid % S, half = tid / S;
    const int qh = head % a.h_k, vd = S * a.h_v;
    // ---- the history's decay: exp(ssm_a softplus(x . w_alpha + dt))
    for (int t = 0; t < T; ++t) {
        float u = 0.0f;
        const float* x = xn + (size_t) t * a.n_embd;
        const uint16_t* w = a.w_alpha + (size_t) head * a.n_embd;
        for (int i = tid; i < a.n_embd; i += NT) u = fmaf(__uint_as_float((uint32_t) w[i] << 16), x[i], u);
        u = warp_sum(u);
        if (lane == 0) sm.red[warp][t] = u;
    }
    __syncthreads();
    if (tid < T) {
        float u = a.dt[head];
        for (int w = 0; w < NW; ++w) u += sm.red[w][tid];
        const float sp = u > 20.0f ? u : log1pf(__expf(u));
        sm.decay[tid] = __expf(sp * a.ssm_a[head]);
    }
    // ---- half 0 the head's q channels, half 1 its k channels; half 0 also its v columns
    const float* hist = state + (size_t) S * a.h_v * S;
    const auto channel = [&](int c, float (&y)[MAXT]) {
        float h[3], w[4], r[3], x[MAXT];
#pragma unroll
        for (int j = 0; j < 4; ++j) w[j] = a.conv_w[(size_t) c * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) { h[j] = hist[(size_t) c * 3 + j]; r[j] = bw.conv_right[(size_t) c * 3 + j]; }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) x[t] = t < T ? qkv[(size_t) t * a.C + c] : 0.0f;
#pragma unroll
        for (int t = 0; t < MAXT; ++t) y[t] = t < T ? conv_block<MAXT>(h, w, r, x, t, T) : 0.0f;
    };
    float y[MAXT];
    channel((half ? S * a.h_k : 0) + qh * S + col, y);
    __syncthreads();   // red is read
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) continue;
        const float ss = warp_sum(y[t] * y[t]);
        if (lane == 0) sm.red[warp][t] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= T) continue;
        const int w0 = half * (NW / 2);
        const float ss = sm.red[w0][t] + sm.red[w0 + 1][t] + sm.red[w0 + 2][t] + sm.red[w0 + 3][t];
        (half ? sm.kn : sm.qn)[t][col] = y[t] * rsqrtf(ss + 1e-6f);
    }
    if (half == 0) {
        channel(2 * S * a.h_k + head * S + col, y);
#pragma unroll
        for (int t = 0; t < MAXT; ++t)
            if (t < T) sm.v[t][col] = y[t];
    }
    __syncthreads();
    // ---- a thread per (query, key) pair of the block, then a thread per query's softmax
    if (tid < T * T) {
        const float *q = sm.qn[tid / T], *k = sm.kn[tid % T];
        float d = 0.0f;
        for (int i = 0; i < S; ++i) d = fmaf(q[i], k[i], d);
        sm.wl[tid / T][tid % T] = d * bw.logit_scale[head];
    }
    __syncthreads();
    if (tid < T) {
        float* l = sm.wl[tid];
        l[T] = bw.history_bias[head] + bw.history_c[head] * log_ratio;
        float m = l[0], z = 0.0f;
        for (int s = 1; s <= T; ++s) m = fmaxf(m, l[s]);
        for (int s = 0; s <= T; ++s) z += l[s] = __expf(l[s] - m);
        for (int s = 0; s <= T; ++s) l[s] /= z;
        l[T] *= sm.decay[tid] * rsqrtf((float) S);
    }
    // ---- the committed state's readout, half the key dimension in each half
    float o[MAXT] = {};
    for (int i = half * (S / 2); i < (half + 1) * (S / 2); ++i) {
        const float s = state[((size_t) i * a.h_v + head) * S + col];
#pragma unroll
        for (int t = 0; t < MAXT; ++t)
            if (t < T) o[t] = fmaf(s, sm.qn[t][i], o[t]);
    }
#pragma unroll
    for (int t = 0; t < MAXT; ++t)
        if (t < T) sm.part[half][t][col] = o[t];
    __syncthreads();
    if (half == 0) {
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) continue;
            float r = sm.wl[t][T] * (sm.part[0][t][col] + sm.part[1][t][col]);
            for (int s = 0; s < T; ++s) r = fmaf(sm.wl[t][s], sm.v[s][col], r);
            o[t] = r;
            r = warp_sum(r * r);
            if (lane == 0) sm.red[warp][t] = r;
        }
    }
    __syncthreads();
    if (half == 0) {   // the window's gated RMS norm
        const float gam = a.gamma[col];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) continue;
            const float ss = sm.red[0][t] + sm.red[1][t] + sm.red[2][t] + sm.red[3][t];
            const size_t at = (size_t) t * vd + head * S + col;
            const float z = zg[at];
            const float act = a.gate_act == GdnGate::Silu ? z / (1.0f + __expf(-z)) : 1.0f / (1.0f + __expf(-z));
            const float yv = o[t] * rsqrtf(ss / (float) S + a.eps) * gam * act;
            if (out) out[at] = yv;
            if (out16) out16[at] = __bfloat16_as_ushort(__float2bfloat16_rn(yv));
        }
    }
}

constexpr int kMaxExperts = 512;

// one block: every row's softmax and its n_used largest, summed by expert, then the cut
__global__ void block_coreset_kernel(float* __restrict__ logits, int ld, int T, int n_expert, int n_used, float top_p) {
    logits += (size_t) blockIdx.x * T * ld;
    __shared__ float p[kMaxExperts], total[kMaxExperts], red[NW];
    pdl_wait();
    pdl_launch_dependents();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const auto all_sum = [&](float v) {
        v = warp_sum(v);
        __syncthreads();
        if (lane == 0) red[warp] = v;
        __syncthreads();
        v = 0.0f;
        for (int w = 0; w < NW; ++w) v += red[w];
        return v;
    };
    for (int i = tid; i < n_expert; i += NT) total[i] = 0.0f;
    for (int t = 0; t < T; ++t) {
        const float* l = logits + (size_t) t * ld;
        float m = -INFINITY;
        for (int i = tid; i < n_expert; i += NT) m = fmaxf(m, l[i]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        __syncthreads();
        if (lane == 0) red[warp] = m;
        __syncthreads();
        m = red[0];
        for (int w = 1; w < NW; ++w) m = fmaxf(m, red[w]);
        float z = 0.0f;
        for (int i = tid; i < n_expert; i += NT) z += p[i] = __expf(l[i] - m);
        z = all_sum(z);
        for (int i = tid; i < n_expert; i += NT) {
            const float v = p[i];
            int rank = 0;
            for (int e = 0; e < n_expert; ++e) rank += p[e] > v || (p[e] == v && e < i);
            if (rank < n_used) total[i] += v / z;
        }
        __syncthreads();
    }
    float z = 0.0f;
    for (int i = tid; i < n_expert; i += NT) z += total[i];
    z = all_sum(z);
    for (int i = tid; i < n_expert; i += NT) {
        const float v = total[i];
        float before = 0.0f;
        for (int e = 0; e < n_expert; ++e)
            if (total[e] > v || (total[e] == v && e < i)) before += total[e];
        if (v > 0.0f && before < top_p * z) continue;
        for (int t = 0; t < T; ++t) logits[(size_t) t * ld + i] = -1e30f;
    }
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

void gdn_block_draft(const DecRecArgs& a, const GdnBlockWeights& w, int n_tok, void* stream, const SegRow* segs, size_t state_off,
                     int n_seg) {
    if (n_seg < 1 || (n_seg > 1 && !segs) || n_tok < 1 || n_tok > kBlockDraftMaxT || a.nk > 0) {
        basalt::log::error("basalt", "gdn_block_draft: %d rows", n_tok);
        std::abort();
    }
    launch_pdl(n_tok <= 8 ? block_draft_kernel<8> : block_draft_kernel<16>, dim3((unsigned) a.h_v, (unsigned) n_seg), dim3(NT), 0,
               (cudaStream_t) stream, a, w, n_tok, logf((float) n_tok / 32.0f), segs, state_off);
    check("gdn block draft");
}

namespace moe {
void block_coreset(float* logits, int ld, int T, int n_expert, int n_used, float top_p, void* stream, int n_seg) {
    if (T < 1 || T > kBlockDraftMaxT || n_expert > kMaxExperts || n_used > n_expert) {
        basalt::log::error("basalt", "moe block_coreset: %d rows, %d experts, %d used", T, n_expert, n_used);
        std::abort();
    }
    launch_pdl(block_coreset_kernel, dim3((unsigned) n_seg), dim3(NT), 0, (cudaStream_t) stream, logits, ld, T, n_expert, n_used, top_p);
    check("moe block coreset");
}
}  // namespace moe

}  // namespace basalt::kernels
