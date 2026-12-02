// src/models/qwen4exp/kernels/loop_adapter.cu - see include/basalt/models/qwen4exp/kernels/loop_adapter.hpp.
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;
constexpr float kEps = 1e-6f;   // loop_math.RMS_EPS

LoopAdapter g_loop;

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// a block-wide sum over THREADS threads; every thread gets the total
__device__ __forceinline__ float block_sum(float v, float* sm) {
    v = warp_sum(v);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    float t = threadIdx.x < (THREADS >> 5) ? sm[threadIdx.x] : 0.0f;
    if (warp == 0) t = warp_sum(t);
    if (threadIdx.x == 0) sm[0] = t;
    __syncthreads();
    return sm[0];
}

// out[t][c][i] = x[t][c][i] / rms(x[t][c]) * w[c][i]; rms_out[t][c] = rms(x[t][c]) when given.  grid (hc, n)
__global__ void stream_norm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                   float* __restrict__ rms_out, int n_embd, int hc) {
    __shared__ float sm[THREADS / 32];
    const int c = blockIdx.x, t = blockIdx.y;
    const size_t base = ((size_t) t * hc + c) * n_embd;
    float s = 0.0f;
    for (int i = threadIdx.x; i < n_embd; i += THREADS) { const float v = x[base + i]; s += v * v; }
    const float ms = block_sum(s, sm) / (float) n_embd + kEps;
    const float inv = rsqrtf(ms);
    if (rms_out != nullptr && threadIdx.x == 0) rms_out[(size_t) t * hc + c] = sqrtf(ms);
    for (int i = threadIdx.x; i < n_embd; i += THREADS)
        out[base + i] = x[base + i] * inv * w[(size_t) c * n_embd + i];
}

// tmp[t][r] = A[r] . [x1[t]; x2[t]]  (x2 optional: A's rows are k1 + k2 wide).  grid (rank, n)
__global__ void proj_a_kernel(const float* __restrict__ x1, int64_t ld1, int k1, const float* __restrict__ x2,
                              int64_t ld2, int k2, const float* __restrict__ A, float* __restrict__ tmp, int rank) {
    __shared__ float sm[THREADS / 32];
    const int r = blockIdx.x, t = blockIdx.y;
    const float* a = A + (size_t) r * (k1 + k2);
    const float* p = x1 + (size_t) t * ld1;
    float s = 0.0f;
    for (int k = threadIdx.x; k < k1; k += THREADS) s += p[k] * a[k];
    if (x2 != nullptr) {
        const float* q = x2 + (size_t) t * ld2;
        for (int k = threadIdx.x; k < k2; k += THREADS) s += q[k] * a[k1 + k];
    }
    s = block_sum(s, sm);
    if (threadIdx.x == 0) tmp[(size_t) t * rank + r] = s;
}

__device__ __forceinline__ float low_rank(const float* __restrict__ tr, const float* __restrict__ br, int rank) {
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    return acc;
}

// y[t][o] += B[o] . tmp[t].  grid (ceil(out / THREADS), n)
__global__ void proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ B, float* __restrict__ y,
                                  int64_t ld, int out, int rank) {
    const int o = blockIdx.x * THREADS + threadIdx.x, t = blockIdx.y;
    if (o >= out) return;
    y[(size_t) t * ld + o] += low_rank(tmp + (size_t) t * rank, B + (size_t) o * rank, rank);
}

// out = a + tanh(g_s) (n_s(m) rms(a) - a) + g_m B tmp.  grid (ceil(hc_dim / THREADS), n)
__global__ void entry_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                     const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                     const float* __restrict__ B, const float* __restrict__ tgs,
                                     const float* __restrict__ gm, float* __restrict__ out, int n_embd, int hc,
                                     int rank) {
    const int hd = n_embd * hc;
    const int j = blockIdx.x * THREADS + threadIdx.x, t = blockIdx.y;
    if (j >= hd) return;
    const size_t i = (size_t) t * hd + j;
    const float a = anchor[i];
    const float s_hat = ns[i] * rms_a[(size_t) t * hc + j / n_embd];
    const float d = low_rank(tmp + (size_t) t * rank, B + (size_t) j * rank, rank);
    out[i] = a + tgs[j] * (s_hat - a) + gm[j] * d;
}

// x += dk x + g B tmp, in place.  grid (ceil(hc_dim / THREADS), n)
__global__ void mixer_combine_kernel(float* __restrict__ x, const float* __restrict__ tmp, const float* __restrict__ B,
                                     const float* __restrict__ g, const float* __restrict__ dk, int hd, int rank) {
    const int j = blockIdx.x * THREADS + threadIdx.x, t = blockIdx.y;
    if (j >= hd) return;
    const size_t i = (size_t) t * hd + j;
    const float v = x[i];
    x[i] = v + dk[j] * v + g[j] * low_rank(tmp + (size_t) t * rank, B + (size_t) j * rank, rank);
}

// out = (m + w (m - ref)) * rms(m) / rms(m + w (m - ref)) over the whole row.  grid n
__global__ void cd_kernel(const float* __restrict__ m, const float* __restrict__ ref, float* __restrict__ out,
                          float w, int hd) {
    __shared__ float sm[THREADS / 32];
    const size_t base = (size_t) blockIdx.x * hd;
    float sm_m = 0.0f, sm_o = 0.0f;
    for (int j = threadIdx.x; j < hd; j += THREADS) {
        const float v = m[base + j], o = v + w * (v - ref[base + j]);
        sm_m += v * v;
        sm_o += o * o;
    }
    const float rm = sqrtf(block_sum(sm_m, sm) / (float) hd + kEps);
    const float ro = sqrtf(block_sum(sm_o, sm) / (float) hd + kEps);
    const float scale = rm / ro;
    for (int j = threadIdx.x; j < hd; j += THREADS) {
        const float v = m[base + j];
        out[base + j] = (v + w * (v - ref[base + j])) * scale;
    }
}

__global__ void gdn_ab_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                              const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __restrict__ gate,
                              float* __restrict__ beta_out, int hv, int total) {
    const int i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= total) return;
    const int h = i % hv;
    const float a = alpha[i] + dt[h];
    gate[i] = (a > 20.0f ? a : log1pf(expf(a))) * ssm_a[h];
    beta_out[i] = 1.0f / (1.0f + expf(-beta[i]));
}

unsigned blocks(int64_t n) { return (unsigned) ((n + THREADS - 1) / THREADS); }

}  // namespace

const LoopAdapter& loop_adapter() { return g_loop; }
void loop_adapter_install(const LoopAdapter& a) { g_loop = a.passes >= 2 ? a : LoopAdapter{}; }

const LoopLora* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (!on()) return nullptr;
    const int ti = (int) target, nt = (int) LoopTarget::Count;
    if (ti < 0 || ti >= nt) return nullptr;
    const LoopLora* p = nullptr;
    if (pass >= 1 && pass < passes && in_core(layer)) {
        const size_t i = ((size_t) (pass - 1) * core_len() + (size_t) (layer - core_start)) * nt + ti;
        if (i < core.size()) p = &core[i];
    } else if (pass == 0 && layer >= core_end && layer < core_end + coda_layers) {
        const size_t i = (size_t) (layer - core_end) * nt + ti;
        if (i < coda.size()) p = &coda[i];
    }
    return p != nullptr && p->valid() ? p : nullptr;
}

bool LoopAdapter::has_any(int pass, int64_t layer, LoopTarget first, LoopTarget last) const {
    for (int t = (int) first; t <= (int) last; ++t)
        if (lora(pass, layer, (LoopTarget) t) != nullptr) return true;
    return false;
}

void loop_entry(const float* anchor, const float* state, float* out, int pass, int n, void* stream) {
    const LoopAdapter& la = g_loop;
    if (!la.on() || n <= 0 || pass < 1 || pass >= la.passes) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int N = (int) la.n_embd, HC = (int) la.hc, HD = (int) la.hc_dim, R = la.entry_rank;
    const LoopEntryPass& ep = la.entry_pass[(size_t) (pass - 1)];
    for (int t0 = 0; t0 < n; t0 += la.chunk) {
        const int m = std::min(la.chunk, n - t0);
        const size_t off = (size_t) t0 * HD;
        stream_norm_kernel<<<dim3(HC, m), THREADS, 0, cs>>>(state + off, la.entry_norm_s, la.ws_s, nullptr, N, HC);
        stream_norm_kernel<<<dim3(HC, m), THREADS, 0, cs>>>(anchor + off, la.entry_norm_a, la.ws_a, la.ws_rms, N, HC);
        proj_a_kernel<<<dim3(R, m), THREADS, 0, cs>>>(la.ws_s, HD, HD, la.ws_a, HD, HD, la.entry_a, la.tmp, R);
        entry_combine_kernel<<<dim3(blocks(HD), m), THREADS, 0, cs>>>(anchor + off, la.ws_s, la.ws_rms, la.tmp,
                                                                      la.entry_b, ep.tanh_gs, ep.gm, out + off, N, HC,
                                                                      R);
    }
}

void loop_mixer(float* x, const float* src, int pass, int core_step, int n, void* stream) {
    const LoopAdapter& la = g_loop;
    if (!la.on() || n <= 0 || pass < 1 || pass >= la.passes || !la.has_mixer(core_step)) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int N = (int) la.n_embd, HC = (int) la.hc, HD = (int) la.hc_dim, R = la.mixer_rank;
    const LoopAdapter::Mixer& mx = la.mixers[(size_t) core_step];
    const LoopMixerPass& mp = mx.pass[(size_t) (pass - 1)];
    for (int t0 = 0; t0 < n; t0 += la.chunk) {
        const int m = std::min(la.chunk, n - t0);
        const size_t off = (size_t) t0 * HD;
        stream_norm_kernel<<<dim3(HC, m), THREADS, 0, cs>>>(src + off, mx.norm, la.ws_s, nullptr, N, HC);
        proj_a_kernel<<<dim3(R, m), THREADS, 0, cs>>>(la.ws_s, HD, HD, nullptr, 0, 0, mx.a, la.tmp, R);
        mixer_combine_kernel<<<dim3(blocks(HD), m), THREADS, 0, cs>>>(x + off, la.tmp, mx.b, mp.g, mp.dk, HD, R);
    }
}

void loop_lora_add(const float* x, int64_t x_ld, float* y, int64_t y_ld, const LoopLora* lora, int n, bool side,
                   void* stream) {
    const LoopAdapter& la = g_loop;
    if (lora == nullptr || !lora->valid() || n <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = side ? la.tmp_side : la.tmp;
    for (int t0 = 0; t0 < n; t0 += la.chunk) {
        const int m = std::min(la.chunk, n - t0);
        proj_a_kernel<<<dim3(lora->rank, m), THREADS, 0, cs>>>(x + (size_t) t0 * x_ld, x_ld, lora->in, nullptr, 0, 0,
                                                               lora->a, tmp, lora->rank);
        proj_b_add_kernel<<<dim3(blocks(lora->out), m), THREADS, 0, cs>>>(tmp, lora->b, y + (size_t) t0 * y_ld, y_ld,
                                                                          lora->out, lora->rank);
    }
}

void loop_cd(const float* m, const float* ref, float* out, float omega, int n, void* stream) {
    const LoopAdapter& la = g_loop;
    if (!la.on() || n <= 0 || omega == 0.0f) return;
    cd_kernel<<<n, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(m, ref, out, omega, (int) la.hc_dim);
}

void loop_gdn_ab(const float* alpha, const float* beta, const float* dt, const float* ssm_a, float* gate,
                 float* beta_out, int hv, int n, void* stream) {
    if (n <= 0 || hv <= 0) return;
    gdn_ab_kernel<<<blocks((int64_t) n * hv), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate, beta_out, hv, n * hv);
}

namespace {
bool is_qsa(int64_t l, int64_t interval) {
    const int64_t I = std::max<int64_t>(interval, 1);
    return l % I == I - 1;
}
int64_t core_layers_of(int64_t lo, int64_t hi, int64_t interval, bool qsa) {
    const LoopAdapter& la = g_loop;
    if (!la.on()) return 0;
    int64_t n = 0;
    for (int64_t l = std::max<int64_t>(lo, la.core_start); l < std::min<int64_t>(hi, la.core_end); ++l)
        n += is_qsa(l, interval) == qsa ? 1 : 0;
    return n * (la.passes - 1);
}
}  // namespace

int64_t loop_extra_gdn_slots(int64_t lo, int64_t hi, int64_t qsa_interval) {
    return core_layers_of(lo, hi, qsa_interval, false);
}
int64_t loop_extra_qsa_slots(int64_t lo, int64_t hi, int64_t qsa_interval) {
    return core_layers_of(lo, hi, qsa_interval, true);
}

std::vector<LoopStep> loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t lo, int64_t hi) {
    const LoopAdapter& la = g_loop;
    lo = std::max<int64_t>(lo, 0);
    hi = (hi < 0 || hi > n_layers) ? n_layers : hi;
    std::vector<int64_t> gdn((size_t) n_layers, -1), qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) (is_qsa(l, qsa_interval) ? qsa[(size_t) l] = qi++ : gdn[(size_t) l] = gi++);
    std::vector<LoopStep> out;
    auto base = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.gdn_slot = gdn[(size_t) l];
        s.qsa_slot = qsa[(size_t) l];
        return s;
    };
    const bool loop = la.on() && lo <= la.core_start && hi >= la.core_end;
    if (!loop) {
        for (int64_t l = lo; l < hi; ++l) out.push_back(base(l));
        return out;
    }
    for (int64_t l = lo; l < la.core_end; ++l) {
        LoopStep s = base(l);
        s.save_anchor_after = l == la.core_start - 1;
        s.save_exit_after = l == la.core_end - 1;
        out.push_back(s);
    }
    int64_t next_g = gi, next_q = qi;
    for (int p = 1; p < la.passes; ++p) {
        for (int i = 0; i < la.core_len(); ++i) {
            const int64_t l = la.core_start + i;
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = i;
            (is_qsa(l, qsa_interval) ? s.qsa_slot = next_q++ : s.gdn_slot = next_g++);
            s.entry_before = i == 0;
            s.mixer_before = la.has_mixer(i);
            s.save_exit_after = i == la.core_len() - 1;
            s.cd_after = s.save_exit_after && p == la.passes - 1 && la.cd_omega != 0.0f;
            out.push_back(s);
        }
    }
    for (int64_t l = la.core_end; l < hi; ++l) out.push_back(base(l));
    for (size_t i = 0; i < out.size(); ++i) {
        LoopStep& s = out[i];
        const bool next_reads_r = i + 1 < out.size() && (out[i + 1].entry_before || out[i + 1].mixer_before);
        s.materialize_after = s.save_anchor_after || s.save_exit_after || next_reads_r;
    }
    return out;
}

}  // namespace basalt::kernels
