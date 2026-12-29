// src/models/qwen4exp/kernels/loop_ops.cu
// CUDA kernels and schedule/state management for Looped-Qwen4-35B-A3B.
// Compiled without --use_fast_math for exact FP32 parity.

#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float out = (tid < kWarps) ? smem[tid] : 0.0f;
    if (warp == 0) out = warp_sum(out);
    if (tid == 0) smem[0] = out;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float sigmoidf_(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void k_loop_hc_flush(float* __restrict__ R, const float* __restrict__ bo,
                                const float* __restrict__ inj, int64_t hc, int64_t N, int64_t T) {
    const int64_t th = (int64_t) blockIdx.x;
    if (th >= T * hc) return;
    const int64_t t = th / hc;
    const float gate = 2.0f * sigmoidf_(inj[th] / (float) hc);
    float* r_row = R + th * N;
    const float* bo_row = bo + t * N;
    for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
        r_row[d] += bo_row[d] * gate;
    }
}

template <bool OutBf16>
__global__ void k_loop_entry_prep(const float* __restrict__ anchor, const float* __restrict__ m_prev,
                                  const float* __restrict__ norm_a, const float* __restrict__ norm_s,
                                  void* __restrict__ cat_out, float* __restrict__ rms_a,
                                  float* __restrict__ rms_s, int64_t hc, int64_t N, int64_t T, float eps) {
    __shared__ float smem[kWarps];
    const int64_t th = (int64_t) blockIdx.x;
    if (th >= T * hc) return;
    const int64_t t = th / hc;
    const int64_t h = th % hc;
    const int64_t D = hc * N;

    const float* a_row = anchor + th * N;
    const float* s_row = m_prev + th * N;
    const float* na_w = norm_a + h * N;
    const float* ns_w = norm_s + h * N;

    float sum_a = 0.0f;
    float sum_s = 0.0f;
    for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
        const float va = a_row[d];
        const float vs = s_row[d];
        sum_a += va * va;
        sum_s += vs * vs;
    }
    const float ra = sqrtf(block_sum(sum_a, smem) / (float) N + eps);
    const float rs = sqrtf(block_sum(sum_s, smem) / (float) N + eps);
    if (threadIdx.x == 0) {
        rms_a[th] = ra;
        rms_s[th] = rs;
    }
    const float inv_ra = 1.0f / ra;
    const float inv_rs = 1.0f / rs;

    // Concatenate [ns, na] along the feature axis: ns at [t, 0..D), na at [t, D..2D).
    const int64_t base_ns = t * (2 * D) + h * N;
    const int64_t base_na = t * (2 * D) + D + h * N;
    if constexpr (OutBf16) {
        auto* dst = reinterpret_cast<uint16_t*>(cat_out);
        for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
            const float ns = (s_row[d] * inv_rs) * ns_w[d];
            const float na = (a_row[d] * inv_ra) * na_w[d];
            dst[base_ns + d] = bf16_from_f32(ns);
            dst[base_na + d] = bf16_from_f32(na);
        }
    } else {
        auto* dst = reinterpret_cast<float*>(cat_out);
        for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
            const float ns = (s_row[d] * inv_rs) * ns_w[d];
            const float na = (a_row[d] * inv_ra) * na_w[d];
            dst[base_ns + d] = ns;
            dst[base_na + d] = na;
        }
    }
}

__global__ void k_loop_entry_finish(const float* __restrict__ anchor, const float* __restrict__ m_prev,
                                    const float* __restrict__ norm_s, const float* __restrict__ rms_a,
                                    const float* __restrict__ rms_s, const float* __restrict__ delta,
                                    const float* __restrict__ gs_tanh, const float* __restrict__ gm_eff,
                                    float* __restrict__ R_out, int64_t hc, int64_t N, int64_t T,
                                    bool delta_rms_match, float eps) {
    __shared__ float smem[kWarps];
    const int64_t th = (int64_t) blockIdx.x;
    if (th >= T * hc) return;
    const int64_t h = th % hc;

    const float ra = rms_a[th];
    const float rs = rms_s[th];
    float d_scale = 1.0f;
    if (delta_rms_match) {
        const float* d_row = delta + th * N;
        float sum_d = 0.0f;
        for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
            const float vd = d_row[d];
            sum_d += vd * vd;
        }
        const float rd = sqrtf(block_sum(sum_d, smem) / (float) N + eps);
        d_scale = ra / rd;
    }

    const float* a_row = anchor + th * N;
    const float* s_row = m_prev + th * N;
    const float* d_row = delta + th * N;
    const float* ns_w = norm_s + h * N;
    const float* gs_w = gs_tanh + h * N;
    const float* gm_w = gm_eff + h * N;
    float* out_row = R_out + th * N;
    const float s_to_a = ra / rs;

    for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
        const float a = a_row[d];
        const float s_hat = (s_row[d] * s_to_a) * ns_w[d];
        const float de = d_row[d] * d_scale;
        out_row[d] = a + gs_w[d] * (s_hat - a) + gm_w[d] * de;
    }
}

template <bool OutBf16>
__global__ void k_loop_mixer_prep(const float* __restrict__ m_prev, const float* __restrict__ norm_w,
                                  void* __restrict__ u_out, int64_t hc, int64_t N, int64_t T, float eps) {
    __shared__ float smem[kWarps];
    const int64_t th = (int64_t) blockIdx.x;
    if (th >= T * hc) return;
    const int64_t h = th % hc;

    const float* s_row = m_prev + th * N;
    const float* w_row = norm_w + h * N;
    float sum_s = 0.0f;
    for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
        const float vs = s_row[d];
        sum_s += vs * vs;
    }
    const float inv_rs = 1.0f / sqrtf(block_sum(sum_s, smem) / (float) N + eps);

    if constexpr (OutBf16) {
        auto* dst = reinterpret_cast<uint16_t*>(u_out) + th * N;
        for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
            dst[d] = bf16_from_f32((s_row[d] * inv_rs) * w_row[d]);
        }
    } else {
        auto* dst = reinterpret_cast<float*>(u_out) + th * N;
        for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
            dst[d] = (s_row[d] * inv_rs) * w_row[d];
        }
    }
}

__global__ void k_loop_mixer_finish(const float* __restrict__ x, const float* __restrict__ delta,
                                    const float* __restrict__ one_plus_dkappa, const float* __restrict__ gamma,
                                    float* __restrict__ R_out, int64_t hc, int64_t N, int64_t T,
                                    bool delta_rms_match, float eps) {
    __shared__ float smem[kWarps];
    const int64_t th = (int64_t) blockIdx.x;
    if (th >= T * hc) return;
    const int64_t h = th % hc;

    const float* x_row = x + th * N;
    const float* d_row = delta + th * N;

    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sum_x = 0.0f;
        float sum_d = 0.0f;
        for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
            const float vx = x_row[d];
            const float vd = d_row[d];
            sum_x += vx * vx;
            sum_d += vd * vd;
        }
        const float rx = sqrtf(block_sum(sum_x, smem) / (float) N + eps);
        const float rd = sqrtf(block_sum(sum_d, smem) / (float) N + eps);
        d_scale = rx / rd;
    }

    const float* kp_w = one_plus_dkappa + h * N;
    const float* g_w = gamma + h * N;
    float* out_row = R_out + th * N;
    for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
        out_row[d] = kp_w[d] * x_row[d] + g_w[d] * (d_row[d] * d_scale);
    }
}

__global__ void k_loop_cd_hidden(const float* __restrict__ m_prev, const float* __restrict__ m_ref,
                                 float* __restrict__ R_out, int64_t hc, int64_t N, int64_t T, float omega,
                                 bool rms_match, float outlier_rms_thresh, float eps) {
    __shared__ float smem[kWarps];
    const int64_t th = (int64_t) blockIdx.x;
    if (th >= T * hc) return;

    const float* mf_row = m_prev + th * N;
    const float* rf_row = m_ref + th * N;
    float* out_row = R_out + th * N;

    float sum_m = 0.0f;
    for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = mf_row[d];
        sum_m += v * v;
    }
    const float rms = sqrtf(block_sum(sum_m, smem) / (float) N + eps);
    const float lim = outlier_rms_thresh * rms;
    const bool use_thresh = (outlier_rms_thresh > 0.0f);

    float scale = 1.0f;
    if (rms_match) {
        float cnt_l = 0.0f, ref_l = 0.0f, src_l = 0.0f;
        for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
            const float mf = mf_row[d];
            const bool keep = !use_thresh || (fabsf(mf) <= lim);
            if (keep) {
                const float h_cd = mf + omega * (mf - rf_row[d]);
                cnt_l += 1.0f;
                ref_l += mf * mf;
                src_l += h_cd * h_cd;
            }
        }
        const float cnt = block_sum(cnt_l, smem);
        const float ref_sum = block_sum(ref_l, smem);
        const float src_sum = block_sum(src_l, smem);
        if (cnt > 0.0f) {
            const float ref_ms = ref_sum / cnt;
            const float src_ms = src_sum / cnt;
            scale = sqrtf(ref_ms + eps) / sqrtf(src_ms + eps);
        }
    }

    for (int64_t d = threadIdx.x; d < N; d += blockDim.x) {
        const float mf = mf_row[d];
        const bool keep = !use_thresh || (fabsf(mf) <= lim);
        if (!keep) {
            out_row[d] = mf;
        } else {
            const float h_cd = mf + omega * (mf - rf_row[d]);
            out_row[d] = rms_match ? (h_cd * scale) : h_cd;
        }
    }
}

__global__ void k_loop_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t count) {
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) dst[idx] = bf16_from_f32(src[idx]);
}

void free_vec_f(std::vector<float*>& v) {
    for (float* p : v) if (p) cudaFree(p);
    v.clear();
}

void free_vec_u16(std::vector<uint16_t*>& v) {
    for (uint16_t* p : v) if (p) cudaFree(p);
    v.clear();
}

}  // namespace

LoopAdapter::~LoopAdapter() {
    reset();
}

void LoopAdapter::reset() {
    loaded_ = false;
    core_start_ = 0;
    core_end_ = 0;
    num_passes_ = 1;
    hc_ = 4;
    hidden_size_ = 2048;
    rank_ = 128;
    delta_rms_match_ = true;
    sushi_compat_ = false;
    loopcd_omega_ = 0.0f;
    loopcd_ref_penult_ = false;
    loopcd_outlier_thresh_ = 8.0f;
    digest_ = 0;
    n_gdn_virt_ = 0;
    n_qsa_virt_ = 0;
    mixer_layers_.clear();
    mixer_map_.clear();
    steps_.clear();

    if (d_entry_norm_a) { cudaFree(d_entry_norm_a); d_entry_norm_a = nullptr; }
    if (d_entry_norm_s) { cudaFree(d_entry_norm_s); d_entry_norm_s = nullptr; }
    if (d_entry_a) { cudaFree(d_entry_a); d_entry_a = nullptr; }
    if (d_entry_b) { cudaFree(d_entry_b); d_entry_b = nullptr; }
    free_vec_f(d_entry_gs_tanh);
    free_vec_f(d_entry_gm_eff);
    free_vec_f(d_mix_norm);
    free_vec_u16(d_mix_a);
    free_vec_u16(d_mix_b);
    for (auto& v : d_mix_gamma_eff) free_vec_f(v);
    d_mix_gamma_eff.clear();
    for (auto& v : d_mix_one_plus_dkappa_eff) free_vec_f(v);
    d_mix_one_plus_dkappa_eff.clear();
}

int LoopAdapter::mixer_index(int64_t phys_layer) const {
    if (phys_layer < 0 || phys_layer >= (int64_t) mixer_map_.size()) return -1;
    return mixer_map_[(size_t) phys_layer];
}

bool LoopAdapter::build_schedule(int64_t n_layers, int64_t qsa_interval, int64_t core_start, int64_t core_end,
                                 int num_passes, const std::vector<int64_t>& mixer_layers,
                                 std::vector<LoopStep>& out_steps, int64_t& out_gdn, int64_t& out_qsa,
                                 std::string& err) {
    if (n_layers <= 0 || qsa_interval <= 0 || core_start < 1 || core_end <= core_start || core_end >= n_layers ||
        num_passes < 2) {
        err = "loop: invalid geometry for virtual layer schedule";
        return false;
    }
    auto is_qsa = [&](int64_t l) { return (l + 1) % qsa_interval == 0; };
    auto is_mixer = [&](int64_t l) {
        return std::find(mixer_layers.begin(), mixer_layers.end(), l) != mixer_layers.end();
    };

    out_steps.clear();
    out_gdn = 0;
    out_qsa = 0;

    auto push = [&](int64_t l, int pass, bool final_pass) {
        LoopStep s;
        s.phys_layer = l;
        s.pass = pass;
        if (is_qsa(l)) s.qsa_slot = out_qsa++;
        else s.gdn_slot = out_gdn++;
        s.has_mixer = (pass >= 1) && is_mixer(l);
        s.is_prelude_end = (pass == 0) && (l == core_start - 1);
        s.is_core_start = (l == core_start);
        s.is_core_end = (l == core_end - 1);
        s.is_final_pass = final_pass;
        out_steps.push_back(s);
    };

    for (int64_t l = 0; l < core_start; ++l) push(l, 0, true);
    for (int p = 0; p < num_passes; ++p) {
        for (int64_t l = core_start; l < core_end; ++l) push(l, p, p == num_passes - 1);
    }
    for (int64_t l = core_end; l < n_layers; ++l) push(l, 0, true);
    return true;
}

LoopAdapter& loop_adapter() {
    static LoopAdapter inst;
    return inst;
}

void loop_hc_flush(float* R, const float* bo, const float* inj, int64_t hc, int64_t N, int64_t T, void* stream) {
    if (T <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    k_loop_hc_flush<<<(unsigned) (T * hc), kThreads, 0, cs>>>(R, bo, inj, hc, N, T);
}

void loop_entry_prep_f32(const float* anchor, const float* m_prev, const float* norm_a, const float* norm_s,
                         float* cat_f32, float* rms_a, float* rms_s, int64_t hc, int64_t N, int64_t T, float eps,
                         void* stream) {
    if (T <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    k_loop_entry_prep<false><<<(unsigned) (T * hc), kThreads, 0, cs>>>(
        anchor, m_prev, norm_a, norm_s, cat_f32, rms_a, rms_s, hc, N, T, eps);
}

void loop_entry_prep_bf16(const float* anchor, const float* m_prev, const float* norm_a, const float* norm_s,
                          uint16_t* cat_bf16, float* rms_a, float* rms_s, int64_t hc, int64_t N, int64_t T, float eps,
                          void* stream) {
    if (T <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    k_loop_entry_prep<true><<<(unsigned) (T * hc), kThreads, 0, cs>>>(
        anchor, m_prev, norm_a, norm_s, cat_bf16, rms_a, rms_s, hc, N, T, eps);
}

void loop_entry_finish(const float* anchor, const float* m_prev, const float* norm_s, const float* rms_a,
                       const float* rms_s, const float* delta, const float* gs_tanh, const float* gm_eff,
                       float* R_out, int64_t hc, int64_t N, int64_t T, bool delta_rms_match, float eps, void* stream) {
    if (T <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    k_loop_entry_finish<<<(unsigned) (T * hc), kThreads, 0, cs>>>(
        anchor, m_prev, norm_s, rms_a, rms_s, delta, gs_tanh, gm_eff, R_out, hc, N, T, delta_rms_match, eps);
}

void loop_mixer_prep_f32(const float* m_prev, const float* norm_w, float* u_f32, int64_t hc, int64_t N, int64_t T,
                         float eps, void* stream) {
    if (T <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    k_loop_mixer_prep<false><<<(unsigned) (T * hc), kThreads, 0, cs>>>(m_prev, norm_w, u_f32, hc, N, T, eps);
}

void loop_mixer_prep_bf16(const float* m_prev, const float* norm_w, uint16_t* u_bf16, int64_t hc, int64_t N, int64_t T,
                          float eps, void* stream) {
    if (T <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    k_loop_mixer_prep<true><<<(unsigned) (T * hc), kThreads, 0, cs>>>(m_prev, norm_w, u_bf16, hc, N, T, eps);
}

void loop_mixer_finish(const float* x, const float* delta, const float* one_plus_dkappa, const float* gamma,
                       float* R_out, int64_t hc, int64_t N, int64_t T, bool delta_rms_match, float eps, void* stream) {
    if (T <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    k_loop_mixer_finish<<<(unsigned) (T * hc), kThreads, 0, cs>>>(
        x, delta, one_plus_dkappa, gamma, R_out, hc, N, T, delta_rms_match, eps);
}

void loop_cd_hidden(const float* m_prev, const float* m_ref, float* R_out, int64_t hc, int64_t N, int64_t T,
                    float omega, bool rms_match, float outlier_rms_thresh, float eps, void* stream) {
    if (T <= 0 || omega == 0.0f) return;
    auto cs = static_cast<cudaStream_t>(stream);
    k_loop_cd_hidden<<<(unsigned) (T * hc), kThreads, 0, cs>>>(
        m_prev, m_ref, R_out, hc, N, T, omega, rms_match, outlier_rms_thresh, eps);
}

void loop_f32_to_bf16(const float* src, uint16_t* dst, int64_t count, void* stream) {
    if (count <= 0) return;
    auto cs = static_cast<cudaStream_t>(stream);
    const unsigned blocks = (unsigned) ((count + kThreads - 1) / kThreads);
    k_loop_f32_to_bf16<<<blocks, kThreads, 0, cs>>>(src, dst, count);
}

void loop_apply_workspace_entry_decode(const LoopAdapter& la, int pass, const float* anchor, const float* m_prev,
                                       float* R_out, float* cat_f32, float* mid_f32, float* delta_f32, float* rms_buf,
                                       int T, void* stream) {
    const int64_t hc = la.hc(), N = la.hidden_size(), D = hc * N, rank = la.rank();
    float* rms_a = rms_buf;
    float* rms_s = rms_buf + (size_t) T * hc;
    loop_entry_prep_f32(anchor, m_prev, la.d_entry_norm_a, la.d_entry_norm_s, cat_f32, rms_a, rms_s, hc, N, T, 1e-6f,
                        stream);
    bf16_gemv_fp32_mmvf_multi(cat_f32, 2 * D, la.d_entry_a, mid_f32, rank, 2 * D, rank, T, stream);
    bf16_gemv_fp32_mmvf_multi(mid_f32, rank, la.d_entry_b, delta_f32, D, rank, D, T, stream);
    loop_entry_finish(anchor, m_prev, la.d_entry_norm_s, rms_a, rms_s, delta_f32,
                      la.d_entry_gs_tanh[(size_t) pass], la.d_entry_gm_eff[(size_t) pass], R_out, hc, N, T,
                      la.delta_rms_match(), 1e-6f, stream);
}

void loop_apply_mixer_decode(const LoopAdapter& la, int pass, int mixer_idx, const float* x, const float* m_prev,
                             float* R_out, float* u_f32, float* mid_f32, float* delta_f32, int T, void* stream) {
    const int64_t hc = la.hc(), N = la.hidden_size(), D = hc * N, rank = la.rank();
    loop_mixer_prep_f32(m_prev, la.d_mix_norm[(size_t) mixer_idx], u_f32, hc, N, T, 1e-6f, stream);
    bf16_gemv_fp32_mmvf_multi(u_f32, D, la.d_mix_a[(size_t) mixer_idx], mid_f32, rank, D, rank, T, stream);
    bf16_gemv_fp32_mmvf_multi(mid_f32, rank, la.d_mix_b[(size_t) mixer_idx], delta_f32, D, rank, D, T, stream);
    loop_mixer_finish(x, delta_f32, la.d_mix_one_plus_dkappa_eff[(size_t) pass][(size_t) mixer_idx],
                      la.d_mix_gamma_eff[(size_t) pass][(size_t) mixer_idx], R_out, hc, N, T,
                      la.delta_rms_match(), 1e-6f, stream);
}

}  // namespace basalt::kernels
