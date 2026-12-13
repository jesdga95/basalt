// src/models/deepseek41/loop_adapter.cu - the loop adapter's device upload and CUDA kernels: the anchor-grounded
// HCWorkspaceEntry, ratio-preserving LoopCD-Hidden, and the LoRA deltas (standard and grouped `wo_a`), all FP32.
// The math mirrors the exported reference; every mean carries kLoopEntryEps.
#include "models/deepseek41/loop_adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace basalt::models::deepseek41 {
namespace {

constexpr int kBlock = 256;

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return __shfl_sync(0xffffffffu, v, 0);
}

// Block-wide sum of `v` (result valid in every thread).  `smem` holds at least blockDim.x/32 floats; it is safe to
// call this again with the same `smem` (the leading barrier makes the shared-memory reuse race-free).
__device__ __forceinline__ float block_sum(float v, float* smem) {
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum_f(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float tot = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.0f;
        tot = warp_sum_f(tot);
        if (threadIdx.x == 0) smem[0] = tot;
    }
    __syncthreads();
    return smem[0];
}

// ---- entry_apply -----------------------------------------------------------------------------------------------

// One block per (token, stream) row `idx = t * hc + h`: forms ns, na and s_hat over the width `D`.
// grid(T * hc), block(kBlock).  ns / na / s_hat / rms_a are the caller's scratch.  (The unbounded row count lives in
// gridDim.x; gridDim.y/z are capped at 65535, so T can never be placed there.)
__global__ void entry_pre_kernel(const float* __restrict__ anchor, const float* __restrict__ s,
                                 float* __restrict__ ns, float* __restrict__ na, float* __restrict__ s_hat,
                                 float* __restrict__ rms_a_out, int D, float eps) {
    const int idx = blockIdx.x;
    const size_t base = (size_t) idx * (size_t) D;
    const float* ar = anchor + base;
    const float* sr = s + base;
    float* nsr = ns + base;
    float* nar = na + base;
    float* shr = s_hat + base;
    __shared__ float smem[kBlock / 32];

    float sum_a = 0.0f, sum_s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float a = ar[i];
        const float x = sr[i];
        sum_a += a * a;
        sum_s += x * x;
    }
    const float tot_a = block_sum(sum_a, smem);
    const float tot_s = block_sum(sum_s, smem);   // block_sum re-syncs; smem reused
    const float mean_a = tot_a / (float) D;
    const float mean_s = tot_s / (float) D;
    const float rms_a = sqrtf(mean_a + eps);
    const float rms_s = sqrtf(mean_s + eps);

    float sum_ns = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float n = sr[i] / rms_s;
        nsr[i] = n;
        nar[i] = ar[i] / rms_a;
        sum_ns += n * n;
    }
    const float tot_ns = block_sum(sum_ns, smem);
    const float rms_ns = sqrtf(tot_ns / (float) D + eps);
    const float s_scale = rms_a / rms_ns;
    for (int i = threadIdx.x; i < D; i += blockDim.x) shr[i] = nsr[i] * s_scale;

    if (threadIdx.x == 0) rms_a_out[(size_t) idx] = rms_a;
}

// mid[idx, r] = sum_j ns[idx, j] * A[j, r] + na[idx, j] * A[D + j, r], for idx = t * hc + h.
// grid(T * hc, rank), block(kBlock).  A is [2D, rank] row-major.
__global__ void entry_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                    const float* __restrict__ A, float* __restrict__ mid, int D, int rank) {
    const int idx = blockIdx.x;
    const int r = blockIdx.y;
    const float* nsr = ns + (size_t) idx * (size_t) D;
    const float* nar = na + (size_t) idx * (size_t) D;
    const float* ar = A + (size_t) r;
    float sum = 0.0f;
    for (int j = threadIdx.x; j < D; j += blockDim.x) sum += nsr[j] * ar[(size_t) j * rank] + nar[j] * ar[(size_t) (D + j) * rank];
    __shared__ float smem[kBlock / 32];
    mid[(size_t) idx * (size_t) rank + (size_t) r] = block_sum(sum, smem);   // all threads write the same value
}

// out[idx, j] = anchor + tanh(gs[h, j]) * (s_hat - anchor) + gm[h, j] * sum_r mid[idx, r] * B[r, j].
// grid(T * hc, (D + kBlock - 1) / kBlock), block(kBlock).  B is [rank, D] row-major.
__global__ void entry_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ s_hat,
                                     const float* __restrict__ mid, const float* __restrict__ B,
                                     const float* __restrict__ gs, const float* __restrict__ gm,
                                     float* __restrict__ out, int hc, int D, int rank) {
    const int idx = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= D) return;
    const int h = idx % hc;
    const size_t row = (size_t) idx * (size_t) D + (size_t) j;
    const float av = anchor[row];
    const float* mr = mid + (size_t) idx * (size_t) rank;
    const float* br = B + (size_t) j;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += mr[r] * br[(size_t) r * D];
    out[row] = av + tanhf(gs[(size_t) h * D + j]) * (s_hat[row] - av) + gm[(size_t) h * D + j] * delta;
}

__global__ void copy_f32_kernel(const float* __restrict__ in, float* __restrict__ out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}

// ---- loop_cd ---------------------------------------------------------------------------------------------------

// pushed = final + omega * (final - ref); out = pushed * (rms(final) / rms(pushed)) per (token, stream) row.
// grid(T * hc), block(kBlock).  (The unbounded row count lives in gridDim.x.)
__global__ void loop_cd_kernel(const float* __restrict__ final_in, const float* __restrict__ ref,
                               float* __restrict__ out, float omega, int hc, int D, float eps) {
    const int idx = blockIdx.x;
    const size_t base = (size_t) idx * (size_t) D;
    const float* fr = final_in + base;
    const float* rr = ref + base;
    float* yr = out + base;
    __shared__ float smem[kBlock / 32];

    float sum_f = 0.0f, sum_p = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float f = fr[i];
        const float p = f + omega * (f - rr[i]);
        sum_f += f * f;
        sum_p += p * p;
    }
    const float tot_f = block_sum(sum_f, smem);
    const float tot_p = block_sum(sum_p, smem);
    const float rms_f = sqrtf(tot_f / (float) D + eps);
    const float rms_p = sqrtf(tot_p / (float) D + eps);
    const float scale = rms_f / rms_p;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float f = fr[i];
        yr[i] = (f + omega * (f - rr[i])) * scale;
    }
}

// ---- lora_add --------------------------------------------------------------------------------------------------

// mid[t, r] = sum_in x[t, in] * A[in, r].  grid(T, rank), block(kBlock).  A is [in_dim, rank] row-major.
__global__ void lora_proj_a_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ A,
                                   float* __restrict__ mid, int in_dim, int rank) {
    const int t = blockIdx.x;
    const int r = blockIdx.y;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = A + (size_t) r;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < in_dim; i += blockDim.x) sum += xr[i] * ar[(size_t) i * rank];
    __shared__ float smem[kBlock / 32];
    mid[(size_t) t * (size_t) rank + (size_t) r] = block_sum(sum, smem);   // all threads write the same value
}

// y[t, o] += sum_r mid[t, r] * B_eff[r, o].  grid(T, (out_dim + kBlock - 1)/kBlock), block(kBlock).  B_eff [rank, out_dim].
__global__ void lora_proj_b_kernel(const float* __restrict__ mid, const float* __restrict__ B_eff,
                                   float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int t = blockIdx.x;
    const int o = blockIdx.y * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;
    const float* mr = mid + (size_t) t * (size_t) rank;
    const float* br = B_eff + (size_t) o;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += mr[r] * br[(size_t) r * out_dim];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

// Tiled prefill LoRA kernels (T >= 32): share A and B_eff loads across 32 tokens per block to avoid 32x redundant reads.
__global__ void lora_proj_a_tiled_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ A,
                                         float* __restrict__ mid, int T, int in_dim, int rank) {
    constexpr int kTileK = 16;
    __shared__ float sx[32][kTileK + 1];
    __shared__ float sa[kTileK][17];
    const int tx = threadIdx.x, ty = threadIdx.y;   // 16x16 threads
    const int t0 = blockIdx.x * 32 + ty;
    const int t1 = t0 + 16;
    const int r = blockIdx.y * 16 + tx;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int k0 = 0; k0 < in_dim; k0 += kTileK) {
        const int kx = k0 + tx;
        const int ky = k0 + ty;
        sx[ty][tx] = (t0 < T && kx < in_dim) ? x[(size_t) t0 * (size_t) x_ld + (size_t) kx] : 0.0f;
        sx[ty + 16][tx] = (t1 < T && kx < in_dim) ? x[(size_t) t1 * (size_t) x_ld + (size_t) kx] : 0.0f;
        sa[ty][tx] = (ky < in_dim && r < rank) ? A[(size_t) ky * (size_t) rank + (size_t) r] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kTileK; ++k) {
            const float av = sa[k][tx];
            acc0 += sx[ty][k] * av;
            acc1 += sx[ty + 16][k] * av;
        }
        __syncthreads();
    }
    if (r < rank) {
        if (t0 < T) mid[(size_t) t0 * (size_t) rank + (size_t) r] = acc0;
        if (t1 < T) mid[(size_t) t1 * (size_t) rank + (size_t) r] = acc1;
    }
}

__global__ void lora_proj_b_tiled_kernel(const float* __restrict__ mid, const float* __restrict__ B_eff,
                                         float* __restrict__ y, int y_ld, int T, int out_dim, int rank) {
    constexpr int kTileR = 16;
    __shared__ float sm[32][kTileR + 1];
    __shared__ float sb[kTileR][33];
    const int tx = threadIdx.x, ty = threadIdx.y;   // 16x16 threads -> 32x32 output tile
    const int t0 = blockIdx.x * 32 + ty;
    const int t1 = t0 + 16;
    const int o0 = blockIdx.y * 32 + tx;
    const int o1 = o0 + 16;
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    for (int r0 = 0; r0 < rank; r0 += kTileR) {
        const int rx = r0 + tx;
        const int ry = r0 + ty;
        sm[ty][tx] = (t0 < T && rx < rank) ? mid[(size_t) t0 * (size_t) rank + (size_t) rx] : 0.0f;
        sm[ty + 16][tx] = (t1 < T && rx < rank) ? mid[(size_t) t1 * (size_t) rank + (size_t) rx] : 0.0f;
        sb[ty][tx] = (ry < rank && o0 < out_dim) ? B_eff[(size_t) ry * (size_t) out_dim + (size_t) o0] : 0.0f;
        sb[ty][tx + 16] = (ry < rank && o1 < out_dim) ? B_eff[(size_t) ry * (size_t) out_dim + (size_t) o1] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int r = 0; r < kTileR; ++r) {
            const float m0 = sm[ty][r], m1 = sm[ty + 16][r];
            const float b0 = sb[r][tx], b1 = sb[r][tx + 16];
            a00 += m0 * b0;
            a01 += m0 * b1;
            a10 += m1 * b0;
            a11 += m1 * b1;
        }
        __syncthreads();
    }
    if (t0 < T) {
        if (o0 < out_dim) y[(size_t) t0 * (size_t) y_ld + (size_t) o0] += a00;
        if (o1 < out_dim) y[(size_t) t0 * (size_t) y_ld + (size_t) o1] += a01;
    }
    if (t1 < T) {
        if (o0 < out_dim) y[(size_t) t1 * (size_t) y_ld + (size_t) o0] += a10;
        if (o1 < out_dim) y[(size_t) t1 * (size_t) y_ld + (size_t) o1] += a11;
    }
}

// ---- grouped wo_a ----------------------------------------------------------------------------------------------

// mid[t, g, r] = sum_i attn[t, g, i] * A[g, i, r].  grid(T, G * rank), block(kBlock).  A [G, group_in, rank].
__global__ void wo_a_proj_a_kernel(const float* __restrict__ attn, const float* __restrict__ A,
                                   float* __restrict__ mid, int G, int group_in, int rank) {
    const int t = blockIdx.x;
    const int rg = blockIdx.y;
    const int g = rg / rank;
    const int r = rg % rank;
    const float* xr = attn + ((size_t) t * (size_t) G + (size_t) g) * (size_t) group_in;
    const float* ar = A + ((size_t) g * (size_t) group_in) * (size_t) rank + (size_t) r;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < group_in; i += blockDim.x) sum += xr[i] * ar[(size_t) i * rank];
    __shared__ float smem[kBlock / 32];
    mid[((size_t) t * (size_t) G + (size_t) g) * (size_t) rank + (size_t) r] = block_sum(sum, smem);   // same value
}

// oa[t, g, o] += sum_r mid[t, g, r] * B_eff[g, r, o].  grid(T, G, (group_out + kBlock - 1)/kBlock), block(kBlock).
__global__ void wo_a_proj_b_kernel(const float* __restrict__ mid, const float* __restrict__ B_eff,
                                   float* __restrict__ oa, int G, int group_out, int rank) {
    const int t = blockIdx.x;
    const int g = blockIdx.y;
    const int o = blockIdx.z * blockDim.x + threadIdx.x;
    if (o >= group_out) return;
    const float* mr = mid + ((size_t) t * (size_t) G + (size_t) g) * (size_t) rank;
    const float* br = B_eff + ((size_t) g * (size_t) rank) * (size_t) group_out + (size_t) o;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += mr[r] * br[(size_t) r * group_out];
    oa[((size_t) t * (size_t) G + (size_t) g) * (size_t) group_out + (size_t) o] += acc;
}

cudaStream_t resolve_stream(void* stream) { return stream == nullptr ? (cudaStream_t) 0 : (cudaStream_t) stream; }

float* scratch_or_null(size_t floats, float* provided, std::vector<void*>& tmp, cudaStream_t st) {
    if (provided != nullptr) return provided;
    void* p = nullptr;
    if (cudaMallocAsync(&p, floats * sizeof(float), st) != cudaSuccess) return nullptr;
    tmp.push_back(p);
    return (float*) p;
}

}  // namespace

// ---- device bundle ---------------------------------------------------------------------------------------------

void* DsLoopAdapter::dev_alloc(size_t bytes, std::string& err) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        err = "loop_adapter: cudaMalloc failed (" + std::to_string(bytes >> 20) + " MiB): " + cudaGetErrorString(e);
        return nullptr;
    }
    dev_allocs_.push_back(p);
    weight_bytes_ += bytes;
    return p;
}

DsLoopAdapter::~DsLoopAdapter() { free(); }

void DsLoopAdapter::free() {
    int prev = -1;
    if (!dev_allocs_.empty()) {
        cudaGetDevice(&prev);   // restore the caller's device afterwards, like the sibling's reset() does
        if (device_ >= 0) cudaSetDevice(device_);
        for (void* p : dev_allocs_) cudaFree(p);
    }
    dev_allocs_.clear();
    entries_.clear();
    loras_.clear();
    weight_bytes_ = 0;
    loaded_ = false;
    device_ = -1;
    if (prev >= 0) cudaSetDevice(prev);
}

namespace {

// Uploads a host FP32 vector to a fresh device allocation.  Named `upload_vec` (not `upload`) so it does not collide
// with the member `DsLoopAdapter::upload`, which the call sites below would otherwise resolve to instead.
float* upload_vec(DsLoopAdapter& ad, const std::vector<float>& v, std::string& err) {
    if (v.empty()) return nullptr;
    float* p = (float*) ad.dev_alloc(v.size() * sizeof(float), err);
    if (!p) return nullptr;
    if (cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "loop_adapter: cudaMemcpy failed";
        return nullptr;
    }
    return p;
}

// Uploads `b` scaled by `scale` into b_eff.
float* upload_scaled(DsLoopAdapter& ad, const std::vector<float>& b, float scale, std::string& err) {
    std::vector<float> s = b;
    for (float& x : s) x *= scale;
    return upload_vec(ad, s, err);
}

bool upload_pair(DsLoopAdapter& ad, const DsLoRAPairHost& src, float scale, DsLoRAPair& dst, std::string& err) {
    if (!src.present) return true;
    dst.a = upload_vec(ad, src.a, err);
    if (!dst.a) return false;
    dst.b_eff = upload_scaled(ad, src.b, scale, err);
    if (!dst.b_eff) return false;
    dst.in_dim = src.in_dim;
    dst.out_dim = src.out_dim;
    dst.rank = src.rank;
    return true;
}

bool upload_group(DsLoopAdapter& ad, const DsGroupLoRAHost& src, float scale, DsGroupLoRA& dst, std::string& err) {
    if (!src.present) return true;
    dst.a = upload_vec(ad, src.a, err);
    if (!dst.a) return false;
    dst.b_eff = upload_scaled(ad, src.b, scale, err);
    if (!dst.b_eff) return false;
    dst.n_groups = src.n_groups;
    dst.group_in = src.group_in;
    dst.group_out = src.group_out;
    dst.rank = src.rank;
    return true;
}

bool upload_layer_lora(DsLoopAdapter& ad, const DsLayerLoRAHost& src, float scale, DsLayerLoRA& dst,
                       std::string& err) {
    return upload_pair(ad, src.wq_a, scale, dst.wq_a, err) && upload_pair(ad, src.wq_b, scale, dst.wq_b, err) &&
           upload_pair(ad, src.wkv, scale, dst.wkv, err) && upload_pair(ad, src.wo_b, scale, dst.wo_b, err) &&
           upload_group(ad, src.wo_a, scale, dst.wo_a, err) && upload_pair(ad, src.sh_w1, scale, dst.sh_w1, err) &&
           upload_pair(ad, src.sh_w3, scale, dst.sh_w3, err) && upload_pair(ad, src.sh_w2, scale, dst.sh_w2, err);
}

}  // namespace

uint64_t ds41_loop_host_weight_bytes(const DsLoopBundleHost& h) {
    uint64_t bytes = 0;
    for (const auto& [q, he] : h.entries) {
        (void) q;
        if (he.is_zero) continue;
        bytes += (he.gs.size() + he.gm.size() + he.a.size() + he.b.size()) * sizeof(float);
    }
    auto add_pair = [&](const DsLoRAPairHost& p) {
        if (p.present) bytes += (p.a.size() + p.b.size()) * sizeof(float);
    };
    auto add_layer = [&](const DsLayerLoRAHost& l) {
        add_pair(l.wq_a); add_pair(l.wq_b); add_pair(l.wkv); add_pair(l.wo_b);
        if (l.wo_a.present) bytes += (l.wo_a.a.size() + l.wo_a.b.size()) * sizeof(float);
        add_pair(l.sh_w1); add_pair(l.sh_w3); add_pair(l.sh_w2);
    };
    for (const auto& [L, hl] : h.core_lora) { (void) L; add_layer(hl); }
    for (const auto& [L, hl] : h.coda_lora) { (void) L; add_layer(hl); }
    return bytes;
}

bool DsLoopAdapter::load(const std::string& dir, int expected_n_layers, std::string& summary, std::string& err) {
    DsLoopBundleHost h;
    if (!ds41_loop_parse_host(dir, expected_n_layers, h, err)) return false;
    DsLoopRuntimeCfg cfg;
    return upload(h, h.passes, cfg, expected_n_layers, summary, err);
}

bool DsLoopAdapter::upload(const DsLoopBundleHost& h, int run_passes, const DsLoopRuntimeCfg& cfg, int expected_n_layers,
                           std::string& summary, std::string& err) {
    free();
    bool committed = false;
    struct Cleanup {
        DsLoopAdapter* self;
        bool* ok;
        ~Cleanup() { if (!*ok) self->free(); }
    } cleanup{this, &committed};
    core_start_ = h.core_start;
    core_end_ = h.core_end;
    trained_passes_ = h.passes;
    run_passes_ = run_passes > 0 ? run_passes : 2;
    if (run_passes_ < 1 || run_passes_ > trained_passes_) {
        err = "loop_adapter: requested passes " + std::to_string(run_passes_) +
              " exceeds trained passes " + std::to_string(trained_passes_);
        return false;
    }
    cd_omega_ = cfg.cd_omega;
    cd_decay_start_ = cfg.cd_decay_start;
    cd_decay_end_ = cfg.cd_decay_end;
    cd_min_omega_ = cfg.cd_min_omega;
    cd_answer_omega_ = cfg.cd_answer_omega;
    think_end_id_ = cfg.think_end_id;
    hidden_ = h.hidden;
    hc_mult_ = h.hc_mult;
    entry_rank_ = h.entry_rank;
    lora_rank_ = h.lora_rank;
    lora_scale_ = h.lora_scale * cfg.lora_scale_mult;
    control_ = h.control;
    if (cudaGetDevice(&device_) != cudaSuccess) device_ = 0;

    // The layer vector covers [0, n_layers): expected, else the highest layer id present.
    int nlayers = expected_n_layers;
    if (nlayers <= 0) {
        nlayers = core_end_;
        for (const auto& [L, _] : h.core_lora) nlayers = std::max(nlayers, L + 1);
        for (const auto& [L, _] : h.coda_lora) nlayers = std::max(nlayers, L + 1);
    }
    loras_.resize((size_t) nlayers);
    entries_.resize((size_t) trained_passes_);

    for (const auto& [q, he] : h.entries) {
        if (q < 0 || q >= trained_passes_) {
            err = "loop_adapter: entry pass index " + std::to_string(q) + " out of range";
            return false;
        }
        DsEntryWeights& e = entries_[(size_t) q];
        e.rank = he.rank;
        e.hidden = hidden_;
        e.hc = hc_mult_;
        e.is_zero = he.is_zero;
        if (he.is_zero) {   // a zero entry copies the anchor; no weights are read, none are uploaded
            e.gs = nullptr;
            continue;
        }
        e.gs = upload_vec(*this, he.gs, err);
        if (!e.gs) return false;
        e.gm = upload_vec(*this, he.gm, err);
        if (!e.gm) return false;
        e.a = upload_vec(*this, he.a, err);
        if (!e.a) return false;
        e.b = upload_vec(*this, he.b, err);
        if (!e.b) return false;
    }

    for (const auto& [L, hl] : h.core_lora) {
        if (L < 0 || L >= nlayers) { err = "loop_adapter: core layer " + std::to_string(L) + " out of range"; return false; }
        if (!upload_layer_lora(*this, hl, lora_scale_, loras_[(size_t) L], err)) return false;
    }
    for (const auto& [L, hl] : h.coda_lora) {
        if (L < 0 || L >= nlayers) { err = "loop_adapter: coda layer " + std::to_string(L) + " out of range"; return false; }
        if (!upload_layer_lora(*this, hl, lora_scale_, loras_[(size_t) L], err)) return false;
    }

    loaded_ = true;
    committed = true;
    char buf[384];
    std::string sched;
    if (cd_active()) {
        if (cd_decay_end_ > cd_decay_start_)
            sched += " decay=" + std::to_string(cd_decay_start_) + ".." + std::to_string(cd_decay_end_) +
                     "->" + std::to_string(cd_min_omega_);
        if (std::isfinite(cd_answer_omega_))
            sched += " ans_omega=" + std::to_string(cd_answer_omega_) + " (think_end_id=" + std::to_string(think_end_id_) + ")";
    }
    std::snprintf(buf, sizeof buf, "T=%d (trained=%d) core=[%d,%d) hidden=%d hc=%d entries=%d core_lora=%zu coda_lora=%zu scale=%.3f cd_omega=%.3f%s weight=%llu MiB",
                  run_passes_, trained_passes_, core_start_, core_end_, hidden_, hc_mult_, (int) entries_.size() - 1,
                  h.core_lora.size(), h.coda_lora.size(), (double) lora_scale_, (double) cd_omega_, sched.c_str(),
                  (unsigned long long) (weight_bytes_ >> 20));
    summary = buf;
    return true;
}

// ---- kernels ---------------------------------------------------------------------------------------------------

// A launch that leaves an error (e.g. an over-large grid) is caught here rather than surfacing later as a data race
// against scratch.  Clears the per-thread error so it does not leak to the caller.
bool launch_failed() {
    const cudaError_t e = cudaGetLastError();
    return e != cudaSuccess;
}

bool ds41_entry_apply(const float* anchor, const float* s, const float* gs, const float* gm, const float* a,
                      const float* b, int rank, bool is_zero, int T, int hc, int hidden, float* out, float* scratch,
                      void* stream) {
    const cudaStream_t st = resolve_stream(stream);
    const size_t n = (size_t) T * hc * hidden;
    if (is_zero) {
        copy_f32_kernel<<<(unsigned) ((n + kBlock - 1) / kBlock), kBlock, 0, st>>>(anchor, out, n);
        return !launch_failed();
    }
    std::vector<void*> tmp;
    const size_t rows = (size_t) T * hc;
    const size_t need = 3 * n + rows + rows * (size_t) rank;
    float* sc = scratch_or_null(need, scratch, tmp, st);
    if (sc == nullptr) return false;   // OOM: nothing launched, `out` untouched
    float* ns = sc;
    float* na = sc + n;
    float* s_hat = sc + 2 * n;
    float* rms_a = sc + 3 * n;   // written by the pre kernel; s_hat already carries the scale, combine ignores it
    float* mid = rms_a + rows;
    (void) rms_a;
    entry_pre_kernel<<<(unsigned) rows, kBlock, 0, st>>>(anchor, s, ns, na, s_hat, rms_a, hidden, kLoopEntryEps);
    const dim3 pa((unsigned) rows, rank);
    entry_proj_a_kernel<<<pa, kBlock, 0, st>>>(ns, na, a, mid, hidden, rank);
    const dim3 cb((unsigned) rows, (hidden + kBlock - 1) / kBlock);
    entry_combine_kernel<<<cb, kBlock, 0, st>>>(anchor, s_hat, mid, b, gs, gm, out, hc, hidden, rank);
    for (void* p : tmp) cudaFreeAsync(p, st);
    return !launch_failed();
}

bool ds41_loop_cd(const float* final_in, const float* ref, float omega, int T, int hc, int hidden, float* out,
                  void* stream) {
    const cudaStream_t st = resolve_stream(stream);
    const size_t rows = (size_t) T * hc;
    if (omega == 0.0f) {
        const size_t n = rows * (size_t) hidden;
        copy_f32_kernel<<<(unsigned) ((n + kBlock - 1) / kBlock), kBlock, 0, st>>>(final_in, out, n);
        return !launch_failed();
    }
    loop_cd_kernel<<<(unsigned) rows, kBlock, 0, st>>>(final_in, ref, out, omega, hc, hidden, kLoopEntryEps);
    return !launch_failed();
}

bool ds41_lora_add(const float* x, int x_ld, float* y, int y_ld, const float* a, const float* b_eff, int in_dim,
                   int out_dim, int rank, int T, float* scratch, void* stream) {
    const cudaStream_t st = resolve_stream(stream);
    std::vector<void*> tmp;
    float* mid = scratch_or_null((size_t) T * rank, scratch, tmp, st);
    if (mid == nullptr) return false;
    if (T >= 32) {
        const dim3 blk(16, 16);
        const dim3 pa((unsigned) ((T + 31) / 32), (unsigned) ((rank + 15) / 16));
        lora_proj_a_tiled_kernel<<<pa, blk, 0, st>>>(x, x_ld, a, mid, T, in_dim, rank);
        const dim3 pb((unsigned) ((T + 31) / 32), (unsigned) ((out_dim + 31) / 32));
        lora_proj_b_tiled_kernel<<<pb, blk, 0, st>>>(mid, b_eff, y, y_ld, T, out_dim, rank);
    } else {
        const dim3 pa(T, rank);
        lora_proj_a_kernel<<<pa, kBlock, 0, st>>>(x, x_ld, a, mid, in_dim, rank);
        const dim3 pb(T, (out_dim + kBlock - 1) / kBlock);
        lora_proj_b_kernel<<<pb, kBlock, 0, st>>>(mid, b_eff, y, y_ld, out_dim, rank);
    }
    for (void* p : tmp) cudaFreeAsync(p, st);
    return !launch_failed();
}

bool ds41_grouped_wo_a_lora_add(const float* attn, float* oa, const float* a, const float* b_eff, int n_groups,
                                int group_in, int group_out, int rank, int T, float* scratch, void* stream) {
    const cudaStream_t st = resolve_stream(stream);
    std::vector<void*> tmp;
    float* mid = scratch_or_null((size_t) T * n_groups * rank, scratch, tmp, st);
    if (mid == nullptr) return false;
    const dim3 pa(T, n_groups * rank);
    wo_a_proj_a_kernel<<<pa, kBlock, 0, st>>>(attn, a, mid, n_groups, group_in, rank);
    const dim3 pb(T, n_groups, (group_out + kBlock - 1) / kBlock);
    wo_a_proj_b_kernel<<<pb, kBlock, 0, st>>>(mid, b_eff, oa, n_groups, group_out, rank);
    for (void* p : tmp) cudaFreeAsync(p, st);
    return !launch_failed();
}

}  // namespace basalt::models::deepseek41
