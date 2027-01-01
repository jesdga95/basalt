// src/models/deepseek41/dspark_kernels.cu - device kernels of the DSpark drafter (see dspark_kernels.hpp).
#include "models/deepseek41/dspark_kernels.hpp"

#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_fm.cuh"
#include "basalt/throw.hpp"
#include "../../kernels/cuda/philox.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>


namespace basalt::models::deepseek41 {
namespace {
#include "dspark_kernels_ffn.cuh"

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__global__ void k_markov_gather(const uint16_t* __restrict__ w1, const int32_t* __restrict__ tok,
                                float* __restrict__ out) {
    out[threadIdx.x] = bf16f(w1[(size_t) tok[0] * kMarkovRank + threadIdx.x]);
}

__global__ void k_markov_gather_batch(const uint16_t* __restrict__ w1, const int32_t* __restrict__ dtok_batch,
                                      int tok_stride, int step_i, float* __restrict__ out) {
    const int s = blockIdx.x;
    const int32_t tok = dtok_batch[(size_t) s * tok_stride + step_i];
    out[(size_t) s * kMarkovRank + threadIdx.x] = bf16f(w1[(size_t) tok * kMarkovRank + threadIdx.x]);
}

// One warp per vocab row; a lane takes 8 consecutive ranks (one 16-byte load).
__global__ void k_markov_bias(const uint16_t* __restrict__ w2, const float* __restrict__ w1p,
                              const float* __restrict__ logits, int n_vocab, float* __restrict__ col) {
    __shared__ float p[kMarkovRank];
    for (int i = threadIdx.x; i < kMarkovRank; i += blockDim.x) p[i] = w1p[i];
    __syncthreads();
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= n_vocab) return;
    const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) warp * kMarkovRank + lane * 8);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        s += __uint_as_float(words[j] << 16) * p[lane * 8 + 2 * j];
        s += __uint_as_float(words[j] & 0xffff0000u) * p[lane * 8 + 2 * j + 1];
    }
    s = warp_sum(s);
    if (lane == 0) col[warp] = logits[warp] + s;
}

// One warp per vocab row; shares a single load of `w2[warp]` across `n_slots <= kDsparkMaxBatchSlots` slots.
__global__ void k_markov_bias_batch(const uint16_t* __restrict__ w2, const float* __restrict__ w1p_batch,
                                    const float* __restrict__ logits, int n_vocab, int n_slots, int slot_logit_rows,
                                    int step_i, float* __restrict__ col_batch) {
    __shared__ float p[kDsparkMaxBatchSlots][kMarkovRank];
    const int total = n_slots * kMarkovRank;
    for (int i = threadIdx.x; i < total; i += blockDim.x) p[i / kMarkovRank][i % kMarkovRank] = w1p_batch[i];
    __syncthreads();
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (warp >= n_vocab) return;
    const uint4 q = *reinterpret_cast<const uint4*>(w2 + (size_t) warp * kMarkovRank + lane * 8);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    float wv[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        wv[2 * j] = __uint_as_float(words[j] << 16);
        wv[2 * j + 1] = __uint_as_float(words[j] & 0xffff0000u);
    }
    const float* log_p = logits + ((size_t) step_i * n_vocab + warp);
    const size_t log_stride = (size_t) slot_logit_rows * n_vocab;
    float* col_p = col_batch + warp;
#pragma unroll 1
    for (int s = 0; s < n_slots; ++s) {
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc += wv[2 * j] * p[s][lane * 8 + 2 * j];
            acc += wv[2 * j + 1] * p[s][lane * 8 + 2 * j + 1];
        }
        acc = warp_sum(acc);
        if (lane == 0) *col_p = *log_p + acc;
        log_p += log_stride;
        col_p += (size_t) n_vocab;
    }
}

__global__ void k_conf(const float* __restrict__ w, const float* __restrict__ h, const float* __restrict__ w1p,
                       int n_hidden, float* __restrict__ out) {
    __shared__ float red[32];
    float s = 0.f;
    for (int i = threadIdx.x; i < n_hidden; i += blockDim.x) s += w[i] * h[i];
    for (int i = threadIdx.x; i < kMarkovRank; i += blockDim.x) s += w[n_hidden + i] * w1p[i];
    s = block_sum(s, red);
    if (threadIdx.x == 0) *out = 1.f / (1.f + expf(-s));
}

__global__ void k_conf_batch(const float* __restrict__ w, const float* __restrict__ hcout, int h_rows_per_slot,
                             int step_i, const float* __restrict__ w1p_batch, int n_hidden, int conf_stride,
                             float* __restrict__ dconf_batch) {
    __shared__ float red[32];
    const int s = blockIdx.x;
    const float* h = hcout + ((size_t) s * h_rows_per_slot + step_i) * n_hidden;
    const float* w1p = w1p_batch + (size_t) s * kMarkovRank;
    float sum = 0.f;
    for (int i = threadIdx.x; i < n_hidden; i += blockDim.x) sum += w[i] * h[i];
    for (int i = threadIdx.x; i < kMarkovRank; i += blockDim.x) sum += w[n_hidden + i] * w1p[i];
    sum = block_sum(sum, red);
    if (threadIdx.x == 0) dconf_batch[(size_t) s * conf_stride + step_i] = 1.f / (1.f + expf(-sum));
}

constexpr int kBatchArgmaxBlocks = 128;

struct BatchArgmaxWs {
    float val[kBatchArgmaxBlocks];
    int32_t idx[kBatchArgmaxBlocks];
    unsigned done;
};

__device__ __forceinline__ bool argmax_better(float v, int i, float bv, int bi) {
    return v > bv || (v == bv && i < bi);
}

__global__ void k_argmax_batch(const float* __restrict__ col_batch, int n_vocab, int32_t* __restrict__ dtok_batch,
                               int tok_stride, int dst_offset, BatchArgmaxWs* __restrict__ ws_all) {
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    __shared__ bool last;
    const int s = blockIdx.y;
    const float* x = col_batch + (size_t) s * n_vocab;
    BatchArgmaxWs* ws = ws_all + s;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_vocab; i += gridDim.x * blockDim.x) {
        const float v = x[i];
        if (argmax_better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x < 32) {
        const int nw = (int) (blockDim.x >> 5);
        bv = (int) threadIdx.x < nw ? sv[threadIdx.x] : -INFINITY;
        bi = (int) threadIdx.x < nw ? si[threadIdx.x] : 0x7fffffff;
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, o);
            const int oi = __shfl_down_sync(0xffffffffu, bi, o);
            if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (threadIdx.x == 0) {
            ws->val[blockIdx.x] = bv;
            ws->idx[blockIdx.x] = bi;
            __threadfence();
            last = atomicInc(&ws->done, gridDim.x - 1) == gridDim.x - 1;
        }
    }
    __syncthreads();
    if (!last || threadIdx.x >= 32) return;
    __threadfence();
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int b = threadIdx.x; b < (int) gridDim.x; b += 32) {
        const float v = *(volatile float*) &ws->val[b];
        const int i = *(volatile int32_t*) &ws->idx[b];
        if (argmax_better(v, i, bv, bi)) bv = v, bi = i;
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, o);
        const int oi = __shfl_down_sync(0xffffffffu, bi, o);
        if (argmax_better(ov, oi, bv, bi)) bv = ov, bi = oi;
    }
    if (threadIdx.x == 0) dtok_batch[(size_t) s * tok_stride + dst_offset] = bi;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) basalt::throw_runtime("%s: %s", what, cudaGetErrorString(e));
}

}  // namespace

void dspark_moe_gate_up(const void* gate_w, const void* up_w, int n_in, int n_ff, const void* x_q8_1, const int32_t* ids,
                        int n_tokens, int k, float clamp, const int32_t* live_rows, void* h_q8_1, void* stream,
                        int live_stride) {
    const size_t smem = (size_t) (n_in / kMxfp4BlockElems) * sizeof(XBlock);
    if (n_in % kMxfp4BlockElems || n_in > 6144 || n_ff % (kGateUpRowGroups * (kRowsPerBlock / 2)))
        basalt::throw_invalid("dspark_moe_gate_up: shape");
    const dim3 grid(n_ff / (kGateUpRowGroups * (kRowsPerBlock / 2)), n_tokens * k);
    const int iters = (n_in / kMxfp4BlockElems + 31) / 32;
    auto kern = iters <= 3 ? k_gate_up<3> : iters <= 5 ? k_gate_up<5> : k_gate_up<6>;
    kern<<<grid, 256, smem, (cudaStream_t) stream>>>((const unsigned char*) gate_w, (const unsigned char*) up_w, n_in,
                                                    n_ff, (const Q81*) x_q8_1, ids, k, clamp, live_rows, live_stride,
                                                    static_cast<kernels::Q81Fm*>(h_q8_1));
    check("dspark_moe_gate_up");
}

void dspark_moe_down(const void* down_w, int n_ff, int n_out, const void* h_q8_1, const int32_t* ids, int n_tokens, int k,
                     const int32_t* live_rows, float* d, void* stream, int live_stride) {
    const size_t smem = (size_t) (n_ff / kMxfp4BlockElems) * sizeof(XBlock);
    if (n_ff % kMxfp4BlockElems || n_ff > 6144 || n_out % (kRowGroups * kRowsPerBlock)) basalt::throw_invalid("dspark_moe_down: shape");
    const dim3 grid(n_out / (kRowGroups * kRowsPerBlock), n_tokens * k);
    const int iters = (n_ff / kMxfp4BlockElems + 31) / 32;
    auto kern = iters <= 3 ? k_down<3> : iters <= 5 ? k_down<5> : k_down<6>;
    kern<<<grid, 256, smem, (cudaStream_t) stream>>>((const unsigned char*) down_w, n_ff, n_out, (const Q81*) h_q8_1, ids, k,
                                                    live_rows, live_stride, d);
    check("dspark_moe_down");
}

void dspark_moe_combine(const float* d, const float* w, const float* shared, int n_tokens, int k, int n, float* out,
                        void* stream) {
    const dim3 grid((n + 255) / 256, n_tokens);
    kernels::launch_pdl(k_combine, grid, dim3(256), 0, (cudaStream_t) stream, d, w, shared, k, n, out);
    check("dspark_moe_combine");
}

void dspark_kv_rope(const float* raw, const float* norm_w, const int32_t* pos, int n_tokens, float eps,
                    const float* rope_freq, float* kv_out, uint16_t* ring, int ring_slots, void* stream) {
    kernels::launch_pdl(k_kv_rope, dim3(n_tokens), dim3(kLatentW), 0, (cudaStream_t) stream, raw, norm_w, pos, eps,
                        rope_freq, kv_out, reinterpret_cast<__half*>(ring), ring_slots);
    check("dspark_kv_rope");
}

namespace {
// Block (column group, row): x's row as four streams, cur's row as stream 0; the first block copies the metadata.
__global__ void k_block_inputs(const int32_t* __restrict__ meta, int n_meta, const float4* __restrict__ emb,
                               const float4* __restrict__ mask, int n4, int32_t* __restrict__ dmeta, float4* __restrict__ x,
                               float4* __restrict__ cur) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (r == 0 && blockIdx.x == 0)
        for (int j = threadIdx.x; j < n_meta; j += blockDim.x) dmeta[j] = meta[j];
    if (i >= n4) return;
    const float4* src = r == 0 ? emb : mask + (size_t) (r - 1) * 4 * n4;
    float4* xr = x + (size_t) r * 4 * n4;
    const float4 v0 = src[i];
    xr[i] = v0;
    for (int s = 1; s < 4; ++s) xr[(size_t) s * n4 + i] = r == 0 ? v0 : src[(size_t) s * n4 + i];
    cur[(size_t) r * n4 + i] = v0;
}

__global__ void k_block_inputs_batch(const int32_t* __restrict__ meta, int meta_stride, const float4* __restrict__ emb,
                                     const float4* __restrict__ mask, int n4, int rows_per_slot,
                                     int32_t* __restrict__ dmeta, int32_t* __restrict__ dpos_flat,
                                     int32_t* __restrict__ dsel_flat, int32_t* __restrict__ dlive_slot,
                                     int32_t* __restrict__ dtok_batch, float4* __restrict__ x, float4* __restrict__ cur) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int s = r / rows_per_slot;
    const int t = r % rows_per_slot;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0 && blockIdx.x == 0) {
        const int32_t* sm = meta + (size_t) s * meta_stride;
        int32_t* dm = dmeta + (size_t) s * meta_stride;
        for (int j = threadIdx.x; j < meta_stride; j += blockDim.x) dm[j] = sm[j];
        if ((int) threadIdx.x < rows_per_slot) dpos_flat[(size_t) s * rows_per_slot + threadIdx.x] = sm[threadIdx.x];
        const int sel_count = rows_per_slot * rows_per_slot;
        for (int j = threadIdx.x; j < sel_count; j += blockDim.x)
            dsel_flat[(size_t) s * sel_count + j] = sm[4 * rows_per_slot + j];
        if (threadIdx.x == 0) {
            dlive_slot[s] = sm[4 * rows_per_slot + sel_count];
            dtok_batch[(size_t) s * (rows_per_slot + 1)] = sm[4 * rows_per_slot + sel_count + 1];
        }
    }
    if (i >= n4) return;
    const float4* src = t == 0 ? emb + (size_t) s * n4 : mask + (size_t) (t - 1) * 4 * n4;
    float4* xr = x + (size_t) r * 4 * n4;
    const float4 v0 = src[i];
    xr[i] = v0;
    for (int st_i = 1; st_i < 4; ++st_i) xr[(size_t) st_i * n4 + i] = t == 0 ? v0 : src[(size_t) st_i * n4 + i];
    cur[(size_t) r * n4 + i] = v0;
}

__global__ void k_compact_rows(const float4* src, int src_rows_per_slot, int dst_rows_per_slot, int n4,
                               float4* __restrict__ dst) {
    kernels::pdl_wait();
    kernels::pdl_launch_dependents();
    const int r = blockIdx.y;
    const int s = r / dst_rows_per_slot;
    const int t = r % dst_rows_per_slot;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    dst[(size_t) r * n4 + i] = src[((size_t) s * src_rows_per_slot + t) * n4 + i];
}

__global__ void k_fill_positions(int32_t* pos, int64_t pos0, int n) {
    if ((int) threadIdx.x < n) pos[threadIdx.x] = (int32_t) (pos0 + threadIdx.x);
}

// Block (row, stage): one row of 512 fp16 values, 8 a thread.
__global__ void k_commit_rows(const uint4* __restrict__ staged, int stage_slots, uint4* ring0, uint4* ring1, uint4* ring2,
                              int ring_slots, int64_t pos0) {
    const int64_t p = pos0 + blockIdx.x;
    const int l = blockIdx.y;
    uint4* ring = l == 0 ? ring0 : l == 1 ? ring1 : ring2;
    constexpr int kWords = kLatentW * 2 / 16;
    const uint4* src = staged + ((size_t) l * stage_slots + (size_t) (p % stage_slots)) * kWords;
    ring[(size_t) (p % ring_slots) * kWords + threadIdx.x] = src[threadIdx.x];
}
}  // namespace

void dspark_block_inputs(const int32_t* meta, int n_meta, const float* emb, const float* mask, int n, int rows,
                         int32_t* dmeta, float* x, float* cur, void* stream) {
    const int n4 = n / 4;
    kernels::launch_pdl(k_block_inputs, dim3((unsigned) ((n4 + 255) / 256), (unsigned) rows), dim3(256), 0,
                        (cudaStream_t) stream, meta, n_meta, reinterpret_cast<const float4*>(emb),
                        reinterpret_cast<const float4*>(mask), n4, dmeta, reinterpret_cast<float4*>(x),
                        reinterpret_cast<float4*>(cur));
    check("dspark_block_inputs");
}

void dspark_block_inputs_batch(const int32_t* meta, int meta_stride, int n_slots, const float* emb, const float* mask,
                               int n, int rows_per_slot, int32_t* dmeta, int32_t* dpos_flat, int32_t* dsel_flat,
                               int32_t* dlive_slot, int32_t* dtok_batch, float* x, float* cur, void* stream) {
    const int n4 = n / 4;
    const int total_rows = n_slots * rows_per_slot;
    kernels::launch_pdl(k_block_inputs_batch, dim3((unsigned) ((n4 + 255) / 256), (unsigned) total_rows), dim3(256), 0,
                        (cudaStream_t) stream, meta, meta_stride, reinterpret_cast<const float4*>(emb),
                        reinterpret_cast<const float4*>(mask), n4, rows_per_slot, dmeta, dpos_flat, dsel_flat,
                        dlive_slot, dtok_batch, reinterpret_cast<float4*>(x), reinterpret_cast<float4*>(cur));
    check("dspark_block_inputs_batch");
}

void dspark_compact_rows(const float* src, int n_slots, int src_rows_per_slot, int dst_rows_per_slot, int n,
                         float* dst, void* stream) {
    const int n4 = n / 4;
    const int total_rows = n_slots * dst_rows_per_slot;
    kernels::launch_pdl(k_compact_rows, dim3((unsigned) ((n4 + 255) / 256), (unsigned) total_rows), dim3(256), 0,
                        (cudaStream_t) stream, reinterpret_cast<const float4*>(src), src_rows_per_slot,
                        dst_rows_per_slot, n4, reinterpret_cast<float4*>(dst));
    check("dspark_compact_rows");
}

void dspark_fill_positions(int32_t* pos, int64_t pos0, int n, void* stream) {
    if (n <= 0) return;
    k_fill_positions<<<1, 1024, 0, (cudaStream_t) stream>>>(pos, pos0, n);
    check("dspark_fill_positions");
}

void dspark_commit_rows(const uint16_t* staged, int stage_slots, uint16_t* ring0, uint16_t* ring1, uint16_t* ring2,
                        int ring_slots, int64_t pos0, int n, void* stream) {
    if (n <= 0) return;
    k_commit_rows<<<dim3((unsigned) n, 3), kLatentW * 2 / 16, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const uint4*>(staged), stage_slots, reinterpret_cast<uint4*>(ring0), reinterpret_cast<uint4*>(ring1),
        reinterpret_cast<uint4*>(ring2), ring_slots, pos0);
    check("dspark_commit_rows");
}

void dspark_hc_mean(const float* x, int n_rows, int n, float* out, int out_stride, void* stream) {
    k_hc_mean<<<dim3((n + 255) / 256, n_rows), 256, 0, (cudaStream_t) stream>>>(x, n, out, out_stride);
    check("dspark_hc_mean");
}

void dspark_markov_gather(const uint16_t* w1, const int32_t* tok, float* out, void* stream) {
    k_markov_gather<<<1, kMarkovRank, 0, (cudaStream_t) stream>>>(w1, tok, out);
    check("dspark_markov_gather");
}

void dspark_markov_gather_batch(const uint16_t* w1, const int32_t* dtok_batch, int tok_stride, int step_i, int n_slots,
                                float* out, void* stream) {
    if (n_slots <= 0) return;
    k_markov_gather_batch<<<(unsigned) n_slots, kMarkovRank, 0, (cudaStream_t) stream>>>(w1, dtok_batch, tok_stride,
                                                                                         step_i, out);
    check("dspark_markov_gather_batch");
}

void dspark_markov_bias(const uint16_t* w2, const float* w1p, const float* logits, int n_vocab, float* col,
                        void* stream) {
    k_markov_bias<<<(n_vocab * 32 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(w2, w1p, logits, n_vocab, col);
    check("dspark_markov_bias");
}

void dspark_markov_bias_batch(const uint16_t* w2, const float* w1p_batch, const float* logits, int n_vocab, int n_slots,
                              int slot_logit_rows, int step_i, float* col_batch, void* stream) {
    if (n_slots < 1 || n_slots > kDsparkMaxBatchSlots)
        basalt::throw_invalid("dspark_markov_bias_batch: n_slots");
    k_markov_bias_batch<<<(n_vocab * 32 + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        w2, w1p_batch, logits, n_vocab, n_slots, slot_logit_rows, step_i, col_batch);
    check("dspark_markov_bias_batch");
}

void dspark_conf(const float* w, const float* h, const float* w1p, int n_hidden, float* out, void* stream) {
    k_conf<<<1, 256, 0, (cudaStream_t) stream>>>(w, h, w1p, n_hidden, out);
    check("dspark_conf");
}

void dspark_conf_batch(const float* w, const float* hcout, int h_rows_per_slot, int step_i, const float* w1p_batch,
                       int n_hidden, int n_slots, int conf_stride, float* dconf_batch, void* stream) {
    if (n_slots <= 0) return;
    k_conf_batch<<<(unsigned) n_slots, 256, 0, (cudaStream_t) stream>>>(w, hcout, h_rows_per_slot, step_i, w1p_batch,
                                                                        n_hidden, conf_stride, dconf_batch);
    check("dspark_conf_batch");
}

size_t dspark_argmax_batch_workspace_bytes(int max_slots) {
    return (size_t) (max_slots > 0 ? max_slots : 1) * sizeof(BatchArgmaxWs);
}

void dspark_argmax_batch(const float* col_batch, int n_vocab, int n_slots, int32_t* dtok_batch, int tok_stride,
                         int dst_offset, void* workspace, void* stream) {
    if (n_slots <= 0 || n_vocab <= 0) basalt::throw_invalid("dspark_argmax_batch: shape");
    int blocks = (n_vocab + 255) / 256;
    if (blocks > kBatchArgmaxBlocks) blocks = kBatchArgmaxBlocks;
    k_argmax_batch<<<dim3((unsigned) blocks, (unsigned) n_slots), 256, 0, (cudaStream_t) stream>>>(
        col_batch, n_vocab, dtok_batch, tok_stride, dst_offset, static_cast<BatchArgmaxWs*>(workspace));
    check("dspark_argmax_batch");
}

namespace {

constexpr int kSamplePerLane = 32;                                 // logits per lane, in registers
constexpr int kSampleWarpSpan = 32 * kSamplePerLane;               // 1,024 logits per warp
constexpr int kSampleWarps = 4;
constexpr int kSampleBlockSpan = kSampleWarps * kSampleWarpSpan;   // 4,096 logits per block
constexpr int kSampleMaxBlocks = 64;                               // covers n_vocab <= 262,144

__device__ __forceinline__ int ds_sample_k(int32_t top_k, int n_vocab) {
    int k = (top_k > 0 && top_k < kDsparkQMax) ? (int) top_k : kDsparkQMax;
    if (k > n_vocab) k = n_vocab;
    return k < 1 ? 1 : k;
}

__device__ __forceinline__ void ds_take_first(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ __forceinline__ void ds_warp_first(float& bv, int& bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        ds_take_first(bv, bi, ov, oi);
    }
}

template <typename Sink>
__device__ __forceinline__ void ds_warp_merge_lists(const int2* lists, int nl, int stride, int k, int n_vocab,
                                                    Sink&& sink) {
    const int lane = (int) (threadIdx.x & 31);
    float hv[2];
    int hi[2], pos[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int L = lane + 32 * m;
        pos[m] = 0;
        hv[m] = __int_as_float(0xff800000);
        hi[m] = n_vocab;
        if (L < nl) {
            const int2 c = lists[(size_t) L * stride];
            hi[m] = c.x;
            hv[m] = __int_as_float(c.y);
        }
    }
    for (int i = 0; i < k; ++i) {
        float bv = hv[0];
        int bi = hi[0];
        ds_take_first(bv, bi, hv[1], hi[1]);
        ds_warp_first(bv, bi);
        sink(i, bv, bi);
        if (bi < n_vocab) {
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (hi[m] != bi) continue;
                if (++pos[m] < k) {
                    const int2 c = lists[(size_t) (lane + 32 * m) * stride + pos[m]];
                    hi[m] = c.x;
                    hv[m] = __int_as_float(c.y);
                } else {
                    hi[m] = n_vocab;
                    hv[m] = __int_as_float(0xff800000);
                }
            }
        }
    }
}

__device__ __forceinline__ void dspark_sample_part_dev(const float* __restrict__ logits, int n_vocab,
                                                       const DsparkDrawMeta* __restrict__ meta,
                                                       int2* __restrict__ cand, int blk_x) {
    const int k = ds_sample_k(meta->top_k, n_vocab);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = blk_x * kSampleBlockSpan;
    const int lo = blo + warp * kSampleWarpSpan;

    float s[kSamplePerLane];
#pragma unroll
    for (int j = 0; j < kSamplePerLane; ++j) {
        const int v = lo + 32 * j + lane;
        s[j] = v < n_vocab ? logits[v] : __int_as_float(0xff800000);
    }

    __shared__ int2 wl[kSampleWarps][kDsparkQMax];
    float prev_v = __int_as_float(0x7f800000);   // +inf and id -1: round 0 takes every logit
    int prev_i = -1;
    int i = 0;
    for (; i < k; ++i) {
        float b0 = __int_as_float(0xff800000), b1 = __int_as_float(0xff800000);
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int j = 0; j < kSamplePerLane; j += 2) {
            const int v0 = lo + 32 * j + lane, v1 = v0 + 32;
            const float x0 = s[j], x1 = s[j + 1];
            if ((x0 < prev_v || (x0 == prev_v && v0 > prev_i)) && x0 > b0) { b0 = x0; i0 = v0; }
            if ((x1 < prev_v || (x1 == prev_v && v1 > prev_i)) && x1 > b1) { b1 = x1; i1 = v1; }
        }
        ds_take_first(b0, i0, b1, i1);
        ds_warp_first(b0, i0);
        if (i0 >= n_vocab) break;
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        prev_v = b0;
        prev_i = i0;
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + (size_t) blk_x * kDsparkQMax;
        ds_warp_merge_lists(&wl[0][0], kSampleWarps, kDsparkQMax, k, n_vocab, [&](int r, float v, int id) {
            if (lane == 0) dst[r] = make_int2(id, __float_as_int(v));
        });
    }
}

__device__ __forceinline__ void dspark_sample_merge_dev(const int2* __restrict__ cand, int n_blocks, int n_vocab,
                                                        const DsparkDrawMeta* __restrict__ meta, int step_i,
                                                        int32_t* __restrict__ pick_out,
                                                        int32_t* __restrict__ q_ids_out,
                                                        float* __restrict__ q_p_out) {
    const DsparkDrawMeta m = *meta;
    const int k = ds_sample_k(m.top_k, n_vocab);
    const int lane = (int) threadIdx.x;
    __shared__ int2 lists[kSampleMaxBlocks * kDsparkQMax];
    __shared__ int32_t sel_ids[kDsparkQMax];
    __shared__ float sel_logit[kDsparkQMax];
    __shared__ double ex[kDsparkQMax];

    for (int b = 0; b < n_blocks; ++b) {
        for (int r = lane; r < k; r += 32) lists[b * kDsparkQMax + r] = cand[(size_t) b * kDsparkQMax + r];
    }
    __syncwarp();

    int n_valid = 0;
    ds_warp_merge_lists(lists, n_blocks, kDsparkQMax, k, n_vocab, [&](int i, float v, int id) {
        if (id < n_vocab) {
            if (lane == 0) {
                sel_ids[i] = id;
                sel_logit[i] = v;
            }
            ++n_valid;
        }
    });
    if (n_valid == 0) {
        if (lane == 0) {
            sel_ids[0] = 0;
            sel_logit[0] = 0.0f;
        }
        n_valid = 1;
    }
    __syncwarp();

    if (!(m.temperature > 0.0f)) {
        for (int i = lane; i < kDsparkQMax; i += 32) {
            q_ids_out[i] = i == 0 ? sel_ids[0] : -1;
            q_p_out[i] = i == 0 ? 1.0f : 0.0f;
        }
        if (lane == 0) *pick_out = sel_ids[0];
        return;
    }

    int n_keep = n_valid;
    const float mx = sel_logit[0];
    if (m.top_p < 1.0f && n_keep > 1) {
        for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) mx);
        __syncwarp();
        double sum = 0.0;
        if (lane == 0) {
            for (int i = 0; i < n_keep; ++i) sum += ex[i];
        }
        sum = __shfl_sync(0xffffffffu, sum, 0);
        __syncwarp();
        for (int i = lane; i < n_keep; i += 32) ex[i] = ex[i] / sum;
        __syncwarp();
        int cut = n_keep;
        if (lane == 0) {
            double cum = 0.0;
            for (int i = 0; i < n_keep; ++i) {
                cum += ex[i];
                if (cum >= (double) m.top_p) { cut = i + 1; break; }
            }
        }
        cut = __shfl_sync(0xffffffffu, cut, 0);
        const int mk = m.min_keep > 1 ? (int) m.min_keep : 1;
        if (cut < mk) cut = mk < n_keep ? mk : n_keep;
        if (cut < n_keep) n_keep = cut;
        __syncwarp();
    }
    if (m.min_p > 0.0f && n_keep > 1) {
        const float thresh = mx + logf(m.min_p);
        for (int i = 1; i < n_keep; ++i) {
            if (sel_logit[i] < thresh) { n_keep = i; break; }
        }
    }
    const float inv_t = 1.0f / m.temperature;
    if (inv_t != 1.0f) {
        for (int i = lane; i < n_keep; i += 32) sel_logit[i] *= inv_t;
        __syncwarp();
    }
    const float smx = sel_logit[0];
    for (int i = lane; i < n_keep; i += 32) ex[i] = exp((double) sel_logit[i] - (double) smx);
    __syncwarp();
    double sum = 0.0;
    if (lane == 0) {
        for (int i = 0; i < n_keep; ++i) sum += ex[i];
    }
    sum = __shfl_sync(0xffffffffu, sum, 0);
    __syncwarp();
    for (int i = lane; i < n_keep; i += 32) ex[i] = sum > 0.0 ? ex[i] / sum : (i == 0 ? 1.0 : 0.0);
    __syncwarp();

    for (int i = lane; i < kDsparkQMax; i += 32) {
        q_ids_out[i] = i < n_keep ? sel_ids[i] : -1;
        q_p_out[i] = i < n_keep ? (float) ex[i] : 0.0f;
    }
    if (lane == 0) {
        const float u = basalt::kernels::philox_uniform(
            m.seed, (uint64_t) (m.pos + 1 + step_i), basalt::kernels::kPhiloxDraft);
        double cum = 0.0;
        int pi = n_keep - 1;
        for (int i = 0; i < n_keep; ++i) {
            cum += ex[i];
            if ((double) u < cum) { pi = i; break; }
        }
        *pick_out = sel_ids[pi];
    }
}

// Stage 1: top-k of each 4,096-logit block in exact selection order (larger logit, smaller id).
__global__ void __launch_bounds__(kSampleWarps * 32)
k_dspark_sample_part(const float* __restrict__ logits, int n_vocab, const DsparkDrawMeta* __restrict__ meta,
                     int2* __restrict__ cand) {
    dspark_sample_part_dev(logits, n_vocab, meta, cand, (int) blockIdx.x);
}

__global__ void __launch_bounds__(kSampleWarps * 32)
k_dspark_sample_part_batch(const float* __restrict__ col_batch, int n_vocab,
                           const DsparkDrawMeta* __restrict__ meta_batch, int2* __restrict__ cand_all) {
    const int s = (int) blockIdx.y;
    dspark_sample_part_dev(col_batch + (size_t) s * n_vocab, n_vocab, meta_batch + s,
                           cand_all + (size_t) s * kSampleMaxBlocks * kDsparkQMax, (int) blockIdx.x);
}

// Stage 2: one warp merges the block lists, applies top_p -> min_p -> temperature -> FP64 softmax,
// exports normalized (q_ids_out, q_p_out), and draws *pick_out via Philox(seed, pos + 1 + step_i, kPhiloxDraft).
__global__ void __launch_bounds__(32)
k_dspark_sample_merge(const int2* __restrict__ cand, int n_blocks, int n_vocab, const DsparkDrawMeta* __restrict__ meta,
                      int step_i, int32_t* __restrict__ pick_out, int32_t* __restrict__ q_ids_out,
                      float* __restrict__ q_p_out) {
    dspark_sample_merge_dev(cand, n_blocks, n_vocab, meta, step_i, pick_out, q_ids_out, q_p_out);
}

__global__ void __launch_bounds__(32)
k_dspark_sample_merge_batch(const int2* __restrict__ cand_all, int n_blocks, int n_vocab,
                            const DsparkDrawMeta* __restrict__ meta_batch, int step_i, int32_t* __restrict__ dtok_batch,
                            int tok_stride, int q_rows_per_slot, int32_t* __restrict__ q_ids_batch,
                            float* __restrict__ q_p_batch) {
    const int s = (int) blockIdx.x;
    const size_t q_off = ((size_t) s * q_rows_per_slot + step_i) * kDsparkQMax;
    dspark_sample_merge_dev(cand_all + (size_t) s * kSampleMaxBlocks * kDsparkQMax, n_blocks, n_vocab, meta_batch + s,
                            step_i, dtok_batch + (size_t) s * tok_stride + step_i + 1, q_ids_batch + q_off,
                            q_p_batch + q_off);
}

}  // namespace

size_t dspark_sample_workspace_bytes() {
    return (size_t) kSampleMaxBlocks * (size_t) kDsparkQMax * sizeof(int2);
}

void dspark_sample_row(const float* logits, int n_vocab, const DsparkDrawMeta* meta, int step_i, int32_t* pick_out,
                       int32_t* q_ids_out, float* q_p_out, void* workspace, void* stream) {
    if (n_vocab <= 0) basalt::throw_invalid("dspark_sample_row: empty vocab");
    const int n_blocks = (n_vocab + kSampleBlockSpan - 1) / kSampleBlockSpan;
    if (n_blocks > kSampleMaxBlocks) basalt::throw_invalid("dspark_sample_row: vocab exceeds 262144");
    auto* cand = static_cast<int2*>(workspace);
    k_dspark_sample_part<<<(unsigned) n_blocks, kSampleWarps * 32, 0, (cudaStream_t) stream>>>(logits, n_vocab, meta,
                                                                                               cand);
    k_dspark_sample_merge<<<1, 32, 0, (cudaStream_t) stream>>>(cand, n_blocks, n_vocab, meta, step_i, pick_out,
                                                               q_ids_out, q_p_out);
    check("dspark_sample_row");
}

void dspark_sample_batch(const float* col_batch, int n_vocab, const DsparkDrawMeta* meta_batch, int step_i, int n_slots,
                         int32_t* dtok_batch, int tok_stride, int q_rows_per_slot, int32_t* q_ids_batch,
                         float* q_p_batch, void* workspace, void* stream) {
    if (n_vocab <= 0 || n_slots <= 0) basalt::throw_invalid("dspark_sample_batch: shape");
    const int n_blocks = (n_vocab + kSampleBlockSpan - 1) / kSampleBlockSpan;
    if (n_blocks > kSampleMaxBlocks) basalt::throw_invalid("dspark_sample_batch: vocab exceeds 262144");
    auto* cand = static_cast<int2*>(workspace);
    k_dspark_sample_part_batch<<<dim3((unsigned) n_blocks, (unsigned) n_slots), kSampleWarps * 32, 0,
                                 (cudaStream_t) stream>>>(col_batch, n_vocab, meta_batch, cand);
    k_dspark_sample_merge_batch<<<(unsigned) n_slots, 32, 0, (cudaStream_t) stream>>>(
        cand, n_blocks, n_vocab, meta_batch, step_i, dtok_batch, tok_stride, q_rows_per_slot, q_ids_batch, q_p_batch);
    check("dspark_sample_batch");
}

}  // namespace basalt::models::deepseek41
