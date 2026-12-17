// Nano's sequential draft head uses one sparse attention block and shortcut MoE.
#include "mtp.hpp"
#include "attention.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/fp8_tma/common.cuh"
#include "basalt/kernels/row_norm.hpp"

#include <stdexcept>
#include <string>

namespace basalt::models::nemochonk {
namespace {

constexpr float eps = 1.e-5f;
constexpr int threads = 256;
static_assert(width % threads == 0);

// Each block gathers one side of [embedding, hidden], normalizes it with
// its own learned weight, and writes directly into the projection input.
__device__ __forceinline__ void pair_stage(int r, int side, int lane, Matrix embedding, const int* token,
                                           const float* embeds, const float* h, Vector norm_e, Vector norm_h,
                                           float* pair, float* sums) {
    const float* in = side ? h : embeds;
    const float* norm = side ? norm_h : norm_e;
    const auto* table = reinterpret_cast<const __nv_bfloat16*>(embedding);
    const int row = in ? r : token[r];
    float values[width / threads], sum = 0.f;
#pragma unroll
    for (int j = 0; j < width / threads; ++j) {
        const int i = row * width + j * threads + lane;
        const float x = in ? in[i] : __bfloat162float(table[i]);
        values[j] = x;
        sum = fmaf(x, x, sum);
    }
    sum = kernels::fp8_tma::block_reduce_sum<threads>(sum, sums);
    if (lane == 0) sums[0] = rsqrtf(sum / float(width) + eps);
    __syncthreads();
    const float inv = sums[0];
#pragma unroll
    for (int j = 0; j < width / threads; ++j) {
        const int i = j * threads + lane;
        pair[(2 * r + side) * width + i] = values[j] * inv * norm[i];
    }
}

__global__ void pair_kernel(Matrix embedding, const int* token, const float* embeds, const float* h,
                            Vector norm_e, Vector norm_h, float* pair) {
    __shared__ float sums[threads / 32];
    pair_stage(blockIdx.y, blockIdx.x, threadIdx.x, embedding, token, embeds, h, norm_e, norm_h, pair, sums);
}

void check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("nemochonk mtp: ") + cudaGetErrorString(error));
}

// MTP has no recurrent mixer. Its keys, values and index keys depend
// solely on the supplied pair, even when replacing a rejected draft.
void project(const Mtp& m, Matrix embedding, const int* token, const float* h, const float* embeds,
             Work* w, int n, cudaStream_t stream) {
    const auto& b = m.block;
    auto& a = w->mqa;
    pair_kernel<<<dim3(2,n),threads,0,stream>>>(embedding,token,embeds,h,m.norm_e,m.norm_h,w->hidden);
    kernels::bf16_gemv_fp32_mmvf_multi(w->hidden,2*width,m.linear,w->update,width,2*width,width,n,stream);
    kernels::rms_norm_rows(w->update,b.mixer.norm,n,width,eps,w->routed,stream);
    kernels::bf16_gemv_fp32_mmvf_pair(w->routed,width,b.k,a.k,256,256,b.v,a.v,256,256,width,n,stream);
    kernels::bf16_gemv_fp32_mmvf_multi(w->routed,width,b.index.k,a.tmp,128,width,128,n,stream);
    kernels::layernorm_affine_rows(a.tmp,b.index.k_norm,b.index.k_bias,n,128,1.e-6f,a.ik,stream);
}

}  // namespace

void mtp_cache(const Mtp& m, Matrix embedding, const int* token, const float* h, const int* pos,
               uint16_t* cache, Work* w, int n, cudaStream_t stream, const float* embeds) {
    if (n == 0) return;
    if (n < 0 || n > prompt_rows) throw std::invalid_argument("nemochonk mtp: bad cache row count");
    project(m,embedding,token,h,embeds,w,n,stream);
    attention_store(pos,w->mqa.k,w->mqa.v,w->mqa.ik,cache,n,stream);
}

void mtp_step(const Mtp& m, Matrix embedding, const int* token, const float* h, const int* pos,
              uint16_t* cache, Work* w, float* out, void* scratch, int capacity, int bucket, cudaStream_t stream) {
    using kernels::bf16_gemv_fp32_mmvf;
    const auto& b = m.block;
    auto& a = w->mqa;
    project(m,embedding,token,h,nullptr,w,1,stream);
    bf16_gemv_fp32_mmvf(w->routed,b.q,a.q,width,4096,stream);
    if (bucket > 2048) {
        kernels::layernorm_affine_rows(w->routed,b.index.q_norm,b.index.q_bias,1,width,1.e-6f,a.tmp,stream);
        bf16_gemv_fp32_mmvf(a.tmp,b.index.q,a.iq,width,512,stream);
        bf16_gemv_fp32_mmvf(w->routed,b.index.weights,a.iw,width,4,stream);
    }
    attention(pos,capacity,bucket,a.q,a.k,a.v,a.iq,a.ik,a.iw,cache,scratch,a.y,stream);

    // The shortcut branches before the attention residual add. The shared
    // FFN reads the resulting residual, which is also the final skip.
    kernels::rms_norm_rows(w->update,b.shortcut.norm,1,width,eps,w->skip,stream);
    bf16_gemv_fp32_mmvf(a.y,b.o,a.tmp,4096,width,stream);
    kernels::add_inplace(a.tmp,w->update,width,stream);
    kernels::rms_norm_rows(a.tmp,b.ffn.norm,1,width,eps,w->x,stream);
    feed_forward_parts(b,w,scratch,1,stream);
    kernels::add_inplace(w->update,w->routed,width,stream);
    kernels::add_inplace(w->update,a.tmp,width,stream);
    kernels::rms_norm_rows(w->update,m.norm,1,width,eps,out,stream);
    check();
}

}  // namespace basalt::models::nemochonk
