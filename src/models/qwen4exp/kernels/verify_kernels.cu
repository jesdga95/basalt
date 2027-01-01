// src/models/qwen4exp/kernels/verify_kernels.cu - see include/basalt/models/qwen4exp/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "basalt/kernels/host_wait.cuh"
#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/doorbell.cuh"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "resident_plan.cuh"
#include "basalt/kernels/gdn_commit.cuh"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/draft_cum.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

#include "verify_kernels_common.cuh"
#include "verify_kernels_gdn.cuh"
#include "verify_kernels_rows.cuh"

namespace basalt::kernels {

void fetch_blobs(const unsigned long long* src, const int32_t* n, uint8_t* dst, int64_t blob_bytes, int cap, void* stream) {
    if (cap <= 0) return;
    if (blob_bytes % 16 != 0) { basalt::log::error("basalt", "fetch_blobs: blob size must be a multiple of 16"); std::exit(1); }
    fetch_blobs_kernel<<<48 * 8, 256, 0, (cudaStream_t) stream>>>(src, n, (uint4*) dst, (long long) (blob_bytes / 16));
    check("fetch_blobs");
}

void rebase_ptrs(unsigned long long* ptr, const int32_t* n, uint8_t* base, int64_t blob_bytes, void* stream) {
    rebase_ptrs_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ptr, n, (unsigned long long) base, (long long) blob_bytes);
    check("rebase_ptrs");
}

void add_streams_broadcast(const float* h, const float* e, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    add_streams_broadcast_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                                   (cudaStream_t) stream>>>(h, e, R, n_embd, hc);
    check("add_streams_broadcast");
}

void ident_hits(const int32_t* ids, int n, int32_t* slot, int32_t* dst, int32_t* count, void* stream) {
    if (n < 1 || n > 1024) { basalt::log::error("basalt", "ident_hits: n out of range"); std::exit(1); }
    ident_hits_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(ids, n, slot, dst, count);
    check("ident_hits");
}

namespace {
__global__ void mtp_take_row_kernel(float* R, long long rs, float* inj, long long is, float* mixed, long long ms,
                                    const int32_t* __restrict__ row_dev) {
    const int row = *row_dev;
    if (row <= 0) return;
    const long long total = rs + is + ms;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long long) gridDim.x * blockDim.x) {
        if (i < rs) R[i] = R[(long long) row * rs + i];
        else if (i < rs + is) inj[i - rs] = inj[(long long) row * is + (i - rs)];
        else mixed[i - rs - is] = mixed[(long long) row * ms + (i - rs - is)];
    }
}
}  // namespace

void mtp_take_row(float* R, int64_t R_stride, float* inj, int64_t inj_stride, float* mixed, int64_t mixed_stride,
                  const int32_t* row_dev, void* stream) {
    const long long total = (long long) (R_stride + inj_stride + mixed_stride);
    const unsigned blocks = (unsigned) ((total + 255) / 256 < 64 ? (total + 255) / 256 : 64);
    mtp_take_row_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(R, (long long) R_stride, inj, (long long) inj_stride,
                                                                   mixed, (long long) mixed_stride, row_dev);
    check("mtp_take_row");
}

namespace {
// Whether the chain goes on past draft j (probability p, the earlier ones in hist): the same arithmetic, in the same
// order, as the host's (draft_keep with the threshold at th_bits[0], or the DraftRule that follows it when on), and
// not past the draft cap after the rule (0: none).
__device__ bool mtp_chain_keep(const float* hist, float p, int j, const int32_t* th_bits) {
    const int cap = th_bits[1 + basalt::core::kDraftRuleWords];
    if (cap > 0 && j + 1 >= cap) return false;
    const basalt::core::DraftRule* r = (const basalt::core::DraftRule*) (th_bits + 1);
    if (r->on > 0.5f) {
        if (j >= basalt::core::kDraftRuleMax) return false;
        float pr[basalt::core::kDraftRuleMax];
        for (int i = 0; i < j; ++i) pr[i] = ((const volatile float*) hist)[i];
        pr[j] = p;
        return basalt::core::draft_rule_keep(pr, j, *r);
    }
    float c = 1.0f;
    constexpr basalt::core::DraftCumTable kTable = basalt::core::DraftCumTable::Mtp;   // the MTP chain's bins
    for (int i = 0; i < j; ++i) c = c * basalt::core::draft_cum_acc(kTable, ((const volatile float*) hist)[i]);
    c = c * basalt::core::draft_cum_acc(kTable, p);
    return c >= __int_as_float(*th_bits);
}
}  // namespace

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
namespace {
struct CondHandles { unsigned long long h[16]; };
__global__ void mtp_draft_cond_kernel(CondHandles hs, int n, const float* __restrict__ probs,
                                      const int32_t* __restrict__ row, const int32_t* __restrict__ th_bits,
                                      const float* hist, int j) {
    const float p = probs[*row];
    const bool keep = mtp_chain_keep(hist, p, j, th_bits);
    cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[0], keep ? 1u : 0u);
    for (int k = 1; k < n; ++k) cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[k], 0u);
}
}  // namespace

bool mtp_draft_cond(const unsigned long long* h, int n, const float* probs, const int32_t* row,
                    const int32_t* th_bits, void* stream, const float* hist, int j) {
    if (n < 1 || n > 16) { basalt::log::error("basalt", "mtp_draft_cond: n out of range"); std::exit(1); }
    CondHandles hs{};
    for (int k = 0; k < n; ++k) hs.h[k] = h[k];
    mtp_draft_cond_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(hs, n, probs, row, th_bits, hist, j);
    check("mtp_draft_cond");
    return true;
}
#else
bool mtp_draft_cond(const unsigned long long*, int, const float*, const int32_t*, const int32_t*, void*, const float*,
                    int) { return false; }
#endif

namespace {
struct MtpStageArgs {
    MtpStageSeg s[6];
    int ns;
    float4* fdst;
    const volatile float4* fsrc;
    long long n4;
};
__global__ void mtp_stage_kernel(MtpStageArgs a) {
    if ((int) blockIdx.x < a.ns) {
        const MtpStageSeg g = a.s[blockIdx.x];
        for (int i = threadIdx.x; i < g.n; i += blockDim.x) g.dst[i] = ((const volatile int32_t*) g.src)[i];
        return;
    }
    const int nb = (int) gridDim.x - a.ns;
    for (long long i = (long long) (blockIdx.x - a.ns) * blockDim.x + threadIdx.x; i < a.n4;
         i += (long long) nb * blockDim.x) {
        const float4 v = const_cast<const float4*>(a.fsrc)[i];
        a.fdst[i] = v;
    }
}
}  // namespace

void mtp_stage(const MtpStageSeg* segs, int n_segs, float* f_dst, const float* f_src, int64_t n_f, void* stream) {
    if (n_segs < 0 || n_segs > 6 || n_f % 4 != 0 || ((uintptr_t) f_dst | (uintptr_t) f_src) % 16 != 0) {
        basalt::log::error("basalt", "mtp_stage: bad arguments");
        std::exit(1);
    }
    MtpStageArgs a{};
    for (int i = 0; i < n_segs; ++i) a.s[i] = segs[i];
    a.ns = n_segs;
    a.fdst = (float4*) f_dst;
    a.fsrc = (const volatile float4*) f_src;
    a.n4 = n_f / 4;
    const int fb = n_f > 0 ? (int) std::min<long long>((a.n4 + 255) / 256, 30) : 0;
    mtp_stage_kernel<<<n_segs + fb, 256, 0, (cudaStream_t) stream>>>(a);
    check("mtp_stage");
}

namespace {
struct StepEndCond { unsigned long long h[16]; };
__global__ void mtp_step_end_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ row_dev,
                                    int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p,
                                    StepEndCond hs, int n, const int32_t* __restrict__ th_bits,
                                    const float* hist) {
    const int row = *row_dev;
    const int32_t tok = ids[row];
    const float p = probs[row];
    *tok_dst = tok;
    ((volatile float*) out_p)[j] = p;
    __threadfence_system();
    ((volatile int32_t*) out)[j] = tok;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    if (n <= 0) return;
    const bool keep = mtp_chain_keep(hist, p, j, th_bits);
    cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[0], keep ? 1u : 0u);
    for (int k = 1; k < n; ++k) cudaGraphSetConditional((cudaGraphConditionalHandle) hs.h[k], 0u);
#endif
}
}  // namespace

bool mtp_step_end(const int32_t* ids, const int32_t* row_dev, int32_t* tok_dst, int32_t* out, int j, const float* probs,
                  float* out_p, const unsigned long long* h, int n, const int32_t* th_bits,
                  const float* hist, void* stream) {
#if !(defined(CUDART_VERSION) && CUDART_VERSION >= 12040)
    if (n > 0) return false;
#endif
    if (n > 16) { basalt::log::error("basalt", "mtp_step_end: n out of range"); std::exit(1); }
    StepEndCond hs{};
    for (int k = 0; k < n; ++k) hs.h[k] = h[k];
    mtp_step_end_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(ids, row_dev, tok_dst, out, j, probs, out_p, hs, n, th_bits,
                                                            hist);
    check("mtp_step_end");
    return true;
}

namespace {
__global__ void window_ids_kernel(int32_t* steps, int window, int32_t* ids, long long stride) {
    const int q = blockIdx.y;
    int32_t* st = steps + q * 4;
    const int n_kv = st[1];
    const int start = n_kv > window ? n_kv - window : 0;
    const int width = n_kv - start;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < width; j += gridDim.x * blockDim.x)
        ids[q * stride + j] = start + j;
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) st[3] = width;
}
}  // namespace

void window_ids(int32_t* steps, int n, int window, int32_t* ids, int64_t ids_stride, void* stream) {
    window_ids_kernel<<<dim3(8, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(steps, window, ids, (long long) ids_stride);
    check("window_ids");
}

void dense_steps(const int32_t* cells, int n, int32_t* steps, void* stream) {
    if (n <= 0) return;
    dense_steps_kernel<<<(unsigned) ((n + 63) / 64), 64, 0, (cudaStream_t) stream>>>(cells, n, steps);
    check("dense_steps");
}

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        basalt::log::error("basalt", "gdn_conv_l2_multi: invalid arguments");
        std::exit(1);
    }
    launch_pdl(gdn_conv_l2_multi_kernel, dim3((unsigned) (channels / S), (unsigned) n_tok), dim3(S), 0,
               (cudaStream_t) stream, history, qkv, conv_w, h, channels, qk_heads, eps, t_begin);
    check("gdn_conv_l2_multi");
}

void gdn_conv_l2_seg(const SegRow* rows, size_t hist_off, const float* qkv, const float* conv_w, float* h, int channels,
                     int qk_heads, float eps, int n_rows, void* stream) {
    if (!rows || !qkv || !conv_w || !h || channels % S != 0 || n_rows < 1) {
        basalt::log::error("basalt", "gdn_conv_l2_seg: invalid arguments");
        std::exit(1);
    }
    launch_pdl(gdn_conv_l2_seg_kernel, dim3((unsigned) (channels / S), (unsigned) n_rows), dim3(S), 0,
               (cudaStream_t) stream, rows, hist_off, qkv, conv_w, h, channels, qk_heads, eps);
    check("gdn_conv_l2_seg");
}

void gdn_step_norm_seg(const SegRow* rows, size_t state_off, const float* h, int conv_channels, const float* gate,
                       const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                       int n_rows, void* stream, bool silu) {
    if (!rows || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_rows < 1) {
        basalt::log::error("basalt", "gdn_step_norm_seg: invalid arguments");
        std::exit(1);
    }
    if (silu)
        launch_pdl(gdn_step_norm_seg_kernel<true>, dim3((unsigned) h_v, (unsigned) n_rows), dim3(S, RG), 0, (cudaStream_t) stream,
                   rows, state_off, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v);
    else
        launch_pdl(gdn_step_norm_seg_kernel<false>, dim3((unsigned) h_v, (unsigned) n_rows), dim3(S, RG), 0, (cudaStream_t) stream,
                   rows, state_off, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v);
    check("gdn_step_norm_seg");
}

template <int MAXT>
static void commit_layers_seg_impl(const GdnCommitSeg& a, int conv_blocks, int blocks, void* stream) {
    gdn_commit_layers_seg_kernel<MAXT><<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(a, conv_blocks);
}

void gdn_commit_layers_seg(const GdnCommitSeg& a, void* stream, int blocks, int max_n) {
    if (a.n_layers <= 0 || a.n_rows <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    if (std::min(max_n, kSegMaxT) <= kGlueMaxT) commit_layers_seg_impl<kGlueMaxT>(a, conv_blocks, blocks, stream);
    else commit_layers_seg_impl<kSegMaxT>(a, conv_blocks, blocks, stream);
    check("gdn_commit_layers_seg");
}

void gdn_commit_begin(CommitCtl* ctl, const int32_t* epoch, uint32_t* begun, void* stream) {
    gdn_commit_begin_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(ctl, epoch, begun);
    check("gdn_commit_begin");
}

template <int MAXT>
static void commit_layers_dyn_impl(const GdnCommitLayers& a, CommitCtl* ctl, int conv_blocks, int blocks, void* stream) {
    gdn_commit_layers_dyn_kernel<MAXT><<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        a, conv_blocks, ctl);
}

void gdn_commit_layers_dyn(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks, int max_n) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const int m = std::min(max_n, kVerifySegMaxT);
    if (m <= 8) commit_layers_dyn_impl<8>(a, ctl, conv_blocks, blocks, stream);
    else if (m <= kSegMaxT) commit_layers_dyn_impl<kSegMaxT>(a, ctl, conv_blocks, blocks, stream);
    else commit_layers_dyn_impl<kVerifySegMaxT>(a, ctl, conv_blocks, blocks, stream);
    check("gdn_commit_layers_dyn");
}

template <int MAXT>
static void commit_finish_impl(const GdnCommitLayers& a, CommitCtl* ctl, int conv_blocks, int blocks, void* stream,
                               const char* site) {
    gdn_commit_finish_kernel<MAXT><<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        a, conv_blocks, ctl, wait_abort_device_word());
    check(site);   // the caller names itself: an async error latched earlier must not read as this launch's
}

void gdn_commit_finish(const GdnCommitLayers& a, CommitCtl* ctl, void* stream, int blocks, int max_n,
                       const char* site) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const int m = std::min(max_n, kVerifySegMaxT);
    if (m <= 8) commit_finish_impl<8>(a, ctl, conv_blocks, blocks, stream, site);
    else if (m <= kSegMaxT) commit_finish_impl<kSegMaxT>(a, ctl, conv_blocks, blocks, stream, site);
    else commit_finish_impl<kVerifySegMaxT>(a, ctl, conv_blocks, blocks, stream, site);
}


template <int MAXT>
static void commit_lazy_impl(const GdnCommitLayers& a, CommitCtl* ctl, int conv_blocks, int blocks, void* stream,
                             int must_layers, const uint32_t* stop, uint32_t stop_value, const GdnLazyPf* pf) {
    gdn_commit_lazy_kernel<MAXT><<<(unsigned) (blocks > 0 ? blocks : 1), dim3(32, RG), 0, (cudaStream_t) stream>>>(
        a, conv_blocks, ctl, must_layers, stop, stop_value, pf != nullptr ? *pf : GdnLazyPf{});
}

void gdn_commit_lazy(const GdnCommitLayers& a, CommitCtl* ctl, int must_layers, const uint32_t* stop,
                     uint32_t stop_value, void* stream, int blocks, const GdnLazyPf* pf, int max_n) {
    if (a.n_layers <= 0) return;
    const int conv_blocks = (a.C + 32 * RG - 1) / (32 * RG);
    const int m = std::min(max_n, kVerifySegMaxT);
    if (m <= 8) commit_lazy_impl<8>(a, ctl, conv_blocks, blocks, stream, must_layers, stop, stop_value, pf);
    else if (m <= kSegMaxT) commit_lazy_impl<kSegMaxT>(a, ctl, conv_blocks, blocks, stream, must_layers, stop, stop_value, pf);
    else commit_lazy_impl<kVerifySegMaxT>(a, ctl, conv_blocks, blocks, stream, must_layers, stop, stop_value, pf);
    check("gdn_commit_lazy");
}

bool gdn_commit_lazy_none(CommitCtl* ctl) {
    const uint32_t none = 0x40000000u;
    return basalt::core::device_copy(ctl->w + (size_t) kCtlWords * 10, &none, 4, cudaMemcpyHostToDevice) == cudaSuccess;
}


static void gdn_ab_multi_tile(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                              float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    const unsigned blocks = (unsigned) ((2 * h_v + 1) / 2);
    if (n_embd == 32 * 8 * 10) {   // rows of 2560 take the unrolled kernel (the same bits)
        if (n_tok <= 4)
            launch_pdl(gdn_ab_multi_unrolled_kernel<4, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        else if (n_tok <= 6)
            launch_pdl(gdn_ab_multi_unrolled_kernel<6, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        else if (n_tok <= kGlueMaxT)
            // the default window keeps the 8-row accumulator: the eight-row buckets are the common path
            launch_pdl(gdn_ab_multi_unrolled_kernel<kGlueMaxT, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        else if (n_tok <= kSegMaxT)
            launch_pdl(gdn_ab_multi_unrolled_kernel<kSegMaxT, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        else
            launch_pdl(gdn_ab_multi_unrolled_kernel<kVerifySegMaxT, 10>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                       x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    } else if (n_tok <= 4) {
        launch_pdl(gdn_ab_multi_kernel<4>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                   x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    } else if (n_tok <= kGlueMaxT) {
        launch_pdl(gdn_ab_multi_kernel<kGlueMaxT>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                   x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    } else if (n_tok <= kSegMaxT) {
        launch_pdl(gdn_ab_multi_kernel<kSegMaxT>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                   x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    } else {
        launch_pdl(gdn_ab_multi_kernel<kVerifySegMaxT>, dim3(blocks), dim3(64), 0, (cudaStream_t) stream,
                   x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
    }
    check("gdn_ab_multi");
}

// A window of more rows than a tile runs in tiles of tile_rows rows (each row's dots are its own, so a row's bits do
// not depend on the tile).
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream, int tile_rows) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT || tile_rows < 1 || tile_rows > kVerifySegMaxT) {
        basalt::log::error("basalt", "gdn_ab_multi: invalid arguments");
        std::exit(1);
    }
    for (int t0 = 0; t0 < n_tok; t0 += tile_rows)
        gdn_ab_multi_tile(x + (size_t) t0 * n_embd, w_alpha, w_beta, dt, ssm_a, gate + (size_t) t0 * h_v,
                          beta + (size_t) t0 * h_v, n_embd, h_v, std::min(tile_rows, n_tok - t0), stream);
}

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, bool silu) {
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > kVerifySegMaxT) {
        basalt::log::error("basalt", "gdn_step_norm_multi: invalid arguments");
        std::exit(1);
    }
    if (n_keep != nullptr && t_out_begin >= n_tok) {
        gdn_step_commit_kernel<<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep);
    } else {
        if (silu)
            launch_pdl(gdn_step_norm_multi_kernel<true>, dim3((unsigned) h_v), dim3(S, RG), 0, (cudaStream_t) stream,
                       state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin);
        else
            launch_pdl(gdn_step_norm_multi_kernel<false>, dim3((unsigned) h_v), dim3(S, RG), 0, (cudaStream_t) stream,
                       state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin);
    }
    check("gdn_step_norm_multi");
}

namespace {
__global__ void __launch_bounds__(kResidentPlanMax) resident_plan_kernel(const int32_t* __restrict__ ids, int n, int k, const int32_t* __restrict__ res,
                                     int n_expert, const uint8_t* cache_base, const unsigned long long* slot_off,
                                     long long blob, int32_t* __restrict__ pl, long long capx, uint32_t* skip,
                                     uint32_t ring, volatile uint32_t* plan_err, uint32_t* tally) {
    resident_plan_block((int) threadIdx.x, ids, n, k, res, n_expert, cache_base, slot_off, blob, pl, capx, skip, ring,
                        plan_err, tally);
}
__global__ void wait_flag_ge_or_kernel(const volatile uint32_t* flag, uint32_t value, const volatile uint32_t* skip,
                                    unsigned long long* abort) {
    if (*skip == value) return;
    host_wait([&] { return doorbell_load_relaxed(flag) >= value; }, abort, 2u);
    fence_acquire_system();
}
// One block: its threads agree on whether the wait before gave up, so a plan is copied whole or is all zeros.
__global__ void copy_plan_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int n, const uint32_t* skip,
                                 uint32_t value, const volatile unsigned long long* abort) {
    if (skip != nullptr && *skip == value) return;
    const bool ended = __syncthreads_or(threadIdx.x == 0 && abort != nullptr && *abort != 0) != 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = ended ? 0 : src[i];
}
__global__ void copy_or_zero_kernel(float4* __restrict__ dst, const volatile float4* src, long long n4,
                                    const uint32_t* skip, uint32_t value) {
    const bool zero = *skip == value;
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        dst[i] = zero ? make_float4(0.f, 0.f, 0.f, 0.f) : const_cast<const float4*>(src)[i];
}
}  // namespace

void resident_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                   const uint8_t* cache_base, const unsigned long long* slot_off, long long blob, int32_t* plan,
                   long long capx, uint32_t* skip, uint32_t ring, void* stream, uint32_t* plan_err, uint32_t* tally) {
    resident_plan_kernel<<<1, kResidentPlanMax, 0, (cudaStream_t) stream>>>(ids, n_entries, k, res_layer, n_expert, cache_base, slot_off,
                                                              blob, plan, capx, skip, ring, plan_err, tally);
    check("resident_plan");
}
void wait_flag_ge_or(const uint32_t* flag, uint32_t value, const uint32_t* skip, void* stream) {
    wait_flag_ge_or_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, skip, wait_abort_device_word());
    check("wait_flag_ge_or");
}
void copy_plan_from_mapped(int32_t* dst, const int32_t* src, long long n, const uint32_t* skip, uint32_t value,
                           void* stream) {
    if (n <= 0) return;
    copy_plan_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(dst, (const volatile int32_t*) src, (int) n, skip, value,
                                                           wait_abort_device_word());
    check("copy_plan_from_mapped");
}
void copy_or_zero_from_mapped(float* dst, const float* src, long long n, const uint32_t* skip, uint32_t value,
                              void* stream) {
    if (n <= 0) return;
    const long long n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_or_zero_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4, skip,
                                                                    value);
    check("copy_or_zero_from_mapped");
}

namespace {
__global__ void word_copy_list_kernel(WordCopyList l) {
    const WordCopy e = l.e[blockIdx.x];
    for (int i = threadIdx.x; i < e.n; i += blockDim.x) e.dst[i] = e.src[i];
}
}  // namespace

void word_copy_list(const WordCopyList& l, void* stream) {
    if (l.n <= 0) return;
    word_copy_list_kernel<<<l.n, 128, 0, (cudaStream_t) stream>>>(l);
    check("word_copy_list");
}

void embedding_gather_dev(const uint8_t* codes, const float* scales, const float* offsets, const int32_t* tokens,
                          int n_tok, int64_t n, int code_bits, int code_bias, int group_elems, uint64_t row_codes,
                          uint64_t row_groups, float* out, void* stream) {
    for (int base = 0; base < n_tok;) {
        const int nb = n_tok - base < 65535 ? n_tok - base : 65535;
        embedding_gather_dev_kernel<<<dim3((unsigned) ((n + 255) / 256), (unsigned) nb), 256, 0,
                                      (cudaStream_t) stream>>>(codes, scales, offsets, tokens + base, n, code_bits,
                                                               code_bias, group_elems, row_codes, row_groups,
                                                               out + (size_t) base * n);
        base += nb;
    }
    check("embedding_gather_dev");
}

void broadcast_streams(const float* x, float* R, int64_t n_embd, int hc, int n_tok, void* stream) {
    broadcast_streams_kernel<<<dim3((unsigned) ((n_embd * hc + 255) / 256), (unsigned) n_tok), 256, 0,
                               (cudaStream_t) stream>>>(x, R, n_embd, hc);
    check("broadcast_streams");
}

void copy_indexed(float* dst, const float* src, int64_t stride, const int32_t* index, int64_t n, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    copy_indexed_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(dst, src, stride, index, n);
    check("copy_indexed");
}

void ple_hist_gather(float* work, float* const* slots, const SegRow* rows, int64_t n, int n_rows, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    ple_hist_seg_kernel<<<dim3(blocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(work, slots, rows, n, 0);
    check("ple_hist_gather");
}

void ple_hist_scatter(float* const* slots, const float* work, const SegRow* rows, int64_t n, int n_rows, void* stream) {
    const unsigned blocks = (unsigned) ((n + 255) / 256 < 64 ? (n + 255) / 256 : 64);
    ple_hist_seg_kernel<<<dim3(blocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>((float*) work, slots, rows, n, 1);
    check("ple_hist_scatter");
}

// a GPU timestamp (ns, %globaltimer) into buf[i] - the verify window's stage profiler
namespace { __global__ void gpu_stamp_kernel(unsigned long long* buf, int i) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    buf[i] = t;
} }
void gpu_stamp(unsigned long long* buf, int i, void* stream) {
    gpu_stamp_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(buf, i);
}

namespace {
// *done = seq, after every earlier write of this thread is visible to the host
__device__ __forceinline__ void release_sys(uint32_t* done, uint32_t seq) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(done), "r"(seq) : "memory");
}
__global__ void copy_bytes_from_mapped_kernel(unsigned char* dst, const unsigned char* src, size_t n) {
    pdl_wait();
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

__device__ __forceinline__ void stage_selector_row(int slot, const int32_t* ids, int32_t* old_ids, int32_t* col_of,
                                                   int base, int rank, const uint16_t* pred_all, const uint16_t* succ_all,
                                                   uint16_t* pred, uint16_t* succ) {
    const int token = ids[slot], col = base + slot;
    if (threadIdx.x == 0) {
        // A refresh may move an old token to another slot. Only retire its own mapping.
        const int old = old_ids[slot];
        if (old >= 0) atomicCAS(col_of + old, col, -1);
        old_ids[slot] = token;
        atomicExch(col_of + token, col);
    }
    for (int i = threadIdx.x; i < rank; i += blockDim.x) {
        pred[(size_t) col * rank + i] = pred_all[(size_t) token * rank + i];
        succ[(size_t) col * rank + i] = succ_all[(size_t) token * rank + i];
    }
}

__global__ void stage_selector_kernel(const int32_t* ids, int32_t* old_ids, int32_t* col_of, int base, int first, int rank,
                                      const uint16_t* pred_all, const uint16_t* succ_all, uint16_t* pred, uint16_t* succ) {
    stage_selector_row(first + blockIdx.x, ids, old_ids, col_of, base, rank, pred_all, succ_all, pred, succ);
}

__global__ void draft_finish_signal_kernel(const int32_t* ids_src, const float* conf_src, int32_t* ids_dst, float* conf_dst, int n,
                                           uint32_t* done, const uint32_t* seq_src) {
    pdl_wait();
    for (int i = 0; i < n; ++i) {
        ids_dst[i] = ids_src[i];
        conf_dst[i] = conf_src[i];
    }
    release_sys(done, *(const volatile uint32_t*) seq_src);
}
}  // namespace

void copy_bytes_from_mapped(void* dst, const void* src, size_t n, void* stream) {
    if (n == 0) return;
    launch_pdl(copy_bytes_from_mapped_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream, static_cast<unsigned char*>(dst),
               static_cast<const unsigned char*>(src), n);
    check("copy_bytes_from_mapped");
}

void stage_selector(const int32_t* ids, int32_t* old_ids, int32_t* col_of, int base, int first, int n, int rank,
                    const uint16_t* pred_all, const uint16_t* succ_all, uint16_t* pred, uint16_t* succ, void* stream) {
    stage_selector_kernel<<<n, 256, 0, (cudaStream_t) stream>>>(ids, old_ids, col_of, base, first, rank, pred_all, succ_all,
                                                               pred, succ);
    check("stage_selector");
}

void draft_finish_signal(const int32_t* ids_src, const float* conf_src, int32_t* ids_dst, float* conf_dst, int n, uint32_t* done,
                         const uint32_t* seq_src, void* stream) {
    launch_pdl(draft_finish_signal_kernel, dim3(1), dim3(1), 0, (cudaStream_t) stream, ids_src, conf_src, ids_dst, conf_dst, n, done,
               seq_src);
    check("draft_finish_signal");
}

namespace {
constexpr int kForkBlocksPerLayer = 16, kForkHeadBlocks = 64;

template <class T>
__device__ void move_fork_row(T* base, int n, int src, int dst, int part = 0, int parts = 1) {
    for (int j = part * blockDim.x + threadIdx.x; j < n; j += parts * blockDim.x)
        base[(size_t) dst * n + j] = base[(size_t) src * n + j];
}

__global__ void compact_fork_kernel(const __grid_constant__ ForkRows p) {
    const int b = blockIdx.x, src = p.from, dst = p.to;
    if (b < p.layers * kForkBlocksPerLayer) {
        const int base = (b / kForkBlocksPerLayer) * p.mt, part = b % kForkBlocksPerLayer;
        move_fork_row(p.h, p.channels, base + src, base + dst, part, kForkBlocksPerLayer);
        move_fork_row(p.qkv, p.channels, base + src, base + dst, part, kForkBlocksPerLayer);
        if (part == 0) {
            move_fork_row(p.gate, p.heads, base + src, base + dst);
            move_fork_row(p.beta, p.heads, base + src, base + dst);
        }
        return;
    }
    const int i = b - p.layers * kForkBlocksPerLayer;
    if (i < p.qsa) {
        move_fork_row(p.index, p.index_dim, i * p.mt + src, i * p.mt + dst);
        const auto& r = p.pool[i];
        for (int h = 0; h < p.kv_heads; ++h) {
            const auto row = [&](int t) {
                const int cell = p.first + t;
                return (r.table[cell / p.page] * p.kv_heads + h) * p.page + cell % p.page;
            };
            const int a = row(src), d = row(dst);
            if (p.nvfp4_row_bytes > 0) {
                move_fork_row(r.k4, p.nvfp4_row_bytes, a, d);
                move_fork_row(r.v4, p.nvfp4_row_bytes, a, d);
            } else {
                move_fork_row(r.k, p.width, a, d);
                move_fork_row(r.v, p.width, a, d);
                move_fork_row(r.ks, p.width / 64, a, d);
                move_fork_row(r.vs, p.width / 64, a, d);
            }
        }
        return;
    }
    const int part = i - p.qsa;
    move_fork_row(p.mixed, p.dim, src, dst, part, kForkHeadBlocks);
    move_fork_row(p.logits, p.vocab, src, dst, part, kForkHeadBlocks);
    move_fork_row(p.history, p.history_dim, src, dst, part, kForkHeadBlocks);
    move_fork_row(p.taps, p.tap_dim, src, dst, part, kForkHeadBlocks);
}
}  // namespace

void compact_fork(ForkRows p, void* stream) {
    const int blocks = p.layers * kForkBlocksPerLayer + p.qsa + kForkHeadBlocks;
    compact_fork_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(p);
    check("compact_fork");
}

}  // namespace basalt::kernels
