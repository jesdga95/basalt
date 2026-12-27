// src/models/ernie55/dspark.cpp - ERNIE-5.5-Flash DSpark speculative drafter runtime.
#include "models/ernie55/dspark.hpp"
#include "models/ernie55/dspark_internal.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/models/ernie55/kernels.hpp"
#include "basalt/platform/clock.hpp"
#include "models/ernie55/model.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <string_view>
#include <vector>

namespace basalt::models::ernie55 {

ErnieDsparkDrafter::ErnieDsparkDrafter(std::unique_ptr<Impl> p) : p_(std::move(p)) {}
ErnieDsparkDrafter::~ErnieDsparkDrafter() = default;

std::unique_ptr<ErnieDsparkDrafter> ErnieDsparkDrafter::plan_load(const ErnieModel& main, int file_handle,
                                                                  core::LoadPlan& reads, int max_windows,
                                                                  int gpu_cache_per_stage, std::string& err) {
    const Pack& pack = main.pack();
    if (!pack.dspark.present) {
        err = "ernie55 dspark: pack has no dspark section";
        return nullptr;
    }
    auto p = std::make_unique<Impl>();
    p->main = &main;
    p->g = pack.geo;
    p->dp = pack.dspark;
    // gpu-mode split: the drafter rides with the head card, whose layers' caches and selections it reads
    p->device = main.card_device(main.head_card());
    core::OnDevice here(p->device);

    if (p->dp.block_size <= 0 || p->dp.block_size > kDsparkBlock) {
        err = "ernie55 dspark: unsupported block_size " + std::to_string(p->dp.block_size);
        return nullptr;
    }

    p->rope = rope_table_plain(p->dp.rope_theta);

    if (!kernels::cpu::native_fmt(kTypeMXFP4, kTypeMXFP4, p->g.n_latent, p->g.n_ff_exp, p->nat_fmt, err)) {
        err = "ernie55 dspark: " + err;
        return nullptr;
    }
    p->nat_fmt.gate_softcap = p->g.gate_softcap;
    p->nat_fmt.up_softcap = p->g.up_softcap;
    p->gpu_lay = kernels::native_expert_layout(kTypeMXFP4, kTypeMXFP4, p->g.n_latent, p->g.n_ff_exp, 0.0f);
    p->gpu_lay.gate_softcap = p->g.gate_softcap;
    p->gpu_lay.up_softcap = p->g.up_softcap;

    // Allocate optional per-stage lossless GPU-0 hot-expert LRU cache
    const int cache_cap = std::clamp(gpu_cache_per_stage, 0, p->dp.n_expert);
    p->gpu_cache.resize((size_t) p->dp.n_stages);
    for (int s = 0; s < p->dp.n_stages; ++s) {
        p->gpu_cache[(size_t) s].init(cache_cap, p->dp.n_expert, p->dp.blob_bytes);
        if (cache_cap > 0) {
            const size_t pool_bytes = (size_t) cache_cap * p->dp.blob_bytes;
            if (!ck(cudaMalloc(&p->gpu_cache[(size_t) s].dev_pool, pool_bytes), "dspark gpu cache", err))
                return nullptr;
            p->dev_bytes += pool_bytes;
        }
    }

    if (!ck(cudaStreamCreate(&p->stream), "stream", err) ||
        !ck(cudaEventCreateWithFlags(&p->sync_ev, cudaEventDisableTiming), "event", err) ||
        !ck(cudaEventCreateWithFlags(&p->ids_ev, cudaEventDisableTiming), "event", err) ||
        !ck(cudaEventCreateWithFlags(&p->hint_ev, cudaEventDisableTiming), "event", err))
        return nullptr;
    if (cache_cap > 0) {
        if (!ck(cudaStreamCreateWithFlags(&p->promote_stream, cudaStreamNonBlocking), "promote_stream", err) ||
            !ck(cudaEventCreateWithFlags(&p->stage_gpu_ev, cudaEventDisableTiming), "stage_gpu_ev", err))
            return nullptr;
        p->promote_ev.resize((size_t) p->dp.n_stages, nullptr);
        p->promote_active.assign((size_t) p->dp.n_stages, false);
        for (int s = 0; s < p->dp.n_stages; ++s) {
            if (!ck(cudaEventCreateWithFlags(&p->promote_ev[(size_t) s], cudaEventDisableTiming), "promote_ev", err))
                return nullptr;
        }
    }
    if (cublasCreate(&p->cublas) != CUBLAS_STATUS_SUCCESS) {
        err = "ernie55 dspark: cublasCreate failed";
        return nullptr;
    }
    cublasSetStream(p->cublas, p->stream);

    // Load dense tensors: markov_w1 to host RAM (BF16), everything else to GPU 0
    p->h_conf_w_tail.assign((size_t) p->dp.markov_rank, 0.0f);   // the confidence tail, filled with the weight below
    for (const auto& [name, t] : p->dp.tensors) {
        if (name == "markov_w1.weight") {
            if (t.type != kTypeBF16 || t.shape.size() != 2 || t.shape[0] != (uint64_t) p->dp.markov_rank ||
                t.shape[1] != (uint64_t) p->g.n_vocab) {
                err = "ernie55 dspark: markov_w1.weight shape/type mismatch";
                return nullptr;
            }
            p->markov_w1.resize(t.bytes / 2);
            core::LoadItem it;
            it.file = file_handle;
            it.off = t.offset;
            it.bytes = t.bytes;
            it.host = reinterpret_cast<uint8_t*>(p->markov_w1.data());
            reads.add(it);
            continue;
        }
        DevTensor d;
        d.type = t.type;
        d.bytes = t.bytes;
        d.shape = t.shape;
        // Pack stage routers as BF16 via Bf16High only when every F32 element is an exact BF16 value.
        const std::string_view suffix = "ffn_gate_inp.weight";
        bool router_bf16 = false;
        if (t.type == kTypeF32 && name.size() > suffix.size() &&
            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
            if (!f32_range_is_bf16(main.fd(), t.offset, t.bytes, router_bf16, err)) return nullptr;
        }
        if (router_bf16) {
            d.type = kTypeBF16;
            d.bytes = t.bytes / 2;
        }
        const uint64_t pad = (d.type == kTypeQ8_0) ? 256 : 0;
        if (!ck(cudaMalloc(&d.ptr, d.bytes + pad), name.c_str(), err)) return nullptr;
        if (pad) cudaMemset((uint8_t*) d.ptr + d.bytes, 0, pad);
        core::LoadItem it;
        it.file = file_handle;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = d.ptr;
        it.device = p->device;
        if (router_bf16) it.conv = core::Conv::Bf16High;
        reads.add(it);
        if (name == "conf_proj.weight") {   // the markov tail of the confidence weight, as the host reads it too:
            core::LoadItem tail;            // a second copy of its last rank floats into pinned-less host RAM
            if (t.type != kTypeF32 || t.bytes < ((uint64_t) p->g.n_embd + (uint64_t) p->dp.markov_rank) * 4) {
                err = "ernie55 dspark: conf_proj.weight shape/type mismatch";
                return nullptr;
            }
            tail.file = file_handle;
            tail.off = t.offset + t.bytes - (uint64_t) p->dp.markov_rank * 4;
            tail.bytes = (uint64_t) p->dp.markov_rank * 4;
            tail.host = reinterpret_cast<uint8_t*>(p->h_conf_w_tail.data());
            reads.add(tail);
        }
        p->dev_bytes += d.bytes + pad;
        p->dev.emplace(name, std::move(d));
    }

    // Load all stage MXFP4 routed experts into host RAM; page-lock only when the GPU cache is enabled so promotions
    // transfer at full DMA bandwidth without locking 9.7 GiB of kernel RAM when gpu-cache=0.
    p->experts_bytes = p->dp.experts_bytes;
    uint8_t* exp_base = nullptr;
    if (p->dp.experts_bytes == 0) {
        // nothing to allocate
    } else if (cache_cap > 0 &&
               cudaHostAlloc(reinterpret_cast<void**>(&exp_base), p->dp.experts_bytes, cudaHostAllocDefault) == cudaSuccess) {
        p->experts_pinned = exp_base;
        exp_base = p->experts_pinned;
    } else {
        if (cache_cap > 0) {
            (void) cudaGetLastError();   // the declined pinning is handled: the same bytes go pageable, just copied slower
            basalt::log::info("basalt ernie55", "dspark: %.1f GiB of draft experts in pageable RAM (host pinning declined)",
                              (double) p->dp.experts_bytes / (double) (1ull << 30));
        }
        p->experts_fallback.resize(p->dp.experts_bytes);
        exp_base = p->experts_fallback.data();
    }
    {
        // Split into 64 MiB LoadItems for parallel pipelined reading
        constexpr uint64_t kChunk = 64ull << 20;
        uint64_t done = 0;
        while (done < p->dp.experts_bytes) {
            const uint64_t take = std::min(kChunk, p->dp.experts_bytes - done);
            core::LoadItem it;
            it.file = file_handle;
            it.off = p->dp.experts_offset + done;
            it.bytes = take;
            it.host = exp_base + done;
            reads.add(it);
            done += take;
        }
    }

    // Allocate per-session FP16 context rings
    const int nwin = std::max(1, max_windows);
    p->windows.resize((size_t) nwin);
    const size_t ring_elems = (size_t) kDsparkWinCap * (size_t) p->g.hca_head_dim;
    for (int w = 0; w < nwin; ++w) {
        p->windows[(size_t) w].ctx_ring.resize((size_t) p->dp.n_stages, nullptr);
        for (int s = 0; s < p->dp.n_stages; ++s) {
            if (!dalloc(p->windows[(size_t) w].ctx_ring[(size_t) s], ring_elems, "ctx_ring", err)) return nullptr;
            cudaMemsetAsync(p->windows[(size_t) w].ctx_ring[(size_t) s], 0, ring_elems * sizeof(uint16_t), p->stream);
            p->dev_bytes += ring_elems * sizeof(uint16_t);
        }
    }

    // Allocate device scratch buffers for max(block_size, kMaxInjectBatch) = 8 rows
    const int maxR = std::max(kDsparkBlock, kMaxInjectBatch);
    const int H = p->g.n_embd;
    const int q_dim = p->g.hca_heads * p->g.hca_head_dim;
    const int gate_dim = p->g.hca_o_groups * p->g.hca_o_lora;
    const int feat_dim = (int) p->dp.target_layers.size() * H;
    const int q8_cols_max = std::max({feat_dim, H, gate_dim, p->g.n_ff_exp, p->g.hca_q_lora, p->g.n_latent,
                                      p->dp.markov_rank});
    const int max_entries = maxR * p->g.n_used;

    if (!dalloc(p->d_pos, maxR, "d_pos", err) ||
        !dalloc(p->d_res_a, (size_t) maxR * kHcMult * H, "d_res_a", err) ||
        !dalloc(p->d_res_b, (size_t) maxR * kHcMult * H, "d_res_b", err) ||
        !dalloc(p->d_x_in, (size_t) maxR * std::max(H, (p->g.hca_heads / p->g.hca_o_groups) * p->g.hca_head_dim), "d_x_in", err) ||
        !dalloc(p->d_x_norm, (size_t) maxR * H, "d_x_norm", err) ||
        !dalloc(p->d_sub_out, (size_t) maxR * H, "d_sub_out", err) ||
        !dalloc(p->d_mhc_ws, mhc_workspace_bytes(maxR) / sizeof(float), "d_mhc_ws", err) ||
        !dalloc(p->d_mhc_coef, (size_t) maxR * kHcCoef, "d_mhc_coef", err) ||
        !dalloc(p->d_qr, (size_t) maxR * p->g.hca_q_lora, "d_qr", err) ||
        !dalloc(p->d_q, (size_t) maxR * q_dim, "d_q", err) ||
        !dalloc(p->d_kv, (size_t) maxR * p->g.hca_head_dim, "d_kv", err) ||
        !dalloc(p->d_attn_o, (size_t) maxR * q_dim, "d_attn_o", err) ||
        !dalloc(p->d_gate, (size_t) maxR * gate_dim, "d_gate", err) ||
        !dalloc(p->d_ff_g, (size_t) maxR * p->g.n_ff_exp, "d_ff_g", err) ||
        !dalloc(p->d_ff_u, (size_t) maxR * p->g.n_ff_exp, "d_ff_u", err) ||
        !dalloc(p->d_rlogits, (size_t) maxR * 2 * p->g.n_expert, "d_rlogits", err) ||
        !dalloc(p->d_exp_w, (size_t) max_entries, "d_exp_w", err) ||
        !dalloc(p->d_exp_ids, (size_t) max_entries, "d_exp_ids", err) ||
        !dalloc(p->d_hint_ids, (size_t) maxR * kDraftHintK, "d_hint_ids", err) ||
        !dalloc(p->d_hint_w, (size_t) maxR * kDraftHintK, "d_hint_w", err) ||
        !dalloc(p->d_x_lat, (size_t) maxR * p->g.n_latent, "d_x_lat", err) ||
        !dalloc(p->d_exp_out, (size_t) max_entries * p->g.n_latent, "d_exp_out", err) ||
        !dalloc(p->d_routed_out, (size_t) maxR * H, "d_routed_out", err) ||
        !dalloc(p->d_hcout, (size_t) maxR * H, "d_hcout", err) ||
        !dalloc(p->d_hnorm, (size_t) maxR * H, "d_hnorm", err) ||
        !dalloc(p->d_base_logits, (size_t) kDsparkBlock * (size_t) p->g.n_vocab, "d_base_logits", err) ||
        !dalloc(p->d_mbias, (size_t) p->g.n_vocab, "d_mbias", err) ||
        !dalloc(p->d_me, (size_t) p->dp.markov_rank, "d_me", err) ||
        !dalloc(p->d_amax_v, 256, "d_amax_v", err) ||
        !dalloc(p->d_amax_i, 256, "d_amax_i", err) ||
        !dalloc(p->d_tok, 1, "d_tok", err))
        return nullptr;

    // the widest input at maxR columns, or the attention output's eight groups at maxR columns each
    const int o_gin = p->g.hca_heads / p->g.hca_o_groups * p->g.hca_head_dim;
    const size_t q8_bytes = std::max(kernels::native_q8_1_bytes(q8_cols_max, maxR),
                                     kernels::native_q8_1_bytes(o_gin, 1) * (size_t) (p->g.hca_o_groups * maxR));
    const size_t exp_scratch = kernels::native_expert_scratch_bytes(max_entries, p->g.n_ff_exp);
    if (!ck(cudaMalloc(&p->d_xq, q8_bytes), "d_xq", err) ||
        !ck(cudaMalloc(&p->d_exp_scratch, exp_scratch), "d_exp_scratch", err) ||
        !dalloc(p->d_conf_h, kDsparkBlock, "d_conf_h", err) ||
        !dalloc(p->d_mhc_cnt, kDsparkBlock, "d_mhc_cnt", err) ||
        !dalloc(p->d_grp_ptr, max_entries, "d_grp_ptr", err) ||
        !dalloc(p->d_grp_start, max_entries + 1, "d_grp_start", err) ||
        !dalloc(p->d_n_groups, 1, "d_n_groups", err) ||
        !dalloc(p->d_ent_dst, max_entries, "d_ent_dst", err) ||
        !dalloc(p->d_ent_tok, max_entries, "d_ent_tok", err))
        return nullptr;
    // Pinned host staging buffers
    if (!ck(cudaHostAlloc(&p->h_emb, (size_t) maxR * H * sizeof(float), cudaHostAllocPortable), "h_emb", err) ||
        !ck(cudaHostAlloc(&p->h_x_lat, (size_t) maxR * p->g.n_latent * sizeof(float), cudaHostAllocPortable), "h_x_lat", err) ||
        !ck(cudaHostAlloc(&p->h_exp_out, (size_t) max_entries * p->g.n_latent * sizeof(float), cudaHostAllocPortable), "h_exp_out", err) ||
        !ck(cudaHostAlloc(&p->h_exp_ids, (size_t) max_entries * sizeof(int32_t), cudaHostAllocPortable), "h_exp_ids", err) ||
        !ck(cudaHostAlloc(&p->h_hint_ids, (size_t) maxR * kDraftHintK * sizeof(int32_t), cudaHostAllocPortable), "h_hint_ids", err) ||
        !ck(cudaHostAlloc(&p->h_me, (size_t) p->dp.markov_rank * sizeof(float), cudaHostAllocPortable), "h_me", err) ||
        !ck(cudaHostAlloc(&p->h_tok, sizeof(int32_t), cudaHostAllocPortable), "h_tok", err) ||
        !ck(cudaHostAlloc(&p->h_conf_h, (size_t) kDsparkBlock * sizeof(float), cudaHostAllocPortable), "h_conf_h", err) ||
        !ck(cudaHostAlloc(&p->h_grp_ptr, (size_t) max_entries * sizeof(unsigned long long), cudaHostAllocPortable), "h_grp_ptr", err) ||
        !ck(cudaHostAlloc(&p->h_grp_start, (size_t) (max_entries + 1) * sizeof(int32_t), cudaHostAllocPortable), "h_grp_start", err) ||
        !ck(cudaHostAlloc(&p->h_n_groups, sizeof(int32_t), cudaHostAllocPortable), "h_n_groups", err) ||
        !ck(cudaHostAlloc(&p->h_ent_dst, (size_t) max_entries * sizeof(int32_t), cudaHostAllocPortable), "h_ent_dst", err) ||
        !ck(cudaHostAlloc(&p->h_ent_tok, (size_t) max_entries * sizeof(int32_t), cudaHostAllocPortable), "h_ent_tok", err) ||
        !ck(cudaEventCreateWithFlags(&p->conf_h_ev, cudaEventDisableTiming), "conf_h_ev", err))
        return nullptr;
    (void) cudaMemset(p->d_mhc_cnt, 0, (size_t) kDsparkBlock * sizeof(unsigned));   // mhc_pre_norm's counters, left zeroed
    p->h_nact.resize((size_t) maxR * p->nat_fmt.act_bytes);

    return std::unique_ptr<ErnieDsparkDrafter>(new ErnieDsparkDrafter(std::move(p)));
}

uint64_t ErnieDsparkDrafter::device_weight_bytes(const Pack& pack, int gpu_cache_per_stage) {
    uint64_t bytes = 0;
    for (const auto& [name, t] : pack.dspark.tensors) {
        if (name == "markov_w1.weight") continue;   // that one stays in host RAM, as plan_load reads it
        // routers load as BF16 when every F32 element is exact (plan_load checks; the split counts it as it loads)
        const std::string_view suffix = "ffn_gate_inp.weight";
        const bool router = t.type == kTypeF32 && name.size() > suffix.size() &&
                            name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
        bytes += router && t.bytes >= 2 ? t.bytes / 2 : t.bytes;
    }
    const int cap = std::clamp(gpu_cache_per_stage, 0, pack.dspark.n_expert);
    if (cap > 0 && pack.dspark.n_stages > 0)
        bytes += (uint64_t) pack.dspark.n_stages * (uint64_t) cap * pack.dspark.blob_bytes;
    // its device scratch pool and per-window context rings (plan_load's d_* buffers and ctx_ring) ride beside the
    // weights: count a fixed headroom for them, as deepseek41 prices its drafter's kDrafterScratch
    constexpr uint64_t kDsparkScratchBytes = 256ull << 20;
    return bytes + kDsparkScratchBytes;
}

int ErnieDsparkDrafter::open_window() {
    if (p_->next_win >= (int) p_->windows.size()) return -1;
    return p_->next_win++;
}

int ErnieDsparkDrafter::feature_slot(int layer) const {
    for (size_t i = 0; i < p_->dp.target_layers.size(); ++i)
        if (p_->dp.target_layers[i] == layer) return (int) i;
    return -1;
}

int ErnieDsparkDrafter::feature_floats() const { return (int) p_->dp.target_layers.size() * p_->g.n_embd; }
int ErnieDsparkDrafter::block_size() const { return p_->dp.block_size; }
int ErnieDsparkDrafter::n_stages() const { return p_->dp.n_stages; }
uint64_t ErnieDsparkDrafter::device_bytes() const { return p_->dev_bytes; }
uint64_t ErnieDsparkDrafter::host_bytes() const {
    return (uint64_t) p_->markov_w1.size() * 2 + (size_t) p_->experts_bytes;
}

void ErnieDsparkDrafter::forget_from(int w, int64_t pos) {
    if (w < 0 || w >= (int) p_->windows.size()) return;
    auto& win = p_->windows[(size_t) w];
    if (pos <= win.ctx_start) {
        win.ctx_start = pos;
        win.ctx_end = pos;
    } else if (pos < win.ctx_end) {
        win.ctx_end = pos;
    }
}

void ErnieDsparkDrafter::reset(int w) {
    if (w < 0 || w >= (int) p_->windows.size()) return;
    if (p_->pending_w == w) {   // a reset window's pending drafts describe rows that no longer exist: drop them
        p_->pending_n_gen = 0;
        p_->pending_w = -1;
    }
    auto& win = p_->windows[(size_t) w];
    win.ctx_start = 0;
    win.ctx_end = 0;
}

bool ErnieDsparkDrafter::inject_device(int w, int64_t pos0, int n_rows, const float* d_features, void* stream,
                                       std::string& err) {
    if (n_rows <= 0) return true;
    if (w < 0 || w >= (int) p_->windows.size()) {
        err = "ernie55 dspark: invalid window";
        return false;
    }
    core::OnDevice here(p_->device);
    cudaStream_t st = (cudaStream_t) stream;
    const DevTensor *fproj = p_->req("feature_proj.weight", err),
                    *fnorm = p_->req("feature_norm.weight", err);
    if (!fproj || !fnorm) return false;

    const int H = p_->g.n_embd;
    const int F = feature_floats();
    auto& win = p_->windows[(size_t) w];

    for (int r0 = 0; r0 < n_rows; r0 += kMaxInjectBatch) {
        const int tw = std::min(kMaxInjectBatch, n_rows - r0);
        const float* fslice = d_features + (size_t) r0 * (size_t) F;
        p_->matmul_q8_on(fproj, fslice, p_->d_x_norm, F, H, tw, st);
        kernels::rms_norm_rows(p_->d_x_norm, (const float*) fnorm->ptr, tw, H, p_->g.rms_eps, p_->d_x_norm, st);
        for (int s = 0; s < p_->dp.n_stages; ++s) {
            const DevTensor *wkv = p_->req(s, "attn_kv.weight", err),
                            *kvn = p_->req(s, "attn_kv_a_norm.weight", err);
            if (!wkv || !kvn) return false;
            p_->matmul_q8_on(wkv, p_->d_x_norm, p_->d_kv, H, p_->g.hca_head_dim, tw, st);
            dspark_kv_ctx_store(p_->d_kv, (const float*) kvn->ptr, pos0 + r0, tw, p_->g.hca_head_dim, kDsparkWinCap,
                                p_->g.rms_eps, p_->rope, win.ctx_ring[(size_t) s], st);
        }
    }

    if (win.ctx_end == 0 && pos0 > 0) win.ctx_start = pos0;
    else if (pos0 > win.ctx_end) win.ctx_start = pos0;
    win.ctx_end = pos0 + n_rows;
    if (win.ctx_end - win.ctx_start > kDsparkWinCap) win.ctx_start = win.ctx_end - kDsparkWinCap;
    return true;
}

}  // namespace basalt::models::ernie55
