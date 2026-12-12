// src/models/ernie55/dspark_internal.hpp - the DSpark drafter's private implementation: its helpers, stage cache and Impl.
#pragma once

#include "models/ernie55/dspark.hpp"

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
#include "models/ernie55/model.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <string_view>
#include <vector>

namespace basalt::models::ernie55 {

// The drafter's own helpers and types: their namespace keeps these names apart from the same names in the model's
// other files (the session's ck and dalloc).
namespace dspark_detail {

// The drafter's routed experts: the top 4 of the main model's 10 by the same router (renormalized). A draft only has to
// be accepted, and skipping the lower-ranked RAM experts cuts draft host reads while keeping acceptance steady.
constexpr int kDraftTopK = 4;
// A stage's hint for the next one (its router over this stage's router input): the experts a row it names, the
// likeliest first, and the ones the pool warms at most (each L3 group its rows) while the card runs the next stage up
// to its router.
constexpr int kDraftHintK = 8;
constexpr int kDraftWarm = 6;

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeBF16 = 30;
constexpr int kTypeF32 = 0;
constexpr int kTypeMXFP4 = 39;
constexpr int kMaxInjectBatch = 8;

inline float bf16_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t) u << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    err = std::string("ernie55 dspark: ") + what + ": " + cudaGetErrorString(e);
    return false;
}

template <typename T>
bool dalloc(T*& p, size_t count, const char* what, std::string& err) {
    p = nullptr;
    if (count == 0) return true;
    return ck(cudaMalloc(&p, count * sizeof(T)), what, err);
}

template <typename T>
void dfree(T*& p) {
    if (p) { cudaFree(p); p = nullptr; }
}

struct Window {
    std::vector<uint16_t*> ctx_ring;   ///< [n_stages], each [kDsparkWinCap, head_dim] FP16
    int64_t ctx_start = 0;
    int64_t ctx_end = 0;
};

// Per-stage lossless LRU cache of hot MXFP4 routed experts on GPU 0 (100% of experts remain routable via CPU RAM).
struct StageGpuCache {
    uint8_t* dev_pool = nullptr;
    int capacity = 0;
    size_t blob_bytes = 0;
    std::vector<int32_t> slot_of;    ///< [n_expert] -> slot index or -1
    std::vector<int32_t> owner;      ///< [capacity] -> expert id or -1
    std::vector<uint64_t> last_use;  ///< [capacity] -> monotonic tick
    std::vector<uint32_t> miss_cnt;  ///< [n_expert] -> misses seen (admit on 2nd use)
    uint64_t tick = 0;

    void init(int cap, int n_exp, size_t blob) {
        capacity = cap;
        blob_bytes = blob;
        slot_of.assign((size_t) n_exp, -1);
        owner.assign((size_t) cap, -1);
        last_use.assign((size_t) cap, 0);
        miss_cnt.assign((size_t) n_exp, 0);
        tick = 0;
    }

    uint8_t* lookup(int e) {
        if (capacity <= 0) return nullptr;
        const int sl = slot_of[(size_t) e];
        if (sl < 0) return nullptr;
        last_use[(size_t) sl] = ++tick;
        return dev_pool + (size_t) sl * blob_bytes;
    }

    int alloc_victim(int e) {
        if (capacity <= 0) return -1;
        if (slot_of[(size_t) e] >= 0) return slot_of[(size_t) e];
        int victim = 0;
        uint64_t best_t = UINT64_MAX;
        for (int i = 0; i < capacity; ++i) {
            if (owner[(size_t) i] < 0) { victim = i; break; }
            if (last_use[(size_t) i] < best_t) { best_t = last_use[(size_t) i]; victim = i; }
        }
        if (owner[(size_t) victim] >= 0) slot_of[(size_t) owner[(size_t) victim]] = -1;
        owner[(size_t) victim] = e;
        slot_of[(size_t) e] = victim;
        last_use[(size_t) victim] = ++tick;
        return victim;
    }
};

}  // namespace dspark_detail
using namespace dspark_detail;

struct ErnieDsparkDrafter::Impl {
    const ErnieModel* main = nullptr;
    Geometry g;
    DsparkPack dp;
    int device = 0;
    RopeTable rope{};

    std::map<std::string, DevTensor> dev;
    uint64_t dev_bytes = 0;
    std::vector<uint16_t> markov_w1;    ///< BF16 [n_vocab, markov_rank] in host RAM
    uint8_t* experts_pinned = nullptr;       ///< MXFP4 [n_stages, n_expert, blob_bytes] in page-locked host RAM
    std::vector<uint8_t> experts_fallback;   ///< the same bytes in pageable RAM when cudaHostAlloc declines
    uint64_t experts_bytes = 0;              ///< the size of either
    uint8_t* experts_data() { return experts_pinned ? experts_pinned : experts_fallback.data(); }
    kernels::cpu::NativeFmt nat_fmt{};
    kernels::NativeExpertLayout gpu_lay{};
    std::vector<StageGpuCache> gpu_cache;

    std::vector<Window> windows;
    int next_win = 0;

    cudaStream_t stream = nullptr;
    cudaStream_t promote_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cudaEvent_t sync_ev = nullptr;
    cudaEvent_t ids_ev = nullptr, hint_ev = nullptr;   // a stage's choices and inputs on the host; its hint there
    cudaEvent_t stage_gpu_ev = nullptr;
    std::vector<cudaEvent_t> promote_ev;
    std::vector<bool> promote_active;

    // Device scratch buffers sized for max(kDsparkBlock, kMaxInjectBatch) = 8 rows
    int32_t* d_pos = nullptr;
    float *d_res_a = nullptr, *d_res_b = nullptr, *d_x_in = nullptr, *d_x_norm = nullptr, *d_sub_out = nullptr;
    float *d_mhc_ws = nullptr, *d_mhc_coef = nullptr;
    float *d_qr = nullptr, *d_q = nullptr, *d_kv = nullptr;
    float *d_attn_o = nullptr, *d_gate = nullptr;
    float *d_ff_g = nullptr, *d_ff_u = nullptr;
    float *d_rlogits = nullptr, *d_exp_w = nullptr;
    int32_t* d_exp_ids = nullptr;
    int32_t* d_hint_ids = nullptr;
    float* d_hint_w = nullptr;
    float *d_x_lat = nullptr, *d_exp_out = nullptr, *d_routed_out = nullptr;
    float *d_hcout = nullptr, *d_hnorm = nullptr;
    float *d_base_logits = nullptr, *d_mbias = nullptr, *d_me = nullptr;
    float *d_amax_v = nullptr;
    int32_t *d_amax_i = nullptr, *d_tok = nullptr;
    void *d_xq = nullptr, *d_exp_scratch = nullptr;
    float *d_conf_h = nullptr;            ///< each row's head side of the confidence, draft_begin's conf_h launch
    unsigned* d_mhc_cnt = nullptr;        ///< mhc_pre_norm's per-row counters (zeroed once, left zeroed)
    unsigned long long* d_grp_ptr = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;

    // Pinned host staging buffers for fast GPU<->CPU transfers
    float* h_emb = nullptr;
    float* h_x_lat = nullptr;
    float* h_exp_out = nullptr;
    int32_t* h_exp_ids = nullptr;
    int32_t* h_hint_ids = nullptr;
    float* h_me = nullptr;
    int32_t* h_tok = nullptr;
    float* h_conf_h = nullptr;            ///< the D2H of d_conf_h, tiny enough to land beside the head's matmul
    unsigned long long* h_grp_ptr = nullptr;
    int32_t* h_grp_start = nullptr;
    int32_t* h_n_groups = nullptr;
    int32_t* h_ent_dst = nullptr;
    int32_t* h_ent_tok = nullptr;
    std::vector<float> h_conf_w_tail;     ///< conf_proj.weight's markov-rank tail, for the host's confidence
    cudaEvent_t conf_h_ev = nullptr;      ///< behind the conf_h copy, ahead of the LM head's matmul

    // A draft between its two calls: draft_begin's stages ran, draft_end finishes the markov chain
    int pending_n_gen = 0;                ///< 0: no draft pending
    int pending_w = -1;                   ///< the window the pending draft was drawn for
    int32_t pending_anchor = 0;
    std::chrono::steady_clock::time_point pending_t_start;
    std::vector<uint8_t> h_nact;

    // Diagnostics
    int64_t n_blocks = 0, cache_hits = 0, cache_lookups = 0;
    double total_draft_ms = 0.0;

    ~Impl() {
        core::OnDevice here(device);   // the drafter's tensors ride with its card (gpu-mode split: the head card)
        if (promote_stream) cudaStreamSynchronize(promote_stream);
        if (stream) cudaStreamSynchronize(stream);
        if (n_blocks > 0) {
            const double pct = cache_lookups > 0 ? 100.0 * (double) cache_hits / (double) cache_lookups : 0.0;
            basalt::log::info("basalt ernie55", "dspark stats: %lld blocks, %.2f ms/block, gpu-cache hit=%.1f%% (%lld/%lld)",
                              (long long) n_blocks, total_draft_ms / (double) n_blocks, pct,
                              (long long) cache_hits, (long long) cache_lookups);
        }
        for (cudaEvent_t ev : promote_ev)
            if (ev) cudaEventDestroy(ev);
        if (stage_gpu_ev) cudaEventDestroy(stage_gpu_ev);
        if (promote_stream) cudaStreamDestroy(promote_stream);
        for (auto& [k, t] : dev)
            if (t.ptr) cudaFree(t.ptr);
        if (experts_pinned) cudaFreeHost(experts_pinned);
        for (auto& c : gpu_cache) dfree(c.dev_pool);
        for (auto& w : windows)
            for (uint16_t* r : w.ctx_ring) dfree(r);
        dfree(d_pos); dfree(d_res_a); dfree(d_res_b); dfree(d_x_in); dfree(d_x_norm); dfree(d_sub_out);
        dfree(d_mhc_ws); dfree(d_mhc_coef); dfree(d_qr); dfree(d_q); dfree(d_kv);
        dfree(d_attn_o); dfree(d_gate);
        dfree(d_ff_g); dfree(d_ff_u); dfree(d_rlogits); dfree(d_exp_w); dfree(d_exp_ids);
        dfree(d_x_lat); dfree(d_exp_out); dfree(d_routed_out);
        dfree(d_hcout); dfree(d_hnorm); dfree(d_base_logits); dfree(d_mbias); dfree(d_me);
        dfree(d_amax_v); dfree(d_amax_i); dfree(d_tok); dfree(d_xq); dfree(d_exp_scratch);
        dfree(d_conf_h); dfree(d_mhc_cnt); dfree(d_grp_ptr); dfree(d_grp_start); dfree(d_n_groups); dfree(d_ent_dst); dfree(d_ent_tok);
        dfree(d_hint_ids); dfree(d_hint_w);
        if (h_hint_ids) cudaFreeHost(h_hint_ids);
        if (ids_ev) cudaEventDestroy(ids_ev);
        if (hint_ev) cudaEventDestroy(hint_ev);
        if (h_emb) cudaFreeHost(h_emb);
        if (h_x_lat) cudaFreeHost(h_x_lat);
        if (h_exp_out) cudaFreeHost(h_exp_out);
        if (h_exp_ids) cudaFreeHost(h_exp_ids);
        if (h_me) cudaFreeHost(h_me);
        if (h_tok) cudaFreeHost(h_tok);
        if (h_conf_h) cudaFreeHost(h_conf_h);
        if (h_grp_ptr) cudaFreeHost(h_grp_ptr);
        if (h_grp_start) cudaFreeHost(h_grp_start);
        if (h_n_groups) cudaFreeHost(h_n_groups);
        if (h_ent_dst) cudaFreeHost(h_ent_dst);
        if (h_ent_tok) cudaFreeHost(h_ent_tok);
        if (conf_h_ev) cudaEventDestroy(conf_h_ev);
        if (sync_ev) cudaEventDestroy(sync_ev);
        if (cublas) cublasDestroy(cublas);
        if (stream) cudaStreamDestroy(stream);
    }

    const DevTensor* req(const std::string& name, std::string& err) const {
        auto it = dev.find(name);
        if (it == dev.end()) {
            err = "ernie55 dspark: missing tensor " + name;
            return nullptr;
        }
        return &it->second;
    }

    const DevTensor* req(int s, const char* suf, std::string& err) const {
        return req("blk." + std::to_string(s) + "." + suf, err);
    }

    void matmul_q8_on(const DevTensor* w, const float* x, float* y, int n_in, int n_out, int T, cudaStream_t st) const {
        kernels::native_quantize_q8_1(x, d_xq, n_in, T, st);
        const Q8xMat m{w->ptr, d_xq, y, n_out};
        q8_mmvq(&m, 1, n_in, T, st);
    }

    void matmul_f32_on(const float* w, const float* x, float* y, int n_in, int n_out, int T, cublasHandle_t cb) const {
        const float alpha = 1.0f, beta = 0.0f;
        cublasSgemm(cb, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &alpha, w, n_in, x, n_in, &beta, y, n_out);
    }

    // A stage's choices and latent inputs to the host (behind its router and down projection), its own event behind them.
    void begin_stage(int B) {
        const int entries = B * kDraftTopK;
        cudaMemcpyAsync(h_exp_ids, d_exp_ids, (size_t) entries * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_x_lat, d_x_lat, (size_t) B * (size_t) g.n_latent * sizeof(float), cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(ids_ev, stream);
    }

    // Stage s + 1's routing predicted from stage s's router input (`x_norm`, B rows) to the host behind its own event.
    bool hint_stage(int s, const float* x_norm, int B, std::string& err) {
        const DevTensor *rg = req(s + 1, "ffn_gate_inp.weight", err), *rb = req(s + 1, "exp_probs_b.bias", err),
                        *rs = req(s + 1, "exp_probs_scale.weight", err);
        if (!rg || !rb || !rs) return false;
        if (rg->type != kTypeBF16) return true;
        kernels::bf16_gemv_fp32_mmvf_cols(x_norm, (const uint16_t*) rg->ptr, d_rlogits, g.n_embd, 2 * g.n_expert, B, stream);
        split_sigmoid_route(d_rlogits, (const float*) rb->ptr, (const float*) rs->ptr, B, g.n_expert, kDraftHintK,
                            g.norm_topk_prob, d_hint_ids, d_hint_w, stream);
        cudaMemcpyAsync(h_hint_ids, d_hint_ids, (size_t) B * kDraftHintK * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(hint_ev, stream);
        hint_rows = B;
        return true;
    }
    int hint_rows = 0;   // the rows of the hint queued for the next stage (0: none)

    // Once stage s's experts are done: the next stage's hinted experts, the likeliest first over the rows, read into
    // the pool's caches while the card runs that stage up to its router.
    bool warm_next(int s, kernels::cpu::ExpertPool* pool, std::string& err) {
        if (hint_rows <= 0 || pool->groups() < 2) return true;
        if (!ck(cudaEventSynchronize(hint_ev), "stage hint sync", err)) return false;
        const uint8_t* next_base = experts_data() + (size_t) (s + 1) * dp.stage_stride;
        int picked[kDraftWarm];
        int n = 0;
        pool->warm_clear();
        for (int j = 0; j < kDraftHintK && n < kDraftWarm; ++j)
            for (int r = 0; r < hint_rows && n < kDraftWarm; ++r) {
                const int e = h_hint_ids[r * kDraftHintK + j];
                if (e < 0 || e >= dp.n_expert || std::find(picked, picked + n, e) != picked + n) continue;
                picked[n++] = e;
                pool->warm_expert(nat_fmt, next_base + (size_t) e * dp.blob_bytes);
            }
        hint_rows = 0;
        pool->warm_start();
        return true;
    }

    bool run_stage_experts(int s, int B, std::string& err) {
        // the CPU pool: with a layer split both cards' tiers join the ONE pool card 0's tier owns (model.cpp's
        // tier_spec), so shared_tier() (card 0) always has it
        auto& st = main->shared_tier();
        if (!st.tier || !st.tier->pool()) {
            err = "ernie55 dspark: CPU expert pool not ready";
            return false;
        }
        kernels::cpu::ExpertPool* pool = st.tier->pool();
        const int K = kDraftTopK;
        const int L = g.n_latent;
        const int entries = B * K;

        if (!ck(cudaEventSynchronize(ids_ev), "stage expert D2H sync", err)) return false;

        // Deduplicate experts across the B block rows
        struct Slot {
            int expert = -1;
            int nt = 0;
            int tok[kernels::cpu::MAXT] = {};
            int row[kernels::cpu::MAXT] = {};
        };
        std::array<Slot, 128> slots{};
        int n_slots = 0;
        for (int t = 0; t < B; ++t) {
            for (int k = 0; k < K; ++k) {
                const int e = h_exp_ids[t * K + k];
                if (e < 0 || e >= dp.n_expert) {
                    err = "ernie55 dspark: routed expert id out of range";
                    return false;
                }
                int idx = -1;
                for (int i = 0; i < n_slots; ++i) {
                    if (slots[(size_t) i].expert == e) {
                        idx = i;
                        break;
                    }
                }
                if (idx < 0) {
                    idx = n_slots++;
                    slots[(size_t) idx].expert = e;
                    slots[(size_t) idx].nt = 0;
                }
                auto& sl = slots[(size_t) idx];
                sl.tok[sl.nt] = t;
                sl.row[sl.nt] = t * K + k;
                sl.nt++;
            }
        }

        // Partition distinct experts into GPU-0 LRU hits vs CPU-RAM misses
        StageGpuCache& cache = gpu_cache[(size_t) s];
        const uint8_t* stage_base = experts_data() + (size_t) s * dp.stage_stride;
        int n_gpu_grp = 0, n_gpu_ent = 0;
        std::array<kernels::cpu::ExpertJobMulti, 128> jobs{};
        int n_cpu_jobs = 0;
        std::array<int, 128> cpu_rows{};
        int n_cpu_rows = 0;
        std::array<int, 8> promote_ids{};
        int n_promote = 0;

        for (int i = 0; i < n_slots; ++i) {
            const auto& sl = slots[(size_t) i];
            ++cache_lookups;
            uint8_t* dev_blob = cache.lookup(sl.expert);
            if (dev_blob) {
                ++cache_hits;
                h_grp_ptr[(size_t) n_gpu_grp] = (unsigned long long) dev_blob;
                h_grp_start[(size_t) n_gpu_grp] = n_gpu_ent;
                for (int j = 0; j < sl.nt; ++j) {
                    h_ent_dst[(size_t) n_gpu_ent] = sl.row[j];
                    h_ent_tok[(size_t) n_gpu_ent] = sl.tok[j];
                    ++n_gpu_ent;
                }
                ++n_gpu_grp;
            } else {
                auto& jb = jobs[(size_t) n_cpu_jobs++];
                jb.blob = stage_base + (size_t) sl.expert * dp.blob_bytes;
                jb.nt = sl.nt;
                for (int j = 0; j < sl.nt; ++j) {
                    jb.nact[j] = h_nact.data() + (size_t) sl.tok[j] * nat_fmt.act_bytes;
                    jb.out[j] = h_exp_out + (size_t) sl.row[j] * L;
                    cpu_rows[(size_t) n_cpu_rows++] = sl.row[j];
                }
                if (cache.capacity > 0) {
                    const uint32_t m = ++cache.miss_cnt[(size_t) sl.expert];
                    if (m >= 2 && n_promote < 2) promote_ids[(size_t) n_promote++] = sl.expert;
                }
            }
        }
        h_grp_start[(size_t) n_gpu_grp] = n_gpu_ent;

        // 1. Launch GPU-0 grouped MXFP4 hits asynchronously FIRST so GPU & CPU overlap!
        if (n_gpu_grp > 0) {
            if (promote_stream && promote_active[(size_t) s]) {
                cudaStreamWaitEvent(stream, promote_ev[(size_t) s], 0);
                promote_active[(size_t) s] = false;
            }
            *h_n_groups = n_gpu_grp;
            kernels::native_quantize_q8_1(d_x_lat, d_xq, L, B, stream);
            cudaMemcpyAsync(d_grp_ptr, h_grp_ptr, (size_t) n_gpu_grp * sizeof(unsigned long long),
                            cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_grp_start, h_grp_start, (size_t) (n_gpu_grp + 1) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_n_groups, h_n_groups, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_ent_dst, h_ent_dst, (size_t) n_gpu_ent * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_ent_tok, h_ent_tok, (size_t) n_gpu_ent * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream);
            kernels::native_expert_grouped(gpu_lay, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                           n_gpu_grp, n_gpu_ent, d_xq, d_exp_scratch, d_exp_out, stream);
            if (promote_stream && n_promote > 0) cudaEventRecord(stage_gpu_ev, stream);
        }

        // 2. Run CPU-RAM misses in parallel on the 15-worker AVX-VNNI multi-row MXFP4 pool!
        if (n_cpu_jobs > 0) {
            for (int t = 0; t < B; ++t) {
                kernels::cpu::native_quant_act(nat_fmt, h_x_lat + (size_t) t * L,
                                               h_nact.data() + (size_t) t * nat_fmt.act_bytes);
            }
            pool->start_split_multi_native(nat_fmt, jobs.data(), n_cpu_jobs);   // the L3 groups' batch (warm_next)
            pool->finish_split_multi_native();

            if (n_gpu_grp == 0) {
                cudaMemcpyAsync(d_exp_out, h_exp_out, (size_t) entries * (size_t) L * sizeof(float),
                                cudaMemcpyHostToDevice, stream);
            } else {
                for (int i = 0; i < n_cpu_rows; ++i) {
                    const int row = cpu_rows[(size_t) i];
                    cudaMemcpyAsync(d_exp_out + (size_t) row * L, h_exp_out + (size_t) row * L,
                                    (size_t) L * sizeof(float), cudaMemcpyHostToDevice, stream);
                }
            }
        }

        if (s + 1 < dp.n_stages && !warm_next(s, pool, err)) return false;

        // 3. Promote up to 2 hot experts asynchronously on promote_stream once this stage's GPU reads finish
        if (n_promote > 0 && promote_stream) {
            if (n_gpu_grp > 0) cudaStreamWaitEvent(promote_stream, stage_gpu_ev, 0);
            bool copied = false;
            for (int i = 0; i < n_promote; ++i) {
                const int e = promote_ids[(size_t) i];
                const int sl = cache.alloc_victim(e);
                if (sl >= 0) {
                    cudaMemcpyAsync(cache.dev_pool + (size_t) sl * dp.blob_bytes,
                                    stage_base + (size_t) e * dp.blob_bytes, dp.blob_bytes,
                                    cudaMemcpyHostToDevice, promote_stream);
                    copied = true;
                }
            }
            if (copied) {
                cudaEventRecord(promote_ev[(size_t) s], promote_stream);
                promote_active[(size_t) s] = true;
            }
        }
        return true;
    }
};

}  // namespace basalt::models::ernie55
