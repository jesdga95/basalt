// src/models/deepseek41/prefill_ffn.cpp - the routed and shared experts over a chunk of prompt tokens. With gpu-mode
// split one instance runs one card's layers: its buffers live on that device and it stages experts from that card's tier.
//
// Routed: the (token, slot) pairs of the chunk are grouped by expert; each expert's blob is staged once (copied from the
// VRAM tier or the pinned RAM tier, else read from the file) and runs over all its tokens on the MMQ products (gate/up,
// clamped SwiGLU, down). Staging of one launch overlaps the products of the previous one. A second card computes its own
// experts and a share of the RAM ones, read over its own link, beside the main card (prefill::PeerShare); in a short chunk
// the CPU also takes RAM experts with few rows. Their rows join the main card's before the weighted sum. Shared: the dense
// matvec over columns of up to eight tokens.
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/prefill_ffn.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "models/deepseek41/stq_peer_prefill.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

using prefillp::kStageExperts;
constexpr int kReadThreads = 8;     // concurrent blob reads
constexpr int kSharedRows = 1024;   // tokens per shared-expert sub-chunk
constexpr int kCpuRows = 8;         // a RAM expert with this few rows in a short chunk may stay on the CPU
constexpr int kNvfp4 = 40;          // ggml's NVFP4: its blob ends in the FP32 scale tail
constexpr int kStqChunkRows = 2048; // row sub-chunk for STQ/EXL3 FP16 GEMM (fits inside xq1_/xq2_/gu_)
constexpr int kStqFusedRows = 24;   // experts with <= this many rows run fused exl3_expert_grouped (avoids 70 MiB FP16 materialization)

struct alignas(32) StqFusedPlan {
    unsigned long long ptr;
    int32_t start[2];
    int32_t ng;
};

inline bool is_exl3_type(int t) {
    return kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t);
}
inline bool layer_is_exl3(const ExpertLayer& el) {
    if (is_exl3_type(el.gu_type)) return true;
    for (int t : el.expert_gu_type)
        if (is_exl3_type(t)) return true;
    return false;
}

// The scale tails of a launch's experts (NVFP4 only), either via per-expert device pointers or strided staging blobs.
basalt::prefill::mmq::ClampedTails clamped_tails_of(const ExpertLayer& el, const void* const* w_ptrs,
                                                    const uint8_t* blobs, const int32_t* bounds, int n) {
    basalt::prefill::mmq::ClampedTails t;
    if (el.gu_type != kNvfp4) return t;
    t.ptrs = reinterpret_cast<const uint8_t* const*>(w_ptrs);
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

ExpertTails tails_of(const ExpertLayer& el, const uint8_t* blobs, const int32_t* bounds, int n) {
    ExpertTails t;
    if (el.gu_type != kNvfp4) return t;
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

class Impl final : public PrefillFfn {
public:
    Impl(const DsModel& m, LayerOps& ops, int cap, int card)
        : m_(m), g_(m.geo()), ops_(ops), cap_(cap), device_(m.card_device(card)), tier_lo_(m.tier_lo(card)) {}
    ~Impl() override {
        core::OnDevice here(device_);
        for (auto& p : stq_peers_)
            if (p) p->close();
        stop_prefetch();
        if (copy_) cudaStreamSynchronize(copy_);
        if (dq_st_) cudaStreamSynchronize(dq_st_);
        if (ids_st_) cudaStreamSynchronize(ids_st_);
        for (int i = 0; i < 2; ++i)
            if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
        for (int i = 0; i < 2; ++i) {
            if (dq_done_[i]) cudaEventDestroy(dq_done_[i]);
            if (dq_free_[i]) cudaEventDestroy(dq_free_[i]);
        }
        if (dq_st_) cudaStreamDestroy(dq_st_);
        if (blas_) cublasDestroy(blas_);
        for (cudaEvent_t e : pf_events_) cudaEventDestroy(e);
        for (const auto& o : pf_out_) cudaEventDestroy(o.first);
        for (Stage& b : stage_) {
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.done) cudaEventDestroy(b.done);
        }
        for (Stage& b : dstage_) {
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.done) cudaEventDestroy(b.done);
        }
        for (int i = 0; i < 2; ++i)
            if (h_done_[i]) cudaEventDestroy(h_done_[i]);
        if (ids_ev_in_) cudaEventDestroy(ids_ev_in_);
        if (ids_ev_out_) cudaEventDestroy(ids_ev_out_);
        if (ids_st_) cudaStreamDestroy(ids_st_);
        if (copy_) cudaStreamDestroy(copy_);
        for (void* p : dev_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
    }

    bool init(std::string& err) {
        core::OnDevice here(device_);
        namespace mmq = basalt::prefill::mmq;
        all_stq_ = !m_.pack().experts.empty();
        for (const ExpertLayer& e : m_.pack().experts) {
            if (layer_is_exl3(e)) {
                has_stq_ = true;
                continue;
            }
            all_stq_ = false;
            if (!mmq::fits(e.gu_type, 2 * g_.n_ff_exp) || !mmq::fits(e.d_type, g_.n_embd)) {
                err = "deepseek41: the prompt MMQ path does not cover an expert format of this pack";
                return false;
            }
        }
        // the host buffers were allocated with the tier, before it took the free RAM
        tier_tried_ = true;
        tier_ = ops_.expert_tier(err);
        if (!tier_) {
            if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
            return false;
        }
        PromptHost& host = m_.prompt_host();
        slot_ = host.slot;   // the products step from expert to expert in whole blocks of the layer's two formats
        const size_t K = (size_t) g_.n_used, n = (size_t) g_.n_embd;
        max_rows_ = prefillp::stage_rows(K, cap_);
        const size_t E = (size_t) cap_ * K, R = (size_t) max_rows_, ff = (size_t) g_.n_ff_exp;
        const size_t bnd_cap = 2 * (size_t) g_.n_expert + 16;
        // the largest q8 buffer either product reads; xq_tok_ holds the chunk's quantized inputs once per layer.
        // For STQ/EXL3 packs xq1_/xq2_ also double as the FP16 activation buffers for kStqChunkRows rows.
        const size_t xq1_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_embd),
                                                  has_stq_ ? (size_t) kStqChunkRows * n * 2 : 0);
        const size_t xq2_bytes = std::max<size_t>(mmq::q8_bytes((int64_t) R, g_.n_ff_exp),
                                                  has_stq_ ? (size_t) kStqChunkRows * ff * 2 : 0);
        bool ok = dev(xq1_, xq1_bytes) && dev(xq2_, xq2_bytes) &&
                  (all_stq_ ? dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t))
                            : (dev(xq_tok_, mmq::q8_bytes((int64_t) cap_, g_.n_embd)) &&
                               (!has_stq_ || dev(x_f16_, (size_t) cap_ * n * sizeof(uint16_t)))));
        const size_t gu_bytes = R * 2 * ff * 4;
        ok = ok && dev(gu_, gu_bytes);
        ok = ok && dev(ident_, E * 4) && dev(rows_, E * n * 4) && dev(map_, E * 4) && dev(sbnd_, 8 * 4) &&
             dev(bnd_all_, bnd_cap * 4);
        if (has_stq_) {
            stq_v8_plan_words_ = (12 * (size_t) g_.n_expert + 16) & ~size_t(1);   // 8-byte aligned per buf
            // Largest batched row count whose exl3_expert_grouped_v8 scratch fits in `gu_` (zero extra VRAM).
            int64_t lo = 0, hi = std::min<int64_t>((int64_t) E, 65535);
            while (lo < hi) {
                const int64_t mid = (lo + hi + 1) / 2;
                if (kernels::exl3_expert_scratch_bytes(mid, g_.n_embd, g_.n_ff_exp) <= gu_bytes) lo = mid;
                else hi = mid - 1;
            }
            stq_v8_max_rows_ = lo;
            ok = ok && dev(tok_all_, E * 4) &&
                 dev(stq_fused_scr_, kernels::exl3_expert_scratch_bytes(kStqFusedRows, g_.n_embd, g_.n_ff_exp)) &&
                 dev(stq_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
                 pin(h_fused_plan_, 2 * (size_t) g_.n_expert * sizeof(StqFusedPlan)) &&
                 dev(stq_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t)) &&
                 pin(h_v8_plan_, 2 * stq_v8_plan_words_ * sizeof(uint32_t));
            for (int i = 0; i < 2; ++i) {
                ok = ok && dev(dq_gu_[i], 2 * ff * n * sizeof(uint16_t)) &&
                     dev(dq_dn_[i], n * ff * sizeof(uint16_t)) &&
                     cudaEventCreateWithFlags(&dq_done_[i], cudaEventDisableTiming) == cudaSuccess &&
                     cudaEventCreateWithFlags(&dq_free_[i], cudaEventDisableTiming) == cudaSuccess;
            }
            ok = ok && cudaStreamCreateWithFlags(&dq_st_, cudaStreamNonBlocking) == cudaSuccess &&
                 cublasCreate(&blas_) == CUBLAS_STATUS_SUCCESS;
        }
        ok = ok && pin(h_ids_, E * 4);
        for (int i = 0; i < 2; ++i) {
            ok = ok && pin(h_tok_[i], E * 4) && pin(h_map_[i], E * 4) && pin(h_bnd_[i], bnd_cap * 4) &&
                 cudaEventCreateWithFlags(&h_done_[i], cudaEventDisableTiming) == cudaSuccess;
        }
        const size_t stage_cap = all_stq_ ? 1 : (size_t) kStageExperts;
        for (int i = 0; i < 2; ++i) {
            Stage& b = stage_[i];
            b.host = host.stage[i];
            ok = ok && dev(b.blobs, slot_ * stage_cap) && dev(b.tok, R * 4) &&
                 dev(b.w_gu, kStageExperts * sizeof(void*)) && dev(b.w_dn, kStageExperts * sizeof(void*)) &&
                 pin(b.h_w_gu, kStageExperts * sizeof(void*)) && pin(b.h_w_dn, kStageExperts * sizeof(void*)) &&
                 cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&ids_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&ids_ev_in_, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&ids_ev_out_, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            err = "out of memory for the prefill expert buffers";
            return false;
        }
        mmq::iota(ident_, (int64_t) E, nullptr);
        cudaDeviceSynchronize();
        // every tile the products may pick, on each card that runs them: a tile's first launch in a long chunk would wait
        // for the expert copies queued on the card
        std::vector<std::pair<int, int64_t>> routed, all;
        auto add = [](std::vector<std::pair<int, int64_t>>& v, int t, int64_t rows) {
            if (std::find(v.begin(), v.end(), std::make_pair(t, rows)) == v.end()) v.emplace_back(t, rows);
        };
        for (const ExpertLayer& e : m_.pack().experts) {
            if (layer_is_exl3(e)) continue;
            add(routed, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
            add(routed, e.d_type, g_.n_embd);
        }
        all = routed;
        const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
        const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                         {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
        for (int il = 0; il < g_.n_layers; ++il)
            for (const auto& [name, rows] : shexp)
                if (const DevTensor* t = m_.tensor(il, name); t && mmq::fits(t->type, rows)) add(all, t->type, rows);
        for (const auto& [t, rows] : all) mmq::load(t, rows);
        if (tier_->peer_share())   // every second card runs its block's prompt products
            for (const auto& p : tier_->peers()) {
                const core::OnDevice od(p->device());
                for (const auto& [t, rows] : routed) mmq::load(t, rows);
            }
        // --gpu-mode peer: every second card computes the STQ/EXL3 experts of the layers it holds beside the main
        // card. In --gpu-mode split the tier has no peer card, so this stays empty and the single-card path is
        // untouched; a card whose buffers do not fit falls back to the main card staging its experts.
        if (has_stq_ && tier_ && tier_->peer()) {
            uint64_t max_blob = 0;
            for (const ExpertLayer& e : m_.pack().experts) {
                if (!layer_is_exl3(e)) continue;
                for (int i = 0; i < g_.n_expert; ++i) max_blob = std::max<uint64_t>(max_blob, e.blob_size(i));
            }
            stq_peers_.resize(tier_->peers().size());
            for (size_t c = 0; c < tier_->peers().size(); ++c) {
                StqPeerPrefill::Dims dims;
                dims.main_device = device_;
                dims.peer_device = tier_->peers()[c]->device();
                dims.n_embd = g_.n_embd;
                dims.n_ff = g_.n_ff_exp;
                dims.max_tokens = cap_;
                dims.max_rows = (int64_t) cap_ * g_.n_used;
                dims.max_blob_bytes = max_blob;
                dims.peer_reserve_bytes = tier_->peer_reserve_bytes();
                auto sp = std::make_unique<StqPeerPrefill>();
                std::string pe;
                if (!sp->open(dims, pe)) {
                    basalt::log::warn("basalt deepseek41",
                                      "peer STQ prefill unavailable on card %d (%s): the main card stages those experts",
                                      dims.peer_device, pe.c_str());
                    continue;
                }
                stq_peers_[c] = std::move(sp);
            }
        }
        return true;
    }

    void chunk_layers(const std::vector<int>& tokens) override {
        core::OnDevice here(device_);
        if (ids_staged_layer_ >= 0) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        }
        run_layers_ = (int) tokens.size();
        layer_tokens_ = tokens;
    }

    void prepare_routed(int il, int T, const int32_t* ids, void* stream) override {
        core::OnDevice here(device_);
        cudaStream_t st = (cudaStream_t) stream;
        if (ids_staged_layer_ >= 0) cudaEventSynchronize(ids_ev_out_);
        cudaEventRecord(ids_ev_in_, st);
        cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0);
        cudaMemcpyAsync(h_ids_, ids, (size_t) T * (size_t) g_.n_used * 4, cudaMemcpyDeviceToHost, ids_st_);
        cudaEventRecord(ids_ev_out_, ids_st_);
        ids_staged_layer_ = il;
        ids_staged_tokens_ = T;
        if (il == tier_lo_) {
            stop_prefetch();
            ahead_ = false;
            ahead_primed_ = true;
            if (!has_stq_ && tier_ && (int64_t) T * g_.n_used >= prefillp::kAheadPairs) {
                ahead_ = start_ahead();
                if (ahead_) {
                    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
                    const int64_t target = std::min<int64_t>(prefillp::kAheadSlots, (int64_t) run_layers_ * G);
                    std::string ignored;
                    while (issued_ < target) {
                        if (!issue_next(ignored)) break;
                    }
                }
            }
        }
    }

    bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                std::string& err) override {
        core::OnDevice here(device_);
        namespace mmq = basalt::prefill::mmq;
        const int K = g_.n_used;
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        cudaStream_t st = (cudaStream_t) stream;
        if (!tier_ && !tier_tried_) {
            tier_tried_ = true;
            std::string terr;
            tier_ = ops_.expert_tier(terr);
            if (!tier_ && !terr.empty()) basalt::log::warn("basalt deepseek41", "prefill reads experts from the file (%s)", terr.c_str());
        }
        if (layer_is_exl3(el)) {
            ahead_primed_ = false;
            return routed_stq(il, T, x, ids, w, out, st, err);
        }
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        if (il == tier_lo_ && !ahead_primed_) {   // this card's first layer of the chunk: the read-ahead starts over
            stop_prefetch();
            ahead_ = false;
            if (tier_ && (int64_t) T * K >= prefillp::kAheadPairs) ahead_ = start_ahead();
        }
        ahead_primed_ = false;
        if (ahead_) return routed_ahead(il, T, x, ids, w, out, st, err);
        if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        } else {
            cudaStreamSynchronize(st);
            basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
        }
        const int buf = il & 1;
        cudaEventSynchronize(h_done_[buf]);
        int32_t* const map_h = h_map_[buf];
        std::vector<std::vector<int32_t>> by((size_t) g_.n_expert);   // pair = t * K + slot
        for (int e = 0; e < T * K; ++e) {
            if (h_ids_[e] < 0 || h_ids_[e] >= g_.n_expert) {
                err = "deepseek41: router returned a bad expert id";
                return false;
            }
            by[(size_t) h_ids_[e]].push_back(e);
        }
        std::vector<int> used;
        for (int e = 0; e < g_.n_expert; ++e)
            if (!by[(size_t) e].empty()) used.push_back(e);
        Share share;
        if (tier_ && !plan_share(il, T, x, by, used, share, map_h, stream, err)) return false;

        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
        if (!used.empty()) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

        // the main card's rows first, in launch order; the second card's and the CPU's blocks after them
        int64_t pos = 0;
        size_t bnd_off = 0;
        for (size_t b0 = 0; b0 < used.size();) {
            // experts of this launch: up to kStageExperts, up to max_rows_ rows
            int nb = 0;
            int64_t rows = 0, max_rows = 0;
            while (b0 + (size_t) nb < used.size() && nb < kStageExperts) {
                const int64_t c = (int64_t) by[(size_t) used[b0 + (size_t) nb]].size();
                if (nb > 0 && rows + c > max_rows_) break;
                rows += c;
                max_rows = std::max(max_rows, c);
                ++nb;
            }
            Stage& B = stage_[launch_++ & 1];
            cudaEventSynchronize(B.copied);                  // the pinned staging of the launch before last is free
            cudaStreamWaitEvent(copy_, B.done, 0);           // so is its device buffer
            std::vector<int> from_file;
            for (int q = 0; q < nb; ++q) {
                const int e = used[b0 + (size_t) q];
                uint8_t* dst = B.blobs + staged_stride(el) * (size_t) q;
                core::ExpertTier::Source src;
                if (tier_) src = tier_->locate(il - tier_lo_, e);
                if (src.dev && zero_copy) {
                    B.h_w_gu[q] = src.dev;
                    B.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
                } else if (src.dev) {
                    cudaMemcpyAsync(dst, src.dev, L.bytes, cudaMemcpyDeviceToDevice, copy_);
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                } else if (src.pinned) {
                    cudaMemcpyAsync(dst, src.pinned, L.bytes, cudaMemcpyHostToDevice, copy_);
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                } else {
                    from_file.push_back(q);
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                }
            }
            if (!from_file.empty()) {
                std::atomic<bool> read_ok{true};
                std::atomic<size_t> next{0};
                auto worker = [&] {
                    for (size_t i; (i = next.fetch_add(1)) < from_file.size();) {
                        const int q = from_file[i];
                        const int e = used[b0 + (size_t) q];
                        const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                        if (!platform::pread_all(m_.experts_fd(), B.host + slot_ * (size_t) q, L.bytes, off)) read_ok = false;
                    }
                };
                std::vector<std::thread> th;
                for (int i = 1; i < std::min<int>(kReadThreads, (int) from_file.size()); ++i) th.emplace_back(worker);
                worker();
                for (std::thread& t : th) t.join();
                if (!read_ok) {
                    err = "deepseek41: short read of an expert blob";
                    return false;
                }
                for (int q : from_file)
                    cudaMemcpyAsync(B.blobs + staged_stride(el) * (size_t) q, B.host + slot_ * (size_t) q, L.bytes,
                                    cudaMemcpyHostToDevice, copy_);
            }
            if (zero_copy) {
                cudaMemcpyAsync(B.w_gu, B.h_w_gu, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
                cudaMemcpyAsync(B.w_dn, B.h_w_dn, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
            }
            cudaEventRecord(B.copied, copy_);
            int32_t* const tok_h = h_tok_[buf] + pos;
            int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
            int32_t tok_n = 0;
            bnd_h[0] = 0;
            for (int q = 0; q < nb; ++q) {
                for (int32_t p : by[(size_t) used[b0 + (size_t) q]]) {
                    map_h[(size_t) p] = (int32_t) (pos + tok_n);
                    tok_h[tok_n++] = p / K;
                }
                bnd_h[q + 1] = tok_n;
            }
            cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
            int32_t* const bnd_d = bnd_all_ + bnd_off;
            cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
            bnd_off += (size_t) (nb + 1);
            cudaStreamWaitEvent(st, B.copied, 0);
            mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
            mmq::Product p;
            p.w = zero_copy ? nullptr : B.blobs;
            p.w_ptrs = zero_copy ? B.w_gu : nullptr;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) g_.n_ff_exp;
            p.w_cols = g_.n_embd;
            p.expert_bytes = staged_stride(el);
            p.n = nb;
            p.xq = xq1_;
            p.bounds = bnd_d;
            p.ids = ident_;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = gu_;
            p.ld_dst = p.w_rows;
            ctx_.run(p, st);
            const mmq::ClampedTails tails = clamped_tails_of(el, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb);
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
            mmq::Product d;
            d.w = zero_copy ? nullptr : (B.blobs + L.down_off);
            d.w_ptrs = zero_copy ? B.w_dn : nullptr;
            d.type = el.d_type;
            d.w_rows = g_.n_embd;
            d.w_cols = g_.n_ff_exp;
            d.expert_bytes = staged_stride(el);
            d.n = nb;
            d.xq = xq2_;
            d.bounds = bnd_d;
            d.ids = ident_ + pos;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = rows_;
            d.ld_dst = g_.n_embd;
            ctx_.run(d, st);
            cudaEventRecord(B.done, st);
            b0 += (size_t) nb;
            pos += rows;
        }
        if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1)   // the pinned staging is shared: the card's DMA out
            cudaStreamSynchronize(copy_);                         // of it must end before the other card stages into it
        if (!finish_share(share, stream, err)) return false;
        cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[buf], st);
        weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st);
        return true;
    }

    bool shared(int il, int T, const float* x, float* out, void* stream, std::string& err) override {
        core::OnDevice here(device_);
        auto Tn = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *gt = Tn("ffn_gate_shexp.weight"), *up = Tn("ffn_up_shexp.weight"), *dn = Tn("ffn_down_shexp.weight");
        if (!gt || !up || !dn) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
            return false;
        }
        const int n = g_.n_embd, nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
        namespace mmq = basalt::prefill::mmq;
        if (!mmq::fits(gt->type, nf) || !mmq::fits(up->type, nf) || !mmq::fits(dn->type, n)) {
            err = "deepseek41: the prompt MMQ path does not cover a shared expert format of this pack";
            return false;
        }
        float* sg = gu_;
        float* su = gu_ + (size_t) kSharedRows * nf;
        // the three dense products over sub-chunks of kSharedRows tokens
        for (int t0 = 0; t0 < T; t0 += kSharedRows) {
            const int nc = std::min(kSharedRows, T - t0);
            const int32_t b[2] = {0, nc};
            put_words(b, sbnd_, 2, stream);
            mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, gt->type, n, n, nc, stream);
            dense(gt, nf, n, xq1_, nc, sg, stream);
            if (up->type != gt->type) mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, up->type, n, n, nc, stream);
            dense(up, nf, n, xq1_, nc, su, stream);
            mmq::swiglu_clamped_quantize(sg, su, xq2_, dn->type, nc, nf, g_.clamp_shexp[(size_t) il], stream);
            dense(dn, n, nf, xq2_, nc, out + (size_t) t0 * n, stream);
        }
        return true;
    }

    void set_split_share(prefill::PeerShare* share, const prefill::ShareRates& rates) override {
        split_share_ = share;
        split_rates_ = rates;
    }

    bool dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) override {
        core::OnDevice here(device_);
        namespace mmq = basalt::prefill::mmq;
        if (!mmq::fits(type, rows) || mmq::q8_bytes(kSharedRows, cols) > mmq::q8_bytes(max_rows_, g_.n_embd)) return false;
        for (int t0 = 0; t0 < T; t0 += kSharedRows) {
            const int nc = std::min(kSharedRows, T - t0);
            const int32_t b[2] = {0, nc};
            put_words(b, sbnd_, 2, stream);
            mmq::quantize(x + (size_t) t0 * cols, nullptr, xq1_, type, cols, cols, nc, stream);
            basalt::prefill::mmq::Product p;
            p.w = w;
            p.type = type;
            p.w_rows = rows;
            p.w_cols = cols;
            p.expert_bytes = mmq::matrix_bytes(type, rows, cols);
            p.n = 1;
            p.xq = xq1_;
            p.bounds = sbnd_;
            p.ids = ident_;
            p.total_rows = nc;
            p.max_rows = nc;
            p.dst = out + (size_t) t0 * rows;
            p.ld_dst = rows;
            ctx_.run(p, stream);
        }
        return true;
    }

private:
    // STQ / EXL3 routed experts over a prompt chunk: each active expert is dequantized to FP16 in a double-buffered
    // ring on `dq_st_` (overlapping H2D copy on `copy_` and cuBLAS FP16 GEMMs + clamped SwiGLU on `st`).
    bool routed_stq(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                    std::string& err) {
        const int K = g_.n_used, NE = g_.n_expert, n = g_.n_embd, ff = g_.n_ff_exp;
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const int tl = il - tier_lo_;
        // --gpu-mode peer: a long chunk hands the second card its own experts and a priced share of the RAM ones;
        // under ~64 tokens the per-layer x-copy and row returns cost more than the parallel products save
        StqPeerPrefill* const sp = T >= 64 ? stq_peer_for(tl) : nullptr;
        if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        } else {
            cudaStreamSynchronize(st);
            basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
        }
        const int buf = il & 1;
        cudaEventSynchronize(h_done_[buf]);
        int32_t* const map_h = h_map_[buf];
        int32_t* const tok_h = h_tok_[buf];
        std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
        for (int p = 0; p < T * K; ++p) {
            if (h_ids_[p] < 0 || h_ids_[p] >= NE) {
                err = "deepseek41: router returned a bad expert id";
                return false;
            }
            by[(size_t) h_ids_[p]].push_back(p);
        }
        struct ActiveExp {
            int e = 0;
            int64_t pos = 0;
            int64_t ne = 0;
            uint64_t ebytes = 0;
            kernels::NativeExpertLayout L{};
            core::ExpertTier::Source src{};
        };
        std::vector<ActiveExp> res_small, other, peer_list, ram_list;
        double main_bytes = 0;
        for (int e = 0; e < NE; ++e) {
            if (by[(size_t) e].empty()) continue;
            ActiveExp ae;
            ae.e = e;
            ae.ne = (int64_t) by[(size_t) e].size();
            ae.L = kernels::exl3_expert_layout(el.gu_type_of(e), el.d_type_of(e), n, ff);
            ae.ebytes = el.blob_size(e);
            if (ae.L.bytes != ae.ebytes) {
                err = "deepseek41: layer " + std::to_string(il) + " expert " + std::to_string(e) +
                      " blob size does not match STQ layout";
                return false;
            }
            if (tier_) ae.src = tier_->locate(tl, e);
            if (sp) {
                if (ae.src.peer) {   // the second card's own experts
                    peer_list.push_back(ae);
                    continue;
                }
                if (!ae.src.dev && ae.src.pinned) {   // RAM-only experts: the second card may take a priced share
                    ram_list.push_back(ae);
                    continue;
                }
                if (!ae.src.dev) main_bytes += (double) ae.ebytes;   // the main card's link reads them from the file
                if (ae.src.dev && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows)
                    res_small.push_back(ae);
                else
                    other.push_back(ae);
                continue;
            }
            if (ae.src.dev && ae.ne <= kStqFusedRows && stq_v8_max_rows_ >= kStqFusedRows)
                res_small.push_back(ae);
            else
                other.push_back(ae);
        }
        int32_t tok_n = 0;
        auto assign_rows = [&](std::vector<ActiveExp>& list) {
            for (ActiveExp& ae : list) {
                ae.pos = tok_n;
                for (int32_t p : by[(size_t) ae.e]) {
                    map_h[(size_t) p] = tok_n;
                    tok_h[tok_n++] = p / K;
                }
            }
        };
        int64_t peer_pos = 0;
        if (sp && (!ram_list.empty() || !peer_list.empty())) {
            // Pull tiny fused experts (ne <= kStqFusedRows) out of peer_list to unlock half-size FP16 x_copy
            // only when the FP16 x_copy byte savings strictly outweigh the extra peer blob copies.
            bool peer_f16_ok = false;
            if (x_f16_ != nullptr) {
                uint64_t fused_peer_bytes = 0;
                for (const ActiveExp& ae : peer_list)
                    if (ae.ne <= kStqFusedRows) fused_peer_bytes += ae.ebytes;
                const uint64_t x_f16_bytes = (uint64_t) T * (uint64_t) n * sizeof(uint16_t);
                if (fused_peer_bytes == 0) {
                    peer_f16_ok = true;
                } else if (fused_peer_bytes * 2 < x_f16_bytes) {
                    size_t w = 0;
                    for (size_t i = 0; i < peer_list.size(); ++i) {
                        if (peer_list[i].ne <= kStqFusedRows) {
                            main_bytes += (double) peer_list[i].ebytes;
                            other.push_back(peer_list[i]);
                        } else {
                            peer_list[w++] = peer_list[i];
                        }
                    }
                    peer_list.resize(w);
                    peer_f16_ok = true;
                }
            }
            if (const prefill::ShareRates* rates = tier_->share_rates_for(tl)) {
                std::vector<ActiveExp> ram_elig;
                ram_elig.reserve(ram_list.size());
                for (const ActiveExp& ae : ram_list) {
                    if (peer_f16_ok && ae.ne <= kStqFusedRows) {
                        main_bytes += (double) ae.ebytes;
                        other.push_back(ae);
                    } else {
                        ram_elig.push_back(ae);
                    }
                }
                std::sort(peer_list.begin(), peer_list.end(),
                          [](const ActiveExp& a, const ActiveExp& b) { return a.ne > b.ne; });
                std::sort(ram_elig.begin(), ram_elig.end(),
                          [](const ActiveExp& a, const ActiveExp& b) { return a.ne < b.ne; });

                auto exp_work = [](int64_t ne) -> double {
                    return ne > kStqFusedRows ? (320.0 + 0.70 * (double) ne) : (40.0 + (double) ne);
                };
                double main_work = 0.0;
                for (const ActiveExp& ae : res_small) main_work += exp_work(ae.ne);
                for (const ActiveExp& ae : other) main_work += exp_work(ae.ne);

                std::vector<prefillp::StqPeerItem> p_items, r_items;
                p_items.reserve(peer_list.size());
                r_items.reserve(ram_elig.size());
                for (const ActiveExp& ae : peer_list) p_items.push_back({ae.ne, ae.ebytes});
                for (const ActiveExp& ae : ram_elig) r_items.push_back({ae.ne, ae.ebytes});

                const prefillp::StqPeerSplit split = prefillp::plan_stq_peer_split(
                    rates->link0, rates->link1, rates->rows0, rates->rows1, T, n, kStqFusedRows, peer_f16_ok,
                    main_work, main_bytes, p_items, r_items);
                if (split.pull_from_peer > 0) {
                    other.insert(other.end(), peer_list.begin(),
                                 peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
                    peer_list.erase(peer_list.begin(), peer_list.begin() + (ptrdiff_t) split.pull_from_peer);
                }
                peer_list.insert(peer_list.end(), ram_elig.begin(),
                                 ram_elig.begin() + (ptrdiff_t) split.give_from_ram);
                other.insert(other.end(), ram_elig.begin() + (ptrdiff_t) split.give_from_ram, ram_elig.end());
            } else {
                other.insert(other.end(), ram_list.begin(), ram_list.end());
            }
        }
        assign_rows(res_small);
        assign_rows(other);
        if (sp) {
            peer_pos = tok_n;
            assign_rows(peer_list);
        }
        if (tok_n > 0) {
            cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
        }
        if (cublasSetStream(blas_, st) != CUBLAS_STATUS_SUCCESS) {
            err = "deepseek41: cublasSetStream failed in STQ prefill";
            return false;
        }
        const float one = 1.0f, zero = 0.0f;
        const float limit = g_.clamp_exp[(size_t) il];
        auto* const x_f16 = (uint16_t*) xq1_;
        auto* const h_f16 = (uint16_t*) xq2_;
        if (x_f16_ && (!other.empty() || !peer_list.empty()))
            cast_f32_to_f16(x, x_f16_, (int64_t) T * (int64_t) n, st);

        // The second card starts on its experts before the main card's phases queue, so its copies and products run
        // beside them; the guard orders the main stream behind its rows if a phase below returns early.
        StqPeerGuard pj;
        if (sp && !peer_list.empty()) {
            std::vector<StqPeerPrefill::Expert> peer_ex;
            peer_ex.reserve(peer_list.size());
            for (const ActiveExp& ae : peer_list) {
                StqPeerPrefill::Expert pe;
                pe.blob = ae.src.peer ? ae.src.peer : ae.src.pinned;
                pe.on_peer = ae.src.peer != nullptr;
                pe.L = ae.L;
                pe.ebytes = ae.ebytes;
                pe.tok = tok_h + ae.pos;
                pe.n = (int) ae.ne;
                pe.out_off = ae.pos - peer_pos;
                peer_ex.push_back(pe);
            }
            if (!sp->run(x, T, limit, peer_ex, rows_ + (size_t) peer_pos * (size_t) n, st, err, x_f16_)) return false;
            pj.sp = sp;
            pj.stream = st;
            pj.armed = true;
        }

        // Phase 1: batch all VRAM-resident small experts (ne <= kStqFusedRows) into chunked exl3_expert_grouped_v8
        // launches using `gu_` as zero-extra-VRAM scratch (strictly ordered on `st` before Phase 2 touches `gu_`).
        if (!res_small.empty()) {
            const size_t vec_bytes = kernels::cpu::exl3_vec_bytes(n, ff);
            uint32_t* const h_base = h_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
            uint32_t* const d_base = stq_v8_plan_ + (size_t) buf * stq_v8_plan_words_;
            size_t plan_off = 0;
            for (size_t b0 = 0; b0 < res_small.size();) {
                size_t b1 = b0;
                int64_t batch_rows = 0;
                while (b1 < res_small.size() && batch_rows + res_small[b1].ne <= stq_v8_max_rows_) {
                    batch_rows += res_small[b1].ne;
                    ++b1;
                }
                const int ng = (int) (b1 - b0);
                const int64_t batch_pos = res_small[b0].pos;
                std::vector<unsigned long long> ptr((size_t) ng);
                std::vector<int32_t> gstart((size_t) ng + 1);
                std::vector<uint32_t> vec_off((size_t) ng), dn_off((size_t) ng);
                std::vector<int32_t> gu_idx((size_t) ng), d_idx((size_t) ng);
                std::vector<uint8_t> gdone((size_t) ng, 0), ddone((size_t) ng, 0);
                int32_t row_cur = 0;
                for (int g = 0; g < ng; ++g) {
                    const ActiveExp& ae = res_small[b0 + (size_t) g];
                    ptr[(size_t) g] = (unsigned long long) ae.src.dev;
                    gstart[(size_t) g] = row_cur;
                    row_cur += (int32_t) ae.ne;
                    vec_off[(size_t) g] = (uint32_t) (ae.L.bytes - vec_bytes);
                    dn_off[(size_t) g] = (uint32_t) ae.L.down_off;
                }
                gstart[(size_t) ng] = row_cur;
                kernels::Exl3RateBucket gu_b[32], d_b[32];
                int n_gu = 0, n_d = 0, gpos = 0, dpos = 0;
                for (int g0 = 0; g0 < ng; ++g0) {
                    if (!gdone[(size_t) g0]) {
                        if (n_gu >= 32) {
                            err = "deepseek41: too many distinct STQ gate/up rates in prefill batch";
                            return false;
                        }
                        const int t = res_small[b0 + (size_t) g0].L.gu_type;
                        const int off = gpos;
                        for (int g = g0; g < ng; ++g)
                            if (!gdone[(size_t) g] && res_small[b0 + (size_t) g].L.gu_type == t) {
                                gdone[(size_t) g] = 1;
                                gu_idx[(size_t) gpos++] = g;
                            }
                        gu_b[n_gu++] = {t, off, gpos - off, res_small[b0 + (size_t) g0].L.up_off};
                    }
                    if (!ddone[(size_t) g0]) {
                        if (n_d >= 32) {
                            err = "deepseek41: too many distinct STQ down rates in prefill batch";
                            return false;
                        }
                        const int t = res_small[b0 + (size_t) g0].L.d_type;
                        const int off = dpos;
                        for (int g = g0; g < ng; ++g)
                            if (!ddone[(size_t) g] && res_small[b0 + (size_t) g].L.d_type == t) {
                                ddone[(size_t) g] = 1;
                                d_idx[(size_t) dpos++] = g;
                            }
                        d_b[n_d++] = {t, off, dpos - off, 0};
                    }
                }
                // Layout: [ptr(2*ng) | gstart(ng+1) | ng(1) | vec_off(ng) | dn_off(ng) | gu_idx(ng) | d_idx(ng)]
                const size_t off_start = 2 * (size_t) ng;
                const size_t off_ng = off_start + (size_t) ng + 1;
                const size_t off_vec = off_ng + 1;
                const size_t off_dn = off_vec + (size_t) ng;
                const size_t off_gui = off_dn + (size_t) ng;
                const size_t off_di = off_gui + (size_t) ng;
                const size_t total_words = off_di + (size_t) ng;
                uint32_t* const hp = h_base + plan_off;
                uint32_t* const dp = d_base + plan_off;
                std::memcpy(hp, ptr.data(), (size_t) ng * sizeof(unsigned long long));
                std::memcpy(hp + off_start, gstart.data(), ((size_t) ng + 1) * sizeof(int32_t));
                hp[off_ng] = (uint32_t) ng;
                std::memcpy(hp + off_vec, vec_off.data(), (size_t) ng * sizeof(uint32_t));
                std::memcpy(hp + off_dn, dn_off.data(), (size_t) ng * sizeof(uint32_t));
                std::memcpy(hp + off_gui, gu_idx.data(), (size_t) ng * sizeof(int32_t));
                std::memcpy(hp + off_di, d_idx.data(), (size_t) ng * sizeof(int32_t));
                cudaMemcpyAsync(dp, hp, total_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
                kernels::exl3_expert_grouped_v8(n, ff, (const unsigned long long*) dp,
                                                (const int32_t*) (dp + off_start), (const int32_t*) (dp + off_ng),
                                                ident_ + batch_pos, tok_all_ + batch_pos, dp + off_vec, dp + off_dn,
                                                (const int32_t*) (dp + off_gui), gu_b, n_gu,
                                                (const int32_t*) (dp + off_di), d_b, n_d, batch_rows, x, gu_, rows_, st,
                                                limit);
                plan_off = (plan_off + total_words + 1) & ~size_t(1);
                b0 = b1;
            }
        }

        // Phase 2: non-resident small experts (staged fused) and all large experts (double-buffered FP16 dequant + GEMM).
        for (size_t i = 0; i < other.size(); ++i) {
            const ActiveExp& ae = other[i];
            const int e = ae.e;
            const int64_t pos = ae.pos;
            const int64_t ne = ae.ne;
            const kernels::NativeExpertLayout& L = ae.L;
            const uint64_t ebytes = ae.ebytes;
            const core::ExpertTier::Source& src = ae.src;
            const void* blob_dev = nullptr;
            Stage* staged = nullptr;
            if (src.dev) {
                blob_dev = src.dev;
            } else {
                Stage& B = stage_[stq_stage_seq_++ & 1];
                staged = &B;
                cudaStreamWaitEvent(copy_, B.done, 0);
                if (src.pinned) {
                    cudaMemcpyAsync(B.blobs, src.pinned, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
                } else if (src.peer && tier_ && tier_->peer_for(tl)) {
                    int main_dev = 0;
                    cudaGetDevice(&main_dev);
                    const cudaError_t pe =
                        cudaMemcpyPeerAsync(B.blobs, main_dev, src.peer, tier_->peer_for(tl)->device(), (size_t) ebytes, copy_);
                    if (pe != cudaSuccess) {
                        err = std::string("deepseek41: peer copy of an STQ expert blob failed: ") + cudaGetErrorString(pe);
                        return false;
                    }
                } else {
                    cudaEventSynchronize(B.copied);
                    const uint64_t off = m_.pack().experts_range.offset + el.blob_offset(e);
                    if (!platform::pread_all(m_.experts_fd(), B.host, (size_t) ebytes, off)) {
                        err = "deepseek41: short read of an STQ expert blob";
                        return false;
                    }
                    cudaMemcpyAsync(B.blobs, B.host, (size_t) ebytes, cudaMemcpyHostToDevice, copy_);
                }
                cudaEventRecord(B.copied, copy_);
                blob_dev = B.blobs;
            }
            // Small-row fast path: run fused exl3_expert_grouped directly on the compressed PAIR1 blob
            // instead of writing and re-reading 70.8 MiB of FP16 weights for a handful of tokens.
            if (ne <= kStqFusedRows) {
                if (staged) cudaStreamWaitEvent(st, staged->copied, 0);
                const size_t pslot = (size_t) buf * (size_t) NE + i;
                StqFusedPlan& hp = h_fused_plan_[pslot];
                hp.ptr = (unsigned long long) blob_dev;
                hp.start[0] = 0;
                hp.start[1] = (int32_t) ne;
                hp.ng = 1;
                StqFusedPlan* dp = stq_fused_plan_ + pslot;
                cudaMemcpyAsync(dp, &hp, sizeof(StqFusedPlan), cudaMemcpyHostToDevice, st);
                kernels::exl3_expert_grouped(L, &dp->ptr, dp->start, &dp->ng, ident_ + pos, tok_all_ + pos, 1, ne, x,
                                             stq_fused_scr_, rows_, st, 1, limit);
                if (staged) cudaEventRecord(staged->done, st);
                continue;
            }
            const int d = (int) (stq_dq_seq_++ & 1);
            if (staged) cudaStreamWaitEvent(dq_st_, staged->copied, 0);
            cudaStreamWaitEvent(dq_st_, dq_free_[d], 0);
            kernels::exl3_dequant_gu_f16(L, blob_dev, dq_gu_[d], dq_st_);
            kernels::exl3_dequant_down_f16(L, blob_dev, dq_dn_[d], dq_st_);
            cudaEventRecord(dq_done_[d], dq_st_);
            if (staged) cudaEventRecord(staged->done, dq_st_);

            cudaStreamWaitEvent(st, dq_done_[d], 0);
            const int64_t chunk_rows = std::min<int64_t>(kStqChunkRows, max_rows_);
            for (int64_t r0 = 0; r0 < ne; r0 += chunk_rows) {
                const int nc = (int) std::min<int64_t>(chunk_rows, ne - r0);
                if (x_f16_)
                    gather_f16(x_f16_, tok_all_ + pos + r0, x_f16, nc, n, st);
                else
                    gather_f32_to_f16(x, tok_all_ + pos + r0, x_f16, nc, n, st);
                if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, 2 * ff, nc, n, &one, dq_gu_[d], CUDA_R_16F, n,
                                 x_f16, CUDA_R_16F, n, &zero, gu_, CUDA_R_32F, 2 * ff, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                    err = "deepseek41: STQ prefill gate/up GEMM failed";
                    return false;
                }
                swiglu_interleaved_clamped_f16(gu_, h_f16, nc, ff, limit, st);
                if (cublasGemmEx(blas_, CUBLAS_OP_T, CUBLAS_OP_N, n, nc, ff, &one, dq_dn_[d], CUDA_R_16F, ff,
                                 h_f16, CUDA_R_16F, ff, &zero, rows_ + (size_t) (pos + r0) * (size_t) n, CUDA_R_32F, n,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                    err = "deepseek41: STQ prefill down GEMM failed";
                    return false;
                }
            }
            cudaEventRecord(dq_free_[d], st);
        }
        if (pj.armed) {
            // the peer's rows must land before the weighted sum reads them
            if (!sp->join(st, err)) return false;
            pj.disarm();
        }
        cudaEventRecord(h_done_[buf], st);
        if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {
            cudaStreamSynchronize(copy_);
            cudaStreamSynchronize(dq_st_);
        }
        weighted_sum_tokens(rows_, map_, w, T, K, n, out, st);
        return true;
    }

    struct Share {
        std::vector<kernels::cpu::ExpertJobMulti> jobs;
        std::vector<int32_t> act_tokens, pair;   // tokens whose activations the CPU needs; each CPU row's (token, slot) pair
        int cpu_rows = 0;
        int64_t cpu_at = 0;                      // the CPU rows' first row in the layer's rows
        bool peer = false;                       // the second card took a share
        int layer = -1;                          // whose (the tier's layer): the share of that card joins it
        prefill::PeerShare* peer_share = nullptr;
        void* peer_stream = nullptr;
        std::thread cpu_thread;
        void join() {
            if (cpu_thread.joinable()) cpu_thread.join();
        }
        ~Share() {
            join();
            if (peer && peer_share) {
                std::string ignored;
                (void) peer_share->join(peer_stream, ignored);
                peer = false;
            }
        }
    };

    // Orders the main stream behind the peer card's row copies when routed_stq leaves through an early return: the
    // weighted sum must not read rows the second card has not delivered yet. Analogous to Share::~Share().
    struct StqPeerGuard {
        StqPeerPrefill* sp = nullptr;
        void* stream = nullptr;
        bool armed = false;
        ~StqPeerGuard() {
            if (!armed) return;
            armed = false;
            std::string ignored;
            (void) sp->join(stream, ignored);
        }
        void disarm() { armed = false; }
    };

    // The second card that computes layer `tl`'s peer experts in --gpu-mode peer, or null without one.
    StqPeerPrefill* stq_peer_for(int tl) const {
        if (stq_peers_.empty() || !tier_) return nullptr;
        if (tl < 0 || (size_t) tl >= (size_t) g_.n_layers) return nullptr;
        const int idx = tier_->peer_card_index(tl);
        if (idx < 0 || (size_t) idx >= stq_peers_.size()) return nullptr;
        return stq_peers_[(size_t) idx].get();
    }

    prefill::PeerShare* active_share(int tl) const {
        if (tier_)
            if (prefill::PeerShare* s = tier_->share_for(tl)) return s;
        return split_share_;
    }

    bool has_share() const { return (tier_ && tier_->peer_share()) || split_share_ != nullptr; }

    // A layer's formats and its clamped SwiGLU, for the second card.
    prefill::PeerShare::Layer share_layer(int il) const {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        prefill::PeerShare::Layer sl;
        sl.gu_type = el.gu_type;
        sl.d_type = el.d_type;
        sl.blob_bytes = el.blob_bytes;
        sl.stride = staged_stride(el);
        sl.gu_stride = sl.stride;
        sl.down_off = L.down_off;
        sl.d_stride = sl.stride;
        const int n_ff = g_.n_ff_exp;
        const float limit = g_.clamp_exp[(size_t) il];
        sl.act = [n_ff, limit, el](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
            const ExpertTails tails = tails_of(el, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
            swiglu_split_clamped(gu, h, l.rows, n_ff, limit, stream, &tails);
        };
        return sl;
    }

    // Starts the second card on `peer` experts of layer `il` (its homes and the RAM ones it takes), rows by `by`; its rows
    // fill the layer's rows from `at` on. Returns that block's end in `end`.
    bool start_peer(int il, int T, const float* x, const std::vector<std::vector<int32_t>>& by, const std::vector<int>& peer,
                    int64_t at, int64_t& end, int32_t* map_h, void* stream, std::string& err) {
        const int K = g_.n_used;
        const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        prefill::PeerShare* sh = active_share(tl);
        if (!sh) {
            err = "deepseek41: missing peer share";
            return false;
        }
        std::vector<std::vector<int32_t>> tok(peer.size());
        std::vector<prefill::PeerShare::Expert> ex;
        end = at;
        for (size_t i = 0; i < peer.size(); ++i) {
            const int e = peer[i];
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            for (int32_t p : by[(size_t) e]) {
                tok[i].push_back(p / K);
                map_h[(size_t) p] = (int32_t) end++;
            }
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            x1.tok = tok[i].data();
            x1.n = (int) tok[i].size();
            ex.push_back(x1);
        }
        return sh->run(share_layer(il), x, T, ex, rows_ + (size_t) at * (size_t) g_.n_embd, stream, err);
    }

    // The second card's experts of layer `il` in a long chunk start their staging before its routing.
    void prepare_peer(int il) {
        const int tl = il - tier_lo_;   // the tier's and this card's own layer index
        prefill::PeerShare* sh = active_share(tl);
        if (!sh) return;
        std::vector<prefill::PeerShare::Expert> ex;
        for (int e = 0; e < g_.n_expert; ++e) {
            if (!on_peer_[(size_t) tl][(size_t) e]) continue;
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = src.peer != nullptr;
            ex.push_back(x1);
        }
        if (!ex.empty()) sh->prepare(share_layer(il), ex);
    }

    // Of the RAM experts `ram` (highest ids first, `rows` each), how many the second card takes beside its own experts. In a
    // long chunk (`tokens` > 0) the main card's link reads ahead while the layer's attention runs. `layer` is the tier's.
    int peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                   int tokens = 0) const {
        if (tier_ && tier_->share_for(layer))
            return tier_->peer_take(layer, ram_rows, main_rows, main_bytes, peer_rows, tokens, prefillp::kPreRouteCycles);
        if (!split_share_) return 0;
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + layer)];
        const double lead = split_rates_.sm_hz0 > 0 ? (double) tokens * prefillp::kPreRouteCycles / split_rates_.sm_hz0 : 0.0;
        const double in_row =
            (double) (basalt::prefill::mmq::q8_bytes(2, g_.n_embd) - basalt::prefill::mmq::q8_bytes(1, g_.n_embd));
        const double out_row = 4.0 * (double) g_.n_embd;
        return prefill::peer_take(split_rates_, ram_rows, main_rows, main_bytes, peer_rows, (double) el.blob_bytes, in_row,
                                  out_row, lead);
    }

    bool share_buffers(std::string& err) {
        if (hrows_) return true;
        (void) err;
        const PromptHost& host = m_.prompt_host();
        hx_ = host.hx;
        hrows_ = host.hrows;
        act_ = host.act;
        return true;
    }

    // Takes out of `used` what the second card and the CPU compute, and starts them; the main card's bus carries the rest.
    bool plan_share(int il, int T, const float* x, const std::vector<std::vector<int32_t>>& by, std::vector<int>& used, Share& s,
                    int32_t* map_h, void* stream, std::string& err) {
        const int K = g_.n_used;
        const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        if ((int64_t) T * K >= prefillp::kAheadPairs) return true;
        int pinned = 0;
        for (int e : used) pinned += tier_->locate(tl, e).pinned != nullptr;
        if (pinned == 0 && !tier_->peer()) return true;
        if (!share_buffers(err)) return false;
        const size_t n = (size_t) g_.n_embd;
        std::vector<uint8_t> stays((size_t) g_.n_expert, 0);
        int rows = 0;
        // the CPU's: one-row experts, then two-row ones, while the bus would still carry as many experts as it has rows.
        // When a split-mode PeerShare helper GPU is already running in parallel on its own PCIe link, skip the slower CPU
        // fallback once T >= 512 so neither GPU stalls waiting on cpu_thread.join().
        const bool skip_cpu = split_share_ != nullptr && T >= 512;
        std::vector<int32_t> tok_row((size_t) T, -1);
        for (int c = 1; !skip_cpu && c <= kCpuRows; ++c) {
            for (int e : used) {
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                if (!src.pinned || (int) by[(size_t) e].size() != c || stays[(size_t) e]) continue;
                if (s.cpu_rows + c > pinned - (int) s.jobs.size() - 1 || rows + c > prefillp::kShareRows) break;
                kernels::cpu::ExpertJobMulti j;
                j.blob = src.pinned;
                j.nt = c;
                for (int i = 0; i < c; ++i) {
                    const int32_t p = by[(size_t) e][(size_t) i], t = p / K;
                    if (tok_row[(size_t) t] < 0) {
                        tok_row[(size_t) t] = (int32_t) s.act_tokens.size();
                        s.act_tokens.push_back(t);
                    }
                    j.nact[i] = act_ + (size_t) tok_row[(size_t) t] * kernels::cpu::kNativeActBytes;
                    j.out[i] = hrows_ + (size_t) rows * n;
                    s.pair.push_back(p);
                    ++rows;
                }
                s.jobs.push_back(j);
                stays[(size_t) e] = 1;
                s.cpu_rows += c;
            }
        }
        // the second card's: its own experts, and the RAM ones it reads over its own link where that prices lower
        std::vector<int> peer;
        if (active_share(tl)) {
            const ExpertLayer& el = m_.pack().experts[(size_t) il];
            std::vector<int> ram;
            int64_t main_rows = 0, peer_rows = 0;
            double main_bytes = 0;
            for (int e : used) {
                if (stays[(size_t) e]) continue;
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                const int64_t c = (int64_t) by[(size_t) e].size();
                if (src.peer) {
                    peer.push_back(e);
                    peer_rows += c;
                } else if (src.pinned) {
                    ram.push_back(e);
                } else {
                    main_rows += c;
                    if (!src.dev) main_bytes += (double) el.blob_bytes;
                }
            }
            std::reverse(ram.begin(), ram.end());   // the main card walks ids upward, the second card takes from the top
            std::vector<int64_t> ram_rows;
            for (int e : ram) ram_rows.push_back((int64_t) by[(size_t) e].size());
            const int take = peer_count(tl, ram_rows, main_rows, main_bytes, peer_rows);
            peer.insert(peer.end(), ram.begin(), ram.begin() + take);
            for (int e : peer) stays[(size_t) e] = 1;
        }
        if (rows == 0 && peer.empty()) return true;
        used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return stays[(size_t) e] != 0; }), used.end());
        int64_t at = 0;
        for (int e : used) at += (int64_t) by[(size_t) e].size();
        if (!peer.empty()) {
            if (!start_peer(il, T, x, by, peer, at, at, map_h, stream, err)) return false;
            s.peer = true;
            s.layer = tl;
            s.peer_share = active_share(tl);
            s.peer_stream = stream;
        }
        s.cpu_at = at;
        for (size_t i = 0; i < s.pair.size(); ++i) map_h[(size_t) s.pair[i]] = (int32_t) (at + (int64_t) i);
        if (rows == 0) return true;
        if (cudaMemcpyAsync(hx_, x, (size_t) T * n * 4, cudaMemcpyDeviceToHost, ids_st_) != cudaSuccess ||
            cudaStreamSynchronize(ids_st_) != cudaSuccess) {
            err = "deepseek41: reading a short read's activations failed";
            return false;
        }
        s.cpu_thread = std::thread([this, tl, &s] {
            const kernels::cpu::NativeFmt& f = tier_->fmt(tl);
            for (size_t i = 0; i < s.act_tokens.size(); ++i)
                kernels::cpu::native_quant_act(f, hx_ + (size_t) s.act_tokens[i] * g_.n_embd, act_ + i * kernels::cpu::kNativeActBytes);
            tier_->pool()->run_split_multi_native(f, s.jobs.data(), (int) s.jobs.size());
        });
        return true;
    }

    // The rows of the CPU and the second card join the others'.
    bool finish_share(Share& s, void* stream, std::string& err) {
        s.join();
        if (s.peer) {
            s.peer = false;
            if (!active_share(s.layer)->join(stream, err)) return false;
        }
        if (s.pair.empty()) return true;
        const size_t rows = s.pair.size(), n = (size_t) g_.n_embd;
        cudaMemcpyAsync(rows_ + (size_t) s.cpu_at * n, hrows_, rows * n * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
        return true;
    }

    // Which experts of each layer the second card computes in a long chunk: its own, and the RAM ones it reads over its
    // own link where that prices lower, at the layer's tokens with every expert taking an even share of the rows (the
    // groups are staged before the routing is known). The card's layers, in its order: l is the tier's index too.
    void plan_peer() {
        const int nl = run_layers_, K = g_.n_used, NE = g_.n_expert;
        on_peer_.assign((size_t) nl, std::vector<uint8_t>((size_t) NE, 0));
        if (!has_share()) return;
        for (int l = 0; l < run_layers_; ++l) {
            const int64_t each = (int64_t) layer_tokens_[(size_t) l] * K / NE;
            std::vector<int> ram;
            int64_t main_rows = 0, peer_rows = 0;
            double main_bytes = 0;
            for (int e = NE - 1; e >= 0; --e) {
                const core::ExpertTier::Source src = tier_->locate(l, e);
                if (src.peer) {
                    on_peer_[(size_t) l][(size_t) e] = 1;
                    peer_rows += each;
                } else if (src.pinned) {
                    ram.push_back(e);
                } else {
                    main_rows += each;
                    if (!src.dev) main_bytes += (double) m_.pack().experts[(size_t) (tier_lo_ + l)].blob_bytes;
                }
            }
            const int take = peer_count(l, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, peer_rows,
                                        layer_tokens_[(size_t) l]);
            for (int i = 0; i < take; ++i) on_peer_[(size_t) l][(size_t) ram[(size_t) i]] = 1;
        }
    }

    // Brings the experts only the file holds, in the order the products take them, a ring's worth ahead of them into
    // the pinned ring. Piece `seq` of that order sits in ring slot seq % ring_pieces_; a slot is read again once the copy
    // out of it is done. The card's layers, in its order: l is the tier's index too.
    bool start_ahead() {
        const int nl = run_layers_;
        plan_peer();
        pf_idx_.assign((size_t) nl, std::vector<int32_t>((size_t) g_.n_expert, -1));
        pf_list_.assign((size_t) nl, {});
        pf_base_.assign((size_t) nl + 1, 0);
        for (int l = 0; l < nl; ++l) {
            for (int e = 0; e < g_.n_expert; ++e) {
                const core::ExpertTier::Source src = tier_->locate(l, e);
                if (src.dev || src.pinned || src.peer) continue;
                pf_idx_[(size_t) l][(size_t) e] = (int32_t) pf_list_[(size_t) l].size();
                pf_list_[(size_t) l].push_back(e);
            }
            pf_base_[(size_t) l + 1] = pf_base_[(size_t) l] + (int64_t) pf_list_[(size_t) l].size();
        }
        pf_on_ = false;
        const PromptHost& host = m_.prompt_host();
        ring_ = host.ring;
        ring_pieces_ = host.ring_pieces;
        if (pf_base_.back() > 0 && ring_pieces_ < kStageExperts) return false;   // a launch's pieces must fit at once
        if (!ahead_buffers()) return false;
        cudaStreamSynchronize(copy_);
        for (const auto& o : pf_out_) pf_events_.push_back(o.first);
        pf_out_.clear();
        pf_ready_ = 0;
        pf_released_ = 0;
        pf_failed_ = false;
        pf_stop_ = false;
        issued_ = consumed_ = 0;
        if (pf_base_.back() > 0) {
            pf_on_ = true;
            pf_th_ = std::thread([this] { prefetch_loop(run_layers_); });
        }
        prepare_peer(tier_lo_);
        return true;
    }

    // Hands the reader the slots whose copies are done: those already done, or with `wait_oldest` the oldest one too.
    void release_done(bool wait_oldest) {
        int64_t upto = -1;
        while (!pf_out_.empty()) {
            const auto [ev, end] = pf_out_.front();
            if (wait_oldest) {
                cudaEventSynchronize(ev);
                wait_oldest = false;
            } else if (cudaEventQuery(ev) != cudaSuccess) {
                break;
            }
            upto = end;
            pf_events_.push_back(ev);
            pf_out_.pop_front();
        }
        if (upto < 0) return;
        std::lock_guard<std::mutex> lk(pf_mu_);
        pf_released_ = upto;
        pf_cv_.notify_all();
    }

    // Waits until ring piece `seq` is read. While it waits, the slots of finished copies go back to the reader, which may
    // be waiting for one.
    bool wait_ready(int64_t seq, std::string& err) {
        for (;;) {
            release_done(false);
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                if (!pf_failed_ && pf_ready_ <= seq && pf_out_.empty())
                    pf_cv_.wait(lk, [&] { return pf_ready_ > seq || pf_failed_; });
                if (pf_failed_) {
                    err = "deepseek41: short read of an expert blob";
                    return false;
                }
                if (pf_ready_ > seq) return true;
            }
            release_done(true);
        }
    }

    bool ahead_buffers() {
        if (ahead_ready_) return true;
        const size_t E = (size_t) cap_ * g_.n_used;
        if (!tok_all_ && !dev(tok_all_, E * 4)) return false;
        for (Stage& b : dstage_) {
            if ((!b.blobs && !dev(b.blobs, slot_ * kStageExperts)) ||
                (!b.w_gu && !dev(b.w_gu, kStageExperts * sizeof(void*))) ||
                (!b.w_dn && !dev(b.w_dn, kStageExperts * sizeof(void*))) ||
                (!b.h_w_gu && !pin(b.h_w_gu, kStageExperts * sizeof(void*))) ||
                (!b.h_w_dn && !pin(b.h_w_dn, kStageExperts * sizeof(void*))) ||
                (!b.copied && cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess) ||
                (!b.done && cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess))
                return false;
        }
        ahead_ready_ = true;
        return true;
    }

    // Starts the copies of the next group of experts (in layer order) into its slot; they depend on no routing. VRAM
    // experts execute in place via w_gu/w_dn pointer tables with no D2D copy; the second card's experts stay where they are.
    bool issue_next(std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
        const int l = (int) (issued_ / G), g = (int) (issued_ % G);   // the card's layer, in its order
        Stage& D = dstage_[issued_ % prefillp::kAheadSlots];
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
        int64_t last = -1;   // the group's last ring piece
        if (pf_on_)
            for (int q = 0; q < kStageExperts && g * kStageExperts + q < g_.n_expert; ++q)
                if (const int32_t i = pf_idx_[(size_t) l][(size_t) (g * kStageExperts + q)]; i >= 0) last = pf_base_[(size_t) l] + i;
        if (last >= 0 && !wait_ready(last, err)) return false;
        cudaEventSynchronize(D.copied);
        cudaStreamWaitEvent(copy_, D.done, 0);
        int nq = 0;
        for (int q = 0; q < kStageExperts; ++q) {
            const int e = g * kStageExperts + q;
            if (e >= g_.n_expert) break;
            nq = q + 1;
            if (on_peer_[(size_t) l][(size_t) e]) {
                D.h_w_gu[q] = nullptr;
                D.h_w_dn[q] = nullptr;
                continue;
            }
            uint8_t* dst = D.blobs + staged_stride(el) * (size_t) q;
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.dev && zero_copy) {
                D.h_w_gu[q] = src.dev;
                D.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
            } else if (src.dev) {
                cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
                D.h_w_gu[q] = dst;
                D.h_w_dn[q] = dst + L.down_off;
            } else if (src.pinned) {
                cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                D.h_w_gu[q] = dst;
                D.h_w_dn[q] = dst + L.down_off;
            } else {
                const int64_t seq = pf_base_[(size_t) l] + pf_idx_[(size_t) l][(size_t) e];
                cudaMemcpyAsync(dst, ring_ + (size_t) (seq % ring_pieces_) * slot_, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                D.h_w_gu[q] = dst;
                D.h_w_dn[q] = dst + L.down_off;
            }
        }
        if (zero_copy && nq > 0) {
            cudaMemcpyAsync(D.w_gu, D.h_w_gu, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
            cudaMemcpyAsync(D.w_dn, D.h_w_dn, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        }
        cudaEventRecord(D.copied, copy_);
        if (last >= 0) {
            cudaEvent_t ev = nullptr;
            if (!pf_events_.empty()) {
                ev = pf_events_.back();
                pf_events_.pop_back();
            } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                err = "deepseek41: cannot create a ring event";
                return false;
            }
            cudaEventRecord(ev, copy_);
            pf_out_.emplace_back(ev, last + 1);
        }
        ++issued_;
        return true;
    }

    // The routed experts of one layer for a long chunk: every group of experts is staged ahead of its products, across
    // layer boundaries, so the bus copies overlap the attention and the products of the layers before. The second card
    // computes its share beside them.
    bool routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                      std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const int K = g_.n_used, NE = g_.n_expert;
        const int G = (NE + kStageExperts - 1) / kStageExperts;
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        } else {
            cudaStreamSynchronize(st);
            basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
        }
        const int buf = il & 1;
        cudaEventSynchronize(h_done_[buf]);
        int32_t* const map_h = h_map_[buf];
        int32_t* const tok_h = h_tok_[buf];
        std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
        for (int e = 0; e < T * K; ++e) {
            if (h_ids_[e] < 0 || h_ids_[e] >= NE) {
                err = "deepseek41: router returned a bad expert id";
                return false;
            }
            by[(size_t) h_ids_[e]].push_back(e);
        }
        // the main card's rows first, expert by expert (the second card's experts take none here); the second card's block
        // after them
        const std::vector<uint8_t>& away = on_peer_[(size_t) (il - tier_lo_)];
        auto here = [&](int e) { return away[(size_t) e] ? (int64_t) 0 : (int64_t) by[(size_t) e].size(); };
        int32_t tok_n = 0;
        std::vector<int64_t> start((size_t) NE + 1, 0);
        std::vector<int> peer;
        for (int e = 0; e < NE; ++e) {
            if (away[(size_t) e]) {
                peer.push_back(e);   // with or without rows: its staging may have started already
            } else {
                for (int32_t p : by[(size_t) e]) {
                    map_h[(size_t) p] = tok_n;
                    tok_h[tok_n++] = p / K;
                }
            }
            start[(size_t) e + 1] = (int64_t) tok_n;
        }
        if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
        int64_t end = 0;
        if (!peer.empty() && !start_peer(il, T, x, by, peer, (int64_t) tok_n, end, map_h, st, err)) return false;
        if (il + 1 - tier_lo_ < run_layers_) prepare_peer(il + 1);

        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
        if (tok_n > 0) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

        size_t bnd_off = 0;
        for (int g = 0; g < G; ++g) {
            while (issued_ <= consumed_)
                if (!issue_next(err)) return false;
            Stage& D = dstage_[consumed_ % prefillp::kAheadSlots];
            const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
            cudaStreamWaitEvent(st, D.copied, 0);
            // sub-ranges of experts of at most max_rows_ rows (one range unless the routing is very skewed); an expert
            // without rows here inside a range takes no tile
            for (int q0 = e0; q0 < e1;) {
                if (here(q0) == 0) {
                    ++q0;
                    continue;
                }
                int q1 = q0, last = q0;
                int64_t rows = 0, max_rows = 0;
                while (q1 < e1 && (q1 == q0 || rows + here(q1) <= max_rows_)) {
                    rows += here(q1);
                    max_rows = std::max<int64_t>(max_rows, here(q1));
                    if (here(q1) > 0) last = q1;
                    ++q1;
                }
                q1 = last + 1;
                {
                    int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
                    int32_t* const bnd_d = bnd_all_ + bnd_off;
                    for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (start[(size_t) q] - start[(size_t) q0]);
                    cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (q1 - q0 + 1) * 4, cudaMemcpyHostToDevice, st);
                    bnd_off += (size_t) (q1 - q0 + 1);
                    const int32_t* tk = tok_all_ + start[(size_t) q0];
                    const int32_t* pr = ident_ + start[(size_t) q0];
                    uint8_t* blobs = D.blobs + staged_stride(el) * (size_t) (q0 - e0);
                    const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
                    const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
                    mmq::gather_q8(xq_tok_, T, tk, xq1_, rows, g_.n_embd, st);
                    mmq::Product p;
                    p.w = zero_copy ? nullptr : blobs;
                    p.w_ptrs = w_gu;
                    p.type = el.gu_type;
                    p.w_rows = 2 * (int64_t) g_.n_ff_exp;
                    p.w_cols = g_.n_embd;
                    p.expert_bytes = staged_stride(el);
                    p.n = q1 - q0;
                    p.xq = xq1_;
                    p.bounds = bnd_d;
                    p.ids = ident_;
                    p.total_rows = rows;
                    p.max_rows = max_rows;
                    p.dst = gu_;
                    p.ld_dst = p.w_rows;
                    ctx_.run(p, st);
                    const mmq::ClampedTails tails = clamped_tails_of(el, w_gu, blobs, bnd_d, q1 - q0);
                    mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
                    mmq::Product d;
                    d.w = zero_copy ? nullptr : (blobs + L.down_off);
                    d.w_ptrs = w_dn;
                    d.type = el.d_type;
                    d.w_rows = g_.n_embd;
                    d.w_cols = g_.n_ff_exp;
                    d.expert_bytes = staged_stride(el);
                    d.n = q1 - q0;
                    d.xq = xq2_;
                    d.bounds = bnd_d;
                    d.ids = pr;
                    d.total_rows = rows;
                    d.max_rows = max_rows;
                    d.dst = rows_;
                    d.ld_dst = g_.n_embd;
                    ctx_.run(d, st);
                }
                q0 = q1;
            }
            cudaEventRecord(D.done, st);
            ++consumed_;
            while (issued_ < std::min<int64_t>(consumed_ + prefillp::kAheadSlots, (int64_t) run_layers_ * G))
                if (!issue_next(err)) return false;
        }
        if (!peer.empty() && !active_share(il - tier_lo_)->join(st, err)) return false;
        cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[buf], st);
        weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st);
        if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {   // the pinned ring is shared: this card leaves no
            stop_prefetch();                                       // read of it queued for the other card's turn
            cudaStreamSynchronize(copy_);
        }
        return true;
    }

    void stop_prefetch() {
        if (pf_th_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mu_);
                pf_stop_ = true;
            }
            pf_cv_.notify_all();
            pf_th_.join();
        }
        pf_on_ = false;
    }

    void prefetch_loop(int nl) {
        for (int l = 0; l < nl; ++l) {
            const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
            const std::vector<int>& list = pf_list_[(size_t) l];
            for (size_t i0 = 0; i0 < list.size();) {
                const int64_t s0 = pf_base_[(size_t) l] + (int64_t) i0;
                int64_t room = 0;
                {
                    std::unique_lock<std::mutex> lk(pf_mu_);
                    pf_cv_.wait(lk, [&] { return pf_stop_ || s0 < pf_released_ + ring_pieces_; });
                    if (pf_stop_) return;
                    room = pf_released_ + ring_pieces_ - s0;
                }
                const size_t i1 = std::min(list.size(), i0 + (size_t) room);
                auto at = [&](size_t i) { return ring_ + (size_t) ((pf_base_[(size_t) l] + (int64_t) i) % ring_pieces_) * slot_; };
                std::atomic<bool> ok{true};
                std::atomic<size_t> next{i0};
                auto worker = [&] {
                    for (size_t i; (i = next.fetch_add(1)) < i1;) {
                        const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) list[i] * el.blob_bytes;
                        if (!platform::pread_all(m_.experts_fd(), at(i), el.blob_bytes, off)) ok = false;
                    }
                };
                std::vector<std::thread> th;
                for (int i = 1; i < std::min<int>(kReadThreads, (int) (i1 - i0)); ++i) th.emplace_back(worker);
                worker();
                for (std::thread& t : th) t.join();
                std::lock_guard<std::mutex> lk(pf_mu_);
                if (!ok) pf_failed_ = true;
                pf_ready_ = pf_base_[(size_t) l] + (int64_t) i1;
                pf_cv_.notify_all();
                i0 = i1;
            }
        }
    }

    // y[nc][rows] = x . W^T over bounds {0, nc}
    void dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream) {
        basalt::prefill::mmq::Product p;
        p.w = w->ptr;
        p.type = w->type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = basalt::prefill::mmq::matrix_bytes(w->type, rows, cols);
        p.n = 1;
        p.xq = xq;
        p.bounds = sbnd_;
        p.ids = ident_;
        p.total_rows = nc;
        p.max_rows = nc;
        p.dst = dst;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }

    template <class P>
    bool dev(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dev_.push_back(v);
        p = (P*) v;
        return true;
    }

    template <class P>
    bool pin(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMallocHost(&v, bytes) != cudaSuccess) return false;
        pinned_.push_back(v);
        p = (P*) v;
        return true;
    }

    const DsModel& m_;
    const Geometry& g_;
    LayerOps& ops_;
    core::ExpertTier* tier_ = nullptr;
    bool tier_tried_ = false;
    prefill::PeerShare* split_share_ = nullptr;
    prefill::ShareRates split_rates_{};
    struct Stage {
        uint8_t *blobs = nullptr, *host = nullptr;
        int32_t* tok = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
        const void **h_w_gu = nullptr, **h_w_dn = nullptr;
        cudaEvent_t copied = nullptr, done = nullptr;
    };
    Stage stage_[2];
    cudaStream_t copy_ = nullptr, ids_st_ = nullptr;
    cudaEvent_t ids_ev_in_ = nullptr, ids_ev_out_ = nullptr;
    int ids_staged_layer_ = -1, ids_staged_tokens_ = 0;
    uint64_t launch_ = 0;
    bool ahead_ = false, ahead_primed_ = false, ahead_ready_ = false;
    int run_layers_ = 0;
    std::vector<int> layer_tokens_;                 // [layer] the chunk's tokens through it
    std::vector<std::vector<uint8_t>> on_peer_;     // [layer][expert] the second card computes it in a long chunk
    int64_t issued_ = 0, consumed_ = 0;
    Stage dstage_[prefillp::kAheadSlots];
    int32_t *tok_all_ = nullptr, *bnd_all_ = nullptr;
    // read-ahead of the experts that only the file has
    std::thread pf_th_;
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    int64_t pf_ready_ = 0, pf_released_ = 0;   // ring pieces read; pieces whose copies are done
    bool pf_on_ = false, pf_stop_ = false, pf_failed_ = false;
    uint8_t* ring_ = nullptr;                  // the tier's PromptHost ring
    int64_t ring_pieces_ = 0;
    std::deque<std::pair<cudaEvent_t, int64_t>> pf_out_;   // copies out of the ring in flight: event, pieces done after it
    std::vector<cudaEvent_t> pf_events_;                  // events free for reuse
    std::vector<std::vector<int32_t>> pf_idx_;
    std::vector<std::vector<int>> pf_list_;
    std::vector<int64_t> pf_base_;             // [layer] the ring order's first piece of the layer
    int cap_;
    const int device_;    // the card this runs on (the main device with one card)
    const int tier_lo_;   // the global layer its tier's layer 0 covers: a tier call's index is il - tier_lo_
    int64_t max_rows_ = 0;               // (token, slot) rows one launch handles
    size_t slot_ = 0;
    std::vector<void*> dev_, pinned_;
    void *xq1_ = nullptr, *xq2_ = nullptr, *xq_tok_ = nullptr;
    uint16_t* x_f16_ = nullptr;
    int32_t *ident_ = nullptr, *sbnd_ = nullptr;
    float *gu_ = nullptr, *rows_ = nullptr;
    float *hx_ = nullptr, *hrows_ = nullptr;
    int32_t* map_ = nullptr;                 // [pair] the row of the layer's rows that holds it
    int32_t *h_ids_ = nullptr, *h_tok_[2] = {nullptr, nullptr}, *h_map_[2] = {nullptr, nullptr}, *h_bnd_[2] = {nullptr, nullptr};
    cudaEvent_t h_done_[2] = {nullptr, nullptr};
    uint8_t* act_ = nullptr;
    basalt::prefill::mmq::Context ctx_;
    bool has_stq_ = false, all_stq_ = false;
    cublasHandle_t blas_ = nullptr;
    cudaStream_t dq_st_ = nullptr;
    uint16_t *dq_gu_[2] = {nullptr, nullptr}, *dq_dn_[2] = {nullptr, nullptr};
    cudaEvent_t dq_done_[2] = {nullptr, nullptr}, dq_free_[2] = {nullptr, nullptr};
    void* stq_fused_scr_ = nullptr;
    StqFusedPlan *stq_fused_plan_ = nullptr, *h_fused_plan_ = nullptr;
    uint32_t *stq_v8_plan_ = nullptr, *h_v8_plan_ = nullptr;
    size_t stq_v8_plan_words_ = 0;
    int64_t stq_v8_max_rows_ = 0;
    uint64_t stq_stage_seq_ = 0, stq_dq_seq_ = 0;
    std::vector<std::unique_ptr<StqPeerPrefill>> stq_peers_;   // one per second card (--gpu-mode peer); null where open failed
};

}  // namespace

std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<Impl>(model, ops, max_tokens, card);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
