// src/models/xing41/prompt_moe.cpp - streaming expert-grouped MMQ + PeerShare::Reduce + short-prompt CPU-tail prefill.
#include "models/xing41/prompt_moe.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/model.hpp"

#include <algorithm>
#include <numeric>
#include <thread>
#include <utility>

namespace basalt::models::xing41 {
namespace {

namespace mmq = basalt::prefill::mmq;

uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

size_t read_past(const Pack& p) {
    size_t past = 16;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes || is_stq_layer(e)) continue;
        past = std::max(past, mmq::read_past_bytes(e.gu_type, p.geo.n_embd));
        past = std::max(past, mmq::read_past_bytes(e.d_type, p.geo.n_ff_exp));
    }
    return past;
}

struct ScratchPlan {
    uint64_t total = 0;
    uint64_t rows = 0, ident = 0, tok = 0, pair = 0, gu = 0, h = 0, xq_tok = 0, xq1 = 0, xq2 = 0, peer_acc = 0;
    uint64_t ident_n = 0;
    int launch_cap = 0;
    bool has_peer_acc = false;
};

ScratchPlan plan_pmoe_scratch(const Geometry& g, int tokens, bool peer_share) {
    ScratchPlan p;
    auto take = [&](uint64_t bytes) {
        const uint64_t off = p.total;
        p.total = align256(p.total + std::max<uint64_t>(bytes, 16));
        return off;
    };
    const uint64_t T = (uint64_t) std::max(tokens, 1);
    const uint64_t P = T * (uint64_t) g.n_used;
    const uint64_t L = std::min<uint64_t>(P, (uint64_t) kPromptLaunchRows);
    p.launch_cap = (int) L;
    p.ident_n = L + kPromptTilePad;
    p.rows = take(L * (uint64_t) g.n_embd * sizeof(float));
    p.ident = take(p.ident_n * sizeof(int32_t));
    p.tok = take(P * sizeof(int32_t));
    p.pair = take(P * sizeof(int32_t));
    p.gu = take(L * 2ull * (uint64_t) g.n_ff_exp * sizeof(float));
    p.h = take(L * (uint64_t) g.n_ff_exp * sizeof(float));
    p.xq_tok = take(mmq::q8_bytes((int64_t) T, g.n_embd));
    p.xq1 = take(mmq::q8_bytes((int64_t) L, g.n_embd));
    p.xq2 = take(mmq::q8_bytes((int64_t) L, g.n_ff_exp));
    if (peer_share) {
        p.has_peer_acc = true;
        p.peer_acc = take(T * (uint64_t) g.n_embd * sizeof(float));
    }
    return p;
}

struct MainSlice {
    int e = 0;
    int32_t off = 0;
    int32_t cnt = 0;
};

struct CpuWork {
    std::vector<kernels::cpu::ExpertJobMulti> jobs;
    std::vector<int32_t> exp_counts, act_tok, tok, pair;
    std::thread th;
    void join() {
        if (th.joinable()) th.join();
    }
    ~CpuWork() { join(); }
};

}  // namespace

uint64_t prompt_stage_stride(const Pack& p) {
    uint64_t unit = 16;
    uint64_t blob = 0;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        if (!is_stq_layer(e)) {
            for (int t : {e.gu_type, e.d_type}) unit = std::lcm<uint64_t>(unit, ggml_type_size((ggml_type) t));
        }
        blob = std::max<uint64_t>(blob, e.blob_bytes);
    }
    return blob ? ((blob + unit - 1) / unit) * unit : 0;
}

bool prompt_moe_usable(const Pack& p, int l_begin, int l_end) {
    const int hi = (l_end < 0 || l_end > (int) p.experts.size()) ? (int) p.experts.size() : l_end;
    const int lo = std::max(0, l_begin);
    bool any = false;
    for (int l = lo; l < hi; ++l) {
        const ExpertLayer& e = p.experts[(size_t) l];
        if (!e.blob_bytes) continue;
        if (is_stq_layer(e)) {
            if (!kernels::exl3_expert_supported(e.gu_type, e.d_type, p.geo.n_embd, p.geo.n_ff_exp)) return false;
            any = true;
            continue;
        }
        if (!mmq::built()) return false;
        if (!mmq::fits(e.gu_type, 2 * (int64_t) p.geo.n_ff_exp) || !mmq::fits(e.d_type, p.geo.n_embd)) return false;
        const kernels::NativeExpertLayout L =
            kernels::native_expert_layout(e.gu_type, e.d_type, p.geo.n_embd, p.geo.n_ff_exp);
        if (L.up_type != L.gu_type || L.up_off != (size_t) p.geo.n_ff_exp * L.gu_row) return false;
        any = true;
    }
    return any && p.geo.n_used <= kMaxExpertsPerToken && (p.geo.n_embd % 4) == 0;
}

uint64_t prompt_moe_window_bytes(const Pack& p, int tokens, bool peer_share) {
    if (tokens <= kExpertRows || !prompt_moe_usable(p)) return 0;
    bool has_mmq = false, has_stq = false;
    uint64_t max_stq_blob = 0;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        if (is_stq_layer(e)) {
            has_stq = true;
            max_stq_blob = std::max(max_stq_blob, e.blob_bytes);
        } else {
            has_mmq = true;
        }
    }
    uint64_t bytes = 0;
    if (has_mmq) {
        const uint64_t stage = (uint64_t) kPromptStages * ((uint64_t) kPromptStageExperts * prompt_stage_stride(p) + read_past(p));
        bytes += stage + plan_pmoe_scratch(p.geo, tokens, peer_share).total;
    }
    if (has_stq) {
        const Geometry& g = p.geo;
        const uint64_t T = (uint64_t) std::max(tokens, 1);
        const uint64_t P = T * (uint64_t) g.n_used;
        const uint64_t cr = std::min<uint64_t>(P, (uint64_t) kStqChunkRows);
        const uint64_t E = (uint64_t) g.n_embd, F = (uint64_t) g.n_ff_exp;
        bytes += 2 * align256(max_stq_blob) + 2 * align256(2 * F * E * 2) + 2 * align256(E * F * 2) +
                 align256(T * E * 2) + align256(cr * E * 2) + align256(cr * F * 2) + align256(cr * 2 * F * 4) +
                 align256(cr * E * 4) + 2 * align256(P * 4) + align256(cr * 4) +
                 align256(kernels::exl3_expert_scratch_bytes(kStqFusedRows, g.n_embd, g.n_ff_exp)) + 512 +
                 (peer_share ? align256(T * E * 4) : 0);
    }
    return bytes;
}

PromptMoe::~PromptMoe() {
    const core::OnDevice here(m_.card_device(card_));
    release_buffers();
    destroy_stq_state();
    if (copy_) cudaStreamSynchronize(copy_);
    if (ids_stream_) cudaStreamSynchronize(ids_stream_);
    for (Stage& b : stage_) {
        if (b.bounds) cudaFree(b.bounds);
        if (b.host) cudaFreeHost(b.host);
        if (b.w_gu) cudaFree(b.w_gu);
        if (b.w_d) cudaFree(b.w_d);
        if (b.w_gu_h) cudaFreeHost(b.w_gu_h);
        if (b.w_d_h) cudaFreeHost(b.w_d_h);
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    if (tok_pin_) cudaFreeHost(tok_pin_);
    if (pair_pin_) cudaFreeHost(pair_pin_);
    if (cpu_rows_) cudaFreeHost(cpu_rows_);
    if (cpu_x_) cudaFreeHost(cpu_x_);
    if (cpu_act_) platform::free_aligned(cpu_act_);
    if (file_bounce_) cudaFreeHost(file_bounce_);
    if (x_ready_) cudaEventDestroy(x_ready_);
    if (host_done_) cudaEventDestroy(host_done_);
    if (ids_ready_) cudaEventDestroy(ids_ready_);
    if (ids_done_) cudaEventDestroy(ids_done_);
    if (ids_stream_) cudaStreamDestroy(ids_stream_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptMoe::init(int max_chunk, cublasHandle_t cublas, std::string& err) {
    const core::OnDevice here(m_.card_device(card_));
    cublas_ = cublas;
    const Pack& p = m_.pack();
    const Geometry& g = m_.geo();
    stride_ = (size_t) prompt_stage_stride(p);
    past_ = read_past(p);
    max_chunk_ = max_chunk;
    const size_t pairs = (size_t) max_chunk * (size_t) g.n_used;
    const size_t ptr_bytes = (size_t) kPromptStageExperts * sizeof(void*);

    bool ok = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaStreamCreateWithFlags(&ids_stream_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&ids_ready_, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&ids_done_, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&host_done_, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&x_ready_, cudaEventDisableTiming) == cudaSuccess &&
              cudaHostAlloc(reinterpret_cast<void**>(&tok_pin_), pairs * sizeof(int32_t), cudaHostAllocDefault) ==
                  cudaSuccess &&
              cudaHostAlloc(reinterpret_cast<void**>(&pair_pin_), pairs * sizeof(int32_t), cudaHostAllocDefault) ==
                  cudaSuccess;
    if (ok) cudaEventRecord(host_done_, stream_);
    for (Stage& b : stage_) {
        ok = ok && cudaMalloc(reinterpret_cast<void**>(&b.bounds), (kPromptStageExperts + 1) * sizeof(int32_t)) ==
                       cudaSuccess &&
             cudaHostAlloc(reinterpret_cast<void**>(&b.host), (kPromptStageExperts + 1) * sizeof(int32_t),
                           cudaHostAllocDefault) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&b.w_gu), ptr_bytes) == cudaSuccess &&
             cudaMalloc(reinterpret_cast<void**>(&b.w_d), ptr_bytes) == cudaSuccess &&
             cudaHostAlloc(reinterpret_cast<void**>(&b.w_gu_h), ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc(reinterpret_cast<void**>(&b.w_d_h), ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) cudaEventRecord(b.done, stream_);
    }
    if (!ok) {
        cudaGetLastError();
        err = "xing41 prompt: failed initializing MMQ expert staging metadata";
        return false;
    }

    // Preload MMQ kernel tiles once on this card and every Peer GPU so first prefill launch does not stall copies.
    std::vector<std::pair<int, int64_t>> tiles;
    const int l_lo = m_.layer_begin(card_);
    const int l_hi = m_.layer_end(card_);
    for (int l = l_lo; l < l_hi && l < (int) p.experts.size(); ++l) {
        const ExpertLayer& e = p.experts[(size_t) l];
        if (!e.blob_bytes || is_stq_layer(e)) continue;
        for (const auto& t :
             {std::make_pair(e.gu_type, 2 * (int64_t) g.n_ff_exp), std::make_pair(e.d_type, (int64_t) g.n_embd)}) {
            if (std::find(tiles.begin(), tiles.end(), t) == tiles.end()) tiles.push_back(t);
        }
    }
    if (!tiles.empty()) {
        for (const auto& [t, rows] : tiles) mmq::load(t, rows);
        if (core::ExpertTier* tier = m_.tier(card_); tier && tier->peer_share()) {
            for (const auto& pe : tier->peers()) {
                const core::OnDevice od(pe->device());
                for (const auto& [t, rows] : tiles) mmq::load(t, rows);
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "xing41 prompt: MMQ tile load failed";
            return false;
        }
    }
    return true;
}

bool PromptMoe::ensure_staging(std::string& err) {
    if (stage_[0].blobs) return true;
    const size_t one = (size_t) kPromptStageExperts * stride_ + past_;
    for (Stage& b : stage_) {
        if (cudaMalloc(reinterpret_cast<void**>(&b.blobs), one) != cudaSuccess ||
            cudaMemset(b.blobs + (size_t) kPromptStageExperts * stride_, 0, past_) != cudaSuccess) {
            cudaGetLastError();
            release_buffers();
            err = "xing41 prompt: out of device memory for MMQ expert staging";
            return false;
        }
    }
    staging_bytes_ = (uint64_t) kPromptStages * (uint64_t) one;
    return true;
}

bool PromptMoe::ensure_scratch(int tokens, bool peer_share, std::string& err) {
    if (tokens <= cap_ && scratch_base_ && (!peer_share || peer_acc_)) return true;
    if (scratch_base_) {
        cudaStreamSynchronize(stream_);
        cudaFree(scratch_base_);
        scratch_base_ = nullptr;
        scratch_bytes_ = 0;
        cap_ = 0;
        launch_cap_ = 0;
        peer_acc_ = nullptr;
    }
    const ScratchPlan sp = plan_pmoe_scratch(m_.geo(), tokens, peer_share);
    if (cudaMalloc(&scratch_base_, (size_t) sp.total) != cudaSuccess) {
        cudaGetLastError();
        err = "xing41 prompt: out of device memory for MMQ prompt scratch";
        return false;
    }
    uint8_t* base = static_cast<uint8_t*>(scratch_base_);
    rows_ = reinterpret_cast<float*>(base + sp.rows);
    ident_ = reinterpret_cast<int32_t*>(base + sp.ident);
    tok_ = reinterpret_cast<int32_t*>(base + sp.tok);
    pair_ = reinterpret_cast<int32_t*>(base + sp.pair);
    gu_ = reinterpret_cast<float*>(base + sp.gu);
    h_ = reinterpret_cast<float*>(base + sp.h);
    xq_tok_ = base + sp.xq_tok;
    xq1_ = base + sp.xq1;
    xq2_ = base + sp.xq2;
    peer_acc_ = sp.has_peer_acc ? reinterpret_cast<float*>(base + sp.peer_acc) : nullptr;
    mmq::iota(ident_, (int64_t) sp.ident_n, stream_);
    scratch_bytes_ = sp.total;
    cap_ = tokens;
    launch_cap_ = sp.launch_cap;
    return true;
}

bool PromptMoe::ensure_cpu_host(std::string& err) {
    if (cpu_rows_) return true;
    const size_t E = (size_t) m_.geo().n_embd;
    const size_t act_bytes = (size_t) kCpuShortLimit * kernels::cpu::kNativeActBytes;
    if (cudaHostAlloc(reinterpret_cast<void**>(&cpu_rows_), (size_t) kCpuMaxRows * E * sizeof(float),
                      cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void**>(&cpu_x_), (size_t) kCpuShortLimit * E * sizeof(float),
                      cudaHostAllocDefault) != cudaSuccess ||
        !(cpu_act_ = static_cast<uint8_t*>(platform::alloc_aligned(act_bytes, 64)))) {
        cudaGetLastError();
        err = "xing41 prompt: out of host memory for short-prompt CPU share";
        return false;
    }
    return true;
}

bool PromptMoe::ensure_file_bounce(size_t bytes, std::string& err) {
    if (file_bounce_ && bytes <= file_bounce_bytes_) return true;
    if (file_bounce_) {
        cudaFreeHost(file_bounce_);
        file_bounce_ = nullptr;
        file_bounce_bytes_ = 0;
    }
    const size_t sz = std::max(bytes, stride_);
    if (cudaHostAlloc(reinterpret_cast<void**>(&file_bounce_), sz, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        err = "xing41 prompt: out of pinned host memory for file expert bounce";
        return false;
    }
    file_bounce_bytes_ = sz;
    return true;
}

bool PromptMoe::ensure_buffers(int tokens, bool peer_share, std::string& err) {
    if (tokens > max_chunk_) {
        err = "xing41 prompt: chunk exceeds max_chunk";
        return false;
    }
    return ensure_staging(err) && ensure_scratch(tokens, peer_share, err);
}

void PromptMoe::release_buffers() {
    prepared_layer_ = -1;
    release_stq_buffers();
    if (core::ExpertTier* tier = m_.tier(card_)) tier->release_peer_reduce();
    if (!stage_[0].blobs && !scratch_base_) return;
    const core::OnDevice here(m_.card_device(card_));
    if (copy_) cudaStreamSynchronize(copy_);
    if (stream_) cudaStreamSynchronize(stream_);
    for (Stage& b : stage_) {
        if (b.blobs) {
            cudaFree(b.blobs);
            b.blobs = nullptr;
        }
    }
    if (scratch_base_) {
        cudaFree(scratch_base_);
        scratch_base_ = nullptr;
    }
    rows_ = nullptr;
    ident_ = nullptr;
    tok_ = nullptr;
    pair_ = nullptr;
    gu_ = nullptr;
    h_ = nullptr;
    xq_tok_ = nullptr;
    xq1_ = nullptr;
    xq2_ = nullptr;
    peer_acc_ = nullptr;
    staging_bytes_ = 0;
    scratch_bytes_ = 0;
    cap_ = 0;
    launch_cap_ = 0;
}

bool PromptMoe::start_ids(const int32_t* d_ids, int32_t* h_ids, int T, std::string& err) {
    const size_t bytes = (size_t) T * (size_t) m_.geo().n_used * sizeof(int32_t);
    if (cudaEventRecord(ids_ready_, stream_) != cudaSuccess ||
        cudaStreamWaitEvent(ids_stream_, ids_ready_, 0) != cudaSuccess ||
        cudaMemcpyAsync(h_ids, d_ids, bytes, cudaMemcpyDeviceToHost, ids_stream_) != cudaSuccess ||
        cudaEventRecord(ids_done_, ids_stream_) != cudaSuccess) {
        err = std::string("xing41 prompt: router ids copy: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool PromptMoe::wait_ids(std::string& err) {
    if (cudaEventSynchronize(ids_done_) != cudaSuccess) {
        err = std::string("xing41 prompt: router ids wait: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void PromptMoe::group_pairs(int T, const int32_t* ids) {
    const int K = m_.geo().n_used;
    const int NE = m_.geo().n_expert;
    const int P = T * K;
    start_.assign((size_t) NE + 1, 0);
    for (int p = 0; p < P; ++p) {
        if (ids[p] >= 0) ++start_[(size_t) ids[p] + 1];
    }
    for (int e = 0; e < NE; ++e) start_[(size_t) e + 1] += start_[(size_t) e];
    fill_.assign(start_.begin(), start_.end() - 1);
    pairs_.resize((size_t) P);
    for (int p = 0; p < P; ++p) {
        if (ids[p] >= 0) pairs_[(size_t) fill_[(size_t) ids[p]]++] = p;
    }
}

prefill::PeerShare::Layer PromptMoe::make_share_layer(int il) const {
    const int F = m_.geo().n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    prefill::PeerShare::Layer sl;
    sl.gu_type = el.gu_type;
    sl.d_type = el.d_type;
    sl.blob_bytes = el.blob_bytes;
    sl.stride = stride_;
    sl.gu_stride = stride_;
    sl.down_off = m_.expert_layout(il).down_off;
    sl.d_stride = stride_;
    const bool nvfp4 = (el.gu_type == GGML_TYPE_NVFP4 || el.d_type == GGML_TYPE_NVFP4);
    const int d_type = el.d_type;
    const size_t stride = stride_;
    const size_t tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    if ((F % 4) == 0) {
        sl.act_quant = [F, nvfp4, d_type, stride, tail_off](const float* gu, void* hq,
                                                            const prefill::PeerShare::Launch& l, void* stream) {
            mmq::ClampedTails tails;
            if (nvfp4) {
                tails.blobs = l.stage + stride * (size_t) l.q0;
                tails.stride = stride;
                tails.tail_off = tail_off;
                tails.bounds = l.bounds;
                tails.n = l.n;
            }
            mmq::swiglu_clamped_quantize(gu, nullptr, hq, d_type, l.rows, F, /*limit=*/0.0f, stream,
                                         nvfp4 ? &tails : nullptr, /*exact_exp=*/true);
        };
    } else {
        sl.act = [F, nvfp4, stride, tail_off](const float* gu, float* h, const prefill::PeerShare::Launch& l,
                                              void* stream) {
            if (nvfp4) {
                mmq::SwigluForm form;
                form.tail_stride = stride;
                mmq::swiglu(gu, h, l.rows, F, /*interleaved=*/false, stream,
                            reinterpret_cast<const float*>(l.stage + stride * (size_t) l.q0 + tail_off), l.bounds,
                            l.n, form);
            } else {
                kernels::swiglu_scaled(gu, gu + F, nullptr, nullptr, h, l.rows, F, 2 * (int64_t) F, stream);
            }
        };
    }
    return sl;
}

void PromptMoe::prepare_layer(int il) {
    if (prepared_layer_ == il || il < 0 || il >= m_.geo().n_layers) return;
    core::ExpertTier* tier = m_.tier(card_);
    if (!tier) return;
    const int tl = m_.tier_layer(il);
    if (tl < 0) return;
    prefill::PeerShare* share = tier->share_for(tl);
    if (!share) return;
    const int cap = share->stage_capacity();
    if (cap <= 0) return;
    const int NE = m_.geo().n_expert;
    std::vector<prefill::PeerShare::Expert> ex;
    ex.reserve((size_t) std::min(NE, cap));
    for (int e = 0; e < NE && (int) ex.size() < cap; ++e) {
        const core::ExpertTier::Source src = tier->locate(tl, e);
        if (!src.peer) continue;
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer;
        x1.on_peer = true;
        ex.push_back(x1);
    }
    if (ex.empty()) return;
    share->prepare(make_share_layer(il), ex);
    prepared_layer_ = il;
}

bool PromptMoe::start_peer(int il, int T, const float* x, const float* w, const std::vector<int>& experts, int64_t& at,
                           prefill::PeerShare::Reduce& red, std::vector<int32_t>& peer_counts, std::string& err) {
    red = prefill::PeerShare::Reduce{};
    peer_counts.clear();
    if (experts.empty()) return true;
    const Geometry& g = m_.geo();
    const int K = g.n_used;
    core::ExpertTier* tier = m_.tier(card_);
    const int tl = m_.tier_layer(il);

    peer_tok_flat_.clear();
    peer_pair_flat_.clear();
    int64_t total_peer_rows = 0;
    for (int e : experts) total_peer_rows += (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]);
    peer_tok_flat_.reserve((size_t) total_peer_rows);
    peer_pair_flat_.reserve((size_t) total_peer_rows);
    peer_counts.reserve(experts.size());

    std::vector<prefill::PeerShare::Expert> ex;
    ex.reserve(experts.size());
    for (int e : experts) {
        const core::ExpertTier::Source src = tier->locate(tl, e);
        const size_t off = peer_tok_flat_.size();
        const int32_t cnt = start_[(size_t) e + 1] - start_[(size_t) e];
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            const int32_t p = pairs_[(size_t) i];
            const int32_t tk = p / K;
            peer_tok_flat_.push_back(tk);
            peer_pair_flat_.push_back(p);
            tok_pin_[at] = tk;
            pair_pin_[at] = p;
            ++at;
        }
        peer_counts.push_back(cnt);
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        if (!x1.blob) x1.blob = tier->host_blob(tl, e);
        if (!x1.blob) {
            err = "xing41 prompt: expert " + std::to_string(e) + " of layer " + std::to_string(il) +
                  " has no peer or host copy";
            return false;
        }
        x1.on_peer = src.peer != nullptr;
        x1.tok = cnt > 0 ? (peer_tok_flat_.data() + off) : nullptr;
        x1.pair = cnt > 0 ? (peer_pair_flat_.data() + off) : nullptr;
        x1.n = cnt;
        ex.push_back(x1);
    }

    const prefill::PeerShare::Layer sl = make_share_layer(il);
    red.w_main = w;
    red.w_count = (int64_t) T * (int64_t) K;
    red.acc_dst = peer_acc_;
    red.active = false;
    return tier->share_for(tl)->run(sl, x, T, ex, peer_acc_, stream_, err, &red);
}

bool PromptMoe::copy_expert(int il, int e, uint8_t* dst, std::string& err) {
    core::ExpertTier* tier = m_.tier(card_);
    const int tl = m_.tier_layer(il);
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const core::ExpertTier::Source src = tier->locate(tl, e);
    cudaError_t ce;
    if (src.dev) {
        ce = cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
    } else if (src.pinned) {
        ce = cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
    } else if (const uint8_t* hb = tier->host_blob(tl, e)) {
        ce = cudaMemcpyAsync(dst, hb, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
    } else if (src.peer) {
        ce = cudaMemcpyPeerAsync(dst, m_.card_device(card_), src.peer, tier->peer_for(tl)->device(), el.blob_size(e),
                                 copy_);
    } else {
        const size_t eb = (size_t) el.blob_size(e);
        if (!ensure_file_bounce(eb, err)) return false;
        if (cudaStreamSynchronize(copy_) != cudaSuccess ||
            !platform::pread_all(m_.read_fd(), file_bounce_, eb, m_.pack().experts_range.offset + el.blob_offset(e))) {
            err = "xing41 prompt: failed reading cold expert " + std::to_string(e) + " of layer " + std::to_string(il);
            return false;
        }
        ce = cudaMemcpyAsync(dst, file_bounce_, eb, cudaMemcpyHostToDevice, copy_);
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(copy_);
    }
    if (ce != cudaSuccess) {
        err = std::string("xing41 prompt: staging expert failed: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void PromptMoe::products(int il, int T, const uint8_t* blobs, const void* const* w_gu, const void* const* w_d,
                         const int32_t* bounds, int nb, int64_t pos, int64_t rows, int64_t max_rows) {
    const Geometry& g = m_.geo();
    const int E = g.n_embd;
    const int F = g.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    mmq::gather_q8(xq_tok_, T, tok_ + pos, xq1_, rows, E, stream_);

    mmq::Product p;
    p.w = blobs;
    p.w_ptrs = w_gu;
    p.type = el.gu_type;
    p.w_rows = 2 * (int64_t) F;
    p.w_cols = E;
    p.expert_bytes = stride_;
    p.n = nb;
    p.xq = xq1_;
    p.bounds = bounds;
    p.ids = ident_;
    p.total_rows = rows;
    p.max_rows = max_rows;
    p.dst = gu_;
    p.ld_dst = p.w_rows;
    ctx_.run(p, stream_);

    const bool nvfp4 = (el.gu_type == GGML_TYPE_NVFP4 || el.d_type == GGML_TYPE_NVFP4);
    if ((F % 4) == 0) {
        mmq::ClampedTails tails;
        if (nvfp4) {
            tails.ptrs = reinterpret_cast<const uint8_t* const*>(w_gu);
            tails.blobs = blobs;
            tails.stride = stride_;
            tails.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
            tails.bounds = bounds;
            tails.n = nb;
        }
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, F, /*limit=*/0.0f, stream_,
                                     nvfp4 ? &tails : nullptr, /*exact_exp=*/true);
    } else {
        if (nvfp4) {
            mmq::SwigluForm form;
            form.tail_stride = stride_;
            mmq::swiglu(gu_, h_, rows, F, /*interleaved=*/false, stream_,
                        blobs ? reinterpret_cast<const float*>(blobs + el.blob_bytes - kernels::cpu::kNvfp4Tail)
                              : nullptr,
                        bounds, nb, form);
        } else {
            kernels::swiglu_scaled(gu_, gu_ + F, nullptr, nullptr, h_, rows, F, 2 * (int64_t) F, stream_);
        }
        mmq::quantize(h_, nullptr, xq2_, el.d_type, F, F, rows, stream_);
    }

    mmq::Product d;
    d.w = blobs ? (blobs + m_.expert_layout(il).down_off) : nullptr;
    d.w_ptrs = w_d;
    d.type = el.d_type;
    d.w_rows = E;
    d.w_cols = F;
    d.expert_bytes = stride_;
    d.n = nb;
    d.xq = xq2_;
    d.bounds = bounds;
    d.ids = ident_;
    d.total_rows = rows;
    d.max_rows = max_rows;
    d.dst = rows_;
    d.ld_dst = E;
    ctx_.run(d, stream_);
}

bool PromptMoe::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out,
                       std::string& err) {
    if (is_stq_layer(m_.pack().experts[(size_t) il])) {
        return routed_stq(il, T, x, ids, w, out, err);
    }
    const Geometry& g = m_.geo();
    const int E = g.n_embd;
    const int K = g.n_used;
    const int NE = g.n_expert;
    core::ExpertTier* tier = m_.tier(card_);
    const int tl = m_.tier_layer(il);
    prefill::PeerShare* share = tier->share_for(tl);
    if (!ensure_buffers(T, share != nullptr, err)) return false;

    for (int p = 0; p < T * K; ++p) {
        if (ids[p] >= NE) {
            err = "xing41 prompt: router returned out-of-range expert " + std::to_string(ids[p]);
            return false;
        }
    }

    cudaEventSynchronize(host_done_);
    group_pairs(T, ids);

    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    auto n_rows = [&](int e) { return (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]); };

    // Partition active experts between main GPU and Peer GPU (if present).
    const bool had_prepared = (prepared_layer_ == il);
    prepared_layer_ = -1;
    std::vector<int> main_e, peer_e;
    {
        std::vector<int> ram_all;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0.0;
        for (int e = 0; e < NE; ++e) {
            const int64_t nr = n_rows(e);
            const core::ExpertTier::Source src = tier->locate(tl, e);
            if (share && src.peer && (nr > 0 || had_prepared)) {
                peer_e.push_back(e);
                peer_rows += nr;
            } else if (nr == 0) {
                continue;
            } else if (share && src.pinned) {
                ram_all.push_back(e);
            } else {
                main_e.push_back(e);
                main_rows += nr;
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        // Interleave heavy and light RAM experts so peer_take balances compute and PCIe bandwidth.
        std::sort(ram_all.begin(), ram_all.end(), [&](int a, int b) { return n_rows(a) > n_rows(b); });
        std::vector<int> ram;
        std::vector<int64_t> rr;
        ram.reserve(ram_all.size());
        rr.reserve(ram_all.size());
        size_t lo = 0, hi = ram_all.size();
        while (lo < hi) {
            const int e_hi = ram_all[lo++];
            ram.push_back(e_hi);
            rr.push_back(n_rows(e_hi));
            if (lo < hi) {
                const int e_lo = ram_all[--hi];
                ram.push_back(e_lo);
                rr.push_back(n_rows(e_lo));
            }
        }
        int take = 0;
        if (share && !ram.empty()) {
            take = tier->peer_take(tl, rr, main_rows, main_bytes, peer_rows, T, 0.0);
        }
        for (int i = 0; i < take; ++i) peer_e.push_back(ram[(size_t) i]);
        for (size_t i = (size_t) take; i < ram.size(); ++i) main_e.push_back(ram[i]);

        // If peer cannot allocate its temporary [T, E] reduction buffer, keep peer rows <= T so raw output fits in peer_acc_.
        if (share && !peer_e.empty() && !share->can_reduce(T)) {
            int64_t p_tot = 0;
            for (int e : peer_e) p_tot += n_rows(e);
            while (p_tot > (int64_t) T && !peer_e.empty()) {
                const int e = peer_e.back();
                peer_e.pop_back();
                p_tot -= n_rows(e);
                main_e.push_back(e);
            }
        }
        std::sort(main_e.begin(), main_e.end());
    }

    // Optional heterogeneous CPU-tail for short prompts (T <= 256): offload 1..4-row RAM-only experts in parallel.
    CpuWork cpu;
    if (T <= kCpuShortLimit && tier->pool()) {
        int bus = 0;
        for (int e : main_e) {
            const core::ExpertTier::Source src = tier->locate(tl, e);
            bus += (src.pinned && !src.dev);
        }
        if (bus > 2 && ensure_cpu_host(err)) {
            std::vector<int> cand, cand_rows;
            int crow = 0;
            for (int c = 1; c <= kCpuMaxRowPerExp; ++c) {
                for (int e : main_e) {
                    const core::ExpertTier::Source src = tier->locate(tl, e);
                    if (!src.pinned || src.dev || n_rows(e) != c || crow + c > kCpuMaxRows) continue;
                    cand.push_back(e);
                    cand_rows.push_back(c);
                    crow += c;
                }
            }
            int take = 0, rsum = 0;
            while (take < (int) cand.size() && rsum + cand_rows[(size_t) take] <= bus - take - 1) {
                rsum += cand_rows[(size_t) take++];
            }
            if (take > 0) {
                std::vector<uint8_t> taken((size_t) NE, 0);
                std::vector<int32_t> tok_slot((size_t) T, -1);
                int out_row = 0;
                for (int ci = 0; ci < take; ++ci) {
                    const int e = cand[(size_t) ci];
                    const int c = cand_rows[(size_t) ci];
                    const core::ExpertTier::Source src = tier->locate(tl, e);
                    kernels::cpu::ExpertJobMulti j;
                    j.blob = src.pinned;
                    j.nt = c;
                    for (int i = 0; i < c; ++i) {
                        const int32_t p = pairs_[(size_t) (start_[(size_t) e] + i)];
                        const int32_t t = p / K;
                        if (tok_slot[(size_t) t] < 0) {
                            tok_slot[(size_t) t] = (int32_t) cpu.act_tok.size();
                            cpu.act_tok.push_back(t);
                        }
                        j.nact[i] = cpu_act_ + (size_t) tok_slot[(size_t) t] * kernels::cpu::kNativeActBytes;
                        j.out[i] = cpu_rows_ + (size_t) out_row * (size_t) E;
                        cpu.tok.push_back(t);
                        cpu.pair.push_back(p);
                        ++out_row;
                    }
                    cpu.jobs.push_back(j);
                    cpu.exp_counts.push_back(c);
                    taken[(size_t) e] = 1;
                }
                main_e.erase(std::remove_if(main_e.begin(), main_e.end(), [&](int e) { return taken[(size_t) e] != 0; }),
                             main_e.end());
                if (cudaEventRecord(x_ready_, stream_) != cudaSuccess ||
                    cudaStreamWaitEvent(copy_, x_ready_, 0) != cudaSuccess ||
                    cudaMemcpyAsync(cpu_x_, x, (size_t) T * (size_t) E * sizeof(float), cudaMemcpyDeviceToHost,
                                    copy_) != cudaSuccess ||
                    cudaStreamSynchronize(copy_) != cudaSuccess) {
                    err = std::string("xing41 prompt: short-prompt CPU activation download: ") +
                          cudaGetErrorString(cudaGetLastError());
                    return false;
                }
                cpu.th = std::thread([this, tier, tl, &cpu, E] {
                    const kernels::cpu::NativeFmt& f = tier->fmt(tl);
                    for (size_t i = 0; i < cpu.act_tok.size(); ++i) {
                        kernels::cpu::native_quant_act(f, cpu_x_ + (size_t) cpu.act_tok[i] * (size_t) E,
                                                       cpu_act_ + i * kernels::cpu::kNativeActBytes);
                    }
                    tier->pool()->run_split_multi_native(f, cpu.jobs.data(), (int) cpu.jobs.size());
                });
            }
        }
    }

    // Build main GPU slices (splitting any hot expert with > launch_cap_ rows into <= launch_cap_ sub-slices).
    std::vector<MainSlice> slices;
    slices.reserve(main_e.size() + 8);
    int64_t at = 0;
    for (int e : main_e) {
        const int32_t tot = start_[(size_t) e + 1] - start_[(size_t) e];
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            const int32_t p = pairs_[(size_t) i];
            tok_pin_[at] = p / K;
            pair_pin_[at] = p;
            ++at;
        }
        for (int32_t r0 = 0; r0 < tot; r0 += (int32_t) launch_cap_) {
            slices.push_back({e, r0, std::min<int32_t>((int32_t) launch_cap_, tot - r0)});
        }
    }
    const int64_t main_rows = at;

    // Launch Peer GPU asynchronously while main GPU streams its experts.
    prefill::PeerShare::Reduce peer_red;
    std::vector<int32_t> peer_counts;
    if (!start_peer(il, T, x, w, peer_e, at, peer_red, peer_counts, err)) return false;
    const int64_t peer_end = at;

    // Append CPU-tail (tok, pair) so one single H2D covers main + peer fallback + CPU-tail.
    const int64_t cpu_off = at;
    for (size_t i = 0; i < cpu.tok.size(); ++i) {
        tok_pin_[at] = cpu.tok[i];
        pair_pin_[at] = cpu.pair[i];
        ++at;
    }

    if (at > 0) {
        if (cudaMemcpyAsync(tok_, tok_pin_, (size_t) at * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
                cudaSuccess ||
            cudaMemcpyAsync(pair_, pair_pin_, (size_t) at * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
                cudaSuccess) {
            err = "xing41 prompt: row routing upload failed";
            return false;
        }
    }
    if (main_rows > 0) {
        mmq::quantize(x, nullptr, xq_tok_, el.gu_type, E, E, T, stream_);
    }

    const bool nvfp4 = (el.gu_type == GGML_TYPE_NVFP4 || el.d_type == GGML_TYPE_NVFP4);
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, E) == 0 &&
                           mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0 &&
                           (!nvfp4 || (g.n_ff_exp % 4) == 0);
    const size_t down_off = m_.expert_layout(il).down_off;
    int64_t pos = 0;
    for (size_t b0 = 0; b0 < slices.size();) {
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < slices.size() && nb < kPromptStageExperts) {
            const int64_t c = (int64_t) slices[b0 + (size_t) nb].cnt;
            if (nb > 0 && rows + c > (int64_t) launch_cap_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& B = stage_[launch_++ % kPromptStages];
        cudaEventSynchronize(B.done);
        bool staged = false;
        for (int q = 0; q < nb; ++q) {
            const int e = slices[b0 + (size_t) q].e;
            if (zero_copy) {
                const core::ExpertTier::Source src = tier->locate(tl, e);
                if (src.dev) {
                    B.w_gu_h[q] = src.dev;
                    B.w_d_h[q] = src.dev + down_off;
                    continue;
                }
            }
            uint8_t* dst = B.blobs + stride_ * (size_t) q;
            if (!copy_expert(il, e, dst, err)) return false;
            staged = true;
            if (zero_copy) {
                B.w_gu_h[q] = dst;
                B.w_d_h[q] = dst + down_off;
            }
        }
        if (staged) cudaEventRecord(B.copied, copy_);
        B.host[0] = 0;
        for (int q = 0; q < nb; ++q) B.host[q + 1] = B.host[q] + slices[b0 + (size_t) q].cnt;
        cudaMemcpyAsync(B.bounds, B.host, (size_t) (nb + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        if (zero_copy) {
            cudaMemcpyAsync(B.w_gu, B.w_gu_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(B.w_d, B.w_d_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
        }
        if (staged) cudaStreamWaitEvent(stream_, B.copied, 0);
        products(il, T, zero_copy ? nullptr : B.blobs, zero_copy ? B.w_gu : nullptr, zero_copy ? B.w_d : nullptr,
                 B.bounds, nb, pos, rows, max_rows);
        // Each slice belongs to a single expert -> unique tokens -> race-free accum_weighted_rows.
        for (int q = 0; q < nb; ++q) {
            const int32_t q_off = B.host[q];
            const int32_t q_cnt = B.host[q + 1] - q_off;
            if (q_cnt > 0) {
                kernels::accum_weighted_rows(out, rows_ + (size_t) q_off * (size_t) E, tok_ + pos + q_off, w,
                                             pair_ + pos + q_off, q_cnt, E, stream_);
            }
        }
        cudaEventRecord(B.done, stream_);
        b0 += (size_t) nb;
        pos += rows;
    }

    // Join Peer GPU and accumulate its reduced [T, E] (or raw <= T rows) into `out`.
    if (!peer_e.empty()) {
        if (!share->join(stream_, err)) return false;
        if (peer_red.active) {
            kernels::add_inplace(out, peer_acc_, (int64_t) T * (int64_t) E, stream_);
        } else {
            int64_t p_off = 0;
            for (int32_t cnt : peer_counts) {
                if (cnt > 0) {
                    kernels::accum_weighted_rows(out, peer_acc_ + (size_t) p_off * (size_t) E,
                                                 tok_ + main_rows + p_off, w, pair_ + main_rows + p_off, cnt, E,
                                                 stream_);
                }
                p_off += cnt;
            }
        }
    }

    // Join short-prompt CPU-tail, upload <= 64 rows into `rows_`, and accumulate per expert.
    if (!cpu.jobs.empty()) {
        cpu.join();
        const int64_t cpu_n = (int64_t) cpu.tok.size();
        if (cudaMemcpyAsync(rows_, cpu_rows_, (size_t) cpu_n * (size_t) E * sizeof(float), cudaMemcpyHostToDevice,
                            stream_) != cudaSuccess) {
            err = "xing41 prompt: CPU-tail row upload failed";
            return false;
        }
        int64_t c_off = 0;
        for (int32_t cnt : cpu.exp_counts) {
            if (cnt > 0) {
                kernels::accum_weighted_rows(out, rows_ + (size_t) c_off * (size_t) E, tok_ + cpu_off + c_off, w,
                                             pair_ + cpu_off + c_off, cnt, E, stream_);
            }
            c_off += cnt;
        }
    }
    (void) peer_end;
    cudaEventRecord(host_done_, stream_);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("xing41 prompt: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace basalt::models::xing41
