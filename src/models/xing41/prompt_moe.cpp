// src/models/xing41/prompt_moe.cpp - batched expert-grouped MMQ + 2-GPU PeerShare prompt prefill for Xing4.1-Flash.
#include "models/xing41/prompt_moe.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "models/xing41/kernels/mla_dsa.hpp"
#include "models/xing41/model.hpp"

#include <algorithm>
#include <numeric>
#include <utility>

namespace basalt::models::xing41 {
namespace {

namespace mmq = basalt::prefill::mmq;

uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

size_t read_past(const Pack& p) {
    size_t past = 16;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        past = std::max(past, mmq::read_past_bytes(e.gu_type, p.geo.n_embd));
        past = std::max(past, mmq::read_past_bytes(e.d_type, p.geo.n_ff_exp));
    }
    return past;
}

struct ScratchPlan {
    uint64_t total = 0;
    uint64_t rows = 0, map = 0, ident = 0, tok = 0, gu = 0, h = 0, xq_tok = 0, xq1 = 0, xq2 = 0;
    uint64_t ident_n = 0;
};

ScratchPlan plan_pmoe_scratch(const Geometry& g, int tokens) {
    ScratchPlan p;
    auto take = [&](uint64_t bytes) {
        const uint64_t off = p.total;
        p.total = align256(p.total + std::max<uint64_t>(bytes, 16));
        return off;
    };
    const uint64_t T = (uint64_t) std::max(tokens, 1);
    const uint64_t P = T * (uint64_t) g.n_used;
    p.ident_n = P + kPromptTilePad;
    p.rows = take(P * (uint64_t) g.n_embd * sizeof(float));
    p.map = take(P * sizeof(int32_t));
    p.ident = take(p.ident_n * sizeof(int32_t));
    p.tok = take(P * sizeof(int32_t));
    p.gu = take(T * 2ull * (uint64_t) g.n_ff_exp * sizeof(float));
    p.h = take(T * (uint64_t) g.n_ff_exp * sizeof(float));
    p.xq_tok = take(mmq::q8_bytes((int64_t) T, g.n_embd));
    p.xq1 = take(mmq::q8_bytes((int64_t) T, g.n_embd));
    p.xq2 = take(mmq::q8_bytes((int64_t) T, g.n_ff_exp));
    return p;
}

}  // namespace

uint64_t prompt_stage_stride(const Pack& p) {
    uint64_t unit = 16;
    uint64_t blob = 0;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        for (int t : {e.gu_type, e.d_type}) unit = std::lcm<uint64_t>(unit, ggml_type_size((ggml_type) t));
        blob = std::max<uint64_t>(blob, e.blob_bytes);
    }
    return blob ? ((blob + unit - 1) / unit) * unit : 0;
}

bool prompt_moe_usable(const Pack& p, int l_begin, int l_end) {
    if (!mmq::built()) return false;
    const int hi = (l_end < 0 || l_end > (int) p.experts.size()) ? (int) p.experts.size() : l_end;
    const int lo = std::max(0, l_begin);
    bool any = false;
    for (int l = lo; l < hi; ++l) {
        const ExpertLayer& e = p.experts[(size_t) l];
        if (!e.blob_bytes) continue;
        if (!mmq::fits(e.gu_type, 2 * (int64_t) p.geo.n_ff_exp) || !mmq::fits(e.d_type, p.geo.n_embd)) return false;
        const kernels::NativeExpertLayout L =
            kernels::native_expert_layout(e.gu_type, e.d_type, p.geo.n_embd, p.geo.n_ff_exp);
        if (L.up_type != L.gu_type || L.up_off != (size_t) p.geo.n_ff_exp * L.gu_row) return false;
        any = true;
    }
    return any && p.geo.n_used <= kMaxExpertsPerToken;
}

uint64_t prompt_moe_window_bytes(const Pack& p, int tokens) {
    if (tokens <= kExpertRows || !prompt_moe_usable(p)) return 0;
    const uint64_t stage = (uint64_t) kPromptStages * ((uint64_t) kPromptStageExperts * prompt_stage_stride(p) + read_past(p));
    return stage + plan_pmoe_scratch(p.geo, tokens).total;
}

PromptMoe::~PromptMoe() {
    const core::OnDevice here(m_.card_device(card_));
    release_buffers();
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
    if (map_pin_) cudaFreeHost(map_pin_);
    if (host_done_) cudaEventDestroy(host_done_);
    if (ids_ready_) cudaEventDestroy(ids_ready_);
    if (ids_done_) cudaEventDestroy(ids_done_);
    if (ids_stream_) cudaStreamDestroy(ids_stream_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptMoe::init(int max_chunk, std::string& err) {
    const core::OnDevice here(m_.card_device(card_));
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
              cudaHostAlloc(reinterpret_cast<void**>(&tok_pin_), pairs * sizeof(int32_t), cudaHostAllocDefault) ==
                  cudaSuccess &&
              cudaHostAlloc(reinterpret_cast<void**>(&map_pin_), pairs * sizeof(int32_t), cudaHostAllocDefault) ==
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
        if (!e.blob_bytes) continue;
        for (const auto& t :
             {std::make_pair(e.gu_type, 2 * (int64_t) g.n_ff_exp), std::make_pair(e.d_type, (int64_t) g.n_embd)}) {
            if (std::find(tiles.begin(), tiles.end(), t) == tiles.end()) tiles.push_back(t);
        }
    }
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

bool PromptMoe::ensure_scratch(int tokens, std::string& err) {
    if (tokens <= cap_ && scratch_base_) return true;
    if (scratch_base_) {
        cudaStreamSynchronize(stream_);
        cudaFree(scratch_base_);
        scratch_base_ = nullptr;
        scratch_bytes_ = 0;
        cap_ = 0;
    }
    const ScratchPlan sp = plan_pmoe_scratch(m_.geo(), tokens);
    if (cudaMalloc(&scratch_base_, (size_t) sp.total) != cudaSuccess) {
        cudaGetLastError();
        err = "xing41 prompt: out of device memory for MMQ prompt scratch";
        return false;
    }
    uint8_t* base = static_cast<uint8_t*>(scratch_base_);
    rows_ = reinterpret_cast<float*>(base + sp.rows);
    map_ = reinterpret_cast<int32_t*>(base + sp.map);
    ident_ = reinterpret_cast<int32_t*>(base + sp.ident);
    tok_ = reinterpret_cast<int32_t*>(base + sp.tok);
    gu_ = reinterpret_cast<float*>(base + sp.gu);
    h_ = reinterpret_cast<float*>(base + sp.h);
    xq_tok_ = base + sp.xq_tok;
    xq1_ = base + sp.xq1;
    xq2_ = base + sp.xq2;
    mmq::iota(ident_, (int64_t) sp.ident_n, stream_);
    scratch_bytes_ = sp.total;
    cap_ = tokens;
    return true;
}

bool PromptMoe::ensure_buffers(int tokens, std::string& err) {
    if (tokens > max_chunk_) {
        err = "xing41 prompt: chunk exceeds max_chunk";
        return false;
    }
    return ensure_staging(err) && ensure_scratch(tokens, err);
}

void PromptMoe::release_buffers() {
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
    map_ = nullptr;
    ident_ = nullptr;
    tok_ = nullptr;
    gu_ = nullptr;
    h_ = nullptr;
    xq_tok_ = nullptr;
    xq1_ = nullptr;
    xq2_ = nullptr;
    staging_bytes_ = 0;
    scratch_bytes_ = 0;
    cap_ = 0;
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
        map_pin_[p] = -1;
        if (ids[p] >= 0) pairs_[(size_t) fill_[(size_t) ids[p]]++] = p;
    }
}

bool PromptMoe::start_peer(int il, int T, const float* x, const std::vector<int>& experts, int64_t& at,
                           std::string& err) {
    if (experts.empty()) return true;
    const Geometry& g = m_.geo();
    const int K = g.n_used;
    const int F = g.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    core::ExpertTier* tier = m_.tier(card_);
    const int tl = m_.tier_layer(il);
    peer_tok_.resize(experts.size());
    std::vector<prefill::PeerShare::Expert> ex;
    ex.reserve(experts.size());
    const int64_t first = at;
    for (size_t j = 0; j < experts.size(); ++j) {
        const int e = experts[j];
        const core::ExpertTier::Source src = tier->locate(tl, e);
        std::vector<int32_t>& tk = peer_tok_[j];
        tk.clear();
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            tk.push_back(pairs_[(size_t) i] / K);
            map_pin_[pairs_[(size_t) i]] = (int32_t) at++;
        }
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        if (!x1.blob) x1.blob = tier->host_blob(tl, e);
        if (!x1.blob) {
            err = "xing41 prompt: expert " + std::to_string(e) + " of layer " + std::to_string(il) +
                  " has no peer or host copy";
            return false;
        }
        x1.on_peer = src.peer != nullptr;
        x1.tok = tk.data();
        x1.n = (int) tk.size();
        ex.push_back(x1);
    }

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
    return tier->share_for(tl)->run(sl, x, T, ex, rows_ + (size_t) first * (size_t) g.n_embd, stream_, err);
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
        ce = cudaMemcpyPeerAsync(dst, m_.card_device(card_), src.peer, tier->peer_for(tl)->device(), el.blob_bytes,
                                 copy_);
    } else {
        err = "xing41 prompt: expert " + std::to_string(e) + " of layer " + std::to_string(il) + " has no copy";
        return false;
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
    d.ids = ident_ + pos;
    d.total_rows = rows;
    d.max_rows = max_rows;
    d.dst = rows_;
    d.ld_dst = E;
    ctx_.run(d, stream_);
}

bool PromptMoe::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out,
                       std::string& err) {
    if (!ensure_buffers(T, err)) return false;
    const Geometry& g = m_.geo();
    const int K = g.n_used;
    const int NE = g.n_expert;
    for (int p = 0; p < T * K; ++p) {
        if (ids[p] >= NE) {
            err = "xing41 prompt: router returned out-of-range expert " + std::to_string(ids[p]);
            return false;
        }
    }

    cudaEventSynchronize(host_done_);
    group_pairs(T, ids);

    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    core::ExpertTier* tier = m_.tier(card_);
    const int tl = m_.tier_layer(il);
    auto n_rows = [&](int e) { return (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]); };

    prefill::PeerShare* share = tier->share_for(tl);
    std::vector<int> main_e, peer_e;
    {
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0.0;
        for (int e = 0; e < NE; ++e) {
            if (!n_rows(e)) continue;
            const core::ExpertTier::Source src = tier->locate(tl, e);
            if (share && src.peer) {
                peer_e.push_back(e);
                peer_rows += n_rows(e);
            } else if (share && src.pinned) {
                ram.push_back(e);
            } else {
                main_e.push_back(e);
                main_rows += n_rows(e);
                if (!src.dev) main_bytes += (double) el.blob_bytes;
            }
        }
        std::reverse(ram.begin(), ram.end());
        int take = 0;
        if (share && !ram.empty()) {
            std::vector<int64_t> rr;
            rr.reserve(ram.size());
            for (int e : ram) rr.push_back(n_rows(e));
            take = tier->peer_take(tl, rr, main_rows, main_bytes, peer_rows, 0, 0.0);
        }
        peer_e.insert(peer_e.end(), ram.begin(), ram.begin() + take);
        for (size_t i = (size_t) take; i < ram.size(); ++i) main_e.push_back(ram[i]);
        std::sort(main_e.begin(), main_e.end());
    }

    int64_t at = 0;
    for (int e : main_e) {
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            tok_pin_[at] = pairs_[(size_t) i] / K;
            map_pin_[pairs_[(size_t) i]] = (int32_t) at;
            ++at;
        }
    }
    const int64_t main_rows = at;
    if (!start_peer(il, T, x, peer_e, at, err)) return false;
    if (main_rows) {
        if (cudaMemcpyAsync(tok_, tok_pin_, (size_t) main_rows * sizeof(int32_t), cudaMemcpyHostToDevice, stream_) !=
            cudaSuccess) {
            err = "xing41 prompt: row tokens upload failed";
            return false;
        }
        cudaEventRecord(host_done_, stream_);
        mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g.n_embd, g.n_embd, T, stream_);
    }

    const bool nvfp4 = (el.gu_type == GGML_TYPE_NVFP4 || el.d_type == GGML_TYPE_NVFP4);
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0 &&
                           (!nvfp4 || (g.n_ff_exp % 4) == 0);
    const size_t down_off = m_.expert_layout(il).down_off;
    int64_t pos = 0;
    for (size_t b0 = 0; b0 < main_e.size();) {
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < main_e.size() && nb < kPromptStageExperts) {
            const int64_t c = n_rows(main_e[b0 + (size_t) nb]);
            if (nb > 0 && rows + c > cap_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& B = stage_[launch_++ % kPromptStages];
        cudaEventSynchronize(B.done);
        bool staged = false;
        for (int q = 0; q < nb; ++q) {
            const int e = main_e[b0 + (size_t) q];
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
        for (int q = 0; q < nb; ++q) B.host[q + 1] = B.host[q] + (int32_t) n_rows(main_e[b0 + (size_t) q]);
        cudaMemcpyAsync(B.bounds, B.host, (size_t) (nb + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
        if (zero_copy) {
            cudaMemcpyAsync(B.w_gu, B.w_gu_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(B.w_d, B.w_d_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
        }
        if (staged) cudaStreamWaitEvent(stream_, B.copied, 0);
        products(il, T, zero_copy ? nullptr : B.blobs, zero_copy ? B.w_gu : nullptr, zero_copy ? B.w_d : nullptr,
                 B.bounds, nb, pos, rows, max_rows);
        cudaEventRecord(B.done, stream_);
        b0 += (size_t) nb;
        pos += rows;
    }
    return finish(il, T, w, out, !peer_e.empty(), err);
}

bool PromptMoe::finish(int il, int T, const float* w, float* out, bool peer, std::string& err) {
    const Geometry& g = m_.geo();
    if (peer && !m_.tier(card_)->share_for(m_.tier_layer(il))->join(stream_, err)) return false;
    if (cudaMemcpyAsync(map_, map_pin_, (size_t) T * (size_t) g.n_used * sizeof(int32_t), cudaMemcpyHostToDevice,
                        stream_) != cudaSuccess) {
        err = "xing41 prompt: row map upload failed";
        return false;
    }
    cudaEventRecord(host_done_, stream_);
    weighted_sum_map(rows_, map_, w, T, g.n_used, g.n_embd, out, stream_);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("xing41 prompt: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace basalt::models::xing41
