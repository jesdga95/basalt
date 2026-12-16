// src/models/glm5next/prompt_moe.cpp - see prompt_moe.hpp.
//
// One layer: the host groups the chunk's pairs by expert (the router's ids are on the host already, the tier's lookups
// need them there too), hands the second card its share first so it works while the main card's launches go out, then
// stages the main card's experts kPromptStageExperts at a time on a copy stream - a set's copies run while the set
// before it multiplies - and the products of each set run over all of its rows. The rows land in one block, the main
// card's first and the second card's after them, and one kernel sums each token's picks in k order.
#include "models/glm5next/prompt_moe.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/peer_share.hpp"

#include "models/glm5next/kernels/expert_sum.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"

#include "basalt/platform/file.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <numeric>

namespace basalt::models::glm5next {

namespace {

namespace mmq = basalt::prefill::mmq;

// The bytes the products read past the last staged expert: a matrix whose rows are not whole 256-value tiles is read on
// to the next tile (zeros there, as a stray scale could be a NaN).
size_t read_past(const Pack& p) {
    size_t past = 16;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        past = std::max(past, mmq::read_past_bytes(e.gu_type, p.geo.n_embd));
        past = std::max(past, mmq::read_past_bytes(e.d_type, p.geo.n_ff_exp));
    }
    return past;
}

}  // namespace

uint64_t prompt_stage_stride(const Pack& p) {
    // every layer's experts share the staging, and the products step from one expert to the next in whole blocks of
    // their own format, so the stride is a multiple of every format's block (and 16 bytes) and covers the largest blob
    uint64_t unit = 16, blob = 0;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        for (int t : {e.gu_type, e.d_type}) unit = std::lcm<uint64_t>(unit, ggml_type_size((ggml_type) t));
        blob = std::max<uint64_t>(blob, e.blob_bytes);
    }
    return blob ? (blob + unit - 1) / unit * unit : 0;
}

bool prompt_moe_usable(const Pack& p) {
    if (!mmq::built()) return false;
    bool any = false;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        if (!mmq::fits(e.gu_type, 2 * (int64_t) p.geo.n_ff_exp) || !mmq::fits(e.d_type, p.geo.n_embd)) return false;
        const kernels::NativeExpertLayout L =
            kernels::native_expert_layout(e.gu_type, e.d_type, p.geo.n_embd, p.geo.n_ff_exp);
        // the gate/up product reads the gate rows and the up rows as one [2 n_ff, n_embd] matrix
        if (L.up_type != L.gu_type || L.up_off != (size_t) p.geo.n_ff_exp * L.gu_row) return false;
        any = true;
    }
    return any && p.geo.n_used <= kMaxExpertsPerToken;
}

uint64_t prompt_moe_fixed_bytes(const Pack& p) {
    if (!prompt_moe_usable(p)) return 0;
    const uint64_t stage = (uint64_t) kPromptStageExperts * prompt_stage_stride(p) + read_past(p);
    const uint64_t ptrs = 2ull * ((uint64_t) kPromptStageExperts * sizeof(void*) + 256);
    return (uint64_t) kPromptStages * (stage + 256 + (kPromptStageExperts + 1) * 4 + 256 + ptrs);
}

PromptMoe::~PromptMoe() {
    close_ring();
    if (copy_) cudaStreamSynchronize(copy_);
    if (ids_stream_) cudaStreamSynchronize(ids_stream_);
    for (Stage& b : stage_) {
        if (b.blobs) cudaFree(b.blobs);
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

bool PromptMoe::init(std::string& err) {
    const Pack& p = m_.pack();
    const Geometry& g = m_.geo();
    stride_ = prompt_stage_stride(p);
    const size_t past = read_past(p);
    const size_t pairs = (size_t) prefillp::kMaxChunk * g.n_used;
    const size_t ptr_bytes = (size_t) kPromptStageExperts * sizeof(void*);
    bool ok = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaStreamCreateWithFlags(&ids_stream_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&ids_ready_, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&ids_done_, cudaEventDisableTiming) == cudaSuccess &&
              cudaEventCreateWithFlags(&host_done_, cudaEventDisableTiming) == cudaSuccess &&
              cudaHostAlloc((void**) &tok_pin_, ((pairs + 3) & ~size_t(3)) * 4, cudaHostAllocMapped) == cudaSuccess &&
              cudaHostAlloc((void**) &map_pin_, ((pairs + 3) & ~size_t(3)) * 4, cudaHostAllocMapped) == cudaSuccess;
    if (ok) cudaEventRecord(host_done_, stream_);
    for (Stage& b : stage_) {
        ok = ok && cudaMalloc((void**) &b.blobs, kPromptStageExperts * stride_ + past) == cudaSuccess &&
             cudaMemset(b.blobs + kPromptStageExperts * stride_, 0, past) == cudaSuccess &&
             cudaMalloc((void**) &b.bounds, (kPromptStageExperts + 1) * 4) == cudaSuccess &&
             cudaHostAlloc((void**) &b.host, (kPromptStageExperts + 1) * 4, cudaHostAllocDefault) == cudaSuccess &&
             cudaMalloc((void**) &b.w_gu, ptr_bytes) == cudaSuccess &&
             cudaMalloc((void**) &b.w_d, ptr_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &b.w_gu_h, ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaHostAlloc((void**) &b.w_d_h, ptr_bytes, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) cudaEventRecord(b.done, stream_);
    }
    if (!ok) {
        cudaGetLastError();
        err = "glm5next: out of memory for the prompt path's expert staging";
        return false;
    }
    // Every tile the products may pick, on each card that runs them: a tile readied at its first launch would wait for
    // the expert copies queued on the card.
    std::vector<std::pair<int, int64_t>> tiles;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        for (const auto& t : {std::make_pair(e.gu_type, 2 * (int64_t) g.n_ff_exp), std::make_pair(e.d_type, (int64_t) g.n_embd)})
            if (std::find(tiles.begin(), tiles.end(), t) == tiles.end()) tiles.push_back(t);
    }
    for (const auto& [t, rows] : tiles) mmq::load(t, rows);
    if (core::ExpertTier* tier = m_.tier(); tier && tier->peer_share())
        for (const auto& pe : tier->peers()) {
            const core::OnDevice od(pe->device());
            for (const auto& [t, rows] : tiles) mmq::load(t, rows);
        }
    return cudaDeviceSynchronize() == cudaSuccess;
}

PromptMoe::Need PromptMoe::rows_for(int tokens) const {
    const Geometry& g = m_.geo();
    const uint64_t T = (uint64_t) tokens, P = T * (uint64_t) g.n_used;
    Need n;
    n.rows = P * (uint64_t) g.n_embd;
    n.map = P;
    n.ident = P + prefillp::kPromptTile;
    n.tok = P;
    n.gu = T * 2ull * (uint64_t) g.n_ff_exp;
    n.h = T * (uint64_t) g.n_ff_exp;
    n.xq_tok = (mmq::q8_bytes((int64_t) T, g.n_embd) + 3) / 4;
    n.xq1 = (mmq::q8_bytes((int64_t) T, g.n_embd) + 3) / 4;
    n.xq2 = (mmq::q8_bytes((int64_t) T, g.n_ff_exp) + 3) / 4;
    return n;
}

bool PromptMoe::start_ids(const int32_t* d_ids, int32_t* h_ids, int T, std::string& err) {
    const size_t bytes = (size_t) T * (size_t) m_.geo().n_used * sizeof(int32_t);
    if (cudaEventRecord(ids_ready_, stream_) != cudaSuccess ||
        cudaStreamWaitEvent(ids_stream_, ids_ready_, 0) != cudaSuccess ||
        cudaMemcpyAsync(h_ids, d_ids, bytes, cudaMemcpyDeviceToHost, ids_stream_) != cudaSuccess ||
        cudaEventRecord(ids_done_, ids_stream_) != cudaSuccess) {
        err = std::string("glm5next prompt: router ids copy: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool PromptMoe::wait_ids(std::string& err) {
    if (cudaEventSynchronize(ids_done_) != cudaSuccess) {
        err = std::string("glm5next prompt: router ids wait: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void PromptMoe::group_pairs(int T, const int32_t* ids) {
    const int K = m_.geo().n_used, NE = m_.geo().n_expert, P = T * K;
    start_.assign((size_t) NE + 1, 0);
    for (int p = 0; p < P; ++p)
        if (ids[p] >= 0) ++start_[(size_t) ids[p] + 1];
    for (int e = 0; e < NE; ++e) start_[(size_t) e + 1] += start_[(size_t) e];
    fill_.assign(start_.begin(), start_.end() - 1);
    pairs_.resize((size_t) P);
    for (int p = 0; p < P; ++p) {
        map_pin_[p] = -1;
        if (ids[p] >= 0) pairs_[(size_t) fill_[(size_t) ids[p]]++] = p;
    }
}

prefill::PeerShare::Layer PromptMoe::make_share_layer(int il, float clamp) const {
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
    const bool nvfp4 = el.gu_type == GGML_TYPE_NVFP4;
    sl.zero_copy = !nvfp4 && el.d_type != GGML_TYPE_NVFP4 &&
                   mmq::read_past_bytes(el.gu_type, m_.geo().n_embd) == 0 &&
                   mmq::read_past_bytes(el.d_type, F) == 0;
    const int d_type = el.d_type;
    const size_t stride = stride_, tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    if ((F % 4) == 0) {
        sl.act_quant = [F, clamp, nvfp4, d_type, stride, tail_off](
                           const float* gu, void* hq, const prefill::PeerShare::Launch& l, void* stream) {
            mmq::ClampedTails tails;
            if (nvfp4) {
                tails.blobs = l.stage + stride * (size_t) l.q0;
                tails.stride = stride;
                tails.tail_off = tail_off;
                tails.bounds = l.bounds;
                tails.n = l.n;
            }
            mmq::swiglu_clamped_quantize(gu, nullptr, hq, d_type, l.rows, F, clamp, stream,
                                         nvfp4 ? &tails : nullptr, /*exact_exp=*/clamp <= 0.f);
        };
    } else {
        sl.act = [F, clamp, nvfp4, stride, tail_off](const float* gu, float* h, const prefill::PeerShare::Launch& l,
                                                     void* stream) {
            if (nvfp4 && clamp <= 0.f) {
                mmq::SwigluForm form;
                form.tail_stride = stride;
                mmq::swiglu(gu, h, l.rows, F, /*interleaved=*/false, stream,
                            reinterpret_cast<const float*>(l.stage + stride * (size_t) l.q0 + tail_off), l.bounds, l.n,
                            form);
            } else if (clamp > 0.f) {
                kernels::swiglu_clamped(gu, gu + F, clamp, h, l.rows, F, 2 * (int64_t) F, stream);
            } else {
                kernels::swiglu_scaled(gu, gu + F, nullptr, nullptr, h, l.rows, F, 2 * (int64_t) F, stream);
            }
        };
    }
    return sl;
}

void PromptMoe::stage_away(int il) {
    core::ExpertTier* tier = m_.tier();
    prefill::PeerShare* sh = tier ? tier->share_for(il) : nullptr;
    if (!sh) return;
    const int slot = il & 1;
    const int NE = m_.geo().n_expert;
    std::vector<prefill::PeerShare::Expert> ex;
    // Order RAM-sourced peer experts ahead of peer-resident experts so prepare() hides host-to-peer staging during pre-route work.
    for (int pass = 0; pass < 2; ++pass) {
        for (int e = 0; e < NE; ++e) {
            if (!ring_away_[slot][(size_t) e]) continue;
            const core::ExpertTier::Source src = tier->locate(il, e);
            const bool is_peer = src.peer != nullptr;
            if ((pass == 0) == is_peer) continue;
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
            x1.on_peer = is_peer;
            ex.push_back(x1);
        }
    }
    sh->prepare(make_share_layer(il, 0.f), ex);
}

bool PromptMoe::start_peer(int il, int T, const float* x, const float* w, const std::vector<int>& experts, int64_t& at,
                           float clamp, const float*& peer_acc, std::string& err) {
    peer_acc = nullptr;
    if (experts.empty()) return true;
    const Geometry& g = m_.geo();
    const int K = g.n_used;
    core::ExpertTier* tier = m_.tier();
    prefill::PeerShare* share = tier->share_for(il);
    peer_tok_.resize(experts.size());
    peer_pair_.resize(experts.size());
    std::vector<prefill::PeerShare::Expert> ex;
    ex.reserve(experts.size());
    const int64_t first = at;
    for (size_t j = 0; j < experts.size(); ++j) {
        const int e = experts[j];
        const core::ExpertTier::Source src = tier->locate(il, e);
        std::vector<int32_t>& tk = peer_tok_[j];
        std::vector<int32_t>& pr = peer_pair_[j];
        tk.clear();
        pr.clear();
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            const int32_t p = pairs_[(size_t) i];
            tk.push_back(p / K);
            pr.push_back(p);
            map_pin_[p] = (int32_t) at++;
        }
        prefill::PeerShare::Expert x1;
        x1.blob = src.peer ? src.peer : src.pinned;
        x1.on_peer = src.peer != nullptr;
        x1.tok = tk.data();
        x1.pair = pr.data();
        x1.n = (int) tk.size();
        ex.push_back(x1);
    }
    float* const dst = rows_ + (size_t) first * g.n_embd;
    prefill::PeerShare::Reduce red;
    red.w_main = w;
    red.w_count = (int64_t) T * K;
    red.acc_dst = dst;
    if (!share->run(make_share_layer(il, clamp), x, T, ex, dst, stream_, err, w ? &red : nullptr)) return false;
    if (red.active) {
        peer_acc = dst;
        for (int e : experts)
            for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i)
                map_pin_[pairs_[(size_t) i]] = -1;
    }
    return true;
}

bool PromptMoe::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                       std::string& err) {
    const Geometry& g = m_.geo();
    const int K = g.n_used, NE = g.n_expert;
    if (T > cap_) {
        err = "glm5next prompt: a chunk wider than its buffers";
        return false;
    }
    for (int p = 0; p < T * K; ++p)
        if (ids[p] >= NE) {
            err = "glm5next prompt: the router returned expert " + std::to_string(ids[p]);
            return false;
        }
    cudaEventSynchronize(host_done_);
    group_pairs(T, ids);
    if (ring_on()) return routed_ring(il, T, x, ids, w, clamp, out, err);
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    core::ExpertTier* tier = m_.tier();
    auto n_rows = [&](int e) { return (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]); };

    // Who computes what: the second card its own experts, and the RAM ones it reads over its own link where that
    // prices lower (taken from the top ids down, while the main card walks up); the main card the rest.
    prefill::PeerShare* share = tier->share_for(il);
    std::vector<int> main_e, peer_e;
    {
        std::vector<int> ram;
        int64_t main_rows = 0, peer_rows = 0;
        double main_bytes = 0;
        for (int e = 0; e < NE; ++e) {
            if (!n_rows(e)) continue;
            const core::ExpertTier::Source src = tier->locate(il, e);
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
            for (int e : ram) rr.push_back(n_rows(e));
            take = tier->peer_take(il, rr, main_rows, main_bytes, peer_rows, T, 0.0);
        }
        peer_e.insert(peer_e.end(), ram.begin(), ram.begin() + take);
        for (size_t i = (size_t) take; i < ram.size(); ++i) main_e.push_back(ram[i]);
        std::sort(main_e.begin(), main_e.end());
    }

    // the main card's rows first, launch after launch; the second card's after them
    int64_t at = 0;
    for (int e : main_e)
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            tok_pin_[at] = pairs_[(size_t) i] / K;
            map_pin_[pairs_[(size_t) i]] = (int32_t) at;
            ++at;
        }
    const int64_t main_rows = at;
    const float* peer_acc = nullptr;
    if (!start_peer(il, T, x, w, peer_e, at, clamp, peer_acc, err)) return false;
    if (main_rows) {
        if (cudaMemcpyAsync(tok_, tok_pin_, (size_t) main_rows * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "glm5next prompt: the row tokens' upload failed";
            return false;
        }
        cudaEventRecord(host_done_, stream_);
        mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g.n_embd, g.n_embd, T, stream_);
    }

    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0;
    const size_t down_off = m_.expert_layout(il).down_off;
    int64_t pos = 0;
    for (size_t b0 = 0; b0 < main_e.size();) {
        // a launch: up to kPromptStageExperts experts, up to cap_ rows (one expert has at most T <= cap_)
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
        cudaEventSynchronize(B.done);            // its blobs, pinned bounds, and pointer arrays are free
        bool staged = false;
        for (int q = 0; q < nb; ++q) {
            const int e = main_e[b0 + (size_t) q];
            if (zero_copy) {
                const core::ExpertTier::Source src = tier->locate(il, e);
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
        cudaMemcpyAsync(B.bounds, B.host, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, stream_);
        if (zero_copy) {
            cudaMemcpyAsync(B.w_gu, B.w_gu_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
            cudaMemcpyAsync(B.w_d, B.w_d_h, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, stream_);
        }
        if (staged) cudaStreamWaitEvent(stream_, B.copied, 0);
        products(il, T, zero_copy ? nullptr : B.blobs, zero_copy ? B.w_gu : nullptr, zero_copy ? B.w_d : nullptr,
                 B.bounds, nb, pos, rows, max_rows, clamp);
        cudaEventRecord(B.done, stream_);
        b0 += (size_t) nb;
        pos += rows;
    }
    return finish(il, T, w, out, !peer_e.empty(), peer_acc, err);
}

bool PromptMoe::copy_expert(int il, int e, uint8_t* dst, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const core::ExpertTier::Source src = tier->locate(il, e);
    cudaError_t ce;
    if (src.dev) {
        ce = cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
    } else if (src.pinned) {
        ce = cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
    } else if (const uint8_t* hb = tier->host_blob(il, e)) {
        ce = cudaMemcpyAsync(dst, hb, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
    } else if (src.peer) {
        ce = cudaMemcpyPeerAsync(dst, m_.device(), src.peer, tier->peer_for(il)->device(), el.blob_bytes, copy_);
    } else {
        err = "glm5next prompt: expert " + std::to_string(e) + " of layer " + std::to_string(il) + " has no copy";
        return false;
    }
    if (ce != cudaSuccess) {
        err = std::string("glm5next prompt: staging an expert: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void PromptMoe::products(int il, int T, const uint8_t* blobs, const void* const* w_gu, const void* const* w_d,
                         const int32_t* bounds, int nb, int64_t pos, int64_t rows, int64_t max_rows, float clamp) {
    const Geometry& g = m_.geo();
    const int E = g.n_embd, F = g.n_ff_exp;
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
    if ((F % 4) == 0) {
        mmq::ClampedTails tails;
        const bool nvfp4 = el.gu_type == GGML_TYPE_NVFP4;
        if (nvfp4) {
            tails.ptrs = reinterpret_cast<const uint8_t* const*>(w_gu);
            tails.blobs = blobs;
            tails.stride = stride_;
            tails.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
            tails.bounds = bounds;
            tails.n = nb;
        }
        mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, F, clamp, stream_, nvfp4 ? &tails : nullptr,
                                     /*exact_exp=*/clamp <= 0.f);
    } else {
        if (clamp > 0.f)
            kernels::swiglu_clamped(gu_, gu_ + F, clamp, h_, rows, F, 2 * (int64_t) F, stream_);
        else
            kernels::swiglu_scaled(gu_, gu_ + F, nullptr, nullptr, h_, rows, F, 2 * (int64_t) F, stream_);
        mmq::quantize(h_, nullptr, xq2_, el.d_type, F, F, rows, stream_);
    }
    mmq::Product d;
    d.w = blobs ? blobs + m_.expert_layout(il).down_off : nullptr;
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

bool PromptMoe::finish(int il, int T, const float* w, float* out, bool peer, const float* peer_acc,
                       std::string& err, bool map_uploaded) {
    const Geometry& g = m_.geo();
    if (peer && !m_.tier()->share_for(il)->join(stream_, err)) return false;
    if (!map_uploaded) {
        if (cudaMemcpyAsync(map_, map_pin_, (size_t) T * g.n_used * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
            err = "glm5next prompt: the row map's upload failed";
            return false;
        }
        cudaEventRecord(host_done_, stream_);
    }
    weighted_sum_map(rows_, map_, w, T, g.n_used, g.n_embd, out, stream_);
    if (peer_acc) kernels::add_inplace(out, peer_acc, (int64_t) T * g.n_embd, stream_);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("glm5next prompt: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

// ---- the ring

uint64_t PromptMoe::ring_bytes() const {
    // A slot holds the main card's streamed experts for one layer: exclude peer experts (both peer homes and the
    // peer's planned RAM share) and permanent main-card VRAM homes when zero-copy reads them in place.
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    int most = 0;
    std::vector<uint8_t> away;
    for (int l = 0; l < g.n_model_layers(); ++l) {
        if (!m_.has_experts(l)) continue;
        const ExpertLayer& el = m_.pack().experts[(size_t) l];
        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0;
        plan_away(l, prefillp::kMaxChunk, away);
        int n = 0;
        for (int e = 0; e < g.n_expert; ++e) {
            if (!away.empty() && away[(size_t) e]) continue;
            const core::ExpertTier::Source src = tier->locate(l, e);
            if (tier->share_for(l) && src.peer) continue;
            if (zero_copy && src.dev) continue;
            ++n;
        }
        most = std::max(most, std::min(g.n_expert, n + 4));
    }
    return 2ull * (uint64_t) most * stride_ + read_past(m_.pack());
}

bool PromptMoe::open_ring() {
    if (ring_) return true;
    const Geometry& g = m_.geo();
    const uint64_t bytes = ring_bytes();
    if (cudaMalloc((void**) &ring_, bytes) != cudaSuccess) {
        cudaGetLastError();
        ring_ = nullptr;
        return false;
    }
    const size_t past = read_past(m_.pack());
    ring_cap_ = (int) ((bytes - past) / 2 / stride_);
    const size_t bnd_bytes = (((2 * ((size_t) g.n_expert + 1)) + 3) & ~size_t(3)) * sizeof(int32_t);
    const size_t ptr_bytes = (((size_t) g.n_expert + 1) & ~size_t(1)) * sizeof(void*);
    bool ok = cudaMemset(ring_ + bytes - past, 0, past) == cudaSuccess;
    for (int i = 0; i < 2 && ok; ++i)
        ok = cudaMalloc((void**) &rb_dev_[i], bnd_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &rb_pin_[i], bnd_bytes, cudaHostAllocMapped) == cudaSuccess &&
             cudaMalloc((void**) &rb_w_gu_dev_[i], ptr_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &rb_w_gu_pin_[i], ptr_bytes, cudaHostAllocMapped) == cudaSuccess &&
             cudaMalloc((void**) &rb_w_d_dev_[i], ptr_bytes) == cudaSuccess &&
             cudaHostAlloc((void**) &rb_w_d_pin_[i], ptr_bytes, cudaHostAllocMapped) == cudaSuccess &&
             cudaEventCreateWithFlags(&ring_copied_[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&ring_done_[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&bounce_copied_[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventRecord(ring_done_[i], stream_) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        close_ring();
        return false;
    }
    ring_layer_[0] = ring_layer_[1] = -1;
    ring_has_copy_[0] = ring_has_copy_[1] = false;
    bounce_in_use_[0] = bounce_in_use_[1] = false;
    return true;
}

void PromptMoe::drain_file_jobs(int slot) {
    for (auto& f : file_futs_[slot])
        if (f.valid()) (void) f.get();
    file_futs_[slot].clear();
    ring_file_[slot].clear();
}

void PromptMoe::poll_file_copies(int il) {
    if (!ring_) return;
    const int slot = il & 1;
    if (ring_layer_[slot] != il || ring_file_[slot].empty()) return;
    for (auto& f : file_futs_[slot])
        if (f.valid() && f.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
    std::string ignore;
    (void) finish_file_copies(slot, ignore);
    (void) cudaStreamQuery(copy_);
}

bool PromptMoe::finish_file_copies(int slot, std::string& err) {
    if (ring_file_[slot].empty()) return true;
    bool ok = true;
    for (auto& f : file_futs_[slot])
        if (f.valid() && !f.get()) ok = false;
    file_futs_[slot].clear();
    if (!ok) {
        ring_file_[slot].clear();
        err = "glm5next prompt: parallel SSD read into pinned bounce failed";
        return false;
    }
    const uint8_t* hbase = file_bounce_[slot];
    for (size_t k = 0; k < ring_file_[slot].size(); ++k) {
        const RingFileJob& j = ring_file_[slot][k];
        const cudaError_t ce = cudaMemcpyAsync(j.dst, hbase + k * stride_, j.bytes, cudaMemcpyHostToDevice, copy_);
        if (ce != cudaSuccess) {
            ring_file_[slot].clear();
            err = std::string("glm5next prompt: pinned bounce H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    ring_file_[slot].clear();
    cudaEventRecord(bounce_copied_[slot], copy_);
    bounce_in_use_[slot] = true;
    cudaEventRecord(ring_copied_[slot], copy_);
    (void) cudaStreamQuery(copy_);
    return true;
}

void PromptMoe::close_ring() {
    drain_file_jobs(0);
    drain_file_jobs(1);
    if (copy_) cudaStreamSynchronize(copy_);
    for (int s = 0; s < 2; ++s) {
        if (file_bounce_[s]) { cudaFreeHost(file_bounce_[s]); file_bounce_[s] = nullptr; }
        file_bounce_cap_[s] = 0;
        if (bounce_copied_[s]) { cudaEventDestroy(bounce_copied_[s]); bounce_copied_[s] = nullptr; }
        bounce_in_use_[s] = false;
    }
    if (core::ExpertTier* tier = m_.tier()) {
        for (int l = 0; l < m_.geo().n_model_layers(); ++l)
            if (prefill::PeerShare* sh = tier->share_for(l)) { sh->prepare({}, {}); break; }
        tier->release_peer_reduce();
    }
    const bool any = ring_ || rb_dev_[0] || rb_dev_[1] || rb_pin_[0] || rb_pin_[1] ||
                     rb_w_gu_dev_[0] || rb_w_gu_dev_[1] || rb_w_gu_pin_[0] || rb_w_gu_pin_[1] ||
                     rb_w_d_dev_[0] || rb_w_d_dev_[1] || rb_w_d_pin_[0] || rb_w_d_pin_[1] ||
                     ring_copied_[0] || ring_copied_[1] || ring_done_[0] || ring_done_[1];
    if (!any) return;
    if (copy_) cudaStreamSynchronize(copy_);
    if (stream_) cudaStreamSynchronize(stream_);
    if (ring_) cudaFree(ring_);
    ring_ = nullptr;
    ring_cap_ = 0;
    for (int i = 0; i < 2; ++i) {
        if (rb_dev_[i]) cudaFree(rb_dev_[i]);
        if (rb_pin_[i]) cudaFreeHost(rb_pin_[i]);
        if (rb_w_gu_dev_[i]) cudaFree(rb_w_gu_dev_[i]);
        if (rb_w_gu_pin_[i]) cudaFreeHost(rb_w_gu_pin_[i]);
        if (rb_w_d_dev_[i]) cudaFree(rb_w_d_dev_[i]);
        if (rb_w_d_pin_[i]) cudaFreeHost(rb_w_d_pin_[i]);
        if (ring_copied_[i]) cudaEventDestroy(ring_copied_[i]);
        if (ring_done_[i]) cudaEventDestroy(ring_done_[i]);
        rb_dev_[i] = rb_pin_[i] = nullptr;
        rb_w_gu_dev_[i] = rb_w_gu_pin_[i] = rb_w_d_dev_[i] = rb_w_d_pin_[i] = nullptr;
        ring_copied_[i] = ring_done_[i] = nullptr;
        ring_layer_[i] = -1;
        ring_has_copy_[i] = false;
    }
}

void PromptMoe::plan_away(int il, int T, std::vector<uint8_t>& away) const {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    away.assign((size_t) NE, 0);
    core::ExpertTier* tier = m_.tier();
    if (!tier->share_for(il)) return;
    const int64_t each = std::max<int64_t>(1, ((int64_t) T * g.n_used + NE - 1) / NE);
    std::vector<int> ram;
    int64_t main_rows = 0, peer_rows = 0;
    double main_bytes = 0;
    for (int e = 0; e < NE; ++e) {
        const core::ExpertTier::Source src = tier->locate(il, e);
        if (src.peer) {
            away[(size_t) e] = 1;
            peer_rows += each;
        } else if (src.pinned) {
            ram.push_back(e);
        } else {
            main_rows += each;
            if (!src.dev) main_bytes += (double) m_.pack().experts[(size_t) il].blob_bytes;
        }
    }
    const int take = tier->peer_take(il, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, peer_rows, T,
                                     kPreRouteCycles);
    for (int i = 0; i < take; ++i) away[(size_t) ram[(size_t) i]] = 1;
}

void PromptMoe::ring_begin(int T) {
    if (!ring_) return;
    ring_layer_[0] = ring_layer_[1] = -1;
    ring_has_copy_[0] = ring_has_copy_[1] = false;
    for (int l = 0; l < m_.geo().n_model_layers(); ++l)
        if (m_.has_experts(l)) {
            ring_start(l, T);
            break;
        }
}

void PromptMoe::ring_start(int il, int T) {
    const int slot = il & 1;
    drain_file_jobs(slot);
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    core::ExpertTier* tier = m_.tier();
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0;
    plan_away(il, T, ring_away_[slot]);
    ring_layer_[slot] = il;
    // Start peer staging immediately so both links stream in parallel during pre-route attention.
    stage_away(il);
    std::vector<int32_t>& pos = ring_pos_[slot];
    std::vector<const uint8_t*>& ptr = ring_ptr_[slot];
    pos.assign((size_t) NE, -1);
    ptr.assign((size_t) NE, nullptr);
    uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
    const uint64_t layer_off = m_.pack().experts_range.offset + el.offset;
    int p = 0;
    bool waited = false;
    auto ensure_wait = [&]() {
        if (!waited) {
            cudaStreamWaitEvent(copy_, ring_done_[slot], 0);
            waited = true;
        }
    };
    for (int e = 0; e < NE; ++e) {
        if (ring_away_[slot][(size_t) e]) continue;
        const core::ExpertTier::Source src = tier->locate(il, e);
        if (zero_copy && src.dev) {
            ptr[(size_t) e] = src.dev;
            continue;
        }
        if (p >= ring_cap_) continue;
        uint8_t* dst = base + stride_ * (size_t) p;
        if (src.dev) {
            ensure_wait();
            if (cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_) != cudaSuccess) break;
        } else if (src.pinned) {
            ensure_wait();
            if (cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_) != cudaSuccess) break;
        } else if (src.peer) {
            ensure_wait();
            if (cudaMemcpyPeerAsync(dst, m_.device(), src.peer, tier->peer_for(il)->device(), el.blob_bytes, copy_) != cudaSuccess) break;
        } else {
            // Spilled/unpinned file expert: avoid synchronous pageable H2D by reading into pinned bounce on worker threads.
            ensure_wait();
            ring_file_[slot].push_back({e, dst, layer_off + (uint64_t) e * el.blob_bytes, el.blob_bytes});
        }
        pos[(size_t) e] = p++;
        ptr[(size_t) e] = dst;
    }
    ring_has_copy_[slot] = waited;
    if (waited) (void) cudaStreamQuery(copy_);  // flush queued DMA immediately so transfers overlap with pre-route work
    if (ring_file_[slot].empty()) {
        if (waited) cudaEventRecord(ring_copied_[slot], copy_);
    } else {
        const size_t nf = ring_file_[slot].size();
        if (nf > file_bounce_cap_[slot]) {
            if (bounce_in_use_[slot]) {
                cudaEventSynchronize(bounce_copied_[slot]);
                bounce_in_use_[slot] = false;
            }
            if (file_bounce_[slot]) { cudaFreeHost(file_bounce_[slot]); file_bounce_[slot] = nullptr; }
            const size_t want = std::max<size_t>(nf, 24);
            if (cudaHostAlloc((void**) &file_bounce_[slot], want * stride_, cudaHostAllocDefault) == cudaSuccess) {
                file_bounce_cap_[slot] = want;
            } else {
                file_bounce_cap_[slot] = 0;
            }
        } else if (bounce_in_use_[slot]) {
            cudaEventSynchronize(bounce_copied_[slot]);
            bounce_in_use_[slot] = false;
        }
        if (file_bounce_[slot] && file_bounce_cap_[slot] >= nf) {
            const int fd = m_.read_fd();
            const size_t nth = std::min<size_t>(8, nf);
            uint8_t* hbase = file_bounce_[slot];
            const size_t st = stride_;
            const auto* jobs = &ring_file_[slot];
            file_futs_[slot].reserve(nth);
            for (size_t t = 0; t < nth; ++t) {
                const size_t i0 = t * nf / nth, i1 = (t + 1) * nf / nth;
                file_futs_[slot].push_back(std::async(std::launch::async, [fd, tier, il, hbase, st, jobs, i0, i1]() {
                    for (size_t k = i0; k < i1; ++k) {
                        const RingFileJob& j = (*jobs)[k];
                        uint8_t* outp = hbase + k * st;
                        if (fd >= 0 && platform::pread_all(fd, outp, j.bytes, j.off)) continue;
                        if (const uint8_t* hb = tier->host_blob(il, j.e)) {
                            std::memcpy(outp, hb, j.bytes);
                            continue;
                        }
                        return false;
                    }
                    return true;
                }));
            }
        } else {
            for (const RingFileJob& j : ring_file_[slot]) {
                if (const uint8_t* hb = tier->host_blob(il, j.e))
                    cudaMemcpyAsync(j.dst, hb, j.bytes, cudaMemcpyHostToDevice, copy_);
            }
            ring_file_[slot].clear();
            cudaEventRecord(ring_copied_[slot], copy_);
        }
    }
}

bool PromptMoe::routed_ring(int il, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                            std::string& err) {
    (void) ids;
    const Geometry& g = m_.geo();
    const int K = g.n_used, NE = g.n_expert;
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const bool zero_copy = mmq::read_past_bytes(el.gu_type, g.n_embd) == 0 &&
                           mmq::read_past_bytes(el.d_type, g.n_ff_exp) == 0;
    const int slot = il & 1;
    if (ring_layer_[slot] != il) ring_start(il, T);
    auto n_rows = [&](int e) { return (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]); };
    const std::vector<int32_t>& pos = ring_pos_[slot];
    const std::vector<const uint8_t*>& ptr = ring_ptr_[slot];
    std::vector<int> peer_e, active;
    int64_t at = 0;
    int n_slot = 0;
    for (int e = 0; e < NE; ++e) {
        if (ptr[(size_t) e] != nullptr) {
            if (pos[(size_t) e] >= 0) n_slot = std::max(n_slot, pos[(size_t) e] + 1);
            if (n_rows(e)) {
                if (zero_copy) active.push_back(e);
                for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
                    tok_pin_[at] = pairs_[(size_t) i] / K;
                    map_pin_[pairs_[(size_t) i]] = (int32_t) at;
                    ++at;
                }
            }
        } else if (ring_away_[slot][(size_t) e] || n_rows(e)) {
            if (!m_.tier()->share_for(il)) {
                err = "glm5next prompt: expert " + std::to_string(e) + " of layer " + std::to_string(il) +
                      " is in no ring place";
                return false;
            }
            peer_e.push_back(e);
        }
    }
    if (!peer_e.empty()) {
        core::ExpertTier* tier = m_.tier();
        std::stable_partition(peer_e.begin(), peer_e.end(), [&](int e) { return !tier->locate(il, e).peer; });
    }
    const int64_t main_rows = at;
    const float* peer_acc = nullptr;
    if (!start_peer(il, T, x, w, peer_e, at, clamp, peer_acc, err)) return false;
    if (main_rows) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g.n_embd, g.n_embd, T, stream_);
    if (!finish_file_copies(slot, err)) return false;
    // Copy small metadata via mapped memory so uploads do not queue behind bulk H2D expert transfers on copy_.
    auto r4 = [](int64_t n) { return (n + 3) & ~int64_t(3); };
    if (main_rows)
        kernels::copy_from_mapped(reinterpret_cast<float*>(tok_), reinterpret_cast<const float*>(tok_pin_),
                                  r4(main_rows), stream_);
    kernels::copy_from_mapped(reinterpret_cast<float*>(map_), reinterpret_cast<const float*>(map_pin_),
                              r4((int64_t) T * K), stream_);
    cudaEventRecord(host_done_, stream_);
    cudaEventSynchronize(ring_done_[slot]);   // rb_pin_[slot] and rb_w_*_pin_[slot] from il - 2 are free
    if (zero_copy) {
        const size_t down_off = m_.expert_layout(il).down_off;
        struct L { int w0, n; int64_t r0, rows, max_rows; int b; };
        std::vector<L> launches;
        int nbnd = 0, nw = 0;
        int64_t r = 0;
        for (size_t i = 0; i < active.size();) {
            L l{nw, 0, r, 0, 0, nbnd};
            rb_pin_[slot][nbnd++] = 0;
            while (i < active.size() && l.n < kPromptRingLaunch) {
                const int e = active[i];
                const int64_t c = n_rows(e);
                if (l.n > 0 && l.rows + c > cap_) break;
                rb_w_gu_pin_[slot][nw] = ptr[(size_t) e];
                rb_w_d_pin_[slot][nw] = ptr[(size_t) e] + down_off;
                ++nw;
                l.rows += c;
                l.max_rows = std::max(l.max_rows, c);
                rb_pin_[slot][nbnd++] = (int32_t) l.rows;
                ++l.n;
                ++i;
            }
            r += l.rows;
            launches.push_back(l);
        }
        if (nbnd > 0) {
            kernels::copy_from_mapped(reinterpret_cast<float*>(rb_dev_[slot]),
                                      reinterpret_cast<const float*>(rb_pin_[slot]), r4(nbnd), stream_);
            kernels::copy_from_mapped(reinterpret_cast<float*>(rb_w_gu_dev_[slot]),
                                      reinterpret_cast<const float*>(rb_w_gu_pin_[slot]), r4((int64_t) nw * 2), stream_);
            kernels::copy_from_mapped(reinterpret_cast<float*>(rb_w_d_dev_[slot]),
                                      reinterpret_cast<const float*>(rb_w_d_pin_[slot]), r4((int64_t) nw * 2), stream_);
        }
        if (ring_has_copy_[slot]) cudaStreamWaitEvent(stream_, ring_copied_[slot], 0);
        for (const L& l : launches)
            products(il, T, nullptr, rb_w_gu_dev_[slot] + l.w0, rb_w_d_dev_[slot] + l.w0, rb_dev_[slot] + l.b, l.n, l.r0,
                     l.rows, l.max_rows, clamp);
    } else {
        std::vector<int> by_place((size_t) n_slot, -1);
        for (int e = 0; e < NE; ++e)
            if (pos[(size_t) e] >= 0) by_place[(size_t) pos[(size_t) e]] = e;
        struct L { int p0, n; int64_t r0, rows, max_rows; int b; };
        std::vector<L> launches;
        int nbnd = 0;
        int64_t r = 0;
        for (int p = 0; p < n_slot;) {
            L l{p, 0, r, 0, 0, nbnd};
            rb_pin_[slot][nbnd++] = 0;
            while (p < n_slot && l.n < kPromptRingLaunch) {
                const int64_t c = by_place[(size_t) p] >= 0 ? n_rows(by_place[(size_t) p]) : 0;
                if (l.n > 0 && l.rows + c > cap_) break;
                l.rows += c;
                l.max_rows = std::max(l.max_rows, c);
                rb_pin_[slot][nbnd++] = (int32_t) l.rows;
                ++l.n;
                ++p;
            }
            r += l.rows;
            if (l.rows) launches.push_back(l);
        }
        if (nbnd > 0)
            kernels::copy_from_mapped(reinterpret_cast<float*>(rb_dev_[slot]),
                                      reinterpret_cast<const float*>(rb_pin_[slot]), r4(nbnd), stream_);
        if (ring_has_copy_[slot]) cudaStreamWaitEvent(stream_, ring_copied_[slot], 0);
        const uint8_t* base = ring_ + (size_t) slot * (size_t) ring_cap_ * stride_;
        for (const L& l : launches)
            products(il, T, base + stride_ * (size_t) l.p0, nullptr, nullptr, rb_dev_[slot] + l.b, l.n, l.r0, l.rows,
                     l.max_rows, clamp);
    }
    cudaEventRecord(ring_done_[slot], stream_);
    for (int l = il + 1; l < g.n_model_layers(); ++l)
        if (m_.has_experts(l)) {
            if (ring_layer_[l & 1] != l) ring_start(l, T);
            break;
        }
    return finish(il, T, w, out, !peer_e.empty(), peer_acc, err, /*map_uploaded=*/true);
}

}  // namespace basalt::models::glm5next
