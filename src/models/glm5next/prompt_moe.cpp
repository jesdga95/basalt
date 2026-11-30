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
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/prefill/peer_share.hpp"

#include "models/glm5next/kernels/expert_sum.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/prefill_plan.hpp"

#include <algorithm>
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
    return (uint64_t) kPromptStages * (stage + 256 + (kPromptStageExperts + 1) * 4);
}

PromptMoe::~PromptMoe() {
    if (copy_) cudaStreamSynchronize(copy_);
    for (Stage& b : stage_) {
        if (b.blobs) cudaFree(b.blobs);
        if (b.bounds) cudaFree(b.bounds);
        if (b.host) cudaFreeHost(b.host);
        if (b.copied) cudaEventDestroy(b.copied);
        if (b.done) cudaEventDestroy(b.done);
    }
    if (tok_pin_) cudaFreeHost(tok_pin_);
    if (map_pin_) cudaFreeHost(map_pin_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptMoe::init(std::string& err) {
    const Pack& p = m_.pack();
    const Geometry& g = m_.geo();
    stride_ = prompt_stage_stride(p);
    const size_t past = read_past(p);
    const size_t pairs = (size_t) prefillp::kMaxChunk * g.n_used;
    bool ok = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaHostAlloc((void**) &tok_pin_, pairs * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &map_pin_, pairs * 4, cudaHostAllocDefault) == cudaSuccess;
    for (Stage& b : stage_) {
        ok = ok && cudaMalloc((void**) &b.blobs, kPromptStageExperts * stride_ + past) == cudaSuccess &&
             cudaMemset(b.blobs + kPromptStageExperts * stride_, 0, past) == cudaSuccess &&
             cudaMalloc((void**) &b.bounds, (kPromptStageExperts + 1) * 4) == cudaSuccess &&
             cudaHostAlloc((void**) &b.host, (kPromptStageExperts + 1) * 4, cudaHostAllocDefault) == cudaSuccess &&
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
    n.xq1 = (mmq::q8_bytes((int64_t) T, g.n_embd) + 3) / 4;
    n.xq2 = (mmq::q8_bytes((int64_t) T, g.n_ff_exp) + 3) / 4;
    return n;
}

bool PromptMoe::routed(int il, int T, const float* x, const int32_t* ids, const float* w, float clamp, float* out,
                       std::string& err) {
    const Geometry& g = m_.geo();
    const int K = g.n_used, NE = g.n_expert, E = g.n_embd, F = g.n_ff_exp;
    if (T > cap_) {
        err = "glm5next prompt: a chunk wider than its buffers";
        return false;
    }
    const ExpertLayer& el = m_.pack().experts[(size_t) il];
    const kernels::NativeExpertLayout& L = m_.expert_layout(il);
    core::ExpertTier* tier = m_.tier();
    // the pairs by expert, in token order within each
    const int P = T * K;
    start_.assign((size_t) NE + 1, 0);
    for (int p = 0; p < P; ++p) {
        const int32_t e = ids[p];
        if (e >= NE) {
            err = "glm5next prompt: the router returned expert " + std::to_string(e);
            return false;
        }
        if (e >= 0) ++start_[(size_t) e + 1];
    }
    for (int e = 0; e < NE; ++e) start_[(size_t) e + 1] += start_[(size_t) e];
    fill_.assign(start_.begin(), start_.end() - 1);
    pairs_.resize((size_t) P);
    for (int p = 0; p < P; ++p) {
        map_pin_[p] = -1;
        if (ids[p] >= 0) pairs_[(size_t) fill_[(size_t) ids[p]]++] = p;
    }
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
            take = tier->peer_take(il, rr, main_rows, main_bytes, peer_rows, 0, 0.0);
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
    if (!peer_e.empty()) {
        peer_tok_.resize(peer_e.size());
        std::vector<prefill::PeerShare::Expert> ex;
        ex.reserve(peer_e.size());
        for (size_t j = 0; j < peer_e.size(); ++j) {
            const int e = peer_e[j];
            const core::ExpertTier::Source src = tier->locate(il, e);
            std::vector<int32_t>& tk = peer_tok_[j];
            tk.clear();
            for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
                tk.push_back(pairs_[(size_t) i] / K);
                map_pin_[pairs_[(size_t) i]] = (int32_t) at++;
            }
            prefill::PeerShare::Expert x1;
            x1.blob = src.peer ? src.peer : src.pinned;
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
        sl.down_off = L.down_off;
        sl.d_stride = stride_;
        sl.act = [F, clamp](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
            if (clamp > 0.f)
                kernels::swiglu_clamped(gu, gu + F, clamp, h, l.rows, F, 2 * (int64_t) F, stream);
            else
                kernels::swiglu_scaled(gu, gu + F, nullptr, nullptr, h, l.rows, F, 2 * (int64_t) F, stream);
        };
        if (!share->run(sl, x, T, ex, rows_ + (size_t) main_rows * E, stream_, err)) return false;
    }
    if (main_rows && cudaMemcpyAsync(tok_, tok_pin_, (size_t) main_rows * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "glm5next prompt: the row tokens' upload failed";
        return false;
    }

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
        cudaEventSynchronize(B.done);            // its blobs and its pinned bounds are free
        for (int q = 0; q < nb; ++q) {
            const int e = main_e[b0 + (size_t) q];
            uint8_t* dst = B.blobs + stride_ * (size_t) q;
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
        }
        cudaEventRecord(B.copied, copy_);
        B.host[0] = 0;
        for (int q = 0; q < nb; ++q) B.host[q + 1] = B.host[q] + (int32_t) n_rows(main_e[b0 + (size_t) q]);
        cudaMemcpyAsync(B.bounds, B.host, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, stream_);
        cudaStreamWaitEvent(stream_, B.copied, 0);

        mmq::quantize(x, tok_ + pos, xq1_, el.gu_type, E, E, rows, stream_);
        mmq::Product p;
        p.w = B.blobs;
        p.type = el.gu_type;
        p.w_rows = 2 * (int64_t) F;
        p.w_cols = E;
        p.expert_bytes = stride_;
        p.n = nb;
        p.xq = xq1_;
        p.bounds = B.bounds;
        p.ids = ident_;
        p.total_rows = rows;
        p.max_rows = max_rows;
        p.dst = gu_;
        p.ld_dst = p.w_rows;
        ctx_.run(p, stream_);
        if (clamp > 0.f)
            kernels::swiglu_clamped(gu_, gu_ + F, clamp, h_, rows, F, 2 * (int64_t) F, stream_);
        else
            kernels::swiglu_scaled(gu_, gu_ + F, nullptr, nullptr, h_, rows, F, 2 * (int64_t) F, stream_);
        mmq::quantize(h_, nullptr, xq2_, el.d_type, F, F, rows, stream_);
        mmq::Product d;
        d.w = B.blobs + L.down_off;
        d.type = el.d_type;
        d.w_rows = E;
        d.w_cols = F;
        d.expert_bytes = stride_;
        d.n = nb;
        d.xq = xq2_;
        d.bounds = B.bounds;
        d.ids = ident_ + pos;
        d.total_rows = rows;
        d.max_rows = max_rows;
        d.dst = rows_;
        d.ld_dst = E;
        ctx_.run(d, stream_);
        cudaEventRecord(B.done, stream_);
        b0 += (size_t) nb;
        pos += rows;
    }
    if (!peer_e.empty() && !share->join(stream_, err)) return false;
    if (cudaMemcpyAsync(map_, map_pin_, (size_t) P * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "glm5next prompt: the row map's upload failed";
        return false;
    }
    weighted_sum_map(rows_, map_, w, T, K, E, out, stream_);
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("glm5next prompt: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace basalt::models::glm5next
