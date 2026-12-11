// src/models/nemotronh/prompt_moe.cpp - see prompt_moe.hpp.
//
// One layer: the host groups the span's pairs by expert, then stages the experts kPromptStageExperts at a time on a copy
// stream - a set's copies run while the set before it multiplies - and the products of each set run over all of its
// rows, each expert's rows then added into their tokens' sums. A staged expert's NVFP4 scale tail is copied out beside it
// and the bytes after its down rows are zeroed: the down product reads the last row on to the next 256 values, and the
// activations there are zeros, so zeroed weights keep the products finite.
#include "models/nemotronh/prompt_moe.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "models/nemotronh/kernels/ops.hpp"
#include "models/nemotronh/model.hpp"

#include <algorithm>
#include <numeric>

namespace basalt::models::nemotronh {

namespace {

namespace mmq = basalt::prefill::mmq;

constexpr int kNvfp4 = 40;
constexpr int64_t kIdentTile = 512;   // the identity map reaches past the last row by a tile of the products

size_t read_past(const Pack& p) {
    size_t past = 16;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        past = std::max(past, mmq::read_past_bytes(e.gu_type, p.geo.expert_width()));
        past = std::max(past, mmq::read_past_bytes(e.d_type, p.geo.n_ff_exp));
    }
    return past;
}

size_t stage_stride(const Pack& p) {
    uint64_t unit = 16, blob = 0;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        for (int t : {e.gu_type, e.d_type}) unit = std::lcm<uint64_t>(unit, ggml_type_size((ggml_type) t));
        blob = std::max<uint64_t>(blob, e.blob_bytes);
    }
    return blob ? (size_t) ((blob + unit - 1) / unit * unit) : 0;
}

}  // namespace

bool prompt_moe_usable(const Pack& p) {
    if (!mmq::built()) return false;
    const Geometry& g = p.geo;
    bool any = false;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        if (!mmq::supported(e.gu_type) || !mmq::supported(e.d_type) || !mmq::fits(e.gu_type, g.n_ff_exp) ||
            !mmq::fits(e.d_type, g.expert_width()))
            return false;
        any = true;
    }
    return any && g.n_used <= kMaxExpertsPerToken;
}

PromptMoe::~PromptMoe() {
    if (copy_) cudaStreamSynchronize(copy_);
    if (stream_) cudaStreamSynchronize(stream_);
    for (Stage& s : stage_) {
        if (s.blobs) cudaFree(s.blobs);
        if (s.tails) cudaFree(s.tails);
        if (s.bounds) cudaFree(s.bounds);
        if (s.host) cudaFreeHost(s.host);
        if (s.copied) cudaEventDestroy(s.copied);
        if (s.done) cudaEventDestroy(s.done);
    }
    for (void* q : {(void*) rows_, (void*) pair_, (void*) ident_, (void*) tok_, (void*) u_, (void*) h_, xq_tok_, xq1_, xq2_})
        if (q) cudaFree(q);
    if (tok_pin_) cudaFreeHost(tok_pin_);
    if (pair_pin_) cudaFreeHost(pair_pin_);
    if (host_done_) cudaEventDestroy(host_done_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptMoe::init(int tokens, std::string& err) {
    const Pack& p = m_.pack();
    const Geometry& g = m_.geo();
    const int64_t T = tokens, P = T * g.n_used, W = g.expert_width(), F = g.n_ff_exp;
    stride_ = stage_stride(p);
    const size_t past = read_past(p);
    bool ok = cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaEventCreateWithFlags(&host_done_, cudaEventDisableTiming) == cudaSuccess &&
              cudaHostAlloc((void**) &tok_pin_, (size_t) P * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void**) &pair_pin_, (size_t) P * 4, cudaHostAllocDefault) == cudaSuccess &&
              cudaMalloc((void**) &rows_, (size_t) T * W * 4) == cudaSuccess &&
              cudaMalloc((void**) &pair_, (size_t) P * 4) == cudaSuccess &&
              cudaMalloc((void**) &ident_, (size_t) (T + kIdentTile) * 4) == cudaSuccess &&
              cudaMalloc((void**) &tok_, (size_t) P * 4) == cudaSuccess &&
              cudaMalloc((void**) &u_, (size_t) T * F * 4) == cudaSuccess &&
              cudaMalloc((void**) &h_, (size_t) T * F * 4) == cudaSuccess &&
              cudaMalloc(&xq_tok_, mmq::q8_bytes(T, W)) == cudaSuccess && cudaMalloc(&xq1_, mmq::q8_bytes(T, W)) == cudaSuccess &&
              cudaMalloc(&xq2_, mmq::q8_bytes(T, F)) == cudaSuccess;
    if (ok) cudaEventRecord(host_done_, stream_);
    for (Stage& s : stage_) {
        ok = ok && cudaMalloc((void**) &s.blobs, kPromptStageExperts * stride_ + past) == cudaSuccess &&
             cudaMemset(s.blobs, 0, kPromptStageExperts * stride_ + past) == cudaSuccess &&
             cudaMalloc((void**) &s.tails, 16 * kPromptStageExperts) == cudaSuccess &&
             cudaMemset(s.tails, 0, 16 * kPromptStageExperts) == cudaSuccess &&
             cudaMalloc((void**) &s.bounds, (kPromptStageExperts + 1) * 4) == cudaSuccess &&
             cudaHostAlloc((void**) &s.host, (kPromptStageExperts + 1) * 4, cudaHostAllocDefault) == cudaSuccess &&
             cudaEventCreateWithFlags(&s.copied, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming) == cudaSuccess;
        if (ok) cudaEventRecord(s.done, stream_);
    }
    if (!ok) {
        cudaGetLastError();
        err = "nemotronh: out of device memory for the prompt path's experts";
        return false;
    }
    mmq::iota(ident_, T + kIdentTile, stream_);
    // every tile the products may pick: a tile readied at its first launch would wait for the copies queued on the card
    std::vector<std::pair<int, int64_t>> tiles;
    for (const ExpertLayer& e : p.experts) {
        if (!e.blob_bytes) continue;
        for (const auto& t : {std::make_pair(e.gu_type, F), std::make_pair(e.d_type, W)})
            if (std::find(tiles.begin(), tiles.end(), t) == tiles.end()) tiles.push_back(t);
    }
    for (const auto& [t, rows] : tiles) mmq::load(t, rows);
    cap_ = tokens;
    return cudaDeviceSynchronize() == cudaSuccess;
}

bool PromptMoe::stage_expert(int layer, int e, Stage& s, int q, std::string& err) {
    core::ExpertTier* tier = m_.tier();
    const ExpertLayer& el = m_.pack().experts[(size_t) layer];
    const kernels::NativeExpertLayout& L = m_.expert_layout(layer);
    uint8_t* dst = s.blobs + stride_ * (size_t) q;
    const core::ExpertTier::Source src = tier->locate(layer, e);
    cudaError_t ce;
    if (src.dev) {
        ce = cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
    } else if (src.pinned) {
        ce = cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
    } else if (const uint8_t* hb = tier->host_blob(layer, e)) {
        ce = cudaMemcpyAsync(dst, hb, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
    } else {
        err = "nemotronh prompt: expert " + std::to_string(e) + " of layer " + std::to_string(layer) + " has no copy";
        return false;
    }
    const size_t down_end = L.down_off + (size_t) L.n_embd * L.d_row;
    if (ce == cudaSuccess && el.gu_type == kNvfp4)
        ce = cudaMemcpyAsync(s.tails + 4 * q, dst + L.bytes - kernels::cpu::kNvfp4Tail, kernels::cpu::kNvfp4Tail,
                             cudaMemcpyDeviceToDevice, copy_);
    if (ce == cudaSuccess) ce = cudaMemsetAsync(dst + down_end, 0, stride_ - down_end, copy_);
    if (ce != cudaSuccess) {
        err = std::string("nemotronh prompt: staging an expert: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

void PromptMoe::products(int layer, int T, const Stage& s, int nb, int64_t pos, int64_t rows, int64_t max_rows) {
    const Geometry& g = m_.geo();
    const int64_t W = g.expert_width(), F = g.n_ff_exp;
    const ExpertLayer& el = m_.pack().experts[(size_t) layer];
    mmq::gather_q8(xq_tok_, T, tok_ + pos, xq1_, rows, W, stream_);
    mmq::Product u;
    u.w = s.blobs;
    u.type = el.gu_type;
    u.w_rows = F;
    u.w_cols = W;
    u.expert_bytes = stride_;
    u.n = nb;
    u.xq = xq1_;
    u.bounds = s.bounds;
    u.ids = ident_;
    u.total_rows = rows;
    u.max_rows = max_rows;
    u.dst = u_;
    u.ld_dst = F;
    ctx_.run(u, stream_);
    relu2_rows(u_, h_, rows, (int) F, el.gu_type == kNvfp4 ? s.tails : nullptr, s.bounds, nb, stream_);
    mmq::quantize(h_, nullptr, xq2_, el.d_type, F, F, rows, stream_);
    mmq::Product d;
    d.w = s.blobs + m_.expert_layout(layer).down_off;
    d.type = el.d_type;
    d.w_rows = W;
    d.w_cols = F;
    d.expert_bytes = stride_;
    d.n = nb;
    d.xq = xq2_;
    d.bounds = s.bounds;
    d.ids = ident_;   // the launch's rows from rows_'s first
    d.total_rows = rows;
    d.max_rows = max_rows;
    d.dst = rows_;
    d.ld_dst = W;
    ctx_.run(d, stream_);
}

bool PromptMoe::routed(int layer, int T, const float* x, const int32_t* ids, const float* w, float* out, std::string& err) {
    const Geometry& g = m_.geo();
    const int K = g.n_used, NE = g.n_expert, P = T * K;
    const int64_t W = g.expert_width();
    if (T > cap_) {
        err = "nemotronh prompt: a chunk wider than its buffers";
        return false;
    }
    for (int i = 0; i < P; ++i)
        if (ids[i] < 0 || ids[i] >= NE) {
            err = "nemotronh prompt: the router returned expert " + std::to_string(ids[i]);
            return false;
        }
    // the pinned maps of the last layer are uploaded before they are written again
    cudaEventSynchronize(host_done_);
    if (cudaMemsetAsync(out, 0, (size_t) T * W * sizeof(float), stream_) != cudaSuccess) {
        err = "nemotronh prompt: clearing the experts' sums failed";
        return false;
    }
    start_.assign((size_t) NE + 1, 0);
    for (int i = 0; i < P; ++i) ++start_[(size_t) ids[i] + 1];
    for (int e = 0; e < NE; ++e) start_[(size_t) e + 1] += start_[(size_t) e];
    fill_.assign(start_.begin(), start_.end() - 1);
    pairs_.resize((size_t) P);
    for (int i = 0; i < P; ++i) pairs_[(size_t) fill_[(size_t) ids[i]]++] = i;
    std::vector<int> experts;
    for (int e = 0; e < NE; ++e)
        if (start_[(size_t) e + 1] > start_[(size_t) e]) experts.push_back(e);
    auto n_rows = [&](int e) { return (int64_t) (start_[(size_t) e + 1] - start_[(size_t) e]); };
    int64_t at = 0;
    for (int e : experts)
        for (int32_t i = start_[(size_t) e]; i < start_[(size_t) e + 1]; ++i) {
            tok_pin_[at] = pairs_[(size_t) i] / K;
            pair_pin_[at] = pairs_[(size_t) i];
            ++at;
        }
    const ExpertLayer& el = m_.pack().experts[(size_t) layer];
    if (cudaMemcpyAsync(tok_, tok_pin_, (size_t) P * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess ||
        cudaMemcpyAsync(pair_, pair_pin_, (size_t) P * 4, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        err = "nemotronh prompt: the row maps' upload failed";
        return false;
    }
    cudaEventRecord(host_done_, stream_);
    mmq::quantize(x, nullptr, xq_tok_, el.gu_type, W, W, T, stream_);
    int64_t pos = 0;
    for (size_t b0 = 0; b0 < experts.size();) {
        // a launch: up to kPromptStageExperts experts and up to cap_ rows (one expert has at most T rows)
        int nb = 0;
        int64_t rows = 0, max_rows = 0;
        while (b0 + (size_t) nb < experts.size() && nb < kPromptStageExperts) {
            const int64_t c = n_rows(experts[b0 + (size_t) nb]);
            if (nb > 0 && rows + c > cap_) break;
            rows += c;
            max_rows = std::max(max_rows, c);
            ++nb;
        }
        Stage& s = stage_[launch_++ % kPromptStages];
        cudaEventSynchronize(s.done);   // its blobs, tails and pinned bounds are free
        for (int q = 0; q < nb; ++q)
            if (!stage_expert(layer, experts[b0 + (size_t) q], s, q, err)) return false;
        cudaEventRecord(s.copied, copy_);
        s.host[0] = 0;
        for (int q = 0; q < nb; ++q) s.host[q + 1] = s.host[q] + (int32_t) n_rows(experts[b0 + (size_t) q]);
        cudaMemcpyAsync(s.bounds, s.host, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, stream_);
        cudaStreamWaitEvent(stream_, s.copied, 0);
        products(layer, T, s, nb, pos, rows, max_rows);
        cudaEventRecord(s.done, stream_);
        // each expert's rows into their tokens' sums, the experts in order: one expert's tokens are all different
        for (int q = 0; q < nb; ++q) {
            const int64_t r0 = s.host[q], n = s.host[q + 1] - s.host[q];
            scatter_rows_add(rows_ + (size_t) r0 * W, tok_ + pos + r0, pair_ + pos + r0, w, (int) n, (int) W, out, stream_);
        }
        b0 += (size_t) nb;
        pos += rows;
    }
    if (const cudaError_t ce = cudaGetLastError(); ce != cudaSuccess) {
        err = std::string("nemotronh prompt: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

}  // namespace basalt::models::nemotronh
