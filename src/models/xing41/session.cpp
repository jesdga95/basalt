// src/models/xing41/session.cpp - single-slot Xing4.1-Flash ModelSession implementation.
#include "models/xing41/session.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include "basalt/program/expert_spill.hpp"
#include "models/xing41/forward.hpp"
#include "models/xing41/model.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <limits>

namespace basalt::models::xing41 {
namespace {

constexpr uint64_t kWindowMargin = 64ull << 20;

}  // namespace

XingSession::XingSession(XingModel& model, uint64_t context, bool fp8, std::string& err)
    : model_(model), device_(model.device()), context_(context), n_vocab_((int) model.desc().n_vocab) {
    const cudaError_t e_st = cudaStreamCreate(&stream_);
    if (e_st != cudaSuccess) {
        err = std::string("xing41 session: cudaStreamCreate failed: ") + cudaGetErrorString(e_st);
        return;
    }
    if (!caches_.alloc(model.geo(), context, fp8, err)) return;
    if (cudaMalloc(reinterpret_cast<void**>(&logits_), (size_t) n_vocab_ * sizeof(float)) != cudaSuccess) {
        err = "xing41 session: failed to allocate logits buffer";
        return;
    }
    if (cudaMalloc(reinterpret_cast<void**>(&pick_), sizeof(int32_t)) != cudaSuccess) {
        err = "xing41 session: failed to allocate pick buffer";
        return;
    }
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_pick_), sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        err = "xing41 session: failed to allocate pinned pick buffer";
        return;
    }
    basalt::log::info("basalt xing41 session", "context=%llu kv=%s caches=%.2f MiB",
                      (unsigned long long) context_, fp8 ? "fp8" : "fp16",
                      (double) caches_.bytes() / 1048576.0);
}

XingSession::~XingSession() {
    forward_.reset();
    if (logits_) cudaFree(logits_);
    if (pick_) cudaFree(pick_);
    if (h_pick_) cudaFreeHost(h_pick_);
    if (d_bias_) cudaFree(d_bias_);
    if (d_resample_bias_) cudaFree(d_resample_bias_);
    if (d_mask_) cudaFree(d_mask_);
    if (d_history_) cudaFree(d_history_);
    if (stream_) cudaStreamDestroy(stream_);
    caches_.free();
}

XingForward* XingSession::forward(std::string& err) {
    if (!fwd_err_.empty()) {
        err = fwd_err_;
        return nullptr;
    }
    if (!forward_) {
        std::string e;
        auto f = std::make_unique<XingForward>(*this, e);
        if (!e.empty()) {
            fwd_err_ = e;
            err = e;
            return nullptr;
        }
        forward_ = std::move(f);
    }
    return forward_.get();
}

int XingSession::window_cap() {
    const Pack& pack = model_.pack();
    const uint64_t held = forward_ ? forward_->held_bytes() : 0;
    const uint64_t own_all = model_.footprint_bytes();
    const uint64_t own = own_all > held ? own_all - held : 0;
    const uint64_t scratch = forward_ ? forward_->scratch_bytes() : 0;

    for (int pass = 0;; ++pass) {
        size_t free_now = 0, total_now = 0;
        if (basalt::core::gpu_mem_info(&free_now, &total_now) != cudaSuccess) return kMaxPrefillChunk;
        const uint64_t free_bytes = (uint64_t) free_now + scratch;
        const uint64_t avail = free_bytes > (own + kWindowMargin) ? (free_bytes - own - kWindowMargin) : 0;

        int cap = 0;
        for (int want = kMaxPrefillChunk; want >= 1; want = (want == 1 ? 0 : std::max(1, want / 2))) {
            if (xing41_window_bytes(pack, context_, want) <= avail) {
                cap = want;
                break;
            }
            if (want == 1) break;
        }
        if (cap > 0) return cap;
        if (pass > 0) return 0;

        core::ExpertTier* t = model_.tier();
        if (!t) return 0;
        const uint64_t one = xing41_window_bytes(pack, context_, 1);
        const uint64_t need = (own + one + kWindowMargin > free_bytes) ? (own + one + kWindowMargin - free_bytes) : 1;
        lent_ = true;
        if (!t->partial_lend()) {
            t->shrink();
        } else if (!t->lend(need)) {
            return 0;
        }
    }
}

model::Result XingSession::set_logit_bias(const float* bias) {
    bias_on_ = (bias != nullptr);
    if (!bias_on_) return {};
    const size_t bytes = (size_t) n_vocab_ * sizeof(float);
    if (!d_bias_) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess)
            return {model::Status::Error, "xing41: out of device memory for logit bias"};
        d_bias_ = static_cast<float*>(v);
    }
    if (cudaMemcpyAsync(d_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
        return {model::Status::Error, "xing41: logit bias upload failed"};
    return {};
}

model::Result XingSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!forward_) return {model::Status::Error, "xing41: no window has run"};
    if (row != 0) return {model::Status::Error, "xing41: resample_row only supports row 0"};
    if (allow_mask) {
        const size_t bytes = (((size_t) n_vocab_ + 31u) / 32u) * sizeof(uint32_t);
        if (!d_mask_) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess)
                return {model::Status::Error, "xing41: out of device memory for grammar mask"};
            d_mask_ = static_cast<uint32_t*>(v);
        }
        if (cudaMemcpyAsync(d_mask_, allow_mask, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "xing41: grammar mask upload failed"};
    }
    if (bias) {
        const size_t bytes = (size_t) n_vocab_ * sizeof(float);
        if (!d_resample_bias_) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess)
                return {model::Status::Error, "xing41: out of device memory for resample bias"};
            d_resample_bias_ = static_cast<float*>(v);
        }
        if (cudaMemcpyAsync(d_resample_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess)
            return {model::Status::Error, "xing41: resample bias upload failed"};
    }
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter = draws_++;
    if (!sp.greedy && kernels::sampler_list_len(sp.top_k, n_vocab_) > kernels::kSamplerNarrowMax &&
        !kernels::sampler_wide_reserve(n_vocab_, stream_))
        return {model::Status::Error, "xing41: out of device memory for wide sampler"};
    const int32_t* hist_dev = (sp.penalty_last_n > 0 && last_history_len_ > 0) ? d_history_ : nullptr;
    const int hist_len = hist_dev ? last_history_len_ : 0;
    if (!hist_dev) sp.penalty_last_n = 0;
    kernels::sample_tokens(logits_, 1, n_vocab_, hist_dev, hist_len, sp, pick_, stream_);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(h_pick_, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
        core::window_sync::host_sync(stream_) != cudaSuccess)
        return {model::Status::Error, "xing41: masked resample failed"};
    token = *h_pick_;
    return {};
}

model::Result XingSession::copy_logits(int row, float* out) {
    if (!forward_) return {model::Status::Error, "xing41: no window has run"};
    if (row != 0) return {model::Status::Error, "xing41: copy_logits only supports row 0"};
    std::string err;
    if (!forward_->copy_logits(out, err)) return {model::Status::Error, err};
    return {};
}

model::Result XingSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "xing41: empty decode window"};
    if (r.row_tokens && r.n_tokens > 1)
        return {model::Status::Refused, "xing41: multi-row speculative decode not implemented in MVP"};
    if (r.pos == 0) caches_.reset(stream_);

    std::string err;
    XingForward* f = forward(err);
    if (!f) return {model::Status::Error, err};

    const int cap = window_cap();
    if (cap <= 0) return {model::Status::Refused, "xing41: insufficient device memory for decode window"};

    for (int done = 0; done < r.n_tokens; done += cap) {
        const int piece = std::min(cap, r.n_tokens - done);
        const bool last = (done + piece == r.n_tokens);
        if (!f->run(r.tokens + done, piece, r.pos + done, last, err)) return {model::Status::Error, err};
    }

    const bool has_penalties =
        r.sampling && r.sampling->penalty_last_n > 0 && r.history && r.history_len > 0;
    const bool sampled = r.sampling && !r.sampling->greedy && r.sampling->temperature > 0.0f;
    sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!sampled) sampling_.greedy = true;

    int32_t picked = -1;
    last_history_len_ = 0;
    if (sampled || has_penalties) {
        kernels::SamplerParams sp = *r.sampling;
        if (!sampled) {
            sp.greedy = true;
            sp.temperature = 0.0f;
        }
        sp.counter = draws_++;
        sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
        if (sampled && kernels::sampler_list_len(sp.top_k, n_vocab_) > kernels::kSamplerNarrowMax &&
            !kernels::sampler_wide_reserve(n_vocab_, stream_))
            return {model::Status::Error, "xing41: out of device memory for wide sampler"};
        const int32_t* hist_dev = nullptr;
        int hist_len = 0;
        if (has_penalties) {
            if (r.history_len > d_history_cap_) {
                if (d_history_) cudaFree(d_history_);
                d_history_ = nullptr;
                d_history_cap_ = 0;
                if (cudaMalloc(reinterpret_cast<void**>(&d_history_), (size_t) r.history_len * sizeof(int32_t)) !=
                    cudaSuccess)
                    return {model::Status::Error, "xing41: out of device memory for penalty history"};
                d_history_cap_ = r.history_len;
            }
            if (cudaMemcpyAsync(d_history_, r.history, (size_t) r.history_len * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream_) != cudaSuccess)
                return {model::Status::Error, "xing41: penalty history upload failed"};
            hist_dev = d_history_;
            hist_len = r.history_len;
            last_history_len_ = r.history_len;
        } else {
            sp.penalty_last_n = 0;
        }
        kernels::sample_tokens(logits_, 1, n_vocab_, hist_dev, hist_len, sp, pick_, stream_);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_pick_, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess)
            return {model::Status::Error, "xing41: sampled token pick failed"};
        picked = *h_pick_;
        if (r.logits) {
            if (cudaMemcpy(r.logits, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                return {model::Status::Error, "xing41: logits copy failed"};
        }
    } else {
        if (!bias_on_ && kernels::sample_greedy_cluster(logits_, 1, n_vocab_, pick_, stream_)) {
            // Cluster greedy argmax launched on GPU.
        } else {
            kernels::SamplerParams sp{};
            sp.greedy = true;
            sp.temperature = 0.0f;
            sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
            kernels::sample_tokens(logits_, 1, n_vocab_, nullptr, 0, sp, pick_, stream_);
        }
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_pick_, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_) != cudaSuccess ||
            core::window_sync::host_sync(stream_) != cudaSuccess)
            return {model::Status::Error, "xing41: greedy token pick failed"};
        picked = *h_pick_;
        if (r.logits) {
            if (cudaMemcpy(r.logits, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
                return {model::Status::Error, "xing41: logits copy failed"};
        }
    }

    if (r.row_tokens) r.row_tokens[0] = picked;
    if (r.next_token) *r.next_token = picked;
    return {};
}

model::Result XingSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "xing41: empty prefill chunk"};
    std::string err;
    XingForward* f = forward(err);
    if (!f) return {model::Status::Error, err};

    const int cap = window_cap();
    if (cap <= 0) return {model::Status::Refused, "xing41: insufficient device memory for prefill chunk"};

    if (r.pos == 0) {
        caches_.reset(stream_);
        if (core::ExpertTier* t = model_.tier()) t->forget_use();
    }

    for (int done = 0; done < r.n_tokens; done += cap) {
        const int piece = std::min(cap, r.n_tokens - done);
        if (!f->run(r.tokens + done, piece, r.pos + done, /*want_logits=*/false, err))
            return {model::Status::Error, err};
        if (r.progress) r.progress(done + piece);
        if (r.stop && r.stop()) return {};
    }
    return {};
}

void XingSession::end_prompt() {
    if (forward_) forward_->release_wide_window();
    core::ExpertTier* t = model_.tier();
    if (!t) return;
    t->release_peer_reduce();
    if (lent_) {
        std::string e;
        if (!t->reclaim(e, /*restore=*/true))
            basalt::log::warn("basalt xing41 session", "expert tier reclaim failed: %s", e.c_str());
        lent_ = false;
    }
    t->grow();
}

model::ModelSession::ExpertCounts XingSession::expert_counts() const {
    core::ExpertTier* const t = model_.tier();
    return core::tier_counts({&t, 1});
}

std::vector<model::ModelSession::CardExperts> XingSession::experts_by_card() const {
    core::ExpertTier* const t = model_.tier();
    return core::tier_cards({&t, 1});
}

bool XingSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    core::ExpertTier* const t = model_.tier();
    return core::tier_map({&t, 1}, total, homes, routed);
}

std::string XingSession::info_words() const {
    const std::string kv = caches_.fp8() ? "kv=fp8" : "kv=fp16";
    core::ExpertTier* const tiers[] = {model_.tier()};
    const std::string words = core::tier_info_words(tiers, kv);
    return words.empty() ? kv + " " + program::spill_words({}) : words;
}

std::unique_ptr<model::ModelSession> make_session_impl(XingModel& model, uint64_t context, bool fp8, std::string& err) {
    auto s = std::make_unique<XingSession>(model, context, fp8, err);
    if (!err.empty()) return nullptr;
    return s;
}

}  // namespace basalt::models::xing41
