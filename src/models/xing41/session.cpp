// src/models/xing41/session.cpp - single-slot Xing4.1-Flash ModelSession (1 GPU, peer GPUs, or 2-GPU layer split).
#include "models/xing41/session.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/profile_learning.hpp"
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
#include <vector>

namespace basalt::models::xing41 {
namespace {

constexpr uint64_t kWindowMargin = 64ull << 20;

}  // namespace

XingSession::XingSession(XingModel& model, uint64_t context, bool fp8, std::string& err)
    : model_(model),
      cards_(model.cards()),
      head_card_(model.head_card()),
      context_(context),
      n_vocab_((int) model.desc().n_vocab) {
    uint64_t total_cache_bytes = 0;
    for (int c = 0; c < cards_; ++c) {
        card_dev_[c] = model.card_device(c);
        const core::OnDevice here(card_dev_[c]);
        const cudaError_t e_st = cudaStreamCreate(&stream_[c]);
        if (e_st != cudaSuccess) {
            err = std::string("xing41 session: cudaStreamCreate failed: ") + cudaGetErrorString(e_st);
            return;
        }
        if (!caches_[c].alloc_range(model.geo(), model.layer_begin(c), model.layer_end(c), context, fp8, err)) return;
        if (c == head_card_ && model.mtp_enabled()) {
            if (!caches_[c].alloc_mtp(err)) return;
        }
        total_cache_bytes += caches_[c].bytes();
    }

    if (cards_ == 2) {
        {
            const core::OnDevice on0(card_dev_[0]);
            if (cudaEventCreateWithFlags(&handoff_ev_, cudaEventDisableTiming) != cudaSuccess) {
                err = "xing41 session: failed to create split handoff event";
                return;
            }
        }
        {
            const core::OnDevice on1(card_dev_[1]);
            if (cudaEventCreateWithFlags(&handoff_read_ev_, cudaEventDisableTiming) != cudaSuccess) {
                err = "xing41 session: failed to create split handoff-read event";
                return;
            }
        }
    }

    {
        const core::OnDevice on_head(card_dev_[head_card_]);
        if (cudaMalloc(reinterpret_cast<void**>(&logits_), (size_t) n_vocab_ * sizeof(float)) != cudaSuccess) {
            err = "xing41 session: failed to allocate logits buffer";
            return;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&pick_), (size_t) kExpertRows * sizeof(int32_t)) != cudaSuccess) {
            err = "xing41 session: failed to allocate pick buffer";
            return;
        }
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_pick_), (size_t) kExpertRows * sizeof(int32_t),
                          cudaHostAllocDefault) != cudaSuccess) {
            err = "xing41 session: failed to allocate pinned pick buffer";
            return;
        }
    }

    basalt::log::info("basalt xing41 session", "context=%llu kv=%s caches=%.2f MiB%s",
                      (unsigned long long) context_, fp8 ? "fp8" : "fp16",
                      (double) total_cache_bytes / 1048576.0, cards_ == 2 ? " (2-GPU split)" : "");
}

XingSession::~XingSession() {
    if (!model_.profile_save_path().empty()) save_profile("exit");
    for (int c = 0; c < cards_; ++c) {
        if (stream_[c]) {
            const core::OnDevice here(card_dev_[c]);
            cudaStreamSynchronize(stream_[c]);
        }
    }
    for (int c = 0; c < 2; ++c) forward_[c].reset();
    {
        const core::OnDevice on_head(card_dev_[head_card_]);
        if (logits_) cudaFree(logits_);
        if (pick_) cudaFree(pick_);
        if (h_pick_) cudaFreeHost(h_pick_);
        if (d_bias_) cudaFree(d_bias_);
        if (d_resample_bias_) cudaFree(d_resample_bias_);
        if (d_mask_) cudaFree(d_mask_);
        if (d_history_) cudaFree(d_history_);
    }
    if (h_handoff_x_) cudaFreeHost(h_handoff_x_);
    if (h_handoff_sel_) cudaFreeHost(h_handoff_sel_);
    if (handoff_ev_) {
        const core::OnDevice on0(card_dev_[0]);
        cudaEventDestroy(handoff_ev_);
    }
    if (handoff_read_ev_) {
        const core::OnDevice on1(card_dev_[1]);
        cudaEventDestroy(handoff_read_ev_);
    }
    for (int c = 0; c < cards_; ++c) {
        const core::OnDevice here(card_dev_[c]);
        if (stream_[c]) cudaStreamDestroy(stream_[c]);
        caches_[c].free();
    }
}

XingForward* XingSession::forward(int card, std::string& err) {
    if (!fwd_err_.empty()) {
        err = fwd_err_;
        return nullptr;
    }
    if (!forward_[card]) {
        std::string e;
        auto f = std::make_unique<XingForward>(*this, card, e);
        if (!e.empty()) {
            fwd_err_ = e;
            err = e;
            return nullptr;
        }
        forward_[card] = std::move(f);
    }
    return forward_[card].get();
}

int XingSession::window_cap_card(int card, int want_tokens) {
    const core::OnDevice here(card_dev_[card]);
    const Pack& pack = model_.pack();
    const int goal = std::clamp(want_tokens, 1, kMaxPrefillChunk);
    const uint64_t held = forward_[card] ? forward_[card]->held_bytes() : 0;
    const uint64_t own_all = model_.footprint_bytes(card);
    const uint64_t own = own_all > held ? own_all - held : 0;
    const uint64_t scratch = forward_[card] ? forward_[card]->scratch_bytes() : 0;

    const bool peer_share =
        model_.tier(card) && (model_.tier(card)->peer_share() != nullptr ||
                              (model_.has_stq_layers() && !model_.tier(card)->peers().empty()));
    auto fit_cap = [&](uint64_t avail) -> int {
        if (xing41_window_bytes(pack, context_, goal, peer_share) <= avail) return goal;
        for (int want = kMaxPrefillChunk; want >= 1; want = (want == 1 ? 0 : std::max(1, want / 2))) {
            if (want >= goal) continue;
            if (xing41_window_bytes(pack, context_, want, peer_share) <= avail) return want;
            if (want == 1) break;
        }
        return 0;
    };

    for (int pass = 0;; ++pass) {
        size_t free_now = 0, total_now = 0;
        if (basalt::core::gpu_mem_info(&free_now, &total_now) != cudaSuccess) return goal;
        const uint64_t free_bytes = (uint64_t) free_now + scratch;
        const uint64_t avail = free_bytes > (own + kWindowMargin) ? (free_bytes - own - kWindowMargin) : 0;
        const int cap = fit_cap(avail);

        if (cap >= goal || (cap > 0 && (pass > 0 || goal <= kExpertRows))) return cap;
        if (pass > 0) return 0;

        core::ExpertTier* t = model_.tier(card);
        if (!t) return cap;
        if (!t->partial_lend()) {
            lent_[card] = true;
            t->shrink();
        } else {
            bool borrowed = false;
            auto try_lend = [&](int want) -> bool {
                const uint64_t total_need = own + xing41_window_bytes(pack, context_, want, peer_share) + kWindowMargin;
                const uint64_t need_free = total_need > scratch ? (total_need - scratch) : 0;
                return t->lend(need_free);
            };
            if (try_lend(goal)) {
                borrowed = true;
            } else {
                for (int want = kMaxPrefillChunk; want >= 1; want = (want == 1 ? 0 : std::max(1, want / 2))) {
                    if (want >= goal) continue;
                    if (want <= cap) break;
                    if (try_lend(want)) {
                        borrowed = true;
                        break;
                    }
                    if (want == 1) break;
                }
            }
            if (!borrowed) return cap;
            lent_[card] = true;
        }
    }
}

int XingSession::window_cap(int want_tokens) {
    int cap = std::clamp(want_tokens, 1, kMaxPrefillChunk);
    for (int c = 0; c < cards_; ++c) cap = std::min(cap, window_cap_card(c, want_tokens));
    return cap;
}

bool XingSession::ensure_handoff_host(int tokens, std::string& err) {
    if (tokens <= handoff_cap_) return true;
    if (h_handoff_x_) { cudaFreeHost(h_handoff_x_); h_handoff_x_ = nullptr; }
    if (h_handoff_sel_) { cudaFreeHost(h_handoff_sel_); h_handoff_sel_ = nullptr; }
    handoff_cap_ = 0;

    const Geometry& g = model_.geo();
    const size_t x_b = (size_t) tokens * (size_t) g.n_embd * sizeof(float);
    if (cudaHostAlloc(reinterpret_cast<void**>(&h_handoff_x_), x_b, cudaHostAllocDefault) != cudaSuccess) {
        err = "xing41 session: out of pinned host memory for split activation handoff";
        return false;
    }
    if (!g.is_full_indexer(model_.split_at())) {
        const size_t sel_b = (size_t) tokens * (size_t) g.idx_top_k * sizeof(int32_t);
        if (cudaHostAlloc(reinterpret_cast<void**>(&h_handoff_sel_), sel_b, cudaHostAllocDefault) != cudaSuccess) {
            cudaFreeHost(h_handoff_x_);
            h_handoff_x_ = nullptr;
            err = "xing41 session: out of pinned host memory for split IndexShare handoff";
            return false;
        }
    }
    handoff_cap_ = tokens;
    return true;
}

bool XingSession::run_piece(const int32_t* tokens, int piece, int64_t pos0, bool want_logits, std::string& err,
                            int logit_rows) {
    XingForward* f0 = forward(0, err);
    if (!f0) return false;
    if (cards_ == 1) return f0->run(tokens, piece, pos0, want_logits, err, logit_rows);

    XingForward* f1 = forward(1, err);
    if (!f1) return false;

    // Prevent card 0 from overwriting its output hidden/sel buffers while card 1 is still reading the prior piece.
    if (handoff_read_armed_) {
        const core::OnDevice on0(card_dev_[0]);
        if (cudaStreamWaitEvent(stream_[0], handoff_read_ev_, 0) != cudaSuccess) {
            err = "xing41 split: wait for prior handoff read failed";
            return false;
        }
        handoff_read_armed_ = false;
    }

    if (!f0->run(tokens, piece, pos0, /*want_logits=*/false, err)) return false;
    if (!f1->prepare_split_input(piece, pos0, err)) return false;

    const Geometry& g = model_.geo();
    const bool need_sel = !g.is_full_indexer(model_.split_at());
    const size_t x_bytes = (size_t) piece * (size_t) g.n_embd * sizeof(float);
    const size_t sel_bytes = (size_t) piece * (size_t) g.idx_top_k * sizeof(int32_t);
    const int dev0 = card_dev_[0];
    const int dev1 = card_dev_[1];
    const bool same_dev = (dev0 == dev1);
    const bool p2p = !same_dev && core::can_access_peer(dev0, dev1);

    if (same_dev || p2p) {
        {
            const core::OnDevice on0(dev0);
            if (cudaEventRecord(handoff_ev_, stream_[0]) != cudaSuccess) {
                err = "xing41 split: handoff event record failed";
                return false;
            }
        }
        {
            const core::OnDevice on1(dev1);
            if (cudaStreamWaitEvent(stream_[1], handoff_ev_, 0) != cudaSuccess) {
                err = "xing41 split: handoff event wait failed";
                return false;
            }
            cudaError_t ce1 = same_dev
                                  ? cudaMemcpyAsync(f1->hidden_dev(), f0->hidden_dev(), x_bytes,
                                                    cudaMemcpyDeviceToDevice, stream_[1])
                                  : cudaMemcpyPeerAsync(f1->hidden_dev(), dev1, f0->hidden_dev(), dev0, x_bytes,
                                                        stream_[1]);
            cudaError_t ce2 = cudaSuccess;
            if (ce1 == cudaSuccess && need_sel) {
                ce2 = same_dev ? cudaMemcpyAsync(f1->sel_idx_dev(), f0->sel_idx_dev(), sel_bytes,
                                                 cudaMemcpyDeviceToDevice, stream_[1])
                               : cudaMemcpyPeerAsync(f1->sel_idx_dev(), dev1, f0->sel_idx_dev(), dev0, sel_bytes,
                                                     stream_[1]);
            }
            if (ce1 != cudaSuccess || ce2 != cudaSuccess ||
                cudaEventRecord(handoff_read_ev_, stream_[1]) != cudaSuccess) {
                err = std::string("xing41 split: P2P handoff failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            handoff_read_armed_ = true;
        }
    } else {
        if (!ensure_handoff_host(piece, err)) return false;
        {
            const core::OnDevice on0(dev0);
            if (cudaMemcpyAsync(h_handoff_x_, f0->hidden_dev(), x_bytes, cudaMemcpyDeviceToHost, stream_[0]) !=
                    cudaSuccess ||
                (need_sel && cudaMemcpyAsync(h_handoff_sel_, f0->sel_idx_dev(), sel_bytes, cudaMemcpyDeviceToHost,
                                             stream_[0]) != cudaSuccess) ||
                cudaEventRecord(handoff_ev_, stream_[0]) != cudaSuccess ||
                cudaEventSynchronize(handoff_ev_) != cudaSuccess) {
                err = "xing41 split: staged D2H handoff failed";
                return false;
            }
        }
        {
            const core::OnDevice on1(dev1);
            if (cudaMemcpyAsync(f1->hidden_dev(), h_handoff_x_, x_bytes, cudaMemcpyHostToDevice, stream_[1]) !=
                    cudaSuccess ||
                (need_sel && cudaMemcpyAsync(f1->sel_idx_dev(), h_handoff_sel_, sel_bytes, cudaMemcpyHostToDevice,
                                             stream_[1]) != cudaSuccess) ||
                cudaEventRecord(handoff_read_ev_, stream_[1]) != cudaSuccess) {
                err = "xing41 split: staged H2D handoff failed";
                return false;
            }
            handoff_read_armed_ = true;
        }
    }

    return f1->run_from_hidden(tokens, piece, pos0, want_logits, err, logit_rows);
}

model::Result XingSession::set_logit_bias(const float* bias) {
    bias_on_ = (bias != nullptr);
    if (!bias_on_) return {};
    const core::OnDevice on_head(card_dev_[head_card_]);
    const size_t bytes = (size_t) n_vocab_ * sizeof(float);
    if (!d_bias_) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess)
            return {model::Status::Error, "xing41: out of device memory for logit bias"};
        d_bias_ = static_cast<float*>(v);
    }
    if (cudaMemcpyAsync(d_bias_, bias, bytes, cudaMemcpyHostToDevice, stream_[head_card_]) != cudaSuccess)
        return {model::Status::Error, "xing41: logit bias upload failed"};
    return {};
}

int XingSession::max_window() const {
    if (!model_.wide_windows_asked()) return 1;
    return std::clamp(model_.spec_window(), 1, kExpertRows);
}

int XingSession::max_lookup_window() const {
    return model_.wide_windows_asked() ? kExpertRows : 1;
}

double XingSession::window_capture_ms() const {
    double ms = 0.0;
    for (int c = 0; c < cards_; ++c) {
        if (forward_[c]) ms += forward_[c]->last_capture_ms();
    }
    return ms;
}

model::Result XingSession::draft_begin(int32_t anchor, int64_t pos, int n) {
    draft_armed_ = false;
    if (!model_.mtp_enabled() || max_window() < 2 || n < 1) return {};
    std::string err;
    XingForward* fh = forward(head_card_, err);
    if (!fh) return {model::Status::Error, err};
    if (!fh->mtp_ready()) return {};
    draft_anchor_ = anchor;
    draft_pos_ = pos;
    draft_want_ = std::min(n, max_window() - 1);
    draft_armed_ = true;
    return {};
}

model::Result XingSession::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) {
    n = 0;
    if (!draft_armed_) return {};
    draft_armed_ = false;
    const int steps = std::min({max_n, draft_want_, kExpertRows - 1});
    if (steps <= 0) return {};
    std::string err;
    XingForward* fh = forward(head_card_, err);
    if (!fh) return {model::Status::Error, err};
    float local_conf[kExpertRows]{};
    float* cptr = conf ? conf : local_conf;
    if (!fh->draft_chain(draft_anchor_, draft_pos_, steps, ids, cptr, n, need, err)) {
        return {model::Status::Error, err};
    }
    return {};
}

model::Result XingSession::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    if (!forward_[head_card_]) return {model::Status::Error, "xing41: no window has run"};
    const int rows = std::max(forward_[head_card_]->last_logit_rows(), 1);
    if (row < 0 || row >= rows) {
        return {model::Status::Error, "xing41: resample_row row " + std::to_string(row) + " out of range"};
    }
    const core::OnDevice on_head(card_dev_[head_card_]);
    cudaStream_t st = stream_[head_card_];
    if (allow_mask) {
        const size_t bytes = (((size_t) n_vocab_ + 31u) / 32u) * sizeof(uint32_t);
        if (!d_mask_) {
            void* v = nullptr;
            if (cudaMalloc(&v, bytes) != cudaSuccess)
                return {model::Status::Error, "xing41: out of device memory for grammar mask"};
            d_mask_ = static_cast<uint32_t*>(v);
        }
        if (cudaMemcpyAsync(d_mask_, allow_mask, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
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
        if (cudaMemcpyAsync(d_resample_bias_, bias, bytes, cudaMemcpyHostToDevice, st) != cudaSuccess)
            return {model::Status::Error, "xing41: resample bias upload failed"};
    }
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias ? d_resample_bias_ : (bias_on_ ? d_bias_ : nullptr);
    sp.allow_mask = allow_mask ? d_mask_ : nullptr;
    sp.counter = draws_++;
    if (!sp.greedy && kernels::sampler_list_len(sp.top_k, n_vocab_) > kernels::kSamplerNarrowMax &&
        !kernels::sampler_wide_reserve(n_vocab_, st))
        return {model::Status::Error, "xing41: out of device memory for wide sampler"};
    const int32_t* hist_dev =
        (sp.penalty_last_n > 0 && last_history_len_ > 0) ? (d_history_ + (size_t) row * (size_t) last_history_len_)
                                                         : nullptr;
    const int hist_len = hist_dev ? last_history_len_ : 0;
    if (!hist_dev) sp.penalty_last_n = 0;
    const float* row_src =
        (rows == 1) ? logits_ : (forward_[head_card_]->row_logits_dev() + (size_t) row * (size_t) n_vocab_);
    kernels::sample_tokens(row_src, 1, n_vocab_, hist_dev, hist_len, sp, pick_, st);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(h_pick_, pick_, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        core::window_sync::host_sync(st) != cudaSuccess)
        return {model::Status::Error, "xing41: masked resample failed"};
    token = h_pick_[0];
    return {};
}

model::Result XingSession::copy_logits(int row, float* out) {
    if (!forward_[head_card_]) return {model::Status::Error, "xing41: no window has run"};
    std::string err;
    if (!forward_[head_card_]->copy_logits(out, err, row)) return {model::Status::Error, err};
    return {};
}

model::Result XingSession::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "xing41: empty decode window"};
    const int rows = r.row_tokens ? r.n_tokens : 1;
    if (rows > kExpertRows) {
        return {model::Status::Refused, "xing41: multi-row verify window exceeds " + std::to_string(kExpertRows)};
    }
    if (r.pos == 0) {
        for (int c = 0; c < cards_; ++c) caches_[c].reset(stream_[c]);
    }

    std::string err;
    for (int c = 0; c < cards_; ++c) {
        if (!forward(c, err)) return {model::Status::Error, err};
        if (core::ExpertTier* t = model_.tier(c)) t->begin_token(r.n_tokens);
    }

    const int cap = window_cap(r.n_tokens);
    if (cap <= 0) return {model::Status::Refused, "xing41: insufficient device memory for decode window"};
    if (rows > 1 && cap < rows) {
        return {model::Status::Refused, "xing41: insufficient device memory for " + std::to_string(rows) +
                                            "-row verify window"};
    }

    for (int done = 0; done < r.n_tokens; done += cap) {
        const int piece = std::min(cap, r.n_tokens - done);
        const bool last = (done + piece == r.n_tokens);
        if (!run_piece(r.tokens + done, piece, r.pos + done, last, err, last ? rows : 1)) {
            return {model::Status::Error, err};
        }
    }

    const core::OnDevice on_head(card_dev_[head_card_]);
    cudaStream_t st = stream_[head_card_];
    const float* src_logits = (rows == 1) ? logits_ : forward_[head_card_]->row_logits_dev();
    const bool has_penalties =
        r.sampling && r.sampling->penalty_last_n > 0 && r.history && r.history_len > 0;
    const bool sampled = r.sampling && !r.sampling->greedy && r.sampling->temperature > 0.0f;
    sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
    if (!sampled) sampling_.greedy = true;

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
            !kernels::sampler_wide_reserve(n_vocab_, st))
            return {model::Status::Error, "xing41: out of device memory for wide sampler"};
        const int32_t* hist_dev = nullptr;
        int hist_len = 0;
        if (has_penalties) {
            const int hist_total = rows * r.history_len;
            if (hist_total > d_history_cap_) {
                if (d_history_) cudaFree(d_history_);
                d_history_ = nullptr;
                d_history_cap_ = 0;
                if (cudaMalloc(reinterpret_cast<void**>(&d_history_), (size_t) hist_total * sizeof(int32_t)) !=
                    cudaSuccess)
                    return {model::Status::Error, "xing41: out of device memory for penalty history"};
                d_history_cap_ = hist_total;
            }
            if (cudaMemcpyAsync(d_history_, r.history, (size_t) hist_total * sizeof(int32_t),
                                cudaMemcpyHostToDevice, st) != cudaSuccess)
                return {model::Status::Error, "xing41: penalty history upload failed"};
            hist_dev = d_history_;
            hist_len = r.history_len;
            last_history_len_ = r.history_len;
        } else {
            sp.penalty_last_n = 0;
        }
        kernels::sample_tokens(src_logits, rows, n_vocab_, hist_dev, hist_len, sp, pick_, st);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_pick_, pick_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, st) !=
                cudaSuccess ||
            core::window_sync::host_sync(st) != cudaSuccess)
            return {model::Status::Error, "xing41: sampled token pick failed"};
        if (r.logits) {
            const float* last_src = src_logits + (size_t) (rows - 1) * (size_t) n_vocab_;
            if (cudaMemcpy(r.logits, last_src, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) !=
                cudaSuccess)
                return {model::Status::Error, "xing41: logits copy failed"};
        }
    } else {
        if (!bias_on_ && kernels::sample_greedy_cluster(src_logits, rows, n_vocab_, pick_, st)) {
            // Cluster greedy argmax launched on GPU.
        } else {
            kernels::SamplerParams sp{};
            sp.greedy = true;
            sp.temperature = 0.0f;
            sp.logit_bias = bias_on_ ? d_bias_ : nullptr;
            kernels::sample_tokens(src_logits, rows, n_vocab_, nullptr, 0, sp, pick_, st);
        }
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_pick_, pick_, (size_t) rows * sizeof(int32_t), cudaMemcpyDeviceToHost, st) !=
                cudaSuccess ||
            core::window_sync::host_sync(st) != cudaSuccess)
            return {model::Status::Error, "xing41: greedy token pick failed"};
        if (r.logits) {
            const float* last_src = src_logits + (size_t) (rows - 1) * (size_t) n_vocab_;
            if (cudaMemcpy(r.logits, last_src, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost) !=
                cudaSuccess)
                return {model::Status::Error, "xing41: logits copy failed"};
        }
    }

    if (r.row_tokens) {
        for (int i = 0; i < rows; ++i) r.row_tokens[i] = h_pick_[i];
    }
    if (r.next_token) *r.next_token = h_pick_[rows - 1];
    return {};
}

model::Result XingSession::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Refused, "xing41: empty prefill chunk"};
    std::string err;
    for (int c = 0; c < cards_; ++c) {
        if (!forward(c, err)) return {model::Status::Error, err};
    }

    const int cap = window_cap(r.n_tokens);
    if (cap <= 0) return {model::Status::Refused, "xing41: insufficient device memory for prefill chunk"};

    if (r.pos == 0) {
        for (int c = 0; c < cards_; ++c) {
            caches_[c].reset(stream_[c]);
            if (core::ExpertTier* t = model_.tier(c)) t->forget_use();
        }
    }

    for (int done = 0; done < r.n_tokens; done += cap) {
        const int piece = std::min(cap, r.n_tokens - done);
        if (!run_piece(r.tokens + done, piece, r.pos + done, /*want_logits=*/false, err))
            return {model::Status::Error, err};
        if (r.progress) r.progress(done + piece);
        if (r.stop && r.stop()) return {};
    }
    return {};
}

void XingSession::end_prompt() {
    for (int c = 0; c < cards_; ++c) {
        const core::OnDevice here(card_dev_[c]);
        if (forward_[c]) forward_[c]->release_wide_window();
        core::ExpertTier* t = model_.tier(c);
        if (!t) continue;
        t->release_peer_reduce();
        if (lent_[c]) {
            std::string e;
            if (!t->reclaim(e, /*restore=*/true))
                basalt::log::warn("basalt xing41 session", "card %d expert tier reclaim failed: %s", c, e.c_str());
            lent_[c] = false;
        }
        t->grow();
    }
}

void XingSession::between_requests() {
    if (core::profile_save_due(!model_.profile_save_path().empty(), model_.profile_save_min(), profile_saved_at_,
                               std::chrono::steady_clock::now())) {
        save_profile("periodic");
    }
}

void XingSession::end_serving() {
    if (!model_.profile_save_path().empty()) save_profile("exit");
}

void XingSession::save_profile(const char* why) {
    const std::string& path = model_.profile_save_path();
    if (path.empty()) return;
    int64_t lookups = 0;
    for (int c = 0; c < cards_; ++c) {
        core::ExpertTier* t = model_.tier(c);
        if (!t) return;
        lookups += t->lookups() + t->offloaded();
    }
    if (lookups == saved_lookups_) return;
    profile_saved_at_ = std::chrono::steady_clock::now();
    std::vector<std::pair<int32_t, int32_t>> pairs;
    for (int c = 0; c < cards_; ++c) model_.tier(c)->append_profile(pairs);
    const int n_moe = model_.total_moe_layers();
    const int n_exp = model_.geo().n_expert;
    std::string err;
    if (pairs.size() != (size_t) n_moe * (size_t) n_exp) {
        basalt::log::warn("basalt xing41", "expert profile was not saved: incomplete layer coverage (%zu vs %d x %d)",
                          pairs.size(), n_moe, n_exp);
    } else if (core::write_expert_profile(path, model_.path(), n_moe, n_exp, pairs, err)) {
        saved_lookups_ = lookups;
        basalt::log::info("basalt xing41", "expert profile saved to %s (%s)", path.c_str(), why);
    } else {
        basalt::log::warn("basalt xing41", "expert profile was not saved: %s", err.c_str());
    }
}

model::ModelSession::ExpertCounts XingSession::expert_counts() const {
    std::vector<core::ExpertTier*> ts;
    for (int c = 0; c < cards_; ++c) ts.push_back(model_.tier(c));
    return core::tier_counts(ts);
}

std::vector<model::ModelSession::CardExperts> XingSession::experts_by_card() const {
    std::vector<core::ExpertTier*> ts;
    for (int c = 0; c < cards_; ++c) ts.push_back(model_.tier(c));
    return core::tier_cards(ts);
}

bool XingSession::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    std::vector<core::ExpertTier*> ts;
    for (int c = 0; c < cards_; ++c) ts.push_back(model_.tier(c));
    return core::tier_map(ts, total, homes, routed);
}

std::string XingSession::info_words() const {
    const std::string kv = caches_[0].fp8() ? "kv=fp8" : "kv=fp16";
    std::vector<core::ExpertTier*> ts;
    for (int c = 0; c < cards_; ++c) ts.push_back(model_.tier(c));
    const std::string words = core::tier_info_words(ts, kv);
    return words.empty() ? kv + " " + program::spill_words({}) : words;
}

std::unique_ptr<model::ModelSession> make_session_impl(XingModel& model, uint64_t context, bool fp8, std::string& err) {
    auto s = std::make_unique<XingSession>(model, context, fp8, err);
    if (!err.empty()) return nullptr;
    return s;
}

}  // namespace basalt::models::xing41
