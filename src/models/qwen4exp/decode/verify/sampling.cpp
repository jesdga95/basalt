#include "basalt/adapter/bank.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include "common.hpp"
#include "expert_plan.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/log.hpp"
#include <exception>
#include <string>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

bool Verifier::head_adapted() const {
    return (last_batch_ ? adapted_ : ss_->adapter >= 0) && g_->adapters->touches(models::qwen4exp::head_place(*g_));
}

int Verifier::head_keep() const {
    using namespace basalt::kernels;
    if (head_adapted()) return 0;
    if (!head_sampling_) return 1;   // the recorded greedy pick only
    if (sampling_.logit_bias != nullptr) return 0;
    if (hist_d_ != nullptr && sampling_.penalty_last_n > 0 &&
        (sampling_.penalty_repeat != 1.0f || sampling_.penalty_freq != 0.0f || sampling_.penalty_present != 0.0f))
        return 0;
    if (phase_.active() ? sampling_.think_temperature <= 0.0f : (sampling_.greedy || sampling_.temperature <= 0.0f))
        return 1;
    const int n = sampler_list_len(sampling_.top_k, (int) n_vocab_);
    static_assert(kQ80pKeepMax == kI8pKeepMax, "both screened heads keep up to 64 rows a column");
    return n <= kQ80pKeepMax ? n : 0;
}

void Verifier::set_head_keep(int keep) {
    const bool tp_head = tp_sync_ != nullptr && le_ >= g_->n_layers;
    // the window records the two-stage head only where it ends the model, without the head split
    const bool on = head_keep_d_ != nullptr && le_ >= g_->n_layers && (hs_rows_ == 0 || hs_two_ || tp_head);
    // the two-stage Q6_K head has no list length: it bounds every window's far rows
    const bool q6k = !tp_head && vhead_scratch_ != nullptr && head_ != nullptr && head_->loaded() &&
                     head_->type() == 14 && le_ >= g_->n_layers && hs_rows_ == 0;
    head_screened_ = (on && keep > 0) || q6k;
    if (tp_peer_ != nullptr) tp_peer_->set_head_keep(keep);
    if (!on || keep == head_keep_set_) return;
    const OnDevice on_device(device_);
    cudaMemsetAsync(head_keep_d_, keep, 1, cs_);   // the low byte: the value is 0..64, the rest of the word is 0
    head_keep_set_ = keep;
}

// on cs_, behind the window: whatever follows on the stream reads exact logits
bool Verifier::head_exact_again() const {
    if (!head_screened_) return true;
    if (tp_peer_ != nullptr) {
        const bool rescore = last_t_ <= basalt::kernels::i8p_vhead_columns() &&
                             head_ != nullptr && head_->i8p() != nullptr && tp_peer_->tp_head_w_ != nullptr &&
                             vhead_scratch_ != nullptr && tp_peer_->vhead_scratch_ != nullptr;
        {
            const OnDevice on1(tp_peer_->device_);
            if (rescore) {
                basalt::kernels::w8a8_quantize(tp_peer_->head_mixed_, tp_peer_->xq_, (int) g_->n_embd, last_t_,
                                               tp_peer_->cs_);
                basalt::kernels::i8p_head_slice(tp_peer_->tp_head_w_, (int) g_->n_embd, tp_r1_, tp_r1_, tp_peer_->xq_,
                                                last_t_, tp_peer_->tp_head_logits_, tp_r1_, tp_peer_->cs_);
            }
            basalt::kernels::tp_push_logits_f32(tp_peer_->tp_head_logits_, tp_peer_->tp_peer_logits_, last_t_, tp_r1_,
                                                tp_peer_->tp_peer_ld_, *tp_peer_->tp_sync_, tp_peer_->cs_);
        }
        const OnDevice on0(device_);
        if (rescore) {
            basalt::kernels::w8a8_quantize(head_mixed_, xq_, (int) g_->n_embd, last_t_, cs_);
            basalt::kernels::i8p_head_slice(head_->i8p(), (int) g_->n_embd, (int) n_vocab_, tp_r0_, xq_, last_t_,
                                            head_logits_, (int) n_vocab_, cs_);
        }
        basalt::kernels::tp_wait_logits(*tp_sync_, cs_, tp_r1_rows_, head_logits_, last_t_, tp_r0_, tp_r1_);
        head_screened_ = false;
        return cudaPeekAtLastError() == cudaSuccess;
    }
    const OnDevice on_device(device_);
    const int N = (int) g_->n_embd, V = (int) n_vocab_;
    if (head_->type() == 14 && head_->i8p() == nullptr &&
        (head_adapted() || !basalt::kernels::q6k_vhead_supported(N, V, last_t_))) {
        head_screened_ = false;   // an adapted head, or a window too wide for the two-stage head, ran exact
        return true;
    }
    try {
        if (head_->i8p() != nullptr) {
            // a replayed window leaves the plane's host record at the last capture's: round it again from the head input
            basalt::kernels::w8a8_quantize(head_mixed_, xq_, N, last_t_, cs_);
            basalt::kernels::i8p_head(head_->i8p(), N, V, xq_, last_t_, head_logits_, cs_);
        } else if (head_->type() == 14 && basalt::kernels::q6k_head_supported(N, last_t_))
            basalt::kernels::q6k_head_mmvq(head_->weights(), xq_, head_logits_, N, V, last_t_, cs_);
        else if (head_->type() == 14)
            basalt::kernels::native_mmvq(14, head_->weights(), xq_, head_logits_, N, V, last_t_, cs_);
        else
            basalt::kernels::q80p_mmvq(head_->weights(), xq_, head_logits_, N, V, last_t_, cs_);
    } catch (const std::exception& e) {
        basalt::log::error("basalt", "verify head: the exact pass: %s", e.what());
        return false;
    }
    head_screened_ = false;
    return cudaPeekAtLastError() == cudaSuccess;
}

bool Verifier::exact_head_rows(std::string& err) {
    if (head_adapted()) return true;   // exact as recorded, and the head alone has not the adapter's step
    if (head_exact_again()) return true;
    err = "verify head: the exact pass failed";
    return false;
}

bool Verifier::reserve_wide_sampler(std::string& err) {
    if (next_ != nullptr) return next_->reserve_wide_sampler(err);   // a layer split: the head is on the last stage
    const OnDevice on_device(device_);
    if (basalt::kernels::sampler_wide_reserve((int) n_vocab_, cs_)) return true;
    err = "the sampler has no VRAM for a list longer than 64 entries (top_k 0 or above 64): about " +
          std::to_string((16 * (int64_t) n_vocab_ >> 20) + 1) + " MiB plus the sort's own";
    return false;
}

bool Verifier::resample_row(int t, int64_t pos0, const uint32_t* allow_mask, size_t n_words, const float* bias,
                            int32_t& token, std::string& err) {
    if (next_ != nullptr) return next_->resample_row(t, pos0, allow_mask, n_words, bias, token, err);   // a layer split: the head is on the last stage
    const OnDevice on_device(device_);
    const size_t want_words = ((size_t) n_vocab_ + 31u) / 32u;
    if (head_logits_ == nullptr || t < 0 || (allow_mask != nullptr && n_words != want_words)) {
        err = "resample_row: no such row or a bad mask";
        return false;
    }
    if (!head_exact_again()) { err = "resample_row: the exact head failed"; return false; }   // the mask reads every row
    if (allow_mask != nullptr) {
        const size_t bytes = want_words * sizeof(uint32_t);
        // on cs_ itself: the stream does not order against a plain cudaMemcpy, so the draw could read the previous mask
        if ((!row_mask_device_ && cudaMalloc((void**) &row_mask_device_, bytes) != cudaSuccess) ||
            cudaMemcpyAsync(row_mask_device_, allow_mask, bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "resample_row: the mask upload failed";
            return false;
        }
    }
    if (bias != nullptr) {
        const size_t bytes = (size_t) n_vocab_ * sizeof(float);
        if ((!row_bias_device_ && cudaMalloc((void**) &row_bias_device_, bytes) != cudaSuccess) ||
            cudaMemcpyAsync(row_bias_device_, bias, bytes, cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "resample_row: the bias upload failed";
            return false;
        }
    }
    // a batch window's row draws with its own slot's sampling and position, as the window drew it
    basalt::kernels::SamplerParams sp;
    const int32_t* hist = nullptr;
    int hist_n = 0;
    if (last_batch_ && t < last_t_) {
        sp = slot_sp_[(size_t) last_rows_[t]];
        sp.counter = (uint64_t) last_pos_b_[t];
        if (bh_d_ != nullptr && sp.penalty_last_n > 0) { hist = bh_d_ + (size_t) t * (size_t) bh_len_; hist_n = bh_len_; }
        else sp.penalty_last_n = 0;
    } else {
        sp = sampling_;
        sp.counter = (uint64_t) pos0 + (uint64_t) t;
        if (hist_d_ != nullptr) { hist = hist_d_ + (size_t) t * (size_t) hist_len_; hist_n = (int) hist_len_; }
    }
    sp.counter = core::redraw_counter(sp.counter, allow_mask != nullptr, bias != nullptr);
    sp.allow_mask = allow_mask != nullptr ? row_mask_device_ : nullptr;
    sp.n_drawn = 0;
    sp.drafts = nullptr;
    if (bias != nullptr) sp.logit_bias = row_bias_device_;
    basalt::kernels::sample_tokens(head_logits_ + (size_t) t * (size_t) n_vocab_, 1, (int) n_vocab_, hist, hist_n, sp,
                  m_out_, cs_);
    if (cudaStreamSynchronize(cs_) != cudaSuccess) { err = "resample_row: the sampling failed"; return false; }
    token = ((volatile int32_t*) h_out_)[0];
    return true;
}

bool Verifier::row_logprobs(int t0, int n, const int32_t* picks, int top, float* host, bool bounded) {
    using basalt::kernels::kLogprobStride;
    if (next_ != nullptr) return next_->row_logprobs(t0, n, picks, top, host, bounded);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || picks == nullptr || t0 < 0 || n <= 0 || n_vocab_ <= 0) return false;
    const OnDevice on_device(device_);
    if (head_screened_ && (!bounded || tp_peer_ != nullptr) && !head_exact_again()) return false;
    if (lp_cap_ < (size_t) n) {
        if (lp_buf_ != nullptr) cudaFree(lp_buf_);
        lp_buf_ = nullptr;
        lp_cap_ = 0;
        const size_t floats = basalt::kernels::row_logprobs_scratch_floats(n, (int) n_vocab_) + (size_t) n * (kLogprobStride + 1);
        if (cudaMalloc((void**) &lp_buf_, floats * sizeof(float)) != cudaSuccess) return false;
        lp_cap_ = (size_t) n;
    }
    float* d_out = lp_buf_ + basalt::kernels::row_logprobs_scratch_floats((int) lp_cap_, (int) n_vocab_);
    int32_t* d_picks = reinterpret_cast<int32_t*>(d_out + lp_cap_ * kLogprobStride);
    if (cudaMemcpyAsync(d_picks, picks, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) return false;
    basalt::kernels::row_logprobs(head_logits_ + (size_t) t0 * (size_t) n_vocab_, n, (int) n_vocab_, d_picks, top, d_out,
                                  lp_buf_, cs_);
    return cudaMemcpyAsync(host, d_out, (size_t) n * kLogprobStride * sizeof(float), cudaMemcpyDeviceToHost, cs_) ==
               cudaSuccess && cudaStreamSynchronize(cs_) == cudaSuccess;
}

bool Verifier::copy_logits(int t, float* host) const {
    if (next_ != nullptr) return next_->copy_logits(t, host);   // a layer split: the head is on the last stage
    if (head_logits_ == nullptr || host == nullptr || t < 0 || n_vocab_ <= 0) return false;
    const OnDevice on_device(device_);
    if (head_screened_ && (!head_exact_again() || cudaStreamSynchronize(cs_) != cudaSuccess)) return false;
    return basalt::core::device_copy(host, head_logits_ + (size_t) t * (size_t) n_vocab_, (size_t) n_vocab_ * sizeof(float),
                      cudaMemcpyDeviceToHost) == cudaSuccess;
}

}  // namespace basalt::core
