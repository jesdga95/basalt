// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/tier_reports.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>
#include <limits>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    if (model::Result b = ensured(r.pos + r.n_tokens); !b.ok()) return b;   // a refusal leaves the state as it was
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, nullptr, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, stream_, err);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window failed"};
    stale_ = false;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "mistral5: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: the row is not in the last window"};
    int32_t t = 0;
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, pick_ + 24, &t, e)) return {model::Status::Error, "mistral5: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "mistral5: the session keeps the last window's logits only"};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    const core::HeadRows h{logits_, stream_, d_hist_, history_len_};
    if (draws_.logprobs(h, row0, n, picks, top, lp_, d_out, pick_ + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "mistral5: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "mistral5: copying the logits failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

std::string Session::info_words() const {
    core::ExpertTier* t = m_.tier();
    std::string words = core::tier_info_words({&t, 1}, m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
    if (m_.flags().gpus.cards.size() == 1 && m_.slots() == 1) {
        if (!words.empty()) words += " ";
        words += "vram_elastic=1";
    }
    return words;
}

Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    core::ExpertTier* const t = m_.tier();
    return core::tier_cards({&t, 1});
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t = m_.tier();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    if (low) {
        t->lend_all();
    } else {
        if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
        t->grow();
    }
    if (!m_.experts()->prompt_begin(stream_, e) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Error, "mistral5: " + e};
    expert_slots = t->gpu_slots();
    return {};
}

model::Result Session::set_vram_reserve(int64_t mib, int64_t& expert_slots) {
    if (m_.flags().gpus.cards.size() != 1 || m_.slots() != 1)
        return {model::Status::NotImplemented, "mistral5: dynamic VRAM reserve requires one card and one slot"};

    core::ExpertTier* const tier = m_.tier();
    if (!tier) return {model::Status::Error, "mistral5: the expert tier is not open"};

    std::string err;
    if (cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Fatal, "mistral5: the session stream failed"};
    if (!prompt_end(err)) return {model::Status::Fatal, "mistral5: " + err};
    if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess)
        return {model::Status::Fatal, "mistral5: " + err};
    tier->preserve_plan();

    struct Snapshot {
        uint64_t free_bytes = 0;
        uint64_t open = 0;
        uint64_t planned = 0;
        uint64_t closed = 0;
        int64_t slots = 0;
        bool recall = false;
        std::vector<uint8_t> resident;
        std::vector<uint8_t> locations;
        std::vector<std::vector<int32_t>> recall_ids;
        std::vector<int> per_layer;
    };
    const int layers = (int) m_.pack().experts.size();
    const int n_expert = g_.n_expert;

    auto take_snapshot = [&](Snapshot& s, std::string& e) {
        if (!tier->settle()) {
            e = "mistral5: the expert tier did not settle";
            return false;
        }
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            e = "mistral5: cannot query free VRAM";
            return false;
        }
        s.free_bytes = free_b;
        s.open = tier->open_bytes();
        s.planned = tier->planned_bytes();
        s.closed = tier->closed_wanted(free_b);
        s.slots = tier->gpu_slots();
        s.recall = tier->recall_pending();
        s.recall_ids = tier->recall_snapshot();
        s.resident.assign((size_t) layers * n_expert, 0);
        s.locations.assign((size_t) layers * n_expert, 0);
        s.per_layer.assign(layers, 0);
        for (int l = 0; l < layers; ++l) {
            for (int expert = 0; expert < n_expert; ++expert) {
                const auto source = tier->locate(l, expert);
                const size_t index = (size_t) l * n_expert + expert;
                if (source.dev != nullptr) {
                    s.resident[index] = 1;
                    s.locations[index] = 1;
                    ++s.per_layer[l];
                } else if (source.peer != nullptr) {
                    s.locations[index] = 2;
                } else if (source.pinned != nullptr) {
                    s.locations[index] = 3;
                }
            }
        }
        return true;
    };
    auto missing = [&](const Snapshot& before, const Snapshot& after) {
        if (before.resident.size() != after.resident.size() ||
            before.resident.size() != (size_t) layers * n_expert)
            return std::numeric_limits<int>::max();
        int count = 0;
        for (size_t i = 0; i < before.resident.size(); ++i)
            if (before.resident[i] && !after.resident[i]) ++count;
        return count;
    };
    auto tables = [&](std::string& e) {
        return m_.experts()->prompt_begin(stream_, e) && cudaStreamSynchronize(stream_) == cudaSuccess;
    };
    auto common_ok = [&](const Snapshot& baseline, const Snapshot& now) {
        if (baseline.per_layer.size() != (size_t) layers || now.per_layer.size() != (size_t) layers ||
            baseline.resident.size() != (size_t) layers * n_expert || now.resident.size() != (size_t) layers * n_expert ||
            baseline.locations.size() != (size_t) layers * n_expert || now.locations.size() != (size_t) layers * n_expert)
            return false;
        return now.free_bytes >= tier->free_floor() && now.open <= now.planned;
    };
    auto raise_ok = [&](const Snapshot& baseline, const Snapshot& now) {
        return common_ok(baseline, now) && now.open > 0 && now.slots > 0;
    };
    auto empty_layers = [&](const Snapshot& s) {
        int count = 0;
        for (const int residents : s.per_layer)
            if (residents == 0) ++count;
        return count;
    };
    auto restore = [&](int64_t floor_mib, Snapshot& now, std::string& e) {
        tier->set_free_floor(floor_mib);
        const bool reclaimed = tier->reclaim(e, true);
        tier->grow_start();
        const bool grew = tier->grow_finish();
        const bool tables_ok = tables(e);
        const bool snapped = take_snapshot(now, e);
        return reclaimed && grew && tables_ok && snapped;
    };
    auto recovery_ok = [&](const Snapshot& baseline, const Snapshot& now) {
        if (!common_ok(baseline, now) || missing(baseline, now) != 0 || now.planned != baseline.planned)
            return false;
        if (baseline.open == baseline.planned && !baseline.recall)
            return now.open == now.planned && !now.recall;
        return now.open == baseline.open && now.recall == baseline.recall &&
               now.locations == baseline.locations && now.recall_ids == baseline.recall_ids;
    };

    Snapshot baseline;
    if (!take_snapshot(baseline, err)) return {model::Status::Fatal, err};
    expert_slots = baseline.slots;
    const int64_t old_mib = (int64_t) (tier->free_floor() >> 20);
    const int64_t target_mib = mib < 0 ? tier->start_floor_mib() : mib;

    auto rollback = [&](const std::string& operation_error) {
        Snapshot recovered;
        std::string recovery_error;
        const bool restored = restore(old_mib, recovered, recovery_error);
        expert_slots = tier->gpu_slots();
        basalt::log::warn("basalt mistral5", "rollback snapshot: open %llu planned %llu baseline_open %llu baseline_planned %llu closed %llu recall %d missing %d restored %d",
                          (unsigned long long) recovered.open, (unsigned long long) recovered.planned,
                          (unsigned long long) baseline.open, (unsigned long long) baseline.planned,
                          (unsigned long long) recovered.closed, (int) recovered.recall,
                          missing(baseline, recovered), (int) restored);
        if (restored && recovery_ok(baseline, recovered)) {
            basalt::log::warn("basalt mistral5", "VRAM reserve change failed; restored %lld MiB", (long long) old_mib);
            return model::Result{model::Status::Error,
                                 operation_error + "; rolled back to " + std::to_string(old_mib) + " MiB"};
        }
        if (recovery_error.empty()) recovery_error = "the recovery postcondition failed";
        stale_ = true;
        return model::Result{model::Status::Fatal,
                             operation_error + "; rollback failed: " + recovery_error + "; engine restart required"};
    };

    if (target_mib == old_mib) {
        expert_slots = tier->gpu_slots();
        return {};
    }

    if (target_mib > old_mib) {
        if (baseline.closed != 0 || baseline.recall) {
            basalt::log::warn("basalt mistral5", "VRAM raise refused: open %llu planned %llu closed %llu recall %d",
                              (unsigned long long) baseline.open, (unsigned long long) baseline.planned,
                              (unsigned long long) baseline.closed, (int) baseline.recall);
            return {model::Status::Refused,
                    "mistral5: the expert tier has copies waiting for restore; restore them before raising reserve"};
        }
        tier->set_free_floor(target_mib);
        const bool lent = tier->lend(0);
        const bool tables_ok = tables(err);
        Snapshot now;
        const bool snapped = take_snapshot(now, err);
        expert_slots = tier->gpu_slots();
        if (lent && tables_ok && snapped && raise_ok(baseline, now)) {
            basalt::log::info("basalt mistral5", "VRAM reserve %lld MiB: %lld slots, %lld MiB free",
                              (long long) target_mib, (long long) expert_slots, (long long) (now.free_bytes >> 20));
            return {};
        }
        if (err.empty()) err = "mistral5: could not leave " + std::to_string(target_mib) + " MiB free with nonempty expert layers";
        basalt::log::warn("basalt mistral5", "raise postcondition failed: open %llu planned %llu free %llu empty_layers %d missing %d lent %d tables %d snapped %d",
                          (unsigned long long) now.open, (unsigned long long) now.planned,
                          (unsigned long long) now.free_bytes, empty_layers(now), missing(baseline, now),
                          (int) lent, (int) tables_ok, (int) snapped);
        return rollback(err);
    }

    Snapshot restored;
    const bool restore_ok = restore(target_mib, restored, err);
    expert_slots = tier->gpu_slots();
    if (restore_ok && common_ok(baseline, restored) && restored.open == restored.planned && !restored.recall &&
        missing(baseline, restored) == 0) {
        basalt::log::info("basalt mistral5", "VRAM reserve %lld MiB: %lld slots, %lld MiB free",
                          (long long) target_mib, (long long) expert_slots, (long long) (restored.free_bytes >> 20));
        return {};
    }
    if (err.empty()) err = "mistral5: the expert tier did not fully restore at " + std::to_string(target_mib) + " MiB";
    basalt::log::warn("basalt mistral5", "restore postcondition failed: open %llu planned %llu closed %llu recall %d missing %d free %llu restore_ok %d",
                      (unsigned long long) restored.open, (unsigned long long) restored.planned,
                      (unsigned long long) restored.closed, (int) restored.recall,
                      missing(baseline, restored), (unsigned long long) restored.free_bytes, (int) restore_ok);
    return rollback(err);
}

}  // namespace basalt::models::mistral5
