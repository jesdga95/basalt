// src/models/mistral5/prompt_kv_stage.cpp - optional prompt-owned host-VMM KV staging allocation and transfers.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/cuda_error.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {

cudaError_t PromptPath::drain_and_free(cudaStream_t st) {
    const cudaError_t se = st ? cudaStreamSynchronize(st) : cudaSuccess;
    const cudaError_t fe = free_all();
    return se != cudaSuccess ? se : fe;
}

void PromptPath::fail_kv_stage(cudaError_t ce, const char* what) {
    (void) cudaGetLastError();
    kv_pass_layer_ = -1, kv_pass_staged_ = 0, kv_copy_pending_ = false;
    throw std::runtime_error(std::string("mistral5 prompt: ") + what + ": " + core::cuda_error_text(ce));
}

bool PromptPath::alloc_kv_stage_buf(cudaStream_t st, int step_rows, int pass_chunks, int64_t kv_end, int64_t kv_want,
                                    int staged_layers, uint64_t sav, uint64_t& loan, uint64_t& untouched,
                                    std::string& err) {
    kv_stage_ = nullptr, kv_stage_cap_ = 0, kv_stage_rows_ = 0, kv_stage_miss_ = 0;
    if (!m_.kv_host_vmm() || boundary_ >= 0 || kv_end <= 0) return true;
    const int64_t ctx = m_.context();
    const size_t row_b = kv_row_bytes(m_.kv_fmt());
    const int chunk_from = prompt_chunk_from(false, m_.prompt_peer_windows(), kRows);
    const int64_t need = std::min(
        ctx, kv_pass_need(kv_end, step_rows, rows_, pass_cap(), tail_stream_rows(), kRows, chunk_from, routed_, pass_chunks > 1));
    const int64_t want = std::min(std::max(need, kv_want), ctx);
    core::ExpertTier* tier = m_.tier();
    const uint64_t floor_m = (tier ? tier->free_floor() : 0) + kMargin;
    uint64_t spare = 0;
    size_t free_now = 0, total_now = 0;
    if (const cudaError_t me = core::gpu_mem_info(&free_now, &total_now); me != cudaSuccess) {
        if (me != cudaErrorMemoryAllocation) {
            err = "cannot query free memory for host-KV staging: " + core::cuda_error_text(me);
            return false;
        }
        (void) cudaGetLastError();
    } else if (free_now > floor_m) {
        spare = (uint64_t) free_now - floor_m;
    }
    auto try_rows = [&](int64_t rows) -> bool {
        const uint64_t kv_bytes = kv_stage_bytes(rows, ctx, row_b);
        if (kv_bytes == 0 || kv_bytes > UINT64_MAX - (2ull << 20)) return true;
        const uint64_t own_b = core::cuda_malloc_bytes(kv_bytes);
        if (spare >= own_b) {
            bufs_.owned.reserve(bufs_.owned.size() + 1);
            bool ok = true;
            if (void* p = core::device_take(bufs_.owned, (size_t) kv_bytes, ok); ok) {
                kv_stage_ = static_cast<uint8_t*>(p), kv_stage_cap_ = (size_t) kv_bytes, kv_stage_rows_ = rows;
                basalt::log::info("basalt mistral5", "prompt host-KV stage: %llu MiB for %lld positions (owned)",
                                  (unsigned long long) (kv_stage_cap_ >> 20), (long long) kv_stage_rows_);
                return true;
            }
            const cudaError_t last = cudaPeekAtLastError();
            if (last != cudaSuccess && last != cudaErrorMemoryAllocation) {
                err = "cannot allocate host-KV staging: " + core::cuda_error_text(last);
                return false;
            }
            if (last == cudaErrorMemoryAllocation) (void) cudaGetLastError();
            spare = std::min(spare, own_b - 1);
        }
        const uint64_t kv_a = (std::max<uint64_t>(kv_bytes, 16) + 255) & ~uint64_t(255);
        uint64_t pool = untouched & ~uint64_t(255);
        if (pool < kv_a && tier && !tier->frozen()) {
            const int old_stage = stage_n_;
            const uint64_t deficit = kv_a - pool;
            const auto need_for = [&](int most_off) -> uint64_t {
                const int cs = stage_of(most_off);
                const uint64_t add = cs > old_stage ? (((uint64_t) staging_span(cs - old_stage) + 255) & ~uint64_t(255)) : 0;
                return deficit + add;
            };
            int new_most = 0;
            if (tier->grow_scratch_loan(m_.geo().n_moe, need_for, new_most, sav + kMargin, staged_layers)) {
                if (!m_.experts()->prompt_begin(st, err, /*drain_restore=*/false)) return false;
                if (const cudaError_t se = cudaStreamSynchronize(st); se != cudaSuccess) {
                    err = "cannot refresh expert tables after host-KV staging growth: " + core::cuda_error_text(se);
                    return false;
                }
                const uint64_t new_loan = tier->lent_bytes();
                bufs_.base = tier->lent_data();
                pool = (untouched + (new_loan > loan ? new_loan - loan : 0)) & ~uint64_t(255);
                loan = new_loan;
                const int new_stage = std::max(old_stage, stage_of(new_most));
                if (new_stage > old_stage) {
                    const int grow = new_stage - old_stage;
                    const size_t raw = staging_span(grow);
                    pool -= (raw + 255) & ~size_t(255);
                    uint8_t* ptr = bufs_.base + pool;
                    if (const cudaError_t clr = cudaMemsetAsync(ptr, 0, raw, copy_); clr != cudaSuccess) {
                        err = "cannot clear extended prompt staging: " + core::cuda_error_text(clr);
                        return false;
                    }
                    if (!staging_) staging_ = ptr, stage_base_n_ = grow;
                    else staging_ext_ = ptr, stage_ext_n_ = grow;
                    stage_n_ = new_stage;
                }
            } else if (tier->tier_failed()) {
                err = "could not grow the expert tier loan for host-KV staging";
                return false;
            }
        }
        if (pool >= kv_a) {
            untouched = pool - kv_a;
            kv_stage_ = bufs_.base + untouched, kv_stage_cap_ = (size_t) kv_bytes, kv_stage_rows_ = rows;
            basalt::log::info("basalt mistral5", "prompt host-KV stage: %llu MiB for %lld positions (loan)",
                              (unsigned long long) (kv_stage_cap_ >> 20), (long long) kv_stage_rows_);
            return true;
        }
        kv_stage_miss_ = rows;
        return true;
    };
    if (!try_rows(want)) return false;
    if (!kv_stage_ && want > need && !try_rows(need)) return false;
    if (!kv_stage_ && kv_stage_miss_ > 0)
        basalt::log::warn("basalt mistral5",
                          "prompt host-KV stage unavailable for %lld positions; attention reads host KV over PCIe",
                          (long long) need);
    return true;
}

uint8_t* PromptPath::stage_kv_begin(int layer, const uint8_t* src, int64_t chunk_rows, int64_t pass_rows, size_t row_bytes,
                                    cudaStream_t st) {
    kv_copy_pending_ = false;
    const int64_t rows_need = std::max(chunk_rows, pass_rows);
    if (!kv_stage_ || !src || chunk_rows <= 0 || rows_need <= 0 || row_bytes == 0 ||
        !kv_copy_ || !kv_src_ready_ || !kv_copied_ || (uint64_t) rows_need > kv_stage_cap_ / row_bytes) {
        kv_pass_layer_ = -1, kv_pass_staged_ = 0;
        return nullptr;
    }
    if (layer < 0 || layer != kv_pass_layer_) kv_pass_staged_ = 0;
    const int64_t from = std::min(kv_pass_staged_, chunk_rows);
    if (chunk_rows > from) {
        const size_t off = (size_t) from * row_bytes, len = (size_t) (chunk_rows - from) * row_bytes;
        // Wait for `st` (previous layer's sdsa_attend_rows and this layer's sdsa_keys) before overwriting kv_stage_,
        // then copy asynchronously on kv_copy_ behind idx_scores/idx_topk on `st`.
        cudaError_t ce = cudaEventRecord(kv_src_ready_, st);
        if (ce == cudaSuccess) ce = cudaStreamWaitEvent(kv_copy_, kv_src_ready_, 0);
        if (ce == cudaSuccess) ce = cudaMemcpyAsync(kv_stage_ + off, src + off, len, cudaMemcpyDefault, kv_copy_);
        if (ce == cudaSuccess) ce = cudaEventRecord(kv_copied_, kv_copy_);
        if (ce != cudaSuccess) fail_kv_stage(ce, "cannot stage host KV");
        kv_pass_layer_ = layer, kv_pass_staged_ = chunk_rows, kv_copy_pending_ = true;
    }
    return kv_stage_;
}

void PromptPath::stage_kv_wait(cudaStream_t st) {
    if (!kv_copy_pending_) return;
    kv_copy_pending_ = false;
    if (const cudaError_t ce = cudaStreamWaitEvent(st, kv_copied_, 0); ce != cudaSuccess)
        fail_kv_stage(ce, "cannot wait for staged host KV");
}

}  // namespace basalt::models::mistral5
