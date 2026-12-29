// src/models/mistral5/tp_decode_copies.hpp - CUDA adapter for TP=2 whole-layer decode copies.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/tp_decode_copies_state.hpp"
#include "models/mistral5/tp_worker.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

// Mirrors single-GPU DecodeCopies across both TP=2 cards with dedicated low-priority copy streams.
// Base tier ownership (`owner[]` / `slot[]`) stays untouched; `overlay_entry()` swaps published layers into
// device tables with zero CUDA graph invalidations.
class TpDecodeCopies {
    static constexpr uint64_t kPad = core::ExpertCache::kReadPast;
    TpDecodeCopiesState state_;
    cudaStream_t copy_st_[2] = {nullptr, nullptr};
    int dev_[2] = {0, 1};

public:
    TpDecodeCopies() = default;
    TpDecodeCopies(const TpDecodeCopies&) = delete;
    TpDecodeCopies& operator=(const TpDecodeCopies&) = delete;
    ~TpDecodeCopies() { destroy(); }

    void set_devices(int dev0, int dev1) {
        dev_[0] = dev0;
        dev_[1] = dev1;
    }

    void destroy() {
        for (int r = 0; r < 2; ++r) {
            if (!copy_st_[r] && !state_.data(r)) continue;
            const core::OnDevice on(dev_[r]);
            if (copy_st_[r]) {
                cudaStreamSynchronize(copy_st_[r]);
                cudaStreamDestroy(copy_st_[r]);
                copy_st_[r] = nullptr;
            }
            if (uint8_t* p = state_.data(r)) cudaFree(p);
        }
    }

    void enable(int n_moe, int n_expert, uint64_t blob_bytes, std::vector<uint8_t> is_sdsa_moe) {
        state_.enable(n_moe, n_expert, blob_bytes, kPad, std::move(is_sdsa_moe));
    }

    bool active() const { return state_.active(); }
    uint64_t size(int r = -1) const { return state_.size(r); }
    int64_t ready_experts(int r) const { return state_.ready_experts(r); }
    uint64_t epoch() const { return state_.epoch(); }
    bool held(int l) const { return state_.held(l); }
    uint64_t reserved() const { return state_.reserved(); }
    uint64_t ready() const { return state_.ready(); }
    void new_request() { state_.new_request(); }
    void rearm() { state_.rearm(); }

    // Effective owner/pointer for `place()` without mutating base tier `owner[]` or `slot[]`.
    int effective_owner(int l, int e, int base_owner, const uint8_t*& dc_ptr) const {
        dc_ptr = nullptr;
        if (base_owner != 2 || !state_.ready_layer(l)) return base_owner;
        int r = -1;
        const uint8_t* p = state_.get(l, e, r);
        if (!p) return base_owner;
        dc_ptr = p;
        return r;
    }

    template <class SettleFn, class ClosedFn, class FloorFn, class H2dFn, class LocateFn>
    bool advance(TpWorker& worker, SettleFn settle_fn, ClosedFn closed_fn, FloorFn floor_fn, H2dFn h2d_fn,
                 LocateFn locate_fn, uint64_t& newly_ready, std::string& err) {
        struct Ops {
            TpDecodeCopies& self;
            TpWorker& worker;
            SettleFn& settle_fn;
            ClosedFn& closed_fn;
            FloorFn& floor_fn;
            H2dFn& h2d_fn;
            LocateFn& locate_fn;

            void settle_tier() { settle_fn(); }
            bool tier_failed() const { return false; }
            uint64_t closed_wanted() const { return closed_fn(); }
            uint64_t free_floor() const { return floor_fn(); }
            double h2d_ms_per_blob(int r) const { return h2d_fn(r); }
            TpDecodePlan::Source locate(int l, int e) const { return locate_fn(l, e); }

            bool query_free_vram(uint64_t out[2]) const {
                bool ok[2] = {false, false};
                worker.run_pair(
                    [&] {
                        const core::OnDevice on(self.dev_[0]);
                        size_t f = 0, t = 0;
                        ok[0] = core::gpu_mem_info(&f, &t) == cudaSuccess;
                        if (!ok[0]) (void) cudaGetLastError();
                        out[0] = f;
                    },
                    [&] {
                        size_t f = 0, t = 0;
                        ok[1] = core::gpu_mem_info(&f, &t) == cudaSuccess;
                        if (!ok[1]) (void) cudaGetLastError();
                        out[1] = f;
                    });
                return ok[0] && ok[1];
            }

            bool ensure_streams(std::string& e) {
                bool ok[2] = {true, true};
                worker.run_pair(
                    [&] {
                        if (self.copy_st_[0]) return;
                        const core::OnDevice on(self.dev_[0]);
                        int lo = 0, hi = 0;
                        cudaDeviceGetStreamPriorityRange(&lo, &hi);
                        ok[0] = cudaStreamCreateWithPriority(&self.copy_st_[0], cudaStreamNonBlocking, lo) == cudaSuccess;
                    },
                    [&] {
                        if (self.copy_st_[1]) return;
                        int lo = 0, hi = 0;
                        cudaDeviceGetStreamPriorityRange(&lo, &hi);
                        ok[1] = cudaStreamCreateWithPriority(&self.copy_st_[1], cudaStreamNonBlocking, lo) == cudaSuccess;
                    });
                if (!ok[0] || !ok[1]) {
                    (void) cudaGetLastError();
                    e = "cannot create tensor-mode decode copy streams";
                    return false;
                }
                return true;
            }

            TpCopyAlloc alloc_buffers(const uint64_t bytes[2], uint8_t* out[2]) {
                cudaError_t ce[2] = {cudaSuccess, cudaSuccess};
                worker.run_pair(
                    [&] {
                        if (bytes[0] == 0) return;
                        const core::OnDevice on(self.dev_[0]);
                        ce[0] = cudaMalloc(&out[0], bytes[0]);
                    },
                    [&] {
                        if (bytes[1] == 0) return;
                        ce[1] = cudaMalloc(&out[1], bytes[1]);
                    });
                if (ce[0] == cudaSuccess && ce[1] == cudaSuccess) return TpCopyAlloc::Ok;
                const bool oom = (ce[0] == cudaSuccess || ce[0] == cudaErrorMemoryAllocation) &&
                                 (ce[1] == cudaSuccess || ce[1] == cudaErrorMemoryAllocation);
                worker.run_pair(
                    [&] {
                        const core::OnDevice on(self.dev_[0]);
                        if (ce[0] != cudaSuccess) (void) cudaGetLastError();
                        if (out[0]) { cudaFree(out[0]); out[0] = nullptr; }
                    },
                    [&] {
                        if (ce[1] != cudaSuccess) (void) cudaGetLastError();
                        if (out[1]) { cudaFree(out[1]); out[1] = nullptr; }
                    });
                return oom ? TpCopyAlloc::Oom : TpCopyAlloc::Error;
            }

            void log_started(size_t n0, size_t n1, uint64_t b0, uint64_t b1, uint64_t reserved) const {
                basalt::log::info("basalt mistral5",
                                  "tensor-mode decode copies: %zu + %zu experts, %.1f + %.1f MiB, layer mask 0x%llx",
                                  n0, n1, b0 / 1048576.0, b1 / 1048576.0, (unsigned long long) reserved);
            }

            TpCopyQuery query_copy_stream(int r) const {
                cudaError_t rc = cudaSuccess;
                if (r == 0) {
                    const core::OnDevice on(self.dev_[0]);
                    rc = cudaStreamQuery(self.copy_st_[0]);
                } else {
                    worker.run([&] { rc = cudaStreamQuery(self.copy_st_[1]); });
                }
                if (rc == cudaErrorNotReady) return TpCopyQuery::Pending;
                if (rc != cudaSuccess) (void) cudaGetLastError();
                return rc == cudaSuccess ? TpCopyQuery::Ready : TpCopyQuery::Error;
            }
        } ops{*this, worker, settle_fn, closed_fn, floor_fn, h2d_fn, locate_fn};
        return state_.advance(ops, newly_ready, err);
    }

    template <class H2dFn>
    struct SubmitOps {
        TpDecodeCopies& self;
        TpWorker& worker;
        H2dFn& h2d_fn;

        double h2d_ms_per_blob(int r) const { return h2d_fn(r); }
        bool copy_expert_async(int r, uint8_t* dst, const uint8_t* src, uint64_t bytes) const {
            return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, self.copy_st_[r]) == cudaSuccess;
        }
        bool zero_pad_async(int r, uint8_t* dst, uint64_t bytes) const {
            return cudaMemsetAsync(dst, 0, bytes, self.copy_st_[r]) == cudaSuccess;
        }
        template <class Fn>
        void run_pair(Fn&& fn) const {
            worker.run_pair([&] { const core::OnDevice on(self.dev_[0]); fn(0); },
                            [&] { fn(1); });
        }
    };

    template <class H2dFn>
    bool submit(TpWorker& worker, H2dFn h2d_fn, std::string& err) {
        SubmitOps<H2dFn> ops{*this, worker, h2d_fn};
        return state_.submit(ops, err);
    }

    bool release(TpWorker& worker, uint64_t& released_mask, std::string& err) {
        struct Ops {
            TpDecodeCopies& self;
            TpWorker& worker;

            bool sync_and_free(uint8_t* ptrs[2]) const {
                bool ok[2] = {true, true};
                worker.run_pair(
                    [&] {
                        const core::OnDevice on(self.dev_[0]);
                        ok[0] = cudaDeviceSynchronize() == cudaSuccess &&
                                (!ptrs[0] || cudaFree(ptrs[0]) == cudaSuccess);
                    },
                    [&] {
                        ok[1] = cudaDeviceSynchronize() == cudaSuccess &&
                                (!ptrs[1] || cudaFree(ptrs[1]) == cudaSuccess);
                    });
                if (!ok[0] || !ok[1]) (void) cudaGetLastError();
                return ok[0] && ok[1];
            }
        } ops{*this, worker};
        return state_.release(ops, released_mask, err);
    }
};

}  // namespace basalt::models::mistral5
