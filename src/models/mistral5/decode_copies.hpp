// src/models/mistral5/decode_copies.hpp - whole layers borrowed from RAM for sustained decode.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/decode_copies_state.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::models::mistral5 {

// The tier keeps its original homes. Freeze promotions in the selected layers while the
// transfers use their RAM addresses. Publish a whole layer only after its last copy lands.
class DecodeCopies {
    static constexpr uint64_t kPad = core::ExpertCache::kReadPast;
    DecodeCopiesState state_;
    cudaStream_t copy_ = nullptr;

    struct AdvanceOps {
        core::ExpertTier& tier;
        cudaStream_t& copy;

        void settle_tier() { tier.settle(); }
        bool tier_failed() const { return tier.tier_failed(); }
        uint64_t closed_wanted() const { return tier.closed_wanted(0); }
        uint64_t free_floor() const { return tier.free_floor(); }
        bool query_free_vram(uint64_t& free_out) const {
            size_t free = 0, total = 0;
            if (core::gpu_mem_info(&free, &total) != cudaSuccess) return false;
            free_out = (uint64_t) free;
            return true;
        }
        DecodePlan::Source locate(int layer, int expert) const {
            const auto s = tier.locate(layer, expert);
            return DecodePlan::Source{s.dev != nullptr, s.dev ? nullptr : tier.pinned_blob(layer, expert)};
        }
        bool ensure_stream(std::string& err) {
            if (!copy && cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess) {
                err = "cannot create the decode copy stream";
                return false;
            }
            return true;
        }
        CopyAlloc alloc_buffer(uint64_t bytes, uint8_t*& out) {
            const cudaError_t rc = cudaMalloc(&out, bytes);
            if (rc == cudaErrorMemoryAllocation) {
                (void) cudaGetLastError();
                out = nullptr;
                return CopyAlloc::Oom;
            }
            if (rc != cudaSuccess) {
                out = nullptr;
                return CopyAlloc::Error;
            }
            return CopyAlloc::Ok;
        }
        void log_started(size_t experts, uint64_t bytes, uint32_t reserved) const {
            basalt::log::info("basalt mistral5", "decode copies: %zu experts, %.1f MiB, layer mask 0x%x",
                              experts, bytes / 1048576.0, reserved);
        }
        CopyQuery query_copy_stream() const {
            const auto rc = cudaStreamQuery(copy);
            if (rc == cudaErrorNotReady) return CopyQuery::Pending;
            return rc == cudaSuccess ? CopyQuery::Ready : CopyQuery::Error;
        }
    };

    struct SubmitOps {
        cudaStream_t copy;

        bool copy_expert_async(uint8_t* dst, const uint8_t* src, uint64_t bytes) const {
            return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, copy) == cudaSuccess;
        }
        bool zero_pad_async(uint8_t* dst, uint64_t bytes) const {
            return cudaMemsetAsync(dst, 0, bytes, copy) == cudaSuccess;
        }
    };

    struct ReleaseOps {
        cudaStream_t stream;
        cudaStream_t copy;

        bool sync_and_free(uint8_t* data) const {
            return cudaStreamSynchronize(stream) == cudaSuccess && cudaStreamSynchronize(copy) == cudaSuccess &&
                   cudaFree(data) == cudaSuccess;
        }
    };

public:
    DecodeCopies() = default;
    DecodeCopies(const DecodeCopies&) = delete;
    DecodeCopies& operator=(const DecodeCopies&) = delete;
    ~DecodeCopies() {
        if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
        if (uint8_t* data = state_.data()) cudaFree(data);
    }

    void enable(uint64_t bytes) { state_.enable(bytes, kPad); }
    bool active() const { return state_.active(); }
    uint64_t size() const { return state_.size(); }
    uint64_t epoch() const { return state_.epoch(); }
    void new_request() { state_.new_request(); }
    void rearm() { state_.rearm(); }
    bool held(int l) const { return state_.held(l); }
    uint32_t ready() const { return state_.ready(); }
    const uint8_t* get(int l, int e) const { return state_.get(l, e); }

    bool advance(core::ExpertTier& tier, std::string& err) {
        AdvanceOps ops{tier, copy_};
        return state_.advance(ops, err);
    }

    // Submit behind the target launch. Stop at each layer so another draft can consume it.
    bool submit(std::string& err) {
        SubmitOps ops{copy_};
        return state_.submit(ops, err);
    }

    bool release(cudaStream_t stream, std::string& err) {
        ReleaseOps ops{stream, copy_};
        return state_.release(ops, err);
    }
};

}  // namespace basalt::models::mistral5
