// src/models/mistral5/decode_copies.hpp - whole layers borrowed from RAM for sustained decode.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/residency.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {

// The tier keeps its original homes. Freeze promotions in the selected layers while the
// transfers use their RAM addresses. Publish a whole layer only after its last copy lands.
class DecodeCopies {
    static constexpr uint64_t kGuard = 512ull << 20;   // graph capture and eager KV growth above the tier floor
    static constexpr uint64_t kPad = core::ExpertCache::kReadPast;
    DecodePlan plan_;
    std::vector<const uint8_t*> table_;
    cudaStream_t copy_ = nullptr;
    uint8_t* data_ = nullptr;
    uint64_t bytes_ = 0;
    size_t sent_ = 0;
    bool pending_ = false;

    bool start(core::ExpertTier& tier, std::string& err) {
        tier.settle();
        if (tier.tier_failed() || tier.closed_wanted(0)) return true;
        size_t free = 0, total = 0;
        if (core::gpu_mem_info(&free, &total) != cudaSuccess) {
            err = "cannot query memory for decode copies";
            return false;
        }
        if (free <= tier.free_floor() + kGuard) return true;
        const uint64_t room = free - tier.free_floor() - kGuard;
        DecodePlan next;
        next.build(bytes_, kPad, room, [&](int layer, int expert) {
            const auto s = tier.locate(layer, expert);
            return DecodePlan::Source{s.dev != nullptr, s.dev ? nullptr : tier.pinned_blob(layer, expert)};
        });
        if (!next.size) return true;
        if (!copy_ && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cannot create the decode copy stream";
            return false;
        }
        const cudaError_t rc = cudaMalloc(&data_, next.size);
        if (rc == cudaErrorMemoryAllocation) {
            (void) cudaGetLastError();
            return true;
        }
        if (rc != cudaSuccess) {
            err = "cannot allocate decode copies";
            return false;
        }
        table_.assign(DecodePlan::kExperts * (DecodePlan::kDraft + 1), nullptr);
        plan_ = std::move(next);
        basalt::log::info("basalt mistral5", "decode copies: %zu experts, %.1f MiB, layer mask 0x%x",
                          plan_.copies.size(), plan_.size / 1048576.0, plan_.reserved);
        return true;
    }

public:
    DecodeCopies() = default;
    DecodeCopies(const DecodeCopies&) = delete;
    DecodeCopies& operator=(const DecodeCopies&) = delete;
    ~DecodeCopies() {
        if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
        if (data_) cudaFree(data_);
    }

    void enable(uint64_t bytes) { bytes_ = bytes; }
    bool active() const { return data_ != nullptr; }
    uint64_t size() const { return plan_.size; }
    void new_request() { if (!active()) plan_.age = 0; }
    bool held(int l) const { return DecodePlan::has(plan_.reserved, l); }
    uint32_t ready() const { return plan_.ready; }
    const uint8_t* get(int l, int e) const {
        return DecodePlan::has(ready(), l) ? table_[l * DecodePlan::kExperts + e] : nullptr;
    }

    bool advance(core::ExpertTier& tier, std::string& err) {
        if (!bytes_ || pending_) return true;
        if (!active() && plan_.due() && !start(tier, err)) return false;
        if (plan_.reserved == plan_.ready) return true;
        if (sent_) {
            const auto rc = cudaStreamQuery(copy_);
            if (rc == cudaErrorNotReady) return true;
            if (rc != cudaSuccess) { err = "decode copy stream failed"; return false; }
            plan_.publish(sent_);
        }
        pending_ = sent_ < plan_.copies.size();
        return true;
    }

    // Submit behind the target launch. Stop at each layer so another draft can consume it.
    bool submit(std::string& err) {
        if (!pending_) return true;
        pending_ = false;
        constexpr int kBatch = 48;
        for (int i = 0; i < kBatch; ++i) {
            const auto& c = plan_.copies[sent_++];
            uint8_t* dst = data_ + c.offset;
            if (cudaMemcpyAsync(dst, c.src, bytes_, cudaMemcpyHostToDevice, copy_) != cudaSuccess) {
                err = "cannot stage a decode expert";
                return false;
            }
            table_[c.layer * DecodePlan::kExperts + c.expert] = dst;
            if (plan_.end_layer(sent_)) {
                if (cudaMemsetAsync(dst + bytes_, 0, kPad, copy_) != cudaSuccess) {
                    err = "cannot pad decode copies";
                    return false;
                }
                break;
            }
        }
        return true;
    }

    bool release(cudaStream_t stream, std::string& err) {
        if (data_) {
            if (cudaStreamSynchronize(stream) != cudaSuccess || cudaStreamSynchronize(copy_) != cudaSuccess ||
                cudaFree(data_) != cudaSuccess) {
                err = "cannot release decode copies";
                return false;
            }
            data_ = nullptr;
        }
        plan_ = {};
        sent_ = 0;
        pending_ = false;
        return true;
    }
};

}  // namespace basalt::models::mistral5
