// src/models/mistral5/routed_copies.hpp - temporary copies for the busiest routed layers.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/residency.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

// Only the single-slot automatic tier uses this. A layer's ordinary slots stay in place while
// its missing experts transfer from RAM. Publish each selection between windows. The table
// used by captured graphs never moves. A prompt or KV growth can reclaim the whole allocation.
class RoutedCopies {
    static constexpr int kOrder[] = {1, 2, 4, 0, 3, 5};
    static_assert(kOrder[0] == 1 && kOrder[1] == 2);
    static constexpr uint32_t kThree = (1u << 1) | (1u << 2) | (1u << 4);
    static constexpr uint32_t kFirst = kThree | 1u;
    static constexpr int kExperts = DecodePlan::kExperts;
    static constexpr int kDelay = DecodePlan::kDelay, kBatch = 48, kQuotaUnit = 8;
    static constexpr uint64_t kGuard = 512ull << 20, kPad = core::ExpertCache::kReadPast;
    using Copy = DecodePlan::Copy;
    std::vector<Copy> copies_;
    std::array<std::array<const uint8_t*, kExperts>, 6> table_{};
    std::array<std::array<uint16_t, kExperts>, 6> misses_{};
    // At most one layer has a completed prefix and more transfers to come.
    int partial_ = -1;
    std::bitset<kExperts> prefix_{};
    std::array<std::bitset<kExperts>, 2> selected_{};
    cudaStream_t copy_ = nullptr;
    uint8_t* data_ = nullptr;
    // Keep complete opening layers separate so the prompt can trim or return either.
    // Offsets still refer to the same logical byte sequence as the contiguous fallback.
    std::array<uint8_t*, 2> lead_{};
    std::array<uint64_t, 2> end_{};

    bool release_lead(PromptLayers* keep, std::string& err) {
        for (int i = 0; i != 2; ++i) {
            const int l = i + 1;
            if (!lead_[i]) continue;
            if (keep && (ready_ & (1u << l))) {
                keep->bank[i].data = lead_[i];
                keep->bank[i].table = table_[l];
            } else if (cudaFree(lead_[i]) != cudaSuccess) {
                err = "cannot release a routed layer";
                return false;
            }
            lead_[i] = nullptr;
        }
        end_ = {};
        return true;
    }

    uint64_t bytes_ = 0;
    uint64_t allocated_ = 0;
    uint32_t reserved_ = 0, ready_ = 0;
    int age_ = 0;
    size_t sent_ = 0;
    bool pending_ = false;

    bool start(core::ExpertTier& tier, std::string& err, bool opening = false) {
        tier.settle();
        size_t free = 0, total = 0;
        if (core::gpu_mem_info(&free, &total) != cudaSuccess) {
            err = "cannot query memory for routed copies";
            return false;
        }
        const uint64_t floor = tier.free_floor() + kGuard;
        if (free <= floor) return true;
        uint64_t used = 0;
        // One or both opening layers may already belong to this plan.
        // Their bytes are already absent from free, and each has its own pad.
        uint32_t layers = ready_;
        copies_.clear();
        selected_ = {};
        size_t first_count = 0, quota = 0;
        uint64_t first_bytes = 0;
        std::array<uint64_t, 2> prefix{};
        for (int l : kOrder) {
            if (opening && l != 1 && l != 2) break;
            if ((ready_ >> l) & 1u) continue;
            if (l == 3) {
                // Share spare capacity after the four full layers. A small final
                // transfer lets each layer use space below a full batch.
                const uint64_t room = free - floor - used;
                if (layers != kFirst || room <= 2 * kPad) break;
                quota = std::min<uint64_t>(kExperts, (room - 2 * kPad) / (2 * bytes_));
                quota -= quota % kQuotaUnit;
                if (quota < 32) break;
                first_count = copies_.size();
                first_bytes = used;
            }
            const size_t begin = copies_.size();
            bool eligible = true;
            for (int e = 0; e < kExperts; ++e) {
                const auto loc = tier.locate(l, e);
                if (loc.dev) continue;
                if (!loc.pinned) { eligible = false; break; }
                if (copies_.size() == begin) {
                    cudaPointerAttributes attr{};
                    if (cudaPointerGetAttributes(&attr, loc.pinned) != cudaSuccess) {
                        err = "cannot inspect the routed copy source";
                        return false;
                    }
                    if (attr.type != cudaMemoryTypeHost) { eligible = false; break; }
                }
                copies_.push_back({l, e, loc.pinned, used + (copies_.size() - begin) * bytes_});
            }
            if (eligible) {
                // Every copy has the same size. Fill the most frequently
                // missed experts first, including in fully covered layers.
                const auto& heat = misses_[l];
                const size_t n = quota ? std::min(quota, copies_.size() - begin) : copies_.size() - begin;
                std::partial_sort(copies_.begin() + begin, copies_.begin() + begin + n, copies_.end(),
                                  [&](const Copy& a, const Copy& b) {
                    const auto x = heat[a.expert], y = heat[b.expert];
                    return x == y ? a.expert < b.expert : x > y;
                });
                copies_.resize(begin + n);
                for (size_t i = 0; i < n; ++i) {
                    auto& c = copies_[begin + i];
                    c.offset = used + i * bytes_;
                    if (quota) selected_[l == 5].set(c.expert);
                }
            }
            const uint64_t size = (copies_.size() - begin) * bytes_ + kPad;
            if (!eligible || copies_.size() == begin || size > free - floor - used) {
                copies_.resize(begin);
                continue;
            }
            layers |= 1u << l;
            used += size;
            if (l == 1 || l == 2) prefix[l - 1] = used;
        }
        if (!used || (opening && layers != ((1u << 1) | (1u << 2)))) return true;
        if (!copy_ && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
            err = "cannot create the routed copy stream";
            return false;
        }
        cudaError_t rc = cudaErrorMemoryAllocation;
        // At long context only the first three layers in kOrder may fit.
        // The third allocation still has a nonempty tail. Keep the two
        // leading banks independently reclaimable without marking layer 0 ready.
        if (opening || ((layers & kThree) == kThree && (prefix[0] || prefix[1]))) {
            // If the prompt trimmed a layer, only rebuild that one. On an
            // allocation failure leave every returned bank undisturbed.
            prefix[1] = std::max(prefix[1], prefix[0]);
            std::array<uint8_t*, 2> fresh{};
            rc = cudaSuccess;
            if (prefix[0]) rc = cudaMalloc(&fresh[0], prefix[0]);
            if (rc == cudaSuccess && prefix[1] > prefix[0])
                rc = cudaMalloc(&fresh[1], prefix[1] - prefix[0]);
            if (!opening && rc == cudaSuccess) rc = cudaMalloc(&data_, used - prefix[1]);
            if (rc == cudaSuccess) {
                for (int i = 0; i != 2; ++i)
                    if (fresh[i]) lead_[i] = fresh[i];
                end_ = prefix;
            } else {
                if (rc == cudaErrorMemoryAllocation) cudaGetLastError();
                for (auto* p : fresh)
                    if (p && cudaFree(p) != cudaSuccess) {
                        err = "cannot release a new routed layer";
                        return false;
                    }
            }
        }
        if (opening && rc == cudaErrorMemoryAllocation) return true;
        if (rc == cudaErrorMemoryAllocation) rc = cudaMalloc(&data_, used);
        if (rc == cudaErrorMemoryAllocation && used > first_bytes && first_count) {
            // A contiguous allocation for the smaller plan may still fit.
            cudaGetLastError();
            selected_ = {};
            copies_.resize(first_count);
            used = first_bytes;
            layers = kFirst;
            rc = cudaMalloc(&data_, used);
        }
        if (rc == cudaErrorMemoryAllocation) {
            cudaGetLastError();
            data_ = nullptr;
            return true;
        }
        if (rc != cudaSuccess) {
            err = "cannot allocate routed copies";
            return false;
        }
        allocated_ += used;
        reserved_ = layers;
        basalt::log::info("basalt mistral5", "routed copies: %zu experts, %.1f MiB, layer mask 0x%x",
                          copies_.size(), used / 1048576.0, layers);
        return true;
    }

public:
    ~RoutedCopies() {
        if (copy_) { cudaStreamSynchronize(copy_); cudaStreamDestroy(copy_); }
        if (data_) cudaFree(data_);
        for (auto* p : lead_) if (p) cudaFree(p);
    }

    void enable(uint64_t bytes) { bytes_ = bytes; }
    uint64_t allocated() const { return allocated_; }
    // Before admitting the first request, cover only the two layers that a
    // small text prompt may also use. Keep the selective layers dependent on
    // actual requests. The subsequent plan starts at offset zero of data_.
    bool prime(core::ExpertTier& tier, std::string& err) {
        if (!bytes_ || reserved_ || data_) return true;
        if (!start(tier, err, true)) return false;
        if (!reserved_) return true;
        while (sent_ < copies_.size()) {
            pending_ = true;
            if (!submit(err)) return false;
        }
        if (cudaStreamSynchronize(copy_) != cudaSuccess) {
            err = "cannot finish the opening routed copies";
            return false;
        }
        ready_ = reserved_;
        copies_.clear();
        sent_ = 0;
        end_ = {};
        return true;
    }

    // A saved copy is keyed by layer and expert. All readers have drained.
    // The tier may have grown, lent space or promoted weights. Reject the
    // whole bank unless its missing set is still an exact match.
    int take_back(core::ExpertTier& tier, PromptLayers& held) {
        if (!bytes_ || reserved_ || data_ || pending_ || lead_[0] || lead_[1]) return 0;
        int reused = 0;
        for (int i = 0; i < 2; ++i) {
            auto& bank = held.bank[i];
            if (!bank.data) continue;
            int count = 0;
            const int l = i + 1;
            for (int e = 0; e < kExperts; ++e) {
                const auto loc = tier.locate(l, e);
                const bool expected = !loc.dev;
                if (expected != (bank.table[e] != nullptr) || (expected && !loc.pinned)) {
                    count = 0;
                    break;
                }
                count += expected;
            }
            if (!count) continue;
            lead_[i] = bank.data;
            allocated_ += count * bytes_ + kPad;
            bank.data = nullptr;
            table_[l] = bank.table;
            reserved_ |= 1u << l;
            ready_ |= 1u << l;
            reused += count;
        }
        return reused;
    }

    // Do not let separate short requests trigger a new allocation. In-flight and
    // fully published copies stay available to the next request.
    void new_request() { if (age_ < kDelay) age_ = 0; }
    void retry() { if (!data_ && age_ == kDelay) age_ = 0; }
    static bool selective(int l) { return l == 3 || l == 5; }
    const auto& selected() const { return selected_; }
    int partial() const { return partial_; }
    const auto& prefix() const { return prefix_; }
    void note_miss(int l, int e) {
        auto& count = misses_[l][e];
        if (count < UINT16_MAX) ++count;
    }
    bool held(int l) const {
        return DecodePlan::has(reserved_, l) && (!selective(l) || !((ready_ >> l) & 1u));
    }
    bool complete() const { return priority_ready() && ready_ == reserved_; }
    bool priority_ready() const { return (ready_ & kFirst) == kFirst; }
    // Only advance an existing four-layer plan. Never initiate allocation on a prompt.
    bool filling_priority() const { return (reserved_ & kFirst) == kFirst && !priority_ready(); }
    uint32_t ready() const { return ready_; }
    const uint8_t* get(int l, int e) const {
        if (l == partial_ && prefix_[e]) return table_[l][e];
        return l < (int) table_.size() && ((ready_ >> l) & 1u) ? table_[l][e] : nullptr;
    }

    bool advance(core::ExpertTier& tier, std::string& err) {
        if (!bytes_ || pending_) return true;
        if (age_ < kDelay && ++age_ == kDelay && !start(tier, err)) return false;
        if (reserved_ == ready_) return true;
        if (sent_) {
            const cudaError_t rc = cudaStreamQuery(copy_);
            if (rc == cudaErrorNotReady) return true;
            if (rc != cudaSuccess) { err = "routed copy stream failed"; return false; }
            const int prev = copies_[sent_ - 1].layer;
            if (sent_ == copies_.size() || copies_[sent_].layer != prev) {
                ready_ |= 1u << prev;
                partial_ = -1;
                prefix_.reset();
            } else {
                // The last reads may extend beyond a blob. Leave at least
                // kPad completed bytes before the next copy's destination.
                const size_t gap = (kPad + bytes_ - 1) / bytes_;
                if (sent_ > gap) {
                    for (size_t j = sent_ - gap; j && copies_[j - 1].layer == prev; --j) {
                        partial_ = prev;
                        prefix_.set(copies_[j - 1].expert);
                    }
                }
            }
        }
        // Keep the reserved layers held, but let the draft and next target stage their inputs first.
        pending_ = sent_ < copies_.size();
        return true;
    }

    // The target graph is queued. Only completed transfers become visible, at the next advance.
    bool submit(std::string& err) {
        if (!pending_) return true;
        pending_ = false;
        const int l = copies_[sent_].layer;
        for (int i = 0; i < kBatch && sent_ < copies_.size() && copies_[sent_].layer == l; ++i) {
            const Copy& c = copies_[sent_];
            uint8_t* dst = c.offset < end_[0] ? lead_[0] + c.offset :
                           c.offset < end_[1] ? lead_[1] + (c.offset - end_[0]) : data_ + (c.offset - end_[1]);
            if (cudaMemcpyAsync(dst, c.src, bytes_, cudaMemcpyHostToDevice, copy_) != cudaSuccess) {
                err = "cannot stage routed expert";
                return false;
            }
            if ((sent_ + 1 == copies_.size() || copies_[sent_ + 1].layer != l) &&
                cudaMemsetAsync(dst + bytes_, 0, kPad, copy_) != cudaSuccess) {
                err = "cannot pad routed copies";
                return false;
            }
            table_[l][c.expert] = dst;
            ++sent_;
        }
        return true;
    }

    // The model stream has drained. Finish any pending transfers before the tier may swap its RAM slots.
    bool release(std::string& err, PromptLayers* keep = nullptr) {
        if (data_ || lead_[0] || lead_[1]) {
            if ((copy_ && cudaStreamSynchronize(copy_) != cudaSuccess) || (data_ && cudaFree(data_) != cudaSuccess)) {
                err = "cannot release routed copies";
                return false;
            }
            data_ = nullptr;
            if (!release_lead(keep, err)) return false;
            table_ = {};
        }
        selected_ = {};
        for (auto& layer : misses_) for (auto& count : layer) count >>= 1;
        allocated_ = 0;
        reserved_ = ready_ = 0;
        partial_ = -1;
        prefix_.reset();
        sent_ = 0;
        pending_ = false;
        age_ = 0;
        return true;
    }
};

}  // namespace basalt::models::mistral5
