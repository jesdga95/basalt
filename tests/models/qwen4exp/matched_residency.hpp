#pragma once

#include "matched_moe.hpp"

#include <algorithm>
#include <atomic>
#include <memory>
#include <thread>
#include "basalt/log.hpp"

namespace basalt::models::qwen4exp::matched {

// Keep the histogram separate from the immutable decode placement. An
// append to a live prefix keeps its existing placement until reset.
template<class Device>
class Residency {
    using Batch = typename Device::Resident;
    std::array<std::array<unsigned, 256>, 40> counts{};
    decltype(counts) previous{};
    bool cached = false;
    bool active = false;
    std::array<std::unique_ptr<Batch>, 40> batches;
    std::atomic<size_t> ready{0};
    std::jthread loader;

public:
    size_t calls() const {
        size_t total = 0;
        const auto n = ready.load(std::memory_order_acquire);
        for (size_t i = 0; i < n; ++i)
            if (batches[i]) total += batches[i]->calls;
        return total;
    }

    void reset() {
        loader = {};
        // Only complete placements survive reset. Keep these weights private
        // until the next prompt has independently selected the same experts.
        if (active) {
            cached = ready.exchange(0) == batches.size();
            if (cached) previous = counts;
            for (auto& b : batches) {
                if (!cached) b.reset();
                else if (b) b->calls = 0;
            }
            active = false;
        }
        counts = {};
    }

    void observe(size_t layer, const MatchedMoe::Route& route) {
        if (active) return;
        // Multiple positions in the same prompt chunk can share an expert.
        for (int id : route.ids)
            std::atomic_ref(counts[layer][id]).fetch_add(1, std::memory_order_relaxed);
    }

    template<class Layers>
    void start(Device& gpu, const Layers& layers) {
        if (active || !gpu.residency_enabled()) return;
        active = true;
        if (cached) {
            cached = false;
            try {
                if (counts == previous && gpu.available() >= (2ull << 30)) {
                    ready.store(batches.size(), std::memory_order_release);
                    return;
                }
            } catch (const std::exception& error) {
                log::warn("basalt experts", "CPU fallback during reuse: %s", error.what());
                for (auto& b : batches) b.reset();
                return;
            }
            for (auto& b : batches) b.reset();
        }
        loader = std::jthread([this, &gpu, &layers](std::stop_token stop) {
            for (size_t i = 0; i < layers.size() && !stop.stop_requested(); ++i) {
                const auto& freq = counts[i];
                std::array<unsigned, 256> candidates;
                size_t n = 0;
                for (unsigned j = 0; j < freq.size(); ++j)
                    if (freq[j]) candidates[n++] = j;
                auto ids = std::span(candidates).first(std::min(n, size_t(Device::resident_limit)));
                std::partial_sort(candidates.begin(), candidates.begin() + ids.size(), candidates.begin() + n,
                                  [&](unsigned a, unsigned b) {
                    return freq[a] == freq[b] ? a < b : freq[a] > freq[b];
                });
                const auto& expert = layers[i].experts.routed();
                if (ids.empty() || !Batch::supported(expert)) continue;
                try {
                    if (gpu.available() < (2ull << 30) + Batch::capacity(expert, ids.size())) return;
                    batches[i] = std::make_unique<Batch>(gpu, expert, ids, stop);
                } catch (const std::exception& error) {
                    log::warn("basalt experts", "CPU fallback from layer %zu: %s", i, error.what());
                    // Pressure can change between the budget query and allocation.
                    // Never publish a partially transferred layer.
                    return;
                }
                if (stop.stop_requested()) return;
                ready.store(i + 1, std::memory_order_release);
            }
        });
    }

    MatchedMoe::Batch* get(size_t layer) const {
        return layer < ready.load(std::memory_order_acquire) ? batches[layer].get() : nullptr;
    }
};

}  // namespace basalt::models::qwen4exp::matched
