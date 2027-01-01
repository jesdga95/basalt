// include/basalt/core/ready_experts.hpp - RAM copies of the experts the CPU computes most, as bit planes
// (kernels/cpu/iq_planes.hpp), which it computes faster than the pack's i-quant blocks.  The pack's blob stays where it
// is, for the cards.  The pool writes a copy while it computes the expert from the blob, so a copy takes no thread, no
// extra read and no wait of its own; it is ready once that batch has joined.
#pragma once

#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::core {

class ReadyExperts {
public:
    /// The same number of copies in each layer, at most a quarter of its experts, in three quarters of `room` bytes of
    /// RAM.  Null when no layer takes planes or not one expert a layer fits.  The pages are taken here, on `pool`.
    static std::unique_ptr<ReadyExperts> create(const std::vector<kernels::cpu::NativeFmt>& fmt, int n_expert, uint64_t room,
                                                kernels::cpu::ExpertPool& pool);
    ~ReadyExperts();
    ReadyExperts(const ReadyExperts&) = delete;
    ReadyExperts& operator=(const ReadyExperts&) = delete;

    /// A new batch of `layer` is being put together and none is running.  Until the next call no copy the batch uses is
    /// given to another expert.
    void begin(int layer) { ++layers_[(size_t) layer].batch; }
    /// The batch computes expert `e` of `layer`: points the job at its copy, or at a place to write one when the expert has
    /// been used more than the layer's least used copy.
    void use(int layer, int e, kernels::cpu::ExpertJobMulti& job);

    int per_layer() const { return per_layer_; }
    uint64_t bytes() const { return size_; }
    int64_t uses() const { return uses_; }
    int64_t hits() const { return hits_; }
    int64_t fills() const { return fills_; }

private:
    ReadyExperts() = default;
    struct Layer {
        size_t offset = 0, bytes = 0;   ///< the layer's places inside mem_, bytes per place (0: no planes)
        uint64_t batch = 0;
        double tick = 0;
        int used = 0;
        std::vector<int32_t> owner;     ///< place -> expert
        std::vector<uint64_t> held;     ///< place -> the last batch that used it
    };
    uint8_t* mem_ = nullptr;
    void* mapping_ = nullptr;
    uint64_t mapping_bytes_ = 0, size_ = 0;
    int per_layer_ = 0, n_expert_ = 0;
    std::vector<Layer> layers_;
    std::vector<int32_t> place_;        ///< (layer, expert) -> place, -1 without a copy
    std::vector<double> heat_;          ///< (layer, expert) -> log2 of the decayed uses + tick / half-life
    int64_t uses_ = 0, hits_ = 0, fills_ = 0;
};

}  // namespace basalt::core
