// src/models/qwen4exp/load/split.hpp - Flash-Next's gpu-mode split (model::SplitHooks, docs/architecture/multi-gpu.md): each card
// after the main one runs a block of later layers as a stage with its own dense weights, session and expert cache. The
// shared driver cuts the layers by the shares over the bytes stated here (or at --diag-gpu-cut) and writes each card's
// part of the start line; this states the bytes and takes the cut and the stages' devices.
#pragma once

#include "basalt/core/weights.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/loop/schedule.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "dense_i8.hpp"
#include "dense_stq.hpp"

#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::engine_local {

/// What the cut counts a stage holding past its layers before the sessions exist (layer_plan, and the dry run): verify
/// windows on a later card, the drafter (MTP or DFlash 2) and its copy of the head on the first, the head on the last,
/// and a later card's share of chain B's pair.
inline constexpr int64_t kSplitWindowMib = 96, kSplitDrafterMib = 1000, kSplitHeadMib = 600, kSplitPairLaterMib = 160;

/// Add the session costs to the weights for the cut. The dry run subtracts these same costs to recover weights.
model::SplitKv add_split_sessions(model::SplitSpec& spec, const model::GpuCards& cards, const core::ModelGeometry& g,
                                  int64_t k, int64_t want, int64_t floor);

class LayerSplit final : public basalt::model::SplitHooks {
public:
    /// The dense weights are the same for every KV format and context in one dry run.
    struct DenseBytes {
        std::vector<uint64_t> layer;
        uint64_t shared = 0, first = 0;
        bool read(const basalt::core::PackFiles& pack, const std::vector<std::string>& shards, int64_t layers,
                  const DenseI8& i8, const DenseStq* stq, const std::set<std::string>* skip);
    };
    /// What the bytes are counted over, once the geometry is known.
    struct Open {
        const basalt::core::PackFiles* pack = nullptr;
        const std::vector<std::string>* native_shards = nullptr;
        const std::set<std::string>* skip = nullptr;    ///< tensors no card loads
        const basalt::core::ModelGeometry* g = nullptr;
        const DenseI8* dense_i8 = nullptr;              ///< the int8 projections by layer
        const DenseStq* dense_stq = nullptr;            ///< the dense STQ-Trellis projections by layer
        int64_t k = 0, max_context = 0, kv_floor = 0;
        std::function<uint64_t(size_t card)> room;      ///< per card: its free memory past its reserves
        std::vector<int64_t>* split_at = nullptr;       ///< out: each later stage's first layer
        std::vector<int>* split_devs = nullptr;         ///< out: each later stage's device
        /// --loop-adapter's configuration (null: none): its core's extra passes are priced on the core's layers, and a
        /// cut inside the core is refused
        const basalt::model::loop::Config* loop = nullptr;
    };
    /// Set before split_open.
    void set_open(const Open& in) { in_ = in; }
    /// Each card's part beside its layers, once its expert cache is filled.
    std::function<std::string(size_t card)> part;
    /// The bytes the cut divides (split_spec), for the dry run.
    model::SplitSpec bytes(const model::GpuCards& c, model::SplitKv& kv, const DenseBytes& dense) const;

protected:
    model::SplitSpec split_spec(const model::GpuCards& c) const override {
        model::SplitKv kv;
        DenseBytes dense;
        if (!dense.read(*in_.pack, *in_.native_shards, in_.g->n_layers, *in_.dense_i8, in_.dense_stq, in_.skip)) return {};
        return bytes(c, kv, dense);
    }
    bool split_place(const basalt::model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override { return part ? part(card) : std::string(); }

private:
    Open in_;
};

}  // namespace basalt::models::qwen4exp::engine_local
