// src/models/ernie55/model.hpp - loaded ERNIE-5.5-Flash model: dense weights on the card that runs their layers,
// BF16 embeddings in RAM, Q8_0 (or BF16) output head, and shared multi-GPU/RAM MXFP4 ExpertTier. gpu-mode split
// (model/split_hooks.hpp) divides the layers between two cards: card 0 runs the first layers, card 1 the rest with
// the output head and the drafter (cards(), card_of(), head_card()).
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/platform/mapped_file.hpp"
#include "models/ernie55/context_policy.hpp"
#include "models/ernie55/dspark.hpp"
#include "models/ernie55/pack.hpp"

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {
class ExpertPool;
}

namespace basalt::models::ernie55 {

/// The drafter's hot experts a stage caches on its card (--draft-experts auto) for `avail`, the card's memory once its
/// sessions' startup caches and a GiB for the drafter's dense weights and scratch are counted: a 96 GB card caches 96, a
/// 32 GB one 32, a 16 GB one none (there the main model's expert tier wants every byte).
inline int dspark_auto_cache(uint64_t avail) {
    return avail >= (72ull << 30) ? 96 : avail >= (48ull << 30) ? 64 : avail >= (20ull << 30) ? 32 : 0;
}

struct DevTensor {
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
    int device = 0;   ///< the CUDA device it was allocated on (gpu-mode split: the card of its layer)
};

constexpr int kMaxSecondCards = 5;
constexpr int64_t kDefaultContext = 8192;
constexpr uint64_t kExpertLendSegment = 128ull << 20;
constexpr uint64_t kEmbdMapAlign = 64ull << 10;   ///< a file view's offset alignment (a page on every system)

/// The device bytes `name` takes as it loads (the tensor loop's own roundings: the Q8_0 head, the BF16 routers).
uint64_t tensor_dev_bytes(const std::string& name, const TensorRef& t);

class ErnieModel final : public model::LoadedModel, public model::SplitHooks {
public:
    ErnieModel();
    ~ErnieModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }
    model::PeerHooks* peer() const override;
    /// What each card holds of a split, for the start line (model/multi_gpu.hpp gpu_parts_line).
    std::string gpu_report(int card) const override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int layer, const char* suffix) const {
        return tensor("blk." + std::to_string(layer) + "." + suffix);
    }

    /// Reads one BF16 embedding row from host memory into `out` (n_embd floats).
    bool embedding_row(int32_t token, float* out) const;

    /// The cards the run splits its layers over: 1, or 2 with gpu-mode split.
    int cards() const { return cut_ > 0 ? 2 : 1; }
    /// The layer card 1's part starts at (0: no split).
    int cut() const { return cut_; }
    /// The card that runs layer `l` and owns its caches (0 with one card).
    int card_of(int layer) const { return cards() > 1 && layer >= cut_ ? 1 : 0; }
    /// The card that runs the output head, the logits, the sampling and the drafter: the second one with a split.
    int head_card() const { return cards() - 1; }
    /// The CUDA device card `card` runs on (the main device with one card, and with --diag-gpu-same for both).
    int card_device(int card) const { return card == 0 || second_ < 0 ? device_ : second_; }

    /// ExpertTier descriptor for the 42 MXFP4 MoE layers (latent dim 2048, ff 2048, SiTU-GLU 4/25). With a layer
    /// split, card `card`'s own part of them: its MoE layers, whose first global layer tier_lo() names.
    core::ExpertTierSpec tier_spec(int card = 0) const;
    /// The dry run of a start (memory_plan.hpp).
    static void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);
    /// The global layer index card `card`'s tier layer 0 covers (g.n_dense with one card).
    int tier_lo(int card = 0) const { return card > 0 && cards() > 1 ? cut_ : pack_.geo.n_dense; }
    /// The MoE layer count of card `card`'s tier (every MoE layer with one card).
    int tier_n(int card = 0) const {
        const Geometry& g = pack_.geo;
        if (cards() == 1 || card == 0) return cards() == 1 ? g.n_layers - g.n_dense : cut_ - g.n_dense;
        return g.n_layers - cut_;
    }
    size_t expert_stride() const;
    bool has_stq_layers() const;
    bool all_stq_layers() const;
    bool has_stq_pair1() const;
    bool all_stq_pair1() const;
    core::LoadPlan* planning() const { return planning_; }

    struct SharedTier {
        std::shared_ptr<core::ExpertTier> tier;
        float* h_x = nullptr;
        float* h_rows = nullptr;
    };
    /// The expert tier and the pinned rows it shares: one per model card of a layer split, whatever the sessions.
    SharedTier& shared_tier(int card = 0) const { return shared_tier_[(size_t) card]; }

    const model::LoadRequest& flags() const { return flags_; }
    /// The pages of card `card`'s --kv-pool floor (core::KvReservoir): the elastic DSA caches' growth takes from it. Held by the
    /// session, past the pool's usual role (ernie55 has no pool: its sessions' caches size by the tier's room).
    core::SharedKvPool& kv_hold(int card) const { return kv_hold_[(size_t) card]; }
    int sessions() const { return std::max(flags_.sessions, 1); }
    const std::string& path() const { return path_; }
    int fd() const { return fd_; }
    int device() const { return device_; }
    bool cache_fp8() const { return cache_fmt_ == ctxp::CacheFormat::Fp8; }
    ctxp::CacheFormat cache_format() const { return cache_fmt_; }
    ErnieDsparkDrafter* dspark() const { return dspark_.get(); }

private:
    // ---- gpu-mode split: the layer split's hooks (model/split_hooks.hpp)
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;

    Pack pack_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    core::LoadPlan* planning_ = nullptr;
    mutable std::array<SharedTier, 2> shared_tier_;
    mutable std::array<core::SharedKvPool, 2> kv_hold_;
    mutable std::shared_ptr<kernels::cpu::ExpertPool> split_pool_;   // gpu-mode split: one CPU pool both cards' tiers join
    std::unique_ptr<ErnieDsparkDrafter> dspark_;
    model::GpuCards gpus_;
    model::LoadRequest flags_;
    std::string path_;
    platform::MappedFile embd_map_;          ///< the file's token_embd.weight
    const uint16_t* embd_ = nullptr;         ///< BF16 [n_vocab, n_embd] in that view
    int device_ = 0, fd_ = -1;
    int cut_ = 0, second_ = -1;              ///< the split: card 1's first layer and its CUDA device (-1: no split)
    std::vector<uint64_t> split_need_;       ///< the split's bytes on each card, as the cut counted them
    mutable std::vector<uint64_t> split_room_;   ///< what each card had for the model at the cut
    mutable model::SplitSpec split_spec_;    ///< the spec split_spec built, kept so a moved cut can re-count both cards' bytes
    const model::LoadRequest* req_ = nullptr; ///< what split_spec reads while plan runs
    ctxp::CacheFormat cache_fmt_ = ctxp::CacheFormat::Fp8;
    int64_t ctx_ = kDefaultContext;
};

std::unique_ptr<model::ModelSession> make_session(ErnieModel& model, std::string& err);

}  // namespace basalt::models::ernie55
