// src/models/qwen35/loaded.hpp - the Qwen3.5 pack loader: reads the pack into the shared dense stack, plans the cards and makes the sessions.
#pragma once

#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "models/qwen35/adapter.hpp"

#include "basalt/core/cuda_cc.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/prompt_stage.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/model/peer_hooks.hpp"
#include "basalt/model/split_hooks.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/program/options.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen35/meta.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>

namespace basalt::models::qwen35 {

/// The dry run of a start (memory_plan.hpp), from the pack's tensor table.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);
bool block_meta(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err);

class Loaded final : public model::LoadedModel, private model::PeerHooks, private model::SplitHooks {
public:
    // loaded.cpp
    ~Loaded() override;

    const model::ModelDesc& desc() const override { return desc_; }
    std::string gpu_report(int card) const override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads, std::vector<std::unique_ptr<model::ModelSession>>&) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
private:
    bool plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err);
    bool plan_cards(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, const dense::BlockDrafter& bd,
                    const model::LoadRequest& req, std::string& err);
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override {
        return std::string(card == 0 ? "head, drafter, " : "") + "their cells and state (" + model::gib(split_need_[card]) + ")";
    }

    // ---- gpu-mode peer (PeerHooks): the second card reads the last layers of a long prompt (the prompt split's one stage)
    bool peer_card(size_t, int, std::string&) override { return true; }   // its stage's buffers are made with its weights (plan_stage)
    uint64_t peer_room(size_t card) const override;
    model::PeerSpec peer_spec() const override;
    bool peer_place(const model::PeerPlacement& p, std::string&) override;
    std::string peer_main() const override { return "every layer and its cells"; }
    bool plan_stage(const GgufFile& gg, const dense::Geometry& g, const model::GpuCards& gpus, std::string& err);
    bool plan_stage_memory(const dense::Weights& sw, std::string& err);
    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err);
    bool moe_ffn(const GgufFile& gg, const dense::Geometry& g, const std::string& p, int il, dense::Layer& L, std::string& err);
    bool plan_experts(const std::string& path, const dense::Geometry& g, bool mtp, std::string& err);
    bool block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err);
    const uint16_t* bf16_concat(const GgufFile& gg, const std::string& a, int64_t ea, const std::string& b, int64_t eb,
                                std::string& err);
    const uint16_t* bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err);
    const TensorInfo* need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err);
    static constexpr size_t kNoBlock = (size_t) -1;
    size_t reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err);
    void* take(uint64_t bytes, const std::string& name, std::string& err);
    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err);
    void queue(const GgufFile& gg, const TensorInfo& t, void* dst);
    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err);
    const uint16_t* bf16_pair(const GgufFile& gg, const std::string& a, const std::string& b, int64_t elems, std::string& err);
    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err);

    // ---- two-card tensor parallelism (tensor_load.cpp)
    struct TpColSliceJob {
        uint64_t file_off = 0;
        int64_t rows = 0;
        int64_t full_cols = 0;
        void* d0 = nullptr;
        void* d1 = nullptr;
        bool gdn_v_groups = false;
    };
    void queue_range(const GgufFile& gg, uint64_t rel_off, uint64_t bytes, void* dst);
    bool tp_linear_row_blocks(const GgufFile& gg, const std::string& base, int64_t full_rows, int64_t cols,
                              const std::vector<std::pair<int64_t, int64_t>>& blocks, dense::Linear& out, std::string& err);
    bool tp_linear_col_pair(const GgufFile& gg, const std::string& base, int64_t rows, int64_t full_cols,
                            bool gdn_v_groups, dense::Linear& out0, dense::Linear& out1, std::string& err);
    const void* tp_slice_elems(const GgufFile& gg, const std::string& name, int type, int64_t full_elems, size_t es,
                               const std::vector<std::pair<int64_t, int64_t>>& ranges, std::string& err);
    bool tp_exec_col_slices(std::string& err);
    bool plan_tensor_load(const GgufFile& gg, const std::string& path, const dense::Geometry& g, dense::Options& o,
                          const dense::BlockDrafter& bd_meta, const model::LoadRequest& req, dense::Weights& w0,
                          uint64_t embd_bytes, std::string& err);

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    struct Block {
        int dev = 0;                     // the card it was allocated on
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::vector<Block> blocks_;          // one per weights block reserved: the main card's, each later card's, the stage's
    size_t cur_block_ = 0;               // the block take() carves from: the card whose weights are in hand
    size_t stage_block_ = kNoBlock;      // the prompt split's weights' block
    size_t n_tensors_ = 0;
    uint64_t dev_bytes_ = 0;
    void* embd_ = nullptr;
    void* embd_dev_ = nullptr;
    int embd_dev_id_ = -1;
    bool moe_ = false;                   // the pack is qwen35moe: routed-expert layers
    uint8_t* experts_dev_ = nullptr;     // every layer's routed experts (the drafter layer's after them)
    uint64_t layer_bytes_ = 0;           // one layer's
    core::LoadPlan plan_;                // the model's reads, for the start's one pass
    core::LoadPlan stage_plan_;          // the prompt split's, joined once its stage's memory is held
    core::LoadPlan* queue_to_ = &plan_;
    int plan_file_ = 0, stage_file_ = 0;
    int split_at_ = 0;                   // the first layer on the second card (0: no split)
    std::vector<uint64_t> split_need_;   // the split's bytes on each card, as the cut counted them
    std::vector<int> bounds_;            // 0 .. n_layers when three or more cards run layers (empty: one card, or two)
    uint64_t peer_bytes_ = 0;            // the weights there
    core::PromptStage stage_;         // the prompt split's stage (device -1: none)
    int stage_lo_ = 0;                // its first layer, as the share cut it
    // what the hooks read while a start plans its cards
    const GgufFile* gg_ = nullptr;
    const dense::Geometry* geo_ = nullptr;
    const dense::Options* opt_ = nullptr;
    const dense::BlockDrafter* bd_ = nullptr;
    const model::LoadRequest* req_ = nullptr;
    bool tensor_mode_ = false;
    int tp_dev0_ = 0, tp_dev1_ = 1;
    size_t tp_blk0_ = kNoBlock, tp_blk1_ = kNoBlock;
    uint64_t tp_bytes0_ = 0, tp_bytes1_ = 0;
    std::string tp_pack_path_;
    std::vector<TpColSliceJob> tp_col_jobs_;
};

}  // namespace basalt::models::qwen35
