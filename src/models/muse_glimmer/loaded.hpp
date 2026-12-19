#pragma once

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/kv_floor.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/memory_plan.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/options.hpp"
#include "models/muse_glimmer/adapter.hpp"
#include "models/muse_glimmer/meta.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace basalt::models::muse_glimmer {

void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p);

class Loaded final : public model::LoadedModel {
public:
    ~Loaded() override;

    const model::ModelDesc& desc() const override { return desc_; }
    std::string gpu_report(int card) const override { return card == 0 ? "every layer and its cells" : ""; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>&) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

private:
    bool plan_load(const model::LoadRequest& req, core::LoadPlan& reads, std::string& err);
    bool layer(const GgufFile& gg, const dense::Geometry& g, int il, dense::Layer& L, std::string& err);
    bool block_drafter(const GgufFile& gg, dense::BlockDrafter& d, int H, int n_layers, std::string& err);
    const uint16_t* bf16(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err);
    const TensorInfo* need(const GgufFile& gg, const std::string& name, int type, int64_t elems, std::string& err);
    bool reserve_block(const GgufFile& gg, const dense::Options& o, int lo, int hi, std::string& err);
    void* take(uint64_t bytes, const std::string& name, std::string& err);
    void* upload(const GgufFile& gg, const TensorInfo& t, std::string& err);
    void queue(const GgufFile& gg, const TensorInfo& t, void* dst);
    const float* floats(const GgufFile& gg, const std::string& name, int64_t elems, std::string& err);
    bool linear(const GgufFile& gg, const std::string& base, int64_t rows, int64_t cols, dense::Linear& l, std::string& err);

    model::ModelDesc desc_;
    dense::ModelPtr model_;
    std::map<std::string, TensorInfo> tensors_;
    struct Block {
        uint8_t* base = nullptr;
        uint64_t size = 0, used = 0;
    };
    std::map<int, Block> blocks_;
    size_t n_tensors_ = 0;
    uint64_t dev_bytes_ = 0;
    void* embd_ = nullptr;
    void* embd_dev_ = nullptr;
    int embd_dev_id_ = -1;
    core::LoadPlan plan_;
    int plan_file_ = 0;
};

}  // namespace basalt::models::muse_glimmer
