// src/models/xing41/model.hpp - loaded Xing4.1-Flash pack: dense tensors on GPU, routed experts in core::ExpertTier.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/model/adapter.hpp"
#include "models/xing41/pack.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class ExpertTier;
struct ExpertTierSpec;
}  // namespace basalt::core

namespace basalt::models::xing41 {

struct DevTensor {
    std::string name;
    void* ptr = nullptr;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
};

class XingModel final : public model::LoadedModel {
public:
    ~XingModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    model::PeerHooks* peer() const override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const std::map<std::string, DevTensor>& dev_tensors() const { return dev_; }

    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int layer, const char* suffix) const {
        return tensor("blk." + std::to_string(layer) + "." + suffix);
    }

    int device() const { return device_; }
    int read_fd() const { return read_fd_; }
    const std::string& path() const { return path_; }
    bool kv_fp8() const { return kv_fp8_; }
    uint64_t footprint_bytes() const { return footprint_; }
    const float* rope_step_dev() const { return d_rope_step_; }

    core::ExpertTier* tier() const { return tier_.get(); }
    float* host_rows() const { return h_rows_; }
    float* host_rows_dev() const { return h_rows_dev_; }
    float* host_act() const { return h_act_; }

    const kernels::NativeExpertLayout& expert_layout(int layer) const { return elayouts_[(size_t) layer]; }
    bool has_experts(int layer) const {
        return layer >= 0 && layer < (int) pack_.experts.size() && pack_.experts[(size_t) layer].blob_bytes != 0;
    }

private:
    bool load(const std::string& path, core::LoadPlan& reads, std::string& err);
    bool check_expert_layouts(std::string& err);
    core::ExpertTierSpec tier_spec() const;
    bool ensure_tier(core::LoadPlan& reads, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    std::string path_;
    int device_ = 0;
    int read_fd_ = -1;
    model::LoadRequest req_;
    bool kv_fp8_ = true;
    uint64_t cache_bytes_ = 0;
    uint64_t footprint_ = 0;
    float* d_rope_step_ = nullptr;
    std::shared_ptr<core::ExpertTier> tier_;
    float* h_rows_ = nullptr;
    float* h_rows_dev_ = nullptr;
    float* h_act_ = nullptr;
    std::vector<kernels::NativeExpertLayout> elayouts_;
};

}  // namespace basalt::models::xing41
