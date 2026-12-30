// src/models/xing41/model.hpp - loaded Xing4.1-Flash pack: dense tensors on 1 or 2 (split) GPUs, routed experts in ExpertTier.
#pragma once

#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/split_hooks.hpp"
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

namespace basalt::kernels::cpu {
class ExpertPool;
}  // namespace basalt::kernels::cpu

namespace basalt::models::xing41 {

struct DevTensor {
    std::string name;
    void* ptr = nullptr;
    int device = 0;
    int type = 0;
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;
};

class XingModel final : public model::LoadedModel, public model::SplitHooks {
public:
    ~XingModel() override;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    model::PeerHooks* peer() const override;
    std::string gpu_report(int card) const override;

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    const std::map<std::string, DevTensor>& dev_tensors() const { return dev_; }

    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int layer, const char* suffix) const {
        return tensor("blk." + std::to_string(layer) + "." + suffix);
    }

    int device() const { return card_dev_[0]; }
    int cards() const { return cut_ > 0 ? 2 : 1; }
    bool split() const { return cut_ > 0; }
    int split_at() const { return cut_; }
    int head_card() const { return cut_ > 0 ? 1 : 0; }
    int card_device(int card) const { return card_dev_[card]; }
    int card_of(int layer) const { return (cut_ > 0 && layer >= cut_) ? 1 : 0; }
    int layer_begin(int card) const { return card == 0 ? 0 : cut_; }
    int layer_end(int card) const { return (cut_ > 0 && card == 0) ? cut_ : pack_.geo.n_layers; }

    int read_fd() const { return read_fd_; }
    const std::string& path() const { return path_; }
    const std::string& profile_save_path() const { return req_.expert_profile_save; }
    int profile_save_min() const { return req_.expert_profile_save_min; }
    int total_moe_layers() const { return total_moe_layers_; }
    bool kv_fp8() const { return kv_fp8_; }
    bool mtp_enabled() const { return mtp_active_; }
    bool wide_windows_asked() const { return req_.spec >= 2; }
    int spec_window() const { return req_.spec; }
    uint64_t footprint_bytes(int card = 0) const { return footprint_[card]; }
    const float* rope_step_dev(int card = 0) const { return d_rope_step_[card]; }

    core::ExpertTier* tier(int card = 0) const { return tier_[card].get(); }
    core::ExpertTier* draft_tier() const { return draft_tier_.get(); }
    float* host_rows(int card = 0) const { return h_rows_[card]; }
    float* host_rows_dev(int card = 0) const { return h_rows_dev_[card]; }
    float* host_act(int card = 0) const { return h_act_[card]; }
    float* mtp_host_rows() const { return h_mtp_rows_; }
    float* mtp_host_rows_dev() const { return h_mtp_rows_dev_; }

    const kernels::NativeExpertLayout& expert_layout(int layer) const { return elayouts_[(size_t) layer]; }
    const kernels::NativeExpertLayout& mtp_expert_layout() const { return mtp_elayout_; }
    bool is_stq_layer(int layer) const {
        return layer >= 0 && layer < (int) pack_.experts.size() && basalt::models::xing41::is_stq_layer(pack_.experts[(size_t) layer]);
    }
    bool has_stq_layers() const { return has_stq_layers_; }
    bool mtp_is_stq() const { return mtp_is_stq_; }
    bool has_experts(int layer) const {
        return layer >= 0 && layer < (int) pack_.experts.size() && pack_.experts[(size_t) layer].blob_bytes != 0;
    }
    int tier_layer(int layer) const {
        return (layer >= 0 && layer < (int) tier_idx_.size()) ? tier_idx_[(size_t) layer] : -1;
    }

protected:
    model::SplitSpec split_spec(const model::GpuCards& c) const override;
    bool split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string& err) override;
    std::string split_part(size_t card) const override;

private:
    bool open_and_check(const std::string& path, std::string& err);
    bool load_dense_weights(core::LoadPlan& reads, std::string& err);
    bool check_expert_layouts(std::string& err);
    core::ExpertTierSpec tier_spec(int card) const;
    bool ensure_tiers(core::LoadPlan& reads, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    std::string path_;
    int card_dev_[2] = {0, 0};
    int cut_ = 0;
    int read_fd_ = -1;
    model::LoadRequest req_;
    bool kv_fp8_ = true;
    uint64_t cache_bytes_[2] = {0, 0};
    uint64_t footprint_[2] = {0, 0};
    float* d_rope_step_[2] = {nullptr, nullptr};
    std::shared_ptr<core::ExpertTier> tier_[2];
    std::shared_ptr<core::ExpertTier> draft_tier_;
    mutable std::shared_ptr<kernels::cpu::ExpertPool> split_pool_;
    float* h_rows_[2] = {nullptr, nullptr};
    float* h_rows_dev_[2] = {nullptr, nullptr};
    float* h_act_[2] = {nullptr, nullptr};
    float* h_mtp_rows_ = nullptr;
    float* h_mtp_rows_dev_ = nullptr;
    std::vector<kernels::NativeExpertLayout> elayouts_;
    kernels::NativeExpertLayout mtp_elayout_{};
    std::vector<int> tier_idx_;
    int total_moe_layers_ = 0;
    bool has_stq_layers_ = false;
    bool mtp_is_stq_ = false;
    bool mtp_active_ = false;
    int mtp_vram_experts_ = 0;

    mutable model::SplitSpec split_spec_;
    mutable std::vector<uint64_t> split_room_;
    std::vector<uint64_t> split_need_;
};

}  // namespace basalt::models::xing41
