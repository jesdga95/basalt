// src/models/xing41/model.hpp - Xing4.1-Flash LoadedModel shell (fleshed out in the runtime step).
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/xing41/pack.hpp"

#include <memory>
#include <vector>

namespace basalt::models::xing41 {

class XingModel final : public model::LoadedModel {
public:
    ~XingModel() override = default;

    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

    const model::ModelDesc& desc() const override { return desc_; }
    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }

private:
    Pack pack_;
    model::ModelDesc desc_;
};

}  // namespace basalt::models::xing41
