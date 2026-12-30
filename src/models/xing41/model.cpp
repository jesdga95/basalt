// src/models/xing41/model.cpp - Xing4.1-Flash model stub for Step 2 scaffold verification.
#include "models/xing41/model.hpp"

namespace basalt::models::xing41 {

model::Result XingModel::plan(const model::LoadRequest&, core::LoadPlan&,
                              std::vector<std::unique_ptr<model::ModelSession>>&) {
    return {model::Status::NotImplemented, "xing41 runtime not yet wired"};
}

model::Result XingModel::attach(const model::LoadRequest&,
                                std::vector<std::unique_ptr<model::ModelSession>>&) {
    return {model::Status::NotImplemented, "xing41 runtime not yet wired"};
}

}  // namespace basalt::models::xing41
