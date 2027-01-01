#pragma once
#include "basalt/core/expert_compute.hpp"
#include "basalt/core/expert_store.hpp"
#include <memory>
namespace basalt::models::glm5next {
std::unique_ptr<core::ExpertWorkerExecutor> make_expert_worker(const std::string&,const core::ExpertStore&,std::string&);
}
