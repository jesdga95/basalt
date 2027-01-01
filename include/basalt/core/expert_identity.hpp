#pragma once
#include "basalt/core/expert_placement.hpp"
#include "basalt/core/model_file.hpp"

namespace basalt::core {
struct ExpertWorkerIdentity {
    Sha256Digest pack{}, meta{}, catalog{}, owners{};
    uint32_t host = 0;
    uint64_t expert_count = 0, expert_bytes = 0;
};
/// Plans main experts only. Does not allocate weights, reserve resources or verify full weight payload hashes.
bool expert_worker_identity(const ModelFile& file, const ExpertCatalog& catalog,
                             const std::vector<ExpertHostBudget>& hosts, uint32_t host,
                             ExpertWorkerIdentity& out, std::string& err, ExpertPlacement* placement = nullptr);
std::vector<uint8_t> encode_expert_identity(const ExpertWorkerIdentity& identity);
}
