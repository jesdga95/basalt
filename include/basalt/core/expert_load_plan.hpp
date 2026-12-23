#pragma once
#include "basalt/core/expert_placement.hpp"

namespace basalt::core {

struct ExpertLoadEntry {
    ExpertKey key;
    uint32_t pool = 0;
    uint64_t file_offset = 0, offset = 0, bytes = 0;
};
struct ExpertLoadPool {
    int32_t gpu = -1;
    uint64_t bytes = 0, source_bytes = 0, experts = 0, reserved = 0;
};
struct ExpertLoadPlan {
    uint32_t host = 0;
    uint64_t file_bytes = 0, ram_reserved = 0;
    std::vector<ExpertLoadPool> pools;
    std::vector<ExpertLoadEntry> entries; ///< File order; only this host's main experts.
};
struct ExpertLiveMemory {
    int32_t gpu = -1;
    uint64_t available = 0;
};
/// Maximum Copy-only staging of the shared loader, plus metadata/thread/verification headroom.
inline constexpr uint64_t kExpertLoadStartupRam = 512ull << 20;
bool expert_load_plan(uint64_t file_bytes, const ExpertCatalog& catalog,
                       const std::vector<ExpertHostBudget>& hosts, const ExpertPlacement& placement,
                       uint32_t host, ExpertLoadPlan& out, std::string& err);
/// Live snapshots are after CUDA context initialization. Reserves must remain available after the load.
bool admit_expert_load(const ExpertLoadPlan& plan, const std::vector<ExpertLiveMemory>& live, std::string& err);

enum class ExpertLoadStatus : uint32_t { None, Loaded, Refused, Cancelled, Failed };
struct ExpertLoadPoolReport {
    int32_t gpu = -1;
    uint32_t experts = 0;
    uint64_t bytes = 0, source_bytes = 0, reserved = 0;
    uint64_t before = 0, after = 0, minimum = 0;
};
struct ExpertLoadReport {
    ExpertLoadStatus status = ExpertLoadStatus::None;
    uint64_t source_bytes = 0, verified_samples = 0, peak_rss_bytes = 0, elapsed_ms = 0;
    std::vector<ExpertLoadPoolReport> pools;
};
}
