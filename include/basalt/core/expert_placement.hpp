#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include "basalt/core/sha256.hpp"

namespace basalt::core {

enum class ExpertSet : uint32_t { Main, Draft };

struct ExpertKey {
    ExpertSet set = ExpertSet::Main;
    uint32_t layer = 0, expert = 0;
    bool operator<(const ExpertKey& other) const;
    bool operator==(const ExpertKey& other) const;
};

struct ExpertBlob {
    ExpertKey key;
    uint64_t bytes = 0;
    uint64_t file_offset = 0; ///< Absolute offset in the adapter's pack; never a mapped weight pointer.
    uint32_t priority = UINT32_MAX; ///< Optional measured routing rank for the experiment.
};

/// File-derived sizes, without device pointers or mapped weight storage.
struct ExpertCatalog {
    std::vector<ExpertBlob> experts;
    Sha256Digest layout_identity{}; ///< Adapter's digest of the actual packed layouts, including their formats.
    uint32_t width=0,picks=0; ///< Adapter-supplied routed activation geometry.
};

/// Available bytes are a snapshot; reserves include non-expert weights, KV, scratch, staging and safety headroom.
struct ExpertMemoryBudget {
    uint64_t available = 0, reserved = 0;
};
struct ExpertGpuBudget {
    int32_t gpu = 0;
    ExpertMemoryBudget memory;
};
struct ExpertHostBudget {
    uint32_t host = 0;
    ExpertMemoryBudget ram;
    std::vector<ExpertGpuBudget> gpus;
};

/// An address in the ownership map, never a CUDA pointer. gpu == -1 names this host's single RAM pool.
struct ExpertLocation {
    uint32_t host = 0;
    int32_t gpu = -1;
    bool operator<(const ExpertLocation& other) const;
    bool operator==(const ExpertLocation& other) const;
};
struct ExpertAssignment {
    ExpertKey key;
    ExpertLocation location;
    bool operator==(const ExpertAssignment& other) const;
};
struct ExpertMemoryUse {
    ExpertLocation location;
    uint64_t bytes = 0, copies = 0;
};
struct ExpertPlacement {
    std::vector<ExpertAssignment> owners;     ///< Exactly one authoritative home for each catalog entry.
    std::vector<ExpertAssignment> replicas;   ///< Each extra physical copy consumes space, including on the owner's host.
    std::vector<ExpertMemoryUse> usage; ///< Weight allocations only; reserves stay in the input budgets.
};

/// Deterministic capacity-first placement: expert rank across layers, least-used fitting GPU, then host RAM.
/// No file spill or replicas are introduced. Failure is a greedy placement refusal, not a bin-packing proof.
/// Output is empty on failure. Input order never changes the resulting owners or usage.
bool plan_experts(const ExpertCatalog& catalog, const std::vector<ExpertHostBudget>& hosts,
                  ExpertPlacement& out, std::string& err);
bool expert_allocation_bytes(uint64_t bytes, ExpertLocation location, uint64_t& out);

/// Recomputes usage and checks complete, unique ownership, locations and all replica charges.
/// RAM allocations align to 64 bytes and GPU allocations to 256 bytes, one allocation per expert copy.
/// Does not trust placement.usage. On failure usage is empty; placement is never modified.
bool validate_expert_placement(const ExpertCatalog& catalog, const std::vector<ExpertHostBudget>& hosts,
                               const ExpertPlacement& placement, std::vector<ExpertMemoryUse>& usage,
                               std::string& err);

}  // namespace basalt::core
