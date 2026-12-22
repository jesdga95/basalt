#include "basalt/core/expert_placement.hpp"

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <tuple>

namespace basalt::core {

bool ExpertKey::operator<(const ExpertKey& o) const { return std::tie(set, layer, expert) < std::tie(o.set, o.layer, o.expert); }
bool ExpertKey::operator==(const ExpertKey& o) const { return set == o.set && layer == o.layer && expert == o.expert; }
bool ExpertLocation::operator<(const ExpertLocation& o) const { return std::tie(host, gpu) < std::tie(o.host, o.gpu); }
bool ExpertLocation::operator==(const ExpertLocation& o) const { return host == o.host && gpu == o.gpu; }
bool ExpertAssignment::operator==(const ExpertAssignment& o) const { return key == o.key && location == o.location; }

namespace {
struct Pool {
    uint64_t capacity = 0, used = 0, copies = 0;
};
using Pools = std::map<ExpertLocation, Pool>;
using Blobs = std::map<ExpertKey, uint64_t>;

bool fail(std::string& err, const std::string& why) {
    err = "expert placement: " + why;
    return false;
}

bool inputs(const ExpertCatalog& catalog, const std::vector<ExpertHostBudget>& hosts,
             Blobs& blobs, Pools& pools, std::string& err) {
    if (hosts.empty()) return fail(err, "no hosts");
    uint64_t total = 0;
    for (const auto& blob : catalog.experts) {
        if (blob.key.set != ExpertSet::Main && blob.key.set != ExpertSet::Draft) return fail(err, "unknown expert set");
        if (!blob.bytes) return fail(err, "zero-size expert");
        if (!blobs.emplace(blob.key, blob.bytes).second) return fail(err, "duplicate catalog expert");
        if (blob.bytes > std::numeric_limits<uint64_t>::max() - total) return fail(err, "catalog byte total overflow");
        total += blob.bytes;
    }
    for (const auto& host : hosts) {
        const auto pool = [&](int32_t gpu, ExpertMemoryBudget memory) {
            if (memory.reserved > memory.available) return fail(err, "reserve exceeds available memory");
            if (!pools.emplace(ExpertLocation{host.host, gpu}, Pool{memory.available - memory.reserved, 0, 0}).second)
                return fail(err, "duplicate host or GPU");
            return true;
        };
        if (!pool(-1, host.ram)) return false;
        for (const auto& gpu : host.gpus) {
            if (gpu.gpu < 0) return fail(err, "negative GPU ordinal");
            if (!pool(gpu.gpu, gpu.memory)) return false;
        }
    }
    return true;
}

}  // namespace

bool expert_allocation_bytes(uint64_t bytes, ExpertLocation where, uint64_t& out) {
    const uint64_t mask = where.gpu == -1 ? 63 : 255;
    if (bytes > std::numeric_limits<uint64_t>::max() - mask) return false;
    out = (bytes + mask) & ~mask;
    return true;
}

namespace {

std::vector<ExpertMemoryUse> usage_of(const Pools& pools) {
    std::vector<ExpertMemoryUse> usage;
    for (const auto& [where, pool] : pools) usage.push_back({where, pool.used, pool.copies});
    return usage;
}
}  // namespace

bool validate_expert_placement(const ExpertCatalog& catalog, const std::vector<ExpertHostBudget>& hosts,
                               const ExpertPlacement& placement, std::vector<ExpertMemoryUse>& usage,
                               std::string& err) {
    usage.clear();
    err.clear();
    Blobs blobs;
    Pools pools;
    if (!inputs(catalog, hosts, blobs, pools, err)) return false;
    std::set<ExpertKey> owned;
    std::set<std::pair<ExpertKey, ExpertLocation>> copies;
    const auto charge = [&](const ExpertAssignment& home, bool owner) {
        const auto blob = blobs.find(home.key);
        if (blob == blobs.end()) return fail(err, "assignment names an unknown expert");
        if (owner && !owned.insert(home.key).second) return fail(err, "duplicate authoritative owner");
        if (!copies.emplace(home.key, home.location).second) return fail(err, "duplicate physical copy");
        auto found = pools.find(home.location);
        if (found == pools.end()) return fail(err, "assignment names an unknown host or memory pool");
        uint64_t bytes = 0;
        if (!expert_allocation_bytes(blob->second, home.location, bytes)) return fail(err, "aligned expert size overflow");
        Pool& pool = found->second;
        if (bytes > pool.capacity - pool.used) return fail(err, "expert copies exceed memory budget");
        pool.used += bytes;
        ++pool.copies;
        return true;
    };
    for (const auto& home : placement.owners) if (!charge(home, true)) return false;
    if (owned.size() != blobs.size()) return fail(err, "missing authoritative owner");
    for (const auto& home : placement.replicas) if (!charge(home, false)) return false;
    usage = usage_of(pools);
    return true;
}

bool plan_experts(const ExpertCatalog& catalog, const std::vector<ExpertHostBudget>& hosts,
                  ExpertPlacement& out, std::string& err) {
    out = {};
    err.clear();
    Blobs blobs;
    Pools pools;
    if (!inputs(catalog, hosts, blobs, pools, err)) return false;
    std::vector<ExpertBlob> ordered = catalog.experts;
    std::sort(ordered.begin(), ordered.end(), [](const ExpertBlob& a, const ExpertBlob& b) {
        return std::tie(a.priority, a.key.expert, a.key.layer, a.key.set) < std::tie(b.priority, b.key.expert, b.key.layer, b.key.set);
    });
    ExpertPlacement candidate;
    for (const auto& blob : ordered) {
        auto best = pools.end();
        uint64_t cost = 0;
        for (auto pool = pools.begin(); pool != pools.end(); ++pool) {
            uint64_t bytes = 0;
            if (!expert_allocation_bytes(blob.bytes, pool->first, bytes) || bytes > pool->second.capacity - pool->second.used) continue;
            const bool gpu = pool->first.gpu >= 0;
            const bool best_gpu = best != pools.end() && best->first.gpu >= 0;
            if (best == pools.end() || (gpu && !best_gpu) || (gpu == best_gpu && pool->second.used < best->second.used)) {
                best = pool;
                cost = bytes;
            }
        }
        if (best == pools.end())
            return fail(err, "no remaining pool fits set " + std::to_string((uint32_t) blob.key.set) + " layer " +
                             std::to_string(blob.key.layer) + " expert " + std::to_string(blob.key.expert) +
                             " (" + std::to_string(blob.bytes) + " bytes)");
        best->second.used += cost;
        ++best->second.copies;
        candidate.owners.push_back({blob.key, best->first});
    }
    std::sort(candidate.owners.begin(), candidate.owners.end(), [](const ExpertAssignment& a, const ExpertAssignment& b) { return a.key < b.key; });
    if (!validate_expert_placement(catalog, hosts, candidate, candidate.usage, err)) return false;
    out = std::move(candidate);
    return true;
}

}  // namespace basalt::core
