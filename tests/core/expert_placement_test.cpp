#include "basalt/core/expert_placement.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <random>

namespace {
using namespace basalt::core;
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++failures; }
}
uint64_t use(const std::vector<ExpertMemoryUse>& usage, uint32_t host, int32_t gpu) {
    for (const auto& pool : usage) if (pool.location == ExpertLocation{host, gpu}) return pool.bytes;
    return std::numeric_limits<uint64_t>::max();
}
}  // namespace

int main() {
    std::string err;
    const ExpertCatalog small{{{{ExpertSet::Main, 0, 0}, 65}, {{ExpertSet::Main, 0, 1}, 65},
                               {{ExpertSet::Draft, 0, 0}, 65}}};
    const std::vector<ExpertHostBudget> hosts{{7, {320, 64}, {{0, {320, 64}}, {1, {320, 64}}}}};
    ExpertPlacement plan;
    check(plan_experts(small, hosts, plan, err), "main and draft IDs have separate ownership");
    check(plan.owners.size() == 3 && plan.replicas.empty(), "exactly one home per expert, no implicit replicas");
    check(use(plan.usage, 7, 0) == 256 && use(plan.usage, 7, 1) == 256 && use(plan.usage, 7, -1) == 128,
          "two GPU allocations align to 256 and one shared RAM allocation to 64");
    const ExpertPlacement good = plan;
    std::vector<ExpertMemoryUse> usage;
    const auto valid = [&](const ExpertPlacement& p) { return validate_expert_placement(small, hosts, p, usage, err); };
    plan.usage.clear();
    check(valid(plan) && use(usage, 7, -1) == 128, "validator recomputes usage instead of trusting totals");
    plan = good;
    plan.replicas.push_back({{ExpertSet::Main, 0, 0}, {7, -1}});
    check(valid(plan) && use(usage, 7, -1) == 256, "RAM replica on owner host consumes a second physical allocation");
    plan.replicas.push_back({{ExpertSet::Main, 0, 0}, {7, -1}});
    check(!valid(plan) && usage.empty(), "duplicate replica refused transactionally");
    plan = good;
    plan.replicas.push_back(plan.owners[0]);
    check(!valid(plan), "replica at authoritative location refused");
    plan = good;
    plan.replicas.push_back({{ExpertSet::Main, 0, 0}, {7, -1}});
    plan.replicas.push_back({{ExpertSet::Draft, 0, 0}, {7, -1}});
    check(!valid(plan), "RAM charged once per host across both GPUs, never doubled");
    plan = good;
    plan.owners.pop_back();
    check(!valid(plan), "missing owner refused");
    plan = good;
    plan.owners.push_back(plan.owners[0]);
    check(!valid(plan), "duplicate authoritative owner refused");
    plan = good;
    plan.owners[0].key.expert = 999;
    check(!valid(plan), "unknown expert refused");
    for (ExpertLocation bad : {ExpertLocation{8, -1}, {7, 2}, {7, -2}}) {
        plan = good;
        plan.owners[0].location = bad;
        check(!valid(plan), "unknown host, GPU or negative memory ordinal refused");
    }

    auto bad_hosts = hosts;
    bad_hosts.push_back(hosts[0]);
    check(!plan_experts(small, bad_hosts, plan, err) && plan.owners.empty(), "duplicate host refused with empty output");
    bad_hosts = hosts;
    bad_hosts[0].gpus.push_back(hosts[0].gpus[0]);
    check(!plan_experts(small, bad_hosts, plan, err), "duplicate GPU refused");
    bad_hosts = hosts;
    bad_hosts[0].gpus[0].gpu = -1;
    check(!plan_experts(small, bad_hosts, plan, err), "RAM cannot be declared as a GPU");
    bad_hosts = hosts;
    bad_hosts[0].ram.reserved = 321;
    check(!plan_experts(small, bad_hosts, plan, err), "reserve larger than RAM snapshot refused");
    bad_hosts = hosts;
    bad_hosts[0].gpus[0].memory.reserved = 321;
    check(!plan_experts(small, bad_hosts, plan, err), "reserve larger than GPU snapshot refused");
    check(!plan_experts(small, {}, plan, err), "no hosts refused");

    ExpertCatalog bad = small;
    bad.experts.push_back(small.experts[0]);
    check(!plan_experts(bad, hosts, plan, err), "duplicate catalog key refused");
    bad = small;
    bad.experts[0].bytes = 0;
    check(!plan_experts(bad, hosts, plan, err), "zero-size expert refused");
    bad = small;
    bad.experts[0].key.set = (ExpertSet) 2;
    check(!plan_experts(bad, hosts, plan, err), "unknown expert set refused");
    bad = small;
    bad.experts[0].bytes = std::numeric_limits<uint64_t>::max();
    check(!plan_experts(bad, hosts, plan, err), "aggregate expert bytes cannot overflow");
    bad.experts.resize(1);
    const std::vector<ExpertHostBudget> enormous{{0, {std::numeric_limits<uint64_t>::max(), 0}, {}}};
    check(!plan_experts(bad, enormous, plan, err), "alignment overflow cannot create free capacity");
    plan.owners = {{bad.experts[0].key, {0, -1}}};
    check(!validate_expert_placement(bad, enormous, plan, usage, err), "validator checks alignment overflow too");
    const std::vector<ExpertHostBudget> tight{{0, {255, 0}, {}}};
    check(!plan_experts(small, tight, plan, err) && plan.owners.empty(), "insufficient capacity never spills to file");

    constexpr uint64_t gib = 1ull << 30;
    ExpertCatalog real;
    uint64_t raw = 0;
    for (uint32_t layer = 3; layer < 45; ++layer) for (uint32_t expert = 0; expert < 288; ++expert) {
        const uint64_t bytes = layer < 7 || layer >= 41 ? 8978432 : 8585216;
        real.experts.push_back({{ExpertSet::Main, layer, expert}, bytes});
        raw += bytes;
    }
    check(raw == 104752742400ull, "real M layout has the independently verified expert byte total");
    std::vector<ExpertHostBudget> resources{
        {0, {40 * gib, 10 * gib}, {{0, {15 * gib, 15 * gib}}, {1, {15 * gib, gib}}}},
        {1, {88 * gib, 16 * gib}, {{0, {15 * gib, gib}}, {1, {15 * gib, gib}}}}};
    check(plan_experts(real, resources, plan, err), "42 layers by 288 mixed-size experts fit two hosts");
    const ExpertPlacement reference = plan;
    check(plan.owners.size() == 12096 && use(plan.usage, 0, 0) == 0, "full coverage and coordinator GPU reserve respected");
    check(validate_expert_placement(real, resources, plan, usage, err), "real layout passes independent admission");
    std::mt19937 rng(37);
    for (int trial = 0; trial < 16; ++trial) {
        std::shuffle(real.experts.begin(), real.experts.end(), rng);
        std::shuffle(resources.begin(), resources.end(), rng);
        for (auto& host : resources) std::shuffle(host.gpus.begin(), host.gpus.end(), rng);
        check(plan_experts(real, resources, plan, err) && plan.owners == reference.owners,
              "owner map is deterministic across catalog, host and GPU input permutations");
    }
    for (auto& host : resources) {
        host.ram.reserved = host.ram.available;
        for (auto& gpu : host.gpus) gpu.memory.reserved = gpu.memory.available;
    }
    check(!plan_experts(real, resources, plan, err) && plan.owners.empty() && plan.usage.empty(),
          "real layout refuses an exhausted cluster transactionally");
    std::printf("expert placement: %d failures\n", failures);
    return failures ? 1 : 0;
}
