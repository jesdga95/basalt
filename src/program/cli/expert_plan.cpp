#include "expert_plan.hpp"

#include "basalt/core/expert_placement.hpp"
#include "basalt/core/expert_resources.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/community_row.hpp"

#include <cstdio>
#include <limits>
#include <sstream>

namespace basalt::program::cli {
namespace {
using core::Json;

std::string report(const std::string& path, const core::ExpertCatalog& catalog, uint64_t draft_count,
                    uint64_t draft_bytes, const std::vector<core::ExpertHostBudget>& hosts,
                    const core::ExpertPlacement& placement) {
    std::ostringstream out;
    uint64_t raw = 0;
    for (const auto& e : catalog.experts) raw += e.bytes; // The planner checked the total for overflow.
    out << "{\"schema\":1,\"kind\":\"expert-capacity-plan\",\"runtime_ready\":false,\"model\":" << json_quote(path)
        << ",\"policy\":\"gpu-first-least-used-rank-across-layers\",\"expert_set\":\"main\",\"expert_count\":"
        << catalog.experts.size() << ",\"expert_bytes\":" << raw << ",\"excluded_draft_count\":" << draft_count
        << ",\"excluded_draft_bytes\":" << draft_bytes << ",\"pools\":[";
    bool first = true;
    for (const auto& use : placement.usage) {
        core::ExpertMemoryBudget budget;
        for (const auto& host : hosts) if (host.host == use.location.host) {
            if (use.location.gpu == -1) budget = host.ram;
            else for (const auto& gpu : host.gpus) if (gpu.gpu == use.location.gpu) budget = gpu.memory;
        }
        if (!first) out << ',';
        first = false;
        const uint64_t capacity = budget.available - budget.reserved;
        out << "{\"host\":" << use.location.host << ",\"gpu\":" << use.location.gpu
            << ",\"available_bytes\":" << budget.available << ",\"reserved_bytes\":" << budget.reserved
            << ",\"capacity_bytes\":" << capacity << ",\"expert_bytes\":" << use.bytes
            << ",\"remaining_bytes\":" << capacity - use.bytes << ",\"copies\":" << use.copies << '}';
    }
    out << "],\"owners\":[";
    first = true;
    for (const auto& home : placement.owners) {
        if (!first) out << ',';
        first = false;
        out << "{\"set\":\"main\",\"layer\":" << home.key.layer << ",\"expert\":" << home.key.expert
            << ",\"host\":" << home.location.host << ",\"gpu\":" << home.location.gpu << '}';
    }
    out << "],\"replicas\":[]}\n";
    return out.str();
}

int error(int code, const std::string& err) {
    basalt::log::error("plan-experts", "%s", err.c_str());
    return code;
}
}  // namespace

int expert_plan_subcommand(int argc, char** argv) {
    std::string path, snapshot;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::printf("basalt plan-experts --model FILE.basalt --resources FILE.json\n"
                        "Metadata-only capacity diagnostic; writes main-expert ownership JSON to stdout.\n"
                        "Reserves are explicit snapshots, not measured runtime requirements.\n");
            return 0;
        }
        std::string* dest = arg == "--model" ? &path : arg == "--resources" ? &snapshot : nullptr;
        if (!dest || !dest->empty() || i + 1 >= argc) return error(2, "expected --model FILE.basalt --resources FILE.json");
        *dest = argv[++i];
    }
    if (path.empty() || snapshot.empty()) return error(2, "--model and --resources are required");
    std::string err;
    std::vector<core::ExpertHostBudget> hosts;
    if (!core::read_expert_resources(snapshot, hosts, err)) return error(2, err);
    core::ModelFile file;
    if (!file.open(path, err) || !file.load_meta(err)) return error(2, err);
    const Json* kv = file.meta().get("gguf_kv");
    const Json* arch = kv ? kv->get("general.architecture") : nullptr;
    const auto* adapter = model::find_adapter(arch && arch->is_string() ? arch->s : "");
    if (!adapter) return error(2, "model architecture is unavailable in this build");
    core::ExpertCatalog all, main;
    const auto read = adapter->expert_catalog(path, all);
    if (!read.ok()) return error(2, read.message);
    uint64_t draft_count = 0, draft_bytes = 0;
    for (const auto& e : all.experts) {
        if (e.key.set == core::ExpertSet::Main) main.experts.push_back(e);
        else {
            if (e.bytes > std::numeric_limits<uint64_t>::max() - draft_bytes) return error(2, "draft size overflow");
            ++draft_count;
            draft_bytes += e.bytes;
        }
    }
    if (main.experts.empty()) return error(2, "model contains no main experts");
    core::ExpertPlacement placement;
    if (!core::plan_experts(main, hosts, placement, err)) return error(1, err);
    const std::string json = report(path, main, draft_count, draft_bytes, hosts, placement);
    if (std::fwrite(json.data(), 1, json.size(), stdout) != json.size()) return error(2, "could not write capacity report");
    return 0;
}

}  // namespace basalt::program::cli
