#include "basalt/core/expert_resources.hpp"
#include "basalt/core/model_file.hpp"
#include <limits>

namespace basalt::core {
namespace {
bool keys(const Json& j, std::initializer_list<const char*> names, std::string& err) {
    if (!j.is_object() || j.members.size() != names.size()) {
        err = "resource object has missing or unknown fields";
        return false;
    }
    for (const char* name : names) {
        if (!j.get(name)) {
            err = std::string("resource object is missing ") + name;
            return false;
        }
    }
    return true;
}

bool integer(const Json& j, uint64_t& out, std::string& err) {
    if (j.type != Json::Type::Int || j.neg) {
        err = "resource IDs and byte counts must be nonnegative integers";
        return false;
    }
    out = j.u;
    return true;
}

bool array(const Json& j, std::string& err) {
    if (!j.is_array() || j.count != j.items.size()) {
        err = "resource lists must be arrays of at most 64 entries";
        return false;
    }
    return true;
}

bool memory(const Json& j, ExpertMemoryBudget& out, std::string& err) {
    return keys(j, {"available", "reserved"}, err) && integer(*j.get("available"), out.available, err) &&
           integer(*j.get("reserved"), out.reserved, err);
}

}
bool read_expert_resources(const std::string& path, std::vector<ExpertHostBudget>& out, std::string& err) {
    out.clear();
    const uint64_t size = core::FileRange(path).size();
    if (size == 0 || size > (1u << 20)) {
        err = "resource snapshot must be a readable JSON file of 1 byte to 1 MiB";
        return false;
    }
    std::vector<uint8_t> bytes;
    Json root;
    if (!core::read_range(core::FileRange(path, 0, size), bytes, err) ||
        !core::parse_json((const char*) bytes.data(), bytes.size(), root, err) ||
        !keys(root, {"schema", "hosts"}, err)) return false;
    uint64_t schema = 0;
    if (!integer(*root.get("schema"), schema, err)) return false;
    if (schema != 1) { err = "unsupported resource snapshot schema"; return false; }
    const auto& hosts = *root.get("hosts");
    if (!array(hosts, err)) return false;
    std::vector<ExpertHostBudget> parsed_hosts;
    for (const auto& item : hosts.items) {
        ExpertHostBudget host;
        uint64_t id = 0;
        if (!keys(item, {"host", "ram", "gpus"}, err) || !integer(*item.get("host"), id, err) ||
            !memory(*item.get("ram"), host.ram, err) || !array(*item.get("gpus"), err)) return false;
        if (id > std::numeric_limits<uint32_t>::max()) { err = "host ID exceeds uint32"; return false; }
        host.host = (uint32_t) id;
        for (const auto& card : item.get("gpus")->items) {
            ExpertGpuBudget gpu;
            if (!keys(card, {"gpu", "memory"}, err) || !integer(*card.get("gpu"), id, err) ||
                !memory(*card.get("memory"), gpu.memory, err)) return false;
            if (id > (uint64_t) std::numeric_limits<int32_t>::max()) { err = "GPU ID exceeds int32"; return false; }
            gpu.gpu = (int32_t) id;
            host.gpus.push_back(gpu);
        }
        parsed_hosts.push_back(std::move(host));
    }
    out = std::move(parsed_hosts);
    return true;
}

}  // namespace basalt::core
