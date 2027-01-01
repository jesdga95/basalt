#include "basalt/core/expert_cluster.hpp"
#include "basalt/core/expert_resources.hpp"
#include <limits>
#include <set>

namespace basalt::core {
namespace {
bool fields(const Json& j,std::initializer_list<const char*> names) {
    if(!j.is_object() || j.members.size()!=names.size()) return false;
    for(const char* name:names) if(!j.get(name)) return false;
    return true;
}
}
bool read_expert_cluster(const std::string& path,ExpertClusterConfig& out,std::string& err) {
    out={};const FileRange file(path);const auto size=file.size();
    if(!size || size>(1u<<20)) {err="expert cluster: configuration must be 1 byte to 1 MiB";return false;}
    std::vector<uint8_t> bytes;Json root;
    if(!read_range(file,bytes,err) || !parse_json((const char*)bytes.data(),bytes.size(),root,err)) return false;
    if(!fields(root,{"schema","coordinator_host","resources","workers"}) || root.get("schema")->type!=Json::Type::Int ||
       root.get("schema")->neg || root.get("schema")->u!=2 ||
       root.get("coordinator_host")->type!=Json::Type::Int || root.get("coordinator_host")->neg ||
       root.get("coordinator_host")->u>UINT32_MAX || !root.get("resources")->is_string() ||
       root.get("resources")->s.empty()) {err="expert cluster: invalid schema or configuration fields";return false;}
    const auto& workers=*root.get("workers");
    if(!workers.is_array() || workers.count!=workers.items.size() || workers.items.empty()) {
        err="expert cluster: workers must contain 1 to 64 endpoints";return false;
    }
    ExpertClusterConfig config;std::set<uint32_t> hosts;std::set<std::string> addresses;
    config.coordinator_host=(uint32_t)root.get("coordinator_host")->u;
    if(!read_expert_resources(root.get("resources")->s,config.resources,err)) return false;
    for(const auto& item:workers.items) {
        if(!fields(item,{"host","endpoint"}) || item.get("host")->type!=Json::Type::Int ||
           item.get("host")->neg || item.get("host")->u>std::numeric_limits<uint32_t>::max() ||
           !item.get("endpoint")->is_string()) {err="expert cluster: invalid worker fields";return false;}
        ExpertWorkerEndpoint worker;worker.host=(uint32_t)item.get("host")->u;
        const auto& address=item.get("endpoint")->s;
        if(!platform::parse_tcp_endpoint(address,worker.endpoint,err)) return false;
        if(!worker.endpoint.port || !hosts.insert(worker.host).second || !addresses.insert(address).second) {
            err="expert cluster: zero port or duplicate worker";return false;
        }
        config.workers.push_back(std::move(worker));
    }
    std::set<uint32_t> budgets;
    for(const auto& host:config.resources) if(!budgets.insert(host.host).second) {
        err="expert cluster: duplicate resource host";return false;
    }
    if(hosts!=budgets) {err="expert cluster: worker and resource hosts differ";return false;}
    if(!hosts.count(config.coordinator_host)) {err="expert cluster: coordinator host has no worker";return false;}
    out=std::move(config);return true;
}
std::unique_ptr<ExpertCluster> open_expert_cluster(const ModelFile& file,const ExpertCatalog& catalog,
                                                const ExpertClusterConfig& config,std::string& err) {
    std::vector<ExpertWorkerBinding> bindings;ExpertPlacement placement;
    for(const auto& worker:config.workers) {
        ExpertWorkerBinding binding;binding.endpoint=worker.endpoint;
        if(!expert_worker_identity(file,catalog,config.resources,worker.host,binding.identity,err,&placement)) return nullptr;
        bindings.push_back(std::move(binding));
    }
    return ExpertCluster::connect(bindings,placement,catalog,err,config.coordinator_host);
}
}
