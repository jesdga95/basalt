#pragma once
#include "basalt/core/expert_identity.hpp"
#include "basalt/core/expert_compute.hpp"
#include "basalt/platform/tcp.hpp"
#include <memory>

namespace basalt::core {
struct ExpertWorkerEndpoint { uint32_t host=0; platform::TcpEndpoint endpoint; };
struct ExpertClusterConfig {
    uint32_t coordinator_host=0;
    std::vector<ExpertHostBudget> resources;
    std::vector<ExpertWorkerEndpoint> workers;
};
bool read_expert_cluster(const std::string& path,ExpertClusterConfig&,std::string& err);
struct ExpertWorkerBinding { ExpertWorkerIdentity identity; platform::TcpEndpoint endpoint; };
struct ExpertClusterStats { uint64_t batches=0,cpu_rows=0,gpu_rows=0,wall_us=0; };

/// One caller, fixed ownership, concurrent hosts. An error is terminal; no replay or partial output.
class ExpertCluster {
public:
    ~ExpertCluster();
    static std::unique_ptr<ExpertCluster> connect(const std::vector<ExpertWorkerBinding>&,
        const ExpertPlacement&,const ExpertCatalog&,std::string& err,uint32_t coordinator_host=0);
    bool execute(const ExpertComputeRequest& complete, std::vector<float>& rows,std::string& err);
    ExpertClusterStats stats() const;
private:
    struct State;
    ExpertCluster();
    std::unique_ptr<State> state_;
};
std::unique_ptr<ExpertCluster> open_expert_cluster(const ModelFile&,const ExpertCatalog&,
                                                const ExpertClusterConfig&,std::string& err);
}
