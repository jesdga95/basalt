#include "worker_probe.hpp"
#include <algorithm>
#include <map>
#include <set>
namespace basalt::program::cli {
std::vector<core::ExpertComputeRequest> expert_compute_probes(const core::ExpertCatalog& catalog,const core::ExpertPlacement& plan,uint32_t host) {
    std::map<uint32_t,std::map<int32_t,std::vector<uint32_t>>> layers;
    for(const auto& o:plan.owners) if(o.location.host==host) layers[o.key.layer][o.location.gpu].push_back(o.key.expert);
    std::vector<uint32_t> ids;for(const auto& [layer,pools]:layers) ids.push_back(layer);
    if(ids.empty() || !catalog.width || !catalog.picks) return {};
    std::set<uint32_t> selected{ids.front(),ids[ids.size()/2],ids.back()};
    std::vector<core::ExpertComputeRequest> requests;
    for(uint32_t layer:selected) {
        std::vector<uint32_t> experts;const auto& pools=layers.at(layer);
        const size_t picks=std::min<uint32_t>(catalog.picks,core::kExpertComputePicks);
        for(size_t rank=0;experts.size()<picks;++rank) {
            const auto before=experts.size();
            for(const auto& [gpu,list]:pools) if(rank<list.size() && experts.size()<picks) experts.push_back(list[rank]);
            if(experts.size()==before) break;
        }
        for(uint32_t tokens:{1u,2u,4u,8u}) {
            core::ExpertComputeRequest r;r.layer=layer;r.width=catalog.width;r.tokens=tokens;r.picks=(uint32_t)experts.size();
            uint32_t random=layer*1664525u+1013904223u;
            std::vector<float> activation(r.width);
            for(auto& v:activation) {random=random*1664525u+1013904223u;v=((int32_t)(random>>16)-32768)/32768.f;}
            for(uint32_t t=0;t<tokens;++t) {
                r.activations.insert(r.activations.end(),activation.begin(),activation.end());
                for(uint32_t k=0;k<r.picks;++k) r.routes.push_back({experts[k],t*r.picks+k});
            }
            requests.push_back(std::move(r));
        }
    }
    return requests;
}
}
