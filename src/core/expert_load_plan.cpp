#include "basalt/core/expert_load_plan.hpp"
#include <algorithm>
#include <limits>
#include <map>

namespace basalt::core {
namespace {
bool fail(std::string& err, const char* message) { err=std::string("expert load: ")+message; return false; }
bool round(uint64_t n, uint64_t align, uint64_t& result) {
    if(n>UINT64_MAX-(align-1)) return false;
    result=(n+align-1)&~(align-1); return true;
}
}
bool expert_load_plan(uint64_t file_bytes,const ExpertCatalog& catalog,const std::vector<ExpertHostBudget>& hosts,
                       const ExpertPlacement& placement,uint32_t host,ExpertLoadPlan& out,std::string& err) {
    out={};
    if(!placement.replicas.empty()) return fail(err,"replicas require a separately bound loading contract");
    ExpertCatalog main;
    std::map<ExpertKey,ExpertBlob> blobs;
    for(const auto& blob:catalog.experts) if(blob.key.set==ExpertSet::Main) {
        main.experts.push_back(blob); blobs.emplace(blob.key,blob);
    }
    std::vector<ExpertMemoryUse> usage;
    if(!validate_expert_placement(main,hosts,placement,usage,err)) return false;
    const auto found=std::find_if(hosts.begin(),hosts.end(),[&](const auto& h){return h.host==host;});
    if(found==hosts.end()) return fail(err,"host absent from snapshot");
    ExpertLoadPlan plan;
    plan.host=host; plan.file_bytes=file_bytes; plan.ram_reserved=found->ram.reserved;
    for(const auto& use:usage) if(use.location.host==host && use.bytes) {
        uint64_t bytes=0;
        // Pool allocations commit pages; charge their trailing padding in addition to per-expert alignment.
        if(!round(use.bytes,use.location.gpu<0?4096:2ull<<20,bytes)) return fail(err,"pool allocation size overflow");
        uint64_t reserved=found->ram.reserved, available=found->ram.available;
        if(use.location.gpu>=0) for(const auto& gpu:found->gpus) if(gpu.gpu==use.location.gpu) {
            reserved=gpu.memory.reserved; available=gpu.memory.available;
        }
        if(bytes>available-reserved) return fail(err,"page-rounded pool exceeds the snapshot budget");
        plan.pools.push_back({use.location.gpu,bytes,0,0,reserved});
    }
    std::vector<uint64_t> cursor(plan.pools.size());
    for(const auto& owner:placement.owners) if(owner.location.host==host) {
        const auto& blob=blobs.at(owner.key);
        if(blob.file_offset>file_bytes || blob.bytes>file_bytes-blob.file_offset) return fail(err,"expert source exceeds pack bounds");
        const auto p=std::find_if(plan.pools.begin(),plan.pools.end(),[&](const auto& pool){return pool.gpu==owner.location.gpu;});
        if(p==plan.pools.end()) return fail(err,"owner has no allocation pool");
        const size_t index=(size_t)(p-plan.pools.begin());
        uint64_t bytes=0;
        if(!expert_allocation_bytes(blob.bytes,owner.location,bytes) || cursor[index]>p->bytes || bytes>p->bytes-cursor[index])
            return fail(err,"expert destination exceeds pool");
        plan.entries.push_back({blob.key,(uint32_t)index,blob.file_offset,cursor[index],blob.bytes});
        cursor[index]+=bytes; p->source_bytes+=blob.bytes; ++p->experts;
    }
    std::sort(plan.entries.begin(),plan.entries.end(),[](const auto& a,const auto& b){return a.file_offset<b.file_offset;});
    for(size_t i=1;i<plan.entries.size();++i) {
        const auto& previous=plan.entries[i-1];
        if(plan.entries[i].file_offset<previous.file_offset+previous.bytes) return fail(err,"overlapping expert source ranges");
    }
    out=std::move(plan); return true;
}
bool admit_expert_load(const ExpertLoadPlan& plan,const std::vector<ExpertLiveMemory>& live,std::string& err) {
    std::map<int32_t,uint64_t> available;
    for(const auto& memory:live) if(memory.gpu < -1 || !available.emplace(memory.gpu,memory.available).second)
        return fail(err,"invalid or duplicate live memory pool");
    uint64_t ram=kExpertLoadStartupRam;
    for(const auto& pool:plan.pools) {
        if(pool.gpu<0) {
            if(pool.bytes>UINT64_MAX-ram) return fail(err,"RAM requirement overflow");
            ram+=pool.bytes;
        } else {
            const auto a=available.find(pool.gpu);
            if(a==available.end() || a->second<pool.reserved || pool.bytes>a->second-pool.reserved) {
                err="expert load: GPU "+std::to_string(pool.gpu)+" needs "+std::to_string(pool.bytes)+
                    " expert bytes plus "+std::to_string(pool.reserved)+" reserve; live available "+
                    std::to_string(a==available.end()?0:a->second); return false;
            }
        }
    }
    const auto a=available.find(-1);
    if(a==available.end() || a->second<plan.ram_reserved || ram>a->second-plan.ram_reserved) {
        err="expert load: RAM needs "+std::to_string(ram)+" load bytes plus "+std::to_string(plan.ram_reserved)+
            " reserve; live available "+std::to_string(a==available.end()?0:a->second); return false;
    }
    return true;
}
}  // namespace basalt::core
