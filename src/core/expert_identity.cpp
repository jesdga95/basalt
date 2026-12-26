#include "basalt/core/expert_identity.hpp"
#include "basalt/core/expert_wire.hpp"
#include <algorithm>
#include "basalt_git.h"
#include "basalt_version.h"

namespace basalt::core {
std::vector<uint8_t> encode_expert_identity(const ExpertWorkerIdentity& i) {
    std::vector<uint8_t> out;
    for (const auto* digest : {&i.pack, &i.meta, &i.catalog, &i.owners}) out.insert(out.end(),digest->begin(),digest->end());
    expert_wire::append_u32(out,i.host);
    expert_wire::append_u64(out,i.expert_count);
    expert_wire::append_u64(out,i.expert_bytes);
    std::string build = "v" BASALT_VERSION;
    if (std::string(BASALT_BENCH_GIT) != "unknown")
        build += std::string(" (") + BASALT_BENCH_GIT + (BASALT_BENCH_DIRTY ? "-dirty)" : ")");
    const auto digest = sha256(reinterpret_cast<const uint8_t*>(build.data()), build.size());
    out.insert(out.end(), digest.begin(), digest.end());
    return out;
}
bool expert_worker_identity(const ModelFile& file, const ExpertCatalog& catalog,
                             const std::vector<ExpertHostBudget>& hosts, uint32_t host,
                             ExpertWorkerIdentity& out, std::string& err, ExpertPlacement* planned) {
    out={};
    if(planned) *planned={};
    if (std::none_of(hosts.begin(),hosts.end(),[&](const auto& h){return h.host==host;})) {
        err="worker identity: host absent from resource snapshot"; return false;
    }
    if (std::all_of(catalog.layout_identity.begin(),catalog.layout_identity.end(),[](uint8_t b){return b==0;})) {
        err="worker identity: adapter supplied no layout identity"; return false;
    }
    ExpertCatalog main;
    for (const auto& blob : catalog.experts) if (blob.key.set==ExpertSet::Main) main.experts.push_back(blob);
    if (main.experts.empty()) { err="worker identity: no main experts"; return false; }
    ExpertPlacement placement;
    if (!plan_experts(main,hosts,placement,err)) return false;
    std::vector<uint8_t> header,meta;
    const auto meta_range=file.range("meta");
    if (meta_range.empty() || meta_range.size()>(16u<<20)) { err="worker identity: metadata exceeds 16 MiB"; return false; }
    if (!read_range(FileRange(file.path(),0,kHeaderBytes),header,err) || !read_range(meta_range,meta,err)) return false;
    ExpertWorkerIdentity identity;
    identity.pack=sha256(header.data(),header.size());
    identity.meta=sha256(meta.data(),meta.size());
    auto sorted=catalog.experts;
    std::sort(sorted.begin(),sorted.end(),[](const auto& a,const auto& b){return a.key<b.key;});
    std::vector<uint8_t> bytes(catalog.layout_identity.begin(),catalog.layout_identity.end());
    expert_wire::append_u64(bytes,sorted.size());
    for (const auto& blob : sorted) {
        expert_wire::append_u32(bytes,(uint32_t)blob.key.set);
        expert_wire::append_u32(bytes,blob.key.layer);
        expert_wire::append_u32(bytes,blob.key.expert);
        expert_wire::append_u64(bytes,blob.bytes);
    }
    identity.catalog=sha256(bytes.data(),bytes.size());
    bytes.clear();
    expert_wire::append_u64(bytes,placement.owners.size());
    for (const auto& owner : placement.owners) {
        expert_wire::append_u32(bytes,(uint32_t)owner.key.set);
        expert_wire::append_u32(bytes,owner.key.layer);
        expert_wire::append_u32(bytes,owner.key.expert);
        expert_wire::append_u32(bytes,owner.location.host);
        expert_wire::append_u32(bytes,(uint32_t)owner.location.gpu);
        if (owner.location.host==host) {
            ++identity.expert_count;
            const auto b=std::lower_bound(sorted.begin(),sorted.end(),owner.key,[](const auto& blob,const auto& key){return blob.key<key;});
            identity.expert_bytes+=b->bytes; // Planner checked coverage and total byte overflow.
        }
    }
    identity.owners=sha256(bytes.data(),bytes.size());
    identity.host=host;
    out=identity;
    if (planned) *planned=std::move(placement);
    return true;
}
}  // namespace basalt::core
