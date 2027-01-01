#include "models/glm5next/model.hpp"
#include "models/glm5next/expert_catalog.hpp"
#include "basalt/core/expert_cluster.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include <algorithm>
#include <cstring>
#include <limits>

namespace basalt::models::glm5next {
bool GlmModel::ensure_cluster(std::string& err) {
    if(cluster_) {
        if(!embeddings_.empty()) return true;
        err="glm5next: coordinator embedding admission did not finish";return false;
    }
    core::ExpertClusterConfig config;core::ExpertCatalog catalog;core::ModelFile file;
    if(!core::read_expert_cluster(req_.expert_cluster,config,err) || !read_expert_catalog(path_,catalog,err) ||
       !file.open(path_,err)) return false;
    if(file.range("meta").size()>(16u<<20)) {err="glm5next: cluster metadata exceeds 16 MiB";return false;}
    if(!file.load_meta(err)) return false;
    cluster_=core::open_expert_cluster(file,catalog,config,err);
    if(!cluster_) return false;
    const auto* embedding=pack_.find("token_embd.weight");
    const auto host=std::find_if(config.resources.begin(),config.resources.end(),
                               [&](const auto& h){return h.host==config.coordinator_host;});
    if(!embedding || !embedding->bytes || embedding->bytes>std::numeric_limits<size_t>::max() || host==config.resources.end()) {
        err="glm5next: invalid resident embedding geometry or coordinator host";return false;
    }
    platform::HostMemory memory;
    if(!platform::host_available_memory(memory) || memory.available<host->ram.reserved ||
       embedding->bytes>memory.available-host->ram.reserved) {
        err="glm5next: coordinator RAM reserve cannot admit resident embeddings";return false;
    }
    std::vector<uint8_t> embeddings((size_t)embedding->bytes);
    if(!platform::pread_all(read_fd_,embeddings.data(),embedding->bytes,embedding->offset)) {
        err="glm5next: cannot load resident token embeddings";return false;
    }
    if(!platform::host_available_memory(memory) || memory.available<host->ram.reserved) {
        err="glm5next: coordinator RAM reserve lost after embedding load";return false;
    }
    embeddings_=std::move(embeddings);
    basalt::log::info("basalt glm5next","resident token embeddings: bytes=%llu RAM_available=%llu RAM_reserve=%llu",
                      (unsigned long long)embedding->bytes,(unsigned long long)memory.available,
                      (unsigned long long)host->ram.reserved);
    basalt::log::info("basalt glm5next","expert cluster admitted %llu workers; coordinator holds no main expert weights",
                      (unsigned long long)config.workers.size());
    return true;
}
bool GlmModel::read_embedding_row(int32_t token,uint64_t row,void* out,std::string& err) const {
    const auto* embedding=pack_.find("token_embd.weight");
    if(!embedding || token<0 || !row || (uint64_t)token>embedding->bytes/row ||
       row>embedding->bytes-(uint64_t)token*row) {
        err="glm5next forward: embedding row exceeds its packed tensor";return false;
    }
    const uint64_t off=(uint64_t)token*row;
    if(!req_.expert_cluster.empty()) {
        if(embeddings_.size()!=embedding->bytes) {err="glm5next: coordinator embeddings are not resident";return false;}
        std::memcpy(out,embeddings_.data()+(size_t)off,(size_t)row);return true;
    }
    if(platform::pread_all(read_fd_,out,row,embedding->offset+off)) return true;
    err="glm5next forward: cannot read the embedding of token "+std::to_string(token);return false;
}
}
