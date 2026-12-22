#include "models/glm5next/forward.hpp"
#include "models/glm5next/forward_scratch.hpp"
#include "models/glm5next/model.hpp"
#include "models/glm5next/session.hpp"
#include "models/glm5next/kernels/expert_sum.hpp"
#include "basalt/core/expert_cluster.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/core/progress.hpp"
#include <algorithm>

namespace basalt::models::glm5next {
bool GlmForward::cluster_mlp(int layer,const float* normed,int T,float clamp_shared,std::string& err) {
    const int E=geo_.n_embd,K=geo_.n_used;const auto stream=session_.stream();
    if(!pin_rows(T,err) ||
       !ck(cudaMemcpyAsync(h_ids_,s_->rids,(size_t)T*K*sizeof(int32_t),cudaMemcpyDeviceToHost,stream),"cluster routes",err) ||
       !ck(cudaMemcpyAsync(h_x_,normed,(size_t)T*E*sizeof(float),cudaMemcpyDeviceToHost,stream),"cluster activations",err) ||
       !ck(core::window_sync::host_sync(stream),"cluster inputs",err)) return false;
    // The shared expert overlaps the remote rows, then uses the same final addition as the local path.
    if(!shared_rows(layer,normed,T,clamp_shared,err)) return false;
    for(int t0=0;t0<T;t0+=kExpertRows) {
        const int nt=std::min(kExpertRows,T-t0);
        core::ExpertComputeRequest request;request.layer=(uint32_t)layer;request.width=(uint32_t)E;
        request.tokens=(uint32_t)nt;request.picks=(uint32_t)K;
        request.activations.assign(h_x_+(size_t)t0*E,h_x_+(size_t)(t0+nt)*E);
        for(int r=0;r<nt*K;++r) request.routes.push_back({(uint32_t)h_ids_[(size_t)t0*K+r],(uint32_t)r});
        std::vector<float> rows;
        if(!model_.cluster()->execute(request,rows,err)) return false;
        if(!ck(cudaMemcpyAsync(ex_rows_,rows.data(),rows.size()*sizeof(float),cudaMemcpyHostToDevice,stream),"cluster result rows",err)) return false;
        RowPtrs pointers{};
        for(int r=0;r<nt*K;++r) pointers.p[r]=ex_rows_+(size_t)r*E;
        weighted_sum_block(pointers,s_->rweights+(size_t)t0*K,nt,K,E,s_->ffn_out+(size_t)t0*E,stream);
        // Drain before either the host result vector or the bounded device row buffer is reused.
        if(!ck(core::window_sync::host_sync(stream),"cluster reduction",err)) return false;
        core::progress_beat();
    }
    add_shared(T);return true;
}
}
