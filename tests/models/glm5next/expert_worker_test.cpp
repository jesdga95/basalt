#include "models/glm5next/expert_worker.hpp"
#include "models/glm5next/expert_catalog.hpp"
#include "models/glm5next/pack.hpp"
#include "basalt/core/device.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include "basalt/platform/clock.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>

using namespace basalt;
namespace glm=basalt::models::glm5next;
namespace {
int errors=0;
void check(bool ok,const char* what){if(!ok){std::printf("FAIL: %s\n",what);++errors;}}
void cu(cudaError_t e){if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
struct ReferenceGpu {
    int device;std::vector<void*> allocations;
    float *x,*out;void *blob,*act,*scratch;
    unsigned long long* ptr;int32_t *start,*count,*row,*tok;
    explicit ReferenceGpu(int d):device(d){}
    ~ReferenceGpu(){cudaSetDevice(device);for(auto p:allocations) cudaFree(p);}
    void* alloc(size_t n){void* p=nullptr;cu(cudaMalloc(&p,n));allocations.push_back(p);return p;}
    void init(int width,size_t bytes,size_t act_bytes,size_t scratch_bytes){
        cu(cudaSetDevice(device));blob=alloc(bytes);x=(float*)alloc(width*4);out=(float*)alloc(width*4);
        act=alloc(act_bytes);scratch=alloc(scratch_bytes);ptr=(unsigned long long*)alloc(8);
        start=(int32_t*)alloc(8);count=(int32_t*)alloc(4);row=(int32_t*)alloc(4);tok=(int32_t*)alloc(4);
        unsigned long long p=(unsigned long long)blob;int32_t one=1,zero=0,starts[]={0,1};
        cu(cudaMemcpy(ptr,&p,8,cudaMemcpyHostToDevice));cu(cudaMemcpy(start,starts,8,cudaMemcpyHostToDevice));
        cu(cudaMemcpy(count,&one,4,cudaMemcpyHostToDevice));cu(cudaMemcpy(row,&zero,4,cudaMemcpyHostToDevice));cu(cudaMemcpy(tok,&zero,4,cudaMemcpyHostToDevice));
    }
    void run(const kernels::cpu::NativeFmt& fmt,const std::vector<uint8_t>& source,const float* input,float* output){
        cu(cudaSetDevice(device));cu(cudaMemcpy(blob,source.data(),source.size(),cudaMemcpyHostToDevice));
        cu(cudaMemcpy(x,input,(size_t)fmt.n_embd*4,cudaMemcpyHostToDevice));
        const auto layout=kernels::native_expert_layout(fmt.gu_type,fmt.d_type,fmt.n_embd,fmt.n_ff,fmt.swiglu_limit);
        kernels::native_expert_act_rows(fmt,x,1,act,nullptr);
        kernels::native_expert_grouped(layout,ptr,start,count,row,tok,1,1,act,scratch,out,nullptr,1);
        cu(cudaGetLastError());cu(cudaMemcpy(output,out,(size_t)fmt.n_embd*4,cudaMemcpyDeviceToHost));
    }
};
void cpu_reference(const kernels::cpu::NativeFmt& f,const std::vector<uint8_t>& blob,const float* x,float* output){
    std::vector<uint8_t> act(f.act_bytes),hq(f.h_bytes);std::vector<float> ff(f.n_ff);
    kernels::cpu::native_quant_act(f,x,act.data());const void* a[]={act.data()};float* hidden[]={ff.data()};
    kernels::cpu::native_gu_rows(f,blob.data(),a,1,hidden,0,(int)f.n_ff);
    kernels::cpu::native_quant_h(f,ff.data(),hq.data());const void* h[]={hq.data()};float* out[]={output};
    kernels::cpu::native_down_rows(f,blob.data(),h,1,out,0,(int)f.n_embd);
}
}
int main(int argc,char** argv){
    const char* path=argc>1?argv[1]:std::getenv("GLM5NEXT_TINY_PACK");
    if(!path || core::device_count()==0) return 77;
    try {
        std::string err;glm::Pack pack;check(glm::open_pack(path,pack,err),err.c_str());if(errors)return 1;
        core::ExpertCatalog catalog;check(glm::read_expert_catalog(path,catalog,err),err.c_str());if(errors)return 1;
        const auto& g=pack.geo;const int cards=std::min(2,core::device_count());
        std::vector<uint32_t> layers;
        for(const auto& b:catalog.experts) if(b.key.set==core::ExpertSet::Main && (layers.empty() || layers.back()!=b.key.layer)) layers.push_back(b.key.layer);
        std::set<uint32_t> selected{layers.front(),layers[layers.size()/2],layers.back()};
        core::ExpertCatalog subset;core::ExpertPlacement homes;
        for(const auto& b:catalog.experts) if(b.key.set==core::ExpertSet::Main && selected.count(b.key.layer) && b.key.expert<8) {
            subset.experts.push_back(b);homes.owners.push_back({b.key,{0,(int32_t)(b.key.expert%(cards+1))-1}});
        }
        core::ExpertHostBudget host{0,{2ull<<30,0},{}};
        for(int d=0;d<cards;++d) host.gpus.push_back({d,{512ull<<20,0}});
        core::ExpertLoadPlan plan;check(core::expert_load_plan(pack.file.file_bytes(),subset,{host},homes,0,plan,err),err.c_str());if(errors)return 1;
        core::ExpertStore store(path,plan);auto worker=glm::make_expert_worker(path,store,err);check(worker!=nullptr,err.c_str());if(errors)return 1;
        std::atomic<bool> cancel{false};core::ExpertLoadReport load;
        check(store.load(cancel,load,err),err.c_str());if(errors)return 1;
        std::map<core::ExpertKey,std::vector<uint8_t>> source;
        size_t max_blob=0,max_act=0,max_scratch=0;
        for(const auto& b:subset.experts){
            auto& bytes=source[b.key];bytes.resize(b.bytes);
            check(core::read_range_at(core::FileRange(path),b.file_offset,bytes.data(),b.bytes,err),err.c_str());max_blob=std::max<size_t>(max_blob,b.bytes);
        }
        std::map<uint32_t,kernels::cpu::NativeFmt> formats;
        for(auto l:selected){
            const auto& e=pack.experts[l];auto& f=formats[l];const float clamp=l<g.clamp_exp.size()?g.clamp_exp[l]:0;
            check(kernels::cpu::native_fmt(e.gu_type,e.d_type,g.n_embd,g.n_ff_exp,f,err,clamp),err.c_str());
            max_act=std::max(max_act,kernels::native_expert_act_bytes(f));
            max_scratch=std::max(max_scratch,kernels::native_expert_scratch_bytes(kernels::native_expert_layout(e.gu_type,e.d_type,g.n_embd,g.n_ff_exp,clamp),1));
        }
        std::vector<std::unique_ptr<ReferenceGpu>> refs;
        for(int d=0;d<cards;++d){auto ref=std::make_unique<ReferenceGpu>(d);ref->init(g.n_embd,max_blob,max_act,max_scratch);refs.push_back(std::move(ref));}
        uint64_t checked=0;double max_error=0;const auto begin=std::chrono::steady_clock::now();
        for(auto layer:selected) for(uint32_t nt:{1u,2u,4u,8u}) for(uint32_t offset:{0u,1u,2u}) {
            core::ExpertComputeRequest r;r.layer=layer;r.width=g.n_embd;r.tokens=nt;r.picks=std::min(8,g.n_used);
            std::vector<float> x(g.n_embd);for(size_t c=0;c<x.size();++c)x[c]=(float)(int(c*31%129)-64)/64.f;
            for(uint32_t t=0;t<nt;++t){r.activations.insert(r.activations.end(),x.begin(),x.end());for(uint32_t k=0;k<r.picks;++k)r.routes.push_back({(k+offset)%8,t*r.picks+k});}
            if(offset) for(uint32_t t=0;t<nt;++t) for(uint32_t c=0;c<r.width;++c)
                r.activations[(size_t)t*r.width+c]*=t==nt-1?32.f:1.f+0.5f*t;
            if(offset==2 && r.routes.size()>2) {r.routes.erase(r.routes.begin()+1,r.routes.end()-1);std::reverse(r.routes.begin(),r.routes.end());}
            core::ExpertComputeResult result;check(worker->execute(r,cancel,result,err),err.c_str());if(errors)return 1;
            for(size_t i=0;i<r.routes.size();++i){
                const auto key=core::ExpertKey{core::ExpertSet::Main,layer,r.routes[i].expert};const auto blob=store.expert(key);
                std::vector<float> expected(g.n_embd);const auto* input=r.activations.data()+(r.routes[i].row/r.picks)*r.width;
                if(blob.gpu<0)cpu_reference(formats[layer],source[key],input,expected.data());else refs[blob.gpu]->run(formats[layer],source[key],input,expected.data());
                const float* actual=result.values.data()+i*r.width;
                for(size_t c=0;c<expected.size();++c)max_error=std::max(max_error,(double)std::fabs(expected[c]-actual[c]));
                check(!std::memcmp(expected.data(),actual,expected.size()*4),"worker row bitwise matches independent native call at fixed placement");++checked;
            }
        }
        core::ExpertComputeRequest bad{layers.front(),(uint32_t)g.n_embd,1,1,{{999999,0}},std::vector<float>(g.n_embd,0.5f), {}, {}};
        core::ExpertComputeResult result;check(!worker->execute(bad,cancel,result,err)&&result.values.empty(),"unowned ID publishes nothing");
        bad.routes[0].expert=0;cancel.store(true);check(!worker->execute(bad,cancel,result,err)&&result.values.empty(),"pre-cancelled compute publishes nothing");
        cancel.store(false);check(worker->execute(bad,cancel,result,err),"next request succeeds after refusal/cancellation");
        worker.reset();store.unload();
        std::printf("worker parity: %llu rows, max absolute error %.9g, %d failures, %.3f s\n",(unsigned long long)checked,max_error,errors,std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count());
    }catch(const std::exception& e){std::printf("FAIL: %s\n",e.what());return 1;}
    return errors?1:0;
}
