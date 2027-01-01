#include "basalt/core/native_expert_worker.hpp"
#include "basalt/core/expert_store.hpp"
#include "basalt/core/expert_prefill_worker.hpp"
#include "basalt/core/device.hpp"
#include "basalt/log.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include "basalt/platform/clock.hpp"
#include <cstring>
#include <limits>
#include <map>

namespace basalt::core {
namespace {
using Clock=std::chrono::steady_clock;
uint64_t us(Clock::time_point begin) {return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-begin).count();}
void cu(cudaError_t e) {if(e!=cudaSuccess) throw core::CudaError(cudaGetErrorString(e),(int)e);}
struct Metadata {
    unsigned long long ptr[kExpertComputeRows]{};
    int32_t start[kExpertComputeRows + 1]{},count=0,dst[kExpertComputeRows]{},tok[kExpertComputeRows]{};
};
struct Gpu {
    int device=0; cudaStream_t stream=nullptr;
    std::vector<void*> memory;
    float *x=nullptr,*out=nullptr,*host=nullptr;
    void *act=nullptr,*scratch=nullptr;
    Metadata* meta=nullptr;
    explicit Gpu(int d):device(d) {}
    ~Gpu() {
        if(cudaSetDevice(device)!=cudaSuccess) return;
        if(stream) cudaStreamSynchronize(stream);
        for(auto* p:memory) cudaFree(p);
        if(host) cudaFreeHost(host);
        if(stream) cudaStreamDestroy(stream);
    }
    void* alloc(size_t bytes) {void* p=nullptr; cu(cudaMalloc(&p,bytes));memory.push_back(p);return p;}
    void init(int width,size_t act_bytes,size_t scratch_bytes) {
        memory.reserve(5);
        cu(cudaSetDevice(device)); (void)core::device_info(device);
        cu(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        x=(float*)alloc((size_t)width*kExpertComputeTokens*sizeof(float));
        act=alloc(act_bytes*kExpertComputeTokens);scratch=alloc(scratch_bytes);
        size_t output_bytes=(size_t)width*kExpertComputeRows*sizeof(float);
        out=(float*)alloc(output_bytes);meta=(Metadata*)alloc(sizeof(Metadata));
        cu(cudaHostAlloc((void**)&host,output_bytes,cudaHostAllocPortable));
    }
};
struct WaitTotals {
    uint64_t batches=0, cpu_submit_us=0, cpu_finish_us=0, gpu_sync_us=0;
};
class Worker final:public core::ExpertWorkerExecutor {
public:
    Worker(NativeWorkerSpec spec, const ExpertStore& store): spec_(std::move(spec)), store_(store) {}
    ~Worker() override {
        for (size_t i=0;i<waits_.size();++i) {
            const auto& times=waits_[i];
            if (!times.batches) continue;
            basalt::log::info("basalt worker", "expert waits %s: batches %llu CPU submit %llu us CPU finish %llu us GPU sync %llu us",
                i ? "batched" : "single", (unsigned long long)times.batches, (unsigned long long)times.cpu_submit_us,
                (unsigned long long)times.cpu_finish_us, (unsigned long long)times.gpu_sync_us);
        }
    }
    void init() {
        if (spec_.width <= 0 || spec_.width > 16384 || spec_.hidden <= 0 || spec_.picks <= 0 ||
            spec_.picks > (int)kExpertComputePicks || spec_.experts < spec_.picks || spec_.layers.empty())
            throw std::runtime_error("unsupported worker geometry");
        formats_.resize(spec_.layers.size());
        layouts_.resize(spec_.layers.size());
        size_t act = 0, scratch = 0;
        for (size_t i = 0; i < spec_.layers.size(); ++i) {
            const auto& layer = spec_.layers[i];
            if (!layer.bytes) continue;
            std::string err;
            if (!kernels::cpu::native_fmt(layer.gu_type, layer.down_type, spec_.width, spec_.hidden,
                                          formats_[i], err, layer.swiglu_limit))
                throw std::runtime_error(err);
            layouts_[i] = kernels::native_expert_layout(layer.gu_type, layer.down_type, spec_.width,
                                                        spec_.hidden, layer.swiglu_limit);
            if (layouts_[i].bytes != layer.bytes) throw std::runtime_error("expert layout mismatch");
            act = std::max(act, kernels::native_expert_act_bytes(formats_[i]));
            scratch = std::max(scratch, kernels::native_expert_scratch_bytes(layouts_[i], kExpertComputeRows));
        }
        if (!act || !scratch) throw std::runtime_error("no routed expert layouts");
        for(const auto& p:store_.plan().pools) {
            if(p.gpu<0) pool_=std::make_unique<kernels::cpu::ExpertPool>(kernels::cpu::start_pool_workers(0,false,kernels::cpu::PoolAffinity::All),kernels::cpu::PoolAffinity::All);
            else {auto gpu=std::make_unique<Gpu>(p.gpu);gpu->init(spec_.width,act,scratch);gpus_.emplace(p.gpu,std::move(gpu));}
        }
    }
    bool execute(const core::ExpertComputeRequest& r,const std::atomic<bool>& cancel,core::ExpertComputeResult& out,std::string& err) override {
        out={};const auto begin=Clock::now();
        if(!core::validate_expert_compute(r,err)) return false;
        if (!store_.ready() || r.width != (uint32_t)spec_.width || r.picks > (uint32_t)spec_.picks ||
            r.layer >= spec_.layers.size() || !spec_.layers[r.layer].bytes) {
            err = "expert worker: weights or geometry unavailable";
            return false;
        }
        if (!r.weights.empty()) {
            if (!spec_.gpu_prefill) {err="expert worker: this model does not support GPU prefill";return false;}
            return prefill_.execute(store_, layouts_[r.layer], r, cancel, out, err);
        }
        core::ExpertComputeResult result;result.width=r.width;
        result.values.assign(r.routes.size()*r.width,std::numeric_limits<float>::quiet_NaN());
        std::map<uint32_t,core::ExpertResidentBlob> blobs;
        for(const auto& row:r.routes) {
            auto blob=store_.expert({core::ExpertSet::Main,r.layer,row.expert});
            if(row.expert>=(uint32_t)spec_.experts || !blob.data || blob.bytes!=layouts_[r.layer].bytes) {
                err="expert worker: request names an unowned expert";return false;
            }
            blobs.emplace(row.expert,blob);result.rows.push_back(row.row);
        }
        if(cancel.load()) {err="expert worker: cancelled";return false;}
        bool cpu_running=false;
        std::map<int,std::vector<size_t>> mapping;
        std::map<int,Metadata> metadata;
        std::vector<uint8_t> quant;
        std::array<kernels::cpu::ExpertJobMulti,kExpertComputeRows> jobs{}; int njobs=0;
        auto& waits=waits_[r.tokens>1];
        const auto drain=[&] {
            if(cpu_running) {
                const auto started=Clock::now();
                pool_->finish_split_multi_native();cpu_running=false;
                waits.cpu_finish_us+=us(started);
            }
            const auto started=Clock::now();
            cudaError_t first=cudaSuccess;
            for(const auto& [d,m]:mapping) {
                auto e=cudaSetDevice(d);
                if(e==cudaSuccess) e=cudaStreamSynchronize(gpus_.at(d)->stream);
                if(first==cudaSuccess && e!=cudaSuccess) first=e;
            }
            waits.gpu_sync_us+=us(started);
            cu(first); // Every other device must drain even when one reports failure.
        };
        try {
            const auto& fmt=formats_[r.layer];
            if(pool_) {
                quant.resize((size_t)r.tokens*fmt.act_bytes);
                for(uint32_t t=0;t<r.tokens;++t) kernels::cpu::native_quant_act(fmt,r.activations.data()+(size_t)t*r.width,quant.data()+(size_t)t*fmt.act_bytes);
            }
            for(const auto& [expert,blob]:blobs) {
                if(blob.gpu<0) {
                    kernels::cpu::ExpertJobMulti* job=nullptr;
                    for(size_t i=0;i<r.routes.size();++i) if(r.routes[i].expert==expert) {
                        if(!job || job->nt==kernels::cpu::MAXT) {job=&jobs[njobs++];job->blob=blob.data;}
                        job->nact[job->nt]=quant.data()+(size_t)(r.routes[i].row/r.picks)*fmt.act_bytes;
                        job->out[job->nt]=result.values.data()+i*r.width;++job->nt;++result.cpu_rows;
                    }
                } else {
                    auto& m=metadata[blob.gpu];auto& rows=mapping[blob.gpu];
                    m.ptr[m.count]=(unsigned long long)blob.data;m.start[m.count]=(int32_t)rows.size();
                    for(size_t i=0;i<r.routes.size();++i) if(r.routes[i].expert==expert) {
                        const size_t at=rows.size();m.dst[at]=(int32_t)at;m.tok[at]=(int32_t)(r.routes[i].row/r.picks);rows.push_back(i);++result.gpu_rows;
                    }
                    m.start[++m.count]=(int32_t)rows.size();
                }
            }
            result.prepare_us=us(begin); const auto submit=Clock::now();
            if(njobs) {
                cpu_running=pool_->start_split_multi_native(fmt,jobs.data(),njobs);
                waits.cpu_submit_us+=us(submit);
            }
            const size_t launch_rows = r.tokens<=8 ? 64 : kExpertComputeRows;
            for(const auto& [d,m]:metadata) {
                if(cancel.load()) break;
                auto& gpu=*gpus_.at(d);cu(cudaSetDevice(d));
                cu(cudaMemcpyAsync(gpu.x,r.activations.data(),r.activations.size()*4,cudaMemcpyHostToDevice,gpu.stream));
                cu(cudaMemcpyAsync(gpu.meta,&m,sizeof(m),cudaMemcpyHostToDevice,gpu.stream));
                kernels::native_expert_act_rows(fmt,gpu.x,r.tokens,gpu.act,gpu.stream);
                kernels::native_expert_grouped(layouts_[r.layer],gpu.meta->ptr,gpu.meta->start,&gpu.meta->count,
                    gpu.meta->dst,gpu.meta->tok,launch_rows,launch_rows,gpu.act,gpu.scratch,gpu.out,gpu.stream,m.count);
                cu(cudaGetLastError());
                cu(cudaMemcpyAsync(gpu.host,gpu.out,mapping[d].size()*r.width*4,cudaMemcpyDeviceToHost,gpu.stream));
            }
            result.submit_us=us(submit);const auto waiting=Clock::now();drain();result.drain_us=us(waiting);
            if(cancel.load()) {err="expert worker: cancelled";return false;}
            for(const auto& [d,rows]:mapping) for(size_t i=0;i<rows.size();++i)
                std::memcpy(result.values.data()+rows[i]*r.width,gpus_.at(d)->host+i*r.width,r.width*4);
            result.total_us=us(begin);
            if(!core::validate_expert_result(r,result,err)) return false;
            ++waits.batches;out=std::move(result);return true;
        } catch(const std::exception& e) {
            err=std::string("expert worker: ")+e.what();
            try {drain();} catch(const std::exception& cleanup) {err+="; drain: ";err+=cleanup.what();}
            return false;
        }
    }
private:
    ExpertPrefillWorker prefill_;
    std::array<WaitTotals,2> waits_{};
    NativeWorkerSpec spec_;
    const ExpertStore& store_;
    std::vector<kernels::cpu::NativeFmt> formats_;
    std::vector<kernels::NativeExpertLayout> layouts_;
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;
    std::map<int,std::unique_ptr<Gpu>> gpus_;
};
}
std::unique_ptr<ExpertWorkerExecutor> make_native_expert_worker(NativeWorkerSpec spec,
                                                               const ExpertStore& store, std::string& err) {
    try {
        auto worker = std::make_unique<Worker>(std::move(spec), store);
        worker->init();
        return worker;
    } catch (const std::exception& e) {
        err = std::string("expert worker: ") + e.what();
        return nullptr;
    }
}
}  // namespace basalt::core
