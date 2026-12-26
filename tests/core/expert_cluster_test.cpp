#include "basalt/core/expert_cluster.hpp"
#include "basalt/core/expert_connection.hpp"
#include <atomic>
#include <cstdio>
#include <thread>

using namespace basalt;
namespace {
int errors=0;
void check(bool ok,const char* what) {if(!ok) {std::printf("FAIL: %s\n",what);++errors;}}
auto deadline() {return std::chrono::steady_clock::now()+std::chrono::seconds(5);}
struct Group { std::atomic<int> entered{0}; };
struct Runtime : core::ExpertWeightLoader,core::ExpertWorkerExecutor {
    Group& group;int host,mode;
    std::atomic<bool> resident{false},cancelled{false};
    Runtime(Group& g,int h,int m):group(g),host(h),mode(m) {}
    bool load(const std::atomic<bool>& cancel,core::ExpertLoadReport& report,std::string&) override {
        if(mode==3 && host==1) {
            const auto limit=std::chrono::steady_clock::now()+std::chrono::seconds(31);
            while(!cancel.load() && std::chrono::steady_clock::now()<limit)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            if(cancel.load()) return false;
        }
        if(mode==2 && host==0) {
            group.entered.fetch_add(1);
            const auto limit=deadline();
            while(!cancel.load() && std::chrono::steady_clock::now()<limit) std::this_thread::yield();
            cancelled.store(cancel.load());return false;
        }
        resident.store(true);report.status=core::ExpertLoadStatus::Loaded;report.source_bytes=8;
        report.pools={{-1,2,128,8,0,128,0,0}};return true;
    }
    void unload() noexcept override {resident.store(false);}
    bool execute(const core::ExpertComputeRequest& request,const std::atomic<bool>& cancel,
                 core::ExpertComputeResult& result,std::string& err) override {
        if(mode==1 && host==0) {
            group.entered.fetch_add(1);
            const auto limit=deadline();
            while(!cancel.load() && std::chrono::steady_clock::now()<limit) std::this_thread::yield();
            cancelled.store(cancel.load());err="cancelled pending peer";return false;
        }
        if(mode==1 && host==1) {
            const auto limit=deadline();
            while(!group.entered.load() && std::chrono::steady_clock::now()<limit) std::this_thread::yield();
            err="synthetic compute failure";return false;
        }
        // The first batch can complete only if both hosts were dispatched concurrently.
        if(group.entered.load()<2) {
            group.entered.fetch_add(1);const auto limit=deadline();
            while(group.entered.load()<2 && !cancel.load() && std::chrono::steady_clock::now()<limit) std::this_thread::yield();
            if(group.entered.load()<2) {err="hosts were serialized";return false;}
        }
        if (!request.weights.empty()) {
            result.width = request.width;
            result.gpu_rows = (uint32_t) request.routes.size();
            result.values.assign(request.activations.size(), 0.f);
            for (uint32_t t = 0; t < request.tokens; ++t) result.rows.push_back(t);
            for (size_t i = 0; i < request.routes.size(); ++i) {
                const auto& route = request.routes[i];
                if ((int)(route.expert % 2) != host) return false;
                const size_t offset = (route.row / request.picks) * request.width;
                for (uint32_t c = 0; c < request.width; ++c)
                    result.values[offset+c] += request.weights[i] * (request.activations[offset+c] + route.expert * 8.f);
            }
            return true;
        }
        result.width=request.width;result.cpu_rows=(uint32_t)request.routes.size();
        for(const auto& route:request.routes) {
            if((int)(route.expert%2)!=host) {err="wrong owner";return false;}
            result.rows.push_back(route.row);
            for(uint32_t c=0;c<request.width;++c)
                result.values.push_back(request.activations[(route.row/request.picks)*request.width+c]+route.expert*8.f);
        }
        return true;
    }
};
core::ExpertComputeRequest request(uint32_t tokens) {
    core::ExpertComputeRequest r;r.layer=3;r.width=4;r.tokens=tokens;r.picks=2;
    for(uint32_t t=0;t<tokens;++t) {
        for(uint32_t c=0;c<r.width;++c) r.activations.push_back((float)(t*4+c)/16);
        for(uint32_t k=0;k<2;++k) r.routes.push_back({(t+k)%4,t*2+k});
    }
    return r;
}
}
int main() {
    for(int mode=0;mode<4;++mode) {
        Group group;Runtime a(group,0,mode),b(group,1,mode);
        platform::TcpListener listeners[2];std::string err;
        check(listeners[0].open({"127.0.0.1",0},err) && listeners[1].open({"127.0.0.1",0},err),"listeners");
        core::ExpertCatalog catalog;catalog.width=4;catalog.picks=2;
        core::ExpertPlacement placement;std::vector<core::ExpertWorkerBinding> bindings;
        for(uint32_t i=0;i<4;++i) {
            core::ExpertKey key{core::ExpertSet::Main,3,i};
            catalog.experts.push_back({key,4,i*4});placement.owners.push_back({key,{i%2,-1}});
        }
        for(uint32_t h=0;h<2;++h) {
            core::ExpertWorkerIdentity id;id.host=h;id.expert_count=2;id.expert_bytes=8;
            bindings.push_back({id,{"127.0.0.1",listeners[h].port()}});
        }
        std::atomic<bool> served[2];served[0]=false;served[1]=false;
        std::thread workers[2];Runtime* runtimes[]={&a,&b};
        for(int h=0;h<2;++h) workers[h]=std::thread([&,h] {
            platform::TcpStream stream;std::string detail;auto id=bindings[(size_t)h].identity;
            if(mode==2 && h==1) id.pack[0]=1;
            if(mode==2 && h==1) {
                const auto limit=deadline();
                while(!group.entered.load() && std::chrono::steady_clock::now()<limit) std::this_thread::yield();
            }
            if(listeners[h].accept(stream,deadline(),detail))
                served[h].store(core::serve_expert_control(stream,id,detail,runtimes[h],runtimes[h]));
        });
        auto cluster=core::ExpertCluster::connect(bindings,placement,catalog,err);
        if(!cluster && mode!=2) std::printf("admission: %s\n",err.c_str());
        if(mode==2) check(!cluster,"foreign identity refuses whole cluster");
        else {
            check((bool)cluster,"cluster admission");
            if(cluster) {
                for(uint32_t width:{1u,2u,4u,8u,1u}) {
                    auto r=request(width);std::vector<float> rows{999};
                    const bool ok=cluster->execute(r,rows,err);
                    if(mode==1) {check(!ok && rows.empty(),"failed batch publishes no rows");break;}
                    check(ok && rows.size()==(size_t)width*2*4,"complete row matrix");
                    if(ok) for(size_t i=0;i<r.routes.size();++i) for(uint32_t c=0;c<r.width;++c)
                        check(rows[i*r.width+c]==r.activations[(i/r.picks)*r.width+c]+r.routes[i].expert*8.f,
                              "native rows scatter into original token/pick order");
                }
                if(mode==0 || mode==3) {
                    auto bad=request(1);bad.routes[0].expert=99;std::vector<float> rows{999};
                    check(!cluster->execute(bad,rows,err) && rows.empty(),"unowned expert refused before dispatch");
                    bad=request(1);bad.routes[1].row=0;
                    check(!cluster->execute(bad,rows,err) && rows.empty(),"duplicate row refused before dispatch");
                    auto only=request(1);only.routes[1].expert=2;
                    check(cluster->execute(only,rows,err),"host with no selected rows is skipped");
                    const auto stats=cluster->stats();check(stats.batches==6 && stats.cpu_rows==34 && stats.gpu_rows==0,"accounting");
                    // Exercise the same two TCP workers across the prompt threshold and a full DeepSeek chunk.
                    for (uint32_t count : {128u, 129u, core::kExpertPrefillTokens}) {
                        auto prompt = request(count);
                        for (const auto& route : prompt.routes)
                            prompt.weights.push_back(route.row % 2 ? 0.75f : 0.25f);
                        std::vector<float> expected(prompt.activations.size(), 0.f);
                        for (uint32_t t = 0; t < count; ++t)
                            for (uint32_t k = 0; k < prompt.picks; ++k) {
                                const size_t i = t * prompt.picks + k;
                                for (uint32_t c = 0; c < prompt.width; ++c) {
                                    const size_t j = t * prompt.width + c;
                                    expected[j] += prompt.weights[i] * (prompt.activations[j] + prompt.routes[i].expert * 8.f);
                                }
                            }
                        check(cluster->execute(prompt, rows, err) && rows == expected,
                              "batched prefill matches per-token weighted outputs across both workers");
                    }
                } else {
                    std::vector<float> rows;
                    check(!cluster->execute(request(1),rows,err),"failed cluster cannot replay");
                }
            }
        }
        cluster.reset();for(auto& worker:workers) worker.join();
        check(!a.resident.load() && !b.resident.load(),"all weights released after close/failure");
        if(mode==0 || mode==3) check(served[0] && served[1],"clean close on both workers");
        if(mode==1) check(a.cancelled.load(),"peer failure cancels and drains outstanding writer");
        if(mode==2) check(a.cancelled.load(),"identity failure cancels concurrent loading");
    }
    std::printf("expert cluster: %d failures\n",errors);return errors?1:0;
}
