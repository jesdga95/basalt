#include "basalt/core/expert_connection.hpp"
#include <cstdio>
#include <thread>
#include <stdexcept>
using namespace basalt;
namespace wire=core::expert_wire;
namespace {
int errors=0;void check(bool ok,const char* what){if(!ok){std::printf("FAIL: %s\n",what);++errors;}}
auto deadline(){return std::chrono::steady_clock::now()+std::chrono::seconds(3);}
core::ExpertWorkerIdentity identity(){core::ExpertWorkerIdentity i;i.host=1;i.expert_count=4;i.expert_bytes=4096;return i;}
core::ExpertComputeRequest request(){return {3,4,2,2,{{0,3},{1,0}},std::vector<float>(8,0.25f), {}, {}};}
struct Runtime:core::ExpertWeightLoader,core::ExpertWorkerExecutor {
    int mode=0;bool resident=false;std::atomic<bool> entered{false},cancelled{false};
    bool load(const std::atomic<bool>&,core::ExpertLoadReport& r,std::string&) override {
        resident=true;r.status=core::ExpertLoadStatus::Loaded;r.source_bytes=4096;r.pools={{-1,4,4096,4096,0,4096,0,0}};return true;
    }
    void unload() noexcept override {resident=false;}
    bool execute(const core::ExpertComputeRequest& q,const std::atomic<bool>& cancel,core::ExpertComputeResult& r,std::string& err) override {
        entered.store(true);
        if(mode==1) {err="mock execution error";return false;}
        if(mode==2) throw std::runtime_error("mock execution exception");
        if(mode==4) {while(!cancel.load()) std::this_thread::yield();cancelled.store(true);return false;}
        r.width=q.width;r.cpu_rows=(uint32_t)q.routes.size();
        for(const auto& row:q.routes) {r.rows.push_back(row.row);for(uint32_t c=0;c<q.width;++c) r.values.push_back(q.activations[(row.row/q.picks)*q.width+c]+row.expert);}
        if(mode==3) r.rows[0]=1;
        return true;
    }
};
struct Pair {
    platform::TcpListener listener;platform::TcpStream a,b;std::string err;
    bool open(){return listener.open({"127.0.0.1",0},err)&&a.connect({"127.0.0.1",listener.port()},deadline(),err)&&listener.accept(b,deadline(),err);}
};
}
int main(){
    for(int mode=0;mode<4;++mode) {
        Pair p;if(!p.open()){check(false,"connect");continue;}
        Runtime runtime;runtime.mode=mode;bool served=false;std::string detail;
        std::thread worker([&]{served=core::serve_expert_control(p.b,identity(),detail,&runtime,&runtime);p.b.close();});
        core::ExpertControlReport report;int observed=0;
        bool ok=core::check_expert_control(p.a,identity(),report,p.err,true,{request()},[&](const auto& sample,std::string&){
            ++observed;check(sample.result.rows==std::vector<uint32_t>({3,0}),"global row IDs survive TCP");
            check(sample.result.values[0]==0.25f && sample.result.values[4]==1.25f,"unweighted result values survive TCP");return true;});
        p.a.close();worker.join();
        check(ok==(mode==0) && served==(mode==0),"execute success/error/throw/bad coverage");
        check(observed==(mode==0?1:0) && !runtime.resident,"no bad output published; weights always released");
    }
    for(int mode=0;mode<3;++mode) {
        Pair p;if(!p.open()){check(false,"cancel connect");continue;}
        Runtime runtime;runtime.mode=4;bool served=false;std::string detail;
        std::thread worker([&]{served=core::serve_expert_control(p.b,identity(),detail,&runtime,&runtime);p.b.close();});
        wire::Session session{};session[0]=7;wire::Frame f{{wire::Kind::Hello,wire::kIdentityBytes,session,0},core::encode_expert_identity(identity())},reply;
        check(wire::send(p.a,f,deadline(),p.err)&&wire::receive(p.a,reply,deadline(),p.err),"compute handshake");
        if(mode!=2) {f={{wire::Kind::Load,0,session,1},{}};check(wire::send(p.a,f,deadline(),p.err)&&wire::receive(p.a,reply,deadline(),p.err),"compute load");}
        f={{wire::Kind::Execute,0,session,2},core::encode_expert_compute(request())};f.header.bytes=(uint32_t)f.payload.size();
        check(wire::send(p.a,f,deadline(),p.err),"send execute");
        if(mode==2) check(wire::receive(p.a,reply,deadline(),p.err)&&reply.header.kind==wire::Kind::Error,"execution before admission refused");
        else {
            const auto limit=deadline();while(!runtime.entered.load()&&std::chrono::steady_clock::now()<limit) std::this_thread::yield();
            check(runtime.entered.load(),"compute entered");
            if(mode==0) p.a.shutdown();
            else {f={{wire::Kind::Ping,0,session,3},{}};check(wire::send(p.a,f,deadline(),p.err),"pipelined input");}
        }
        worker.join();p.a.close();
        check(!served && !runtime.resident,"disconnect/pipeline/not-loaded fails and unloads");
        if(mode!=2) check(runtime.cancelled.load(),"compute observes cancellation before cleanup");
    }
    std::printf("expert compute connection: %d failures\n",errors);return errors?1:0;
}
