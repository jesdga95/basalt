#include "basalt/core/expert_client.hpp"
#include <cstdio>
#include <thread>

using namespace basalt;
namespace wire=core::expert_wire;
namespace {
int failures=0;
void check(bool ok,const char* label) {if(!ok) {std::printf("FAIL: %s\n",label);++failures;}}
auto deadline() {return std::chrono::steady_clock::now()+std::chrono::seconds(5);}
struct Pair {
    platform::TcpListener listener;platform::TcpStream client,server;std::string error;
    bool open() {return listener.open({"127.0.0.1",0},error) &&
        client.connect({"127.0.0.1",listener.port()},deadline(),error) && listener.accept(server,deadline(),error);}
};
struct Weights final:core::ExpertWeightLoader {
    bool load(const std::atomic<bool>& cancel,core::ExpertLoadReport& r,std::string&) override {
        const auto end=std::chrono::steady_clock::now()+std::chrono::milliseconds(1250);
        while(!cancel && std::chrono::steady_clock::now()<end) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        r.status=core::ExpertLoadStatus::Loaded;return !cancel;
    }
    void unload() noexcept override {}
};
}
int main() {
    core::ExpertWorkerIdentity identity;identity.host=7;identity.pack[0]=1;
    {
        Pair p;if(!p.open()) return 1;
        Weights weights;uint64_t sequence=0;bool served=false;std::string detail;
        std::thread server([&] {
            served=core::serve_expert_control(p.server,identity,detail,&weights,nullptr,[&] {
                core::ExpertTelemetry s;s.host=7;s.sequence=++sequence;
                if(sequence==1) {
                    core::ExpertGpuTelemetry g;g.index=0;g.name="card";g.uuid="uuid-a";g.total=16;g.used=8;s.gpus.push_back(g);
                }
                return s;
            });p.server.close();
        });
        core::ExpertClient client(p.client);unsigned samples=0;
        client.telemetry=[&](const core::ExpertTelemetry& s) {
            check(s.host==7 && s.sequence>samples,"bound fresh samples");++samples;
            check(s.gpus.size()==1 && s.gpus[0].uuid=="uuid-a" && s.gpus[0].total==16,"retain missing sensor identity and capacity");
            if(s.sequence>1) check(s.gpus[0].used==UINT64_MAX,"missing live sensor is unknown");
        };
        core::ExpertLoadReport report;
        check(client.hello(identity,p.error) && client.load(report,p.error),"slow resident loading accepts outgoing samples");
        check(samples>=2 && client.tx_bytes()>0 && client.rx_bytes()>client.tx_bytes(),"samples arrive during work with byte accounting");
        check(client.close(p.error),"close with telemetry");p.client.close();server.join();check(served,"worker drains normally");
    }
    for(int mode=0;mode<5;++mode) {
        Pair p;if(!p.open()) return 1;
        std::thread server([&] {
            wire::Frame request;std::string err;
            if(wire::receive(p.server,request,deadline(),err)) {
                request.header.kind=wire::Kind::Welcome;wire::send(p.server,request,deadline(),err);
                if(wire::receive(p.server,request,deadline(),err)) {
                    core::ExpertTelemetry s;s.host=mode==0?8:7;s.sequence=1;
                    if(mode==4) {core::ExpertGpuTelemetry g;g.uuid="uuid-a";s.gpus.push_back(g);}
                    auto bytes=core::encode_expert_telemetry(s);
                    wire::Frame frame{{wire::Kind::Telemetry,(uint32_t)bytes.size(),request.header.session,request.header.ticket},bytes};
                    if(mode==1) ++frame.header.ticket;
                    wire::send(p.server,frame,deadline(),err);
                    if(mode==2) wire::send(p.server,frame,deadline(),err);
                    if(mode==4) {
                        s.sequence=2;s.gpus[0].uuid="uuid-b";frame.payload=core::encode_expert_telemetry(s);
                        wire::send(p.server,frame,deadline(),err);
                    }
                    if(mode==3) {
                        for(uint64_t i=2;i<35;++i) {
                            s.sequence=i;frame.payload=core::encode_expert_telemetry(s);
                            if(!wire::send(p.server,frame,deadline(),err)) break;
                        }
                    }
                }
            }
            p.server.close();
        });
        core::ExpertClient client(p.client);
        check(client.hello(identity,p.error) && !client.ping({},p.error),"foreign host/ticket, repeated sequence and flood refused");
        check(!client.ping({},p.error),"invalid telemetry makes connection terminal");
        p.client.close();server.join();
    }
    std::printf("expert telemetry connection: %d failures\n",failures);return failures?1:0;
}
