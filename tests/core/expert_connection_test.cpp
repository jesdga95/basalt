#include "basalt/core/expert_connection.hpp"
#include "basalt/core/expert_load_wire.hpp"
#include <atomic>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <thread>

namespace {
using namespace basalt;
namespace wire=core::expert_wire;
int failures=0;
void check(bool ok,const char* what) { if(!ok) { std::printf("FAIL: %s\n",what); ++failures; } }
auto deadline(int ms=2000) { return std::chrono::steady_clock::now()+std::chrono::milliseconds(ms); }
core::ExpertWorkerIdentity identity() {
    core::ExpertWorkerIdentity i;
    i.pack[0]=1; i.meta[0]=2; i.catalog[0]=3; i.owners[0]=4;
    i.host=7; i.expert_count=13; i.expert_bytes=12345678;
    return i;
}
struct Pair {
    platform::TcpListener listener;
    platform::TcpStream client,server;
    std::string error;
    bool open() {
        return listener.open({"127.0.0.1",0},error) && client.connect({"127.0.0.1",listener.port()},deadline(),error) &&
               listener.accept(server,deadline(),error);
    }
};
void check_native(const core::ExpertWorkerIdentity& client_identity,bool expected) {
    Pair pair;
    if(!pair.open()) { check(false,pair.error.c_str()); return; }
    bool served=false;
    std::string server_error;
    std::thread server([&]{served=core::serve_expert_control(pair.server,identity(),server_error); pair.server.close();});
    core::ExpertControlReport report;
    const bool ok=core::check_expert_control(pair.client,client_identity,report,pair.error);
    pair.client.close();
    server.join();
    check(ok==expected && served==expected,"native control result");
    if(expected) {
        check(report.samples.size()==5 && report.samples.back().bytes==wire::kMaxPayload,"all bounded payload probes");
    } else check(report.samples.empty(),"failed handshake exposes no successful partial report");
}
struct Weights final:core::ExpertWeightLoader {
    int mode=0,loads=0,unloads=0;
    std::atomic<bool> entered{false},cancelled{false};
    bool resident=false;
    bool load(const std::atomic<bool>& cancel,core::ExpertLoadReport& report,std::string&) override {
        ++loads; entered.store(true);
        if(mode==2) {
            while(!cancel.load()) std::this_thread::yield();
            cancelled.store(true); report.status=core::ExpertLoadStatus::Cancelled; return false;
        }
        if(mode==3) throw std::runtime_error("test load exception");
        report.status=mode==1?core::ExpertLoadStatus::Refused:core::ExpertLoadStatus::Loaded;
        if(mode==1) return false;
        resident=true;
        report.source_bytes=identity().expert_bytes;
        report.pools.push_back({-1,(uint32_t)identity().expert_count,report.source_bytes,report.source_bytes,0,report.source_bytes,0,0});
        return true;
    }
    void unload() noexcept override { ++unloads; resident=false; }
};
void load_cases() {
    for(int mode:{0,1,3}) {
        Pair pair; if(!pair.open()) { check(false,"load connection"); continue; }
        Weights weights; weights.mode=mode;
        bool served=false; std::string detail;
        std::thread server([&] { served=core::serve_expert_control(pair.server,identity(),detail,&weights); pair.server.close(); });
        core::ExpertControlReport report;
        const bool ok=core::check_expert_control(pair.client,identity(),report,pair.error,true);
        pair.client.close(); server.join();
        check(ok==(mode==0) && served==(mode==0),"load success/refusal/exception result");
        check(weights.loads==1 && weights.unloads>0 && !weights.resident,"weights released on every exit");
        check(report.load.status==(mode==0?core::ExpertLoadStatus::Loaded:mode==1?core::ExpertLoadStatus::Refused:core::ExpertLoadStatus::Failed),"client retains terminal load evidence");
    }
    for(int mode=0;mode<3;++mode) {
        Pair pair; if(!pair.open()) { check(false,"load cancellation connection"); continue; }
        Weights weights; weights.mode=mode==2?0:2;
        bool served=false; std::string detail;
        std::thread server([&] { served=core::serve_expert_control(pair.server,identity(),detail,&weights); pair.server.close(); });
        wire::Session session{}; session[0]=93;
        wire::Frame request{{wire::Kind::Hello,wire::kIdentityBytes,session,0},core::encode_expert_identity(identity())},reply;
        check(wire::send(pair.client,request,deadline(),pair.error) && wire::receive(pair.client,reply,deadline(),pair.error),"load handshake");
        request={{wire::Kind::Load,0,session,1},{}};
        check(wire::send(pair.client,request,deadline(),pair.error),"send load");
        if(mode==2) {
            check(wire::receive(pair.client,reply,deadline(),pair.error) && reply.header.kind==wire::Kind::Loaded,"load acknowledgement");
            request.header.ticket=2;
            check(wire::send(pair.client,request,deadline(),pair.error) && wire::receive(pair.client,reply,deadline(),pair.error) && reply.header.kind==wire::Kind::Error,"duplicate load rejected");
        } else {
            const auto limit=deadline();
            while(!weights.entered.load() && std::chrono::steady_clock::now()<limit) std::this_thread::yield();
            check(weights.entered.load(),"loader entered");
            if(mode==1) { // Input cannot be pipelined while weights are being committed.
                request.header.kind=wire::Kind::Ping; request.header.ticket=2;
                check(wire::send(pair.client,request,deadline(),pair.error),"pipelined input");
            } else pair.client.shutdown();
        }
        if(mode!=1) pair.client.close();
        server.join(); pair.client.close();
        check(!served && !weights.resident && weights.unloads>0,"aborted session drains and unloads");
        if(mode!=2) check(weights.cancelled.load(),"disconnect or pipelined input cancels loader");
    }
}
}
int main() {
    std::string err;
    check(core::encode_expert_identity(identity()).size()==wire::kIdentityBytes,"fixed identity layout");
    check_native(identity(),true);
    load_cases();
    for(int field=0;field<7;++field) {
        auto bad=identity();
        if(field==0) ++bad.pack[0]; else if(field==1) ++bad.meta[0]; else if(field==2) ++bad.catalog[0];
        else if(field==3) ++bad.owners[0]; else if(field==4) ++bad.host; else if(field==5) ++bad.expert_count; else ++bad.expert_bytes;
        check_native(bad,false);
    }
    for(int mode=0;mode<5;++mode) {
        Pair pair;
        if(!pair.open()) { check(false,"control connection"); continue; }
        bool served=false;
        std::string detail;
        std::thread server([&]{served=core::serve_expert_control(pair.server,identity(),detail); pair.server.close();});
        wire::Session session{}; session[0]=91;
        wire::Frame request{{wire::Kind::Hello,wire::kIdentityBytes,session,0},core::encode_expert_identity(identity())},reply;
        if(mode!=0) {
            check(wire::send(pair.client,request,deadline(),err) && wire::receive(pair.client,reply,deadline(),err),"handshake");
            check(reply.header.kind==wire::Kind::Welcome,"welcome");
        }
        request={{wire::Kind::Ping,0,session,1},{}};
        if(mode==1) request.header.session[1]=1; // Foreign session.
        if(mode==2) { // Duplicate ticket after a completed ping.
            check(wire::send(pair.client,request,deadline(),err) && wire::receive(pair.client,reply,deadline(),err),"first ping");
        }
        if(mode==3) { request.header.kind=wire::Kind::Hello; request.header.ticket=0;
                      request.payload=core::encode_expert_identity(identity()); request.header.bytes=wire::kIdentityBytes; }
        if(mode==4) { // EOF mid-body: no partial frame can be accepted.
            request.header.bytes=1024;
            wire::EncodedHeader bytes;
            check(wire::encode_header(request.header,bytes,err),"partial frame header");
            check(pair.client.write_all(bytes.data(),bytes.size(),deadline(),err),"partial frame header send");
            pair.client.shutdown();
        } else {
            check(wire::send(pair.client,request,deadline(),err) && wire::receive(pair.client,reply,deadline(),err),"protocol refusal reply");
            check(reply.header.kind==wire::Kind::Error,"invalid sequence/message/session refused");
        }
        pair.client.close();
        server.join();
        check(!served,"invalid connection never succeeds");
    }
    for(int mode=0;mode<4;++mode) { // A client must reject malformed/stale responses too.
        Pair pair;
        if(!pair.open()) { check(false,"reply test connection"); continue; }
        std::thread server([&]{
            wire::Frame hello;
            std::string detail;
            if(wire::receive(pair.server,hello,deadline(),detail)) {
                hello.header.kind=wire::Kind::Welcome;
                if(mode==0) ++hello.header.session[0];
                if(mode==1) ++hello.payload[0];
                if(mode==2) { hello.header.kind=wire::Kind::Pong; hello.header.ticket=1; hello.header.bytes=0; hello.payload.clear(); }
                wire::send(pair.server,hello,deadline(),detail);
                if(mode==3) {
                    wire::Frame ping;
                    if(wire::receive(pair.server,ping,deadline(),detail)) {
                        ping.header.kind=wire::Kind::Pong;
                        wire::send(pair.server,ping,deadline(),detail);
                        wire::send(pair.server,ping,deadline(),detail);
                    }
                }
            }
            pair.server.close();
        });
        core::ExpertControlReport report;
        check(!core::check_expert_control(pair.client,identity(),report,err) && report.samples.empty(),"foreign/stale/bad identity reply refused");
        pair.client.close();
        server.join();
    }
    {
        Pair pair;
        if(!pair.open()) { check(false,"deadline connection"); return 1; }
        wire::Session session{}; session[0]=1;
        wire::EncodedHeader header;
        wire::encode_header({wire::Kind::Ping,16,session,1},header,err);
        // Header and some body arrive, but the frame still expires on its original deadline.
        check(pair.client.write_all(header.data(),header.size(),deadline(),err),"deadline header");
        const uint8_t byte=1;
        pair.client.write_all(&byte,1,deadline(),err);
        wire::Frame frame;
        frame.payload={99};
        check(!wire::receive(pair.server,frame,deadline(15),err) && frame.payload.empty(),"whole-frame deadline, no partial publication");
        pair.client.shutdown();
        check(!wire::receive(pair.server,frame,deadline(),err),"closed connection cannot resynchronize a partial frame");
    }
    std::printf("expert connection: %d failures\n",failures);
    return failures?1:0;
}
