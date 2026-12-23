#include "basalt/core/expert_connection.hpp"
#include "basalt/core/expert_client.hpp"
#include <thread>
#include <functional>
#include <condition_variable>
#include <mutex>
#include "basalt/core/expert_load_wire.hpp"

namespace basalt::core {
namespace {
using namespace expert_wire;
auto deadline() { return std::chrono::steady_clock::now()+std::chrono::seconds(30); }
enum class Error : uint32_t { Identity=1, Session, Sequence, Message, Execution };
bool operation(platform::TcpStream& stream,std::chrono::seconds budget,
               const std::function<void(const std::atomic<bool>&)>& call,std::string& err,
               const std::function<bool()>& sample) {
    std::atomic<bool> cancel{false};bool done=false;std::mutex mutex;std::condition_variable finished;
    std::exception_ptr failure;
    std::thread work([&] {
        try {call(cancel);} catch(...) {failure=std::current_exception();}
        {std::lock_guard<std::mutex> lock(mutex);done=true;} finished.notify_one();
    });
    struct Join {
        std::thread& work;std::atomic<bool>& cancel;
        ~Join() {cancel.store(true);if(work.joinable()) work.join();}
    } join{work,cancel};
    const auto limit=std::chrono::steady_clock::now()+budget;
    std::unique_lock<std::mutex> lock(mutex);
    while(!done) {
        if(!sample()) {cancel.store(true);stream.shutdown();return false;}
        bool input=false;std::string detail;
        if(!stream.probe_input(input,detail) || input || std::chrono::steady_clock::now()>=limit) {
            cancel.store(true);stream.shutdown();err="worker control: operation cancelled after disconnect, pipelined input or deadline";return false;
        }
        finished.wait_for(lock,std::chrono::milliseconds(10),[&]{return done;});
    }
    lock.unlock();
    work.join();
    if(std::chrono::steady_clock::now()>=limit) {stream.shutdown();err="worker control: operation deadline expired";return false;}
    if(failure) std::rethrow_exception(failure);
    return true;
}
bool reject(platform::TcpStream& stream,const Frame& request,Error code,std::string& err) {
    Frame reply{{Kind::Error,4,request.header.session,request.header.ticket},{}};
    append_u32(reply.payload,(uint32_t)code);
    std::string ignored;
    send(stream,reply,deadline(),ignored);
    err="worker control: rejected identity, session, sequence or message (code "+std::to_string((uint32_t)code)+")";
    return false;
}

}
bool serve_expert_control(platform::TcpStream& stream,const ExpertWorkerIdentity& identity,std::string& err,ExpertWeightLoader* loader,ExpertWorkerExecutor* executor,const ExpertTelemetryProvider& telemetry) {
    struct Cleanup { ExpertWeightLoader* p; ~Cleanup(){if(p) p->unload();} } cleanup{loader};
    Frame request;
    if (!receive(stream,request,deadline(),err)) return false;
    if (request.header.kind!=Kind::Hello) return reject(stream,request,Error::Message,err);
    const auto encoded=encode_expert_identity(identity);
    if (request.payload!=encoded) return reject(stream,request,Error::Identity,err);
    const auto session=request.header.session;
    Frame welcome{{Kind::Welcome,kIdentityBytes,session,0},encoded};
    if (!send(stream,welcome,deadline(),err)) return false;
    uint64_t previous=0;
    bool weights=false;
    auto next_sample=std::chrono::steady_clock::now();
    uint64_t last_sample=0;
    const auto sample=[&] {
        const auto now=std::chrono::steady_clock::now();
        if(!telemetry || now<next_sample) return true;
        next_sample=now+std::chrono::seconds(1);
        ExpertTelemetry reading;
        try {reading=telemetry();} catch(...) {return true;}
        if(reading.sequence<=last_sample) return true;
        auto bytes=encode_expert_telemetry(reading);ExpertTelemetry checked;
        std::string detail;
        if(reading.host!=identity.host || !decode_expert_telemetry(bytes,checked,detail)) return true;
        last_sample=reading.sequence;
        Frame update{{Kind::Telemetry,(uint32_t)bytes.size(),session,request.header.ticket},std::move(bytes)};
        return send(stream,update,now+std::chrono::seconds(1),err);
    };
    for (;;) {
        if (!receive(stream,request,deadline(),err)) return false;
        if (request.header.session!=session) return reject(stream,request,Error::Session,err);
        if (!request.header.ticket || request.header.ticket<=previous) return reject(stream,request,Error::Sequence,err);
        previous=request.header.ticket;
        if(!sample()) return false;
        if (request.header.kind==Kind::Ping) {
            request.header.kind=Kind::Pong;
            if (!send(stream,request,deadline(),err)) return false;
        } else if (request.header.kind==Kind::Close) {
            if(loader) loader->unload();
            request.header.kind=Kind::Closed;
            return send(stream,request,deadline(),err);
        } else if(request.header.kind==Kind::Load && loader && !weights) {
            ExpertLoadReport report;
            std::string load_error;
            bool ok=false;
            if(!operation(stream,std::chrono::minutes(15),[&](const std::atomic<bool>& cancel) {
                try { ok=loader->load(cancel,report,load_error); }
                catch(const std::exception& e) { report.status=ExpertLoadStatus::Failed; load_error=e.what(); }
            },err,sample)) return false;
            Frame loaded{{Kind::Loaded,0,session,request.header.ticket},encode_expert_load_report(report)};
            loaded.header.bytes=(uint32_t)loaded.payload.size();
            if(!send(stream,loaded,deadline(),err)) return false;
            if(!ok || report.status!=ExpertLoadStatus::Loaded) { err=load_error.empty()?"worker control: weights refused":load_error; return false; }
            weights=true;
        } else if((request.header.kind==Kind::Execute || request.header.kind==Kind::Prefill ||
                   request.header.kind==Kind::PrefillQ8) && weights && executor) {
            const bool prefill = request.header.kind != Kind::Execute;
            ExpertComputeRequest compute;ExpertComputeResult result;
            if(!decode_expert_compute(request.payload,compute,err,prefill,request.header.kind==Kind::PrefillQ8))
                return reject(stream,request,Error::Message,err);
            std::string detail;bool ok=false;
            try {
                if(!operation(stream,std::chrono::seconds(30),[&](const std::atomic<bool>& cancel){ok=executor->execute(compute,cancel,result,detail);},err,sample)) return false;
            } catch(const std::exception& e) {detail=e.what();}
            if(!ok || !validate_expert_result(compute,result,detail)) {
                reject(stream,request,Error::Execution,err);
                err=detail.empty()?"worker control: execution failed":detail;return false;
            }
            Frame reply{{prefill ? Kind::Prefilled : Kind::Result,0,session,request.header.ticket},encode_expert_result(result)};
            reply.header.bytes=(uint32_t)reply.payload.size();
            if(!send(stream,reply,deadline(),err)) return false;
        } else return reject(stream,request,Error::Message,err);
    }
}
bool check_expert_control(platform::TcpStream& stream,const ExpertWorkerIdentity& identity,
                           ExpertControlReport& out,std::string& err,bool load,const std::vector<ExpertComputeRequest>& requests,const ExpertComputeObserver& observe) {
    out={};
    if(!requests.empty() && !load) {err="worker control: execution requires a resident load";return false;}
    for(const auto& r:requests) if(!validate_expert_compute(r,err)) return false;
    ExpertControlReport report;
    ExpertClient client(stream);
    client.telemetry=[&](const ExpertTelemetry& sample) {report.telemetry=sample;report.sampled=true;};
    if(!client.hello(identity,err)) return false;
    if(load && !client.load(report.load,err)) {out.load=report.load;return false;}
    for(const auto& r:requests) {
        ExpertComputeSample sample;sample.request=r;
        const auto begin=std::chrono::steady_clock::now();
        if(!client.execute(r,sample.result,err)) return false;
        sample.round_trip_us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
        if(observe && !observe(sample,err)) {stream.shutdown();return false;}
    }
    uint64_t ticket=0;
    for (uint32_t size : {0u,1u,131072u,1048576u,kMaxPayload}) {
        std::vector<uint8_t> ping(size);++ticket;
        for (uint32_t i=0;i<size;++i) ping[i]=(uint8_t)(i*131u+ticket);
        const auto start=std::chrono::steady_clock::now();
        if(!client.ping(ping,err)) return false;
        const double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        report.samples.push_back({size,us});
    }
    if(!client.close(err)) return false;
    out=std::move(report);
    return true;
}
}  // namespace basalt::core
