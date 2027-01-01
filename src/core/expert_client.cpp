#include "basalt/core/expert_client.hpp"
#include "basalt/core/expert_load_wire.hpp"
#include <random>
#include <utility>

namespace basalt::core {
using namespace expert_wire;
bool ExpertClient::fail(std::string& err) {
    terminal_=true;stream_.shutdown();
    if(err.empty()) err="expert client: invalid state or reply";
    return false;
}
bool ExpertClient::exchange(Kind kind,Kind expected,std::vector<uint8_t> payload,Frame& reply,
                            std::chrono::seconds budget,std::string& err) {
    if(terminal_ || (kind!=Kind::Hello && (!welcomed_ || ticket_==kMaxTicket))) return fail(err);
    const uint64_t ticket=kind==Kind::Hello?0:++ticket_;
    const auto limit=std::chrono::steady_clock::now()+budget;
    Frame request{{kind,(uint32_t)payload.size(),session_,ticket},std::move(payload)};
    if(!send(stream_,request,limit,err)) return fail(err);
    tx_+=expert_wire::kHeaderBytes+request.payload.size();
    unsigned frames=0;
    for(;;) {
        if(!receive(stream_,reply,limit,err)) return fail(err);
        rx_+=expert_wire::kHeaderBytes+reply.payload.size();
        if(reply.header.session!=session_ || reply.header.ticket!=ticket) {
            err="expert client: foreign or stale reply";return fail(err);
        }
        if(reply.header.kind!=Kind::Telemetry) break;
        ExpertTelemetry sample;
        if(++frames>(unsigned)budget.count()+2 || !decode_expert_telemetry(reply.payload,sample,err) ||
           sample.host!=identity_.host || sample.sequence<=sequence_) {
            err="expert client: invalid telemetry host, sequence or frame budget";return fail(err);
        }
        sequence_=sample.sequence;
        std::map<uint32_t,ExpertGpuTelemetry> current;
        for(auto& gpu:sample.gpus) {
            for(const auto& [index,known]:inventory_) if(index!=gpu.index && !gpu.uuid.empty() && gpu.uuid==known.uuid) {
                err="expert client: physical GPU ordinal changed";return fail(err);
            }
            const auto previous=inventory_.find(gpu.index);
            if(previous!=inventory_.end()) {
                const auto& known=previous->second;
                if(!known.uuid.empty() && !gpu.uuid.empty() && known.uuid!=gpu.uuid) {
                    err="expert client: physical GPU identity changed";return fail(err);
                }
                if(gpu.uuid.empty()) gpu.uuid=known.uuid;
                if(gpu.name.empty()) gpu.name=known.name;
                if(gpu.total==UINT64_MAX) gpu.total=known.total;
            }
            current[gpu.index]=gpu;
        }
        for(const auto& [index,known]:inventory_) if(!current.count(index)) {
            ExpertGpuTelemetry missing;missing.index=index;missing.uuid=known.uuid;missing.name=known.name;missing.total=known.total;
            sample.gpus.push_back(missing);current[index]=missing;
        }
        inventory_=std::move(current);
        if(telemetry) telemetry(sample);
    }
    if(reply.header.session!=session_ || reply.header.ticket!=ticket || reply.header.kind!=expected) {
        err="expert client: foreign, stale or rejected reply";return fail(err);
    }
    return true;
}
bool ExpertClient::hello(const ExpertWorkerIdentity& identity,std::string& err) {
    if(welcomed_ || terminal_) return fail(err);
    identity_=identity;
    std::random_device random;
    do {
        for(size_t i=0;i<session_.size();i+=4) {
            const auto value=random();
            for(int j=0;j<4;++j) session_[i+(size_t)j]=(uint8_t)(value>>(8*j));
        }
    } while(session_==Session{});
    const auto encoded=encode_expert_identity(identity);Frame reply;
    if(!exchange(Kind::Hello,Kind::Welcome,encoded,reply,std::chrono::seconds(30),err)) return false;
    if(reply.payload!=encoded) {err="expert client: welcome identity mismatch";return fail(err);}
    welcomed_=true;return true;
}
bool ExpertClient::load(ExpertLoadReport& out,std::string& err) {
    out={};if(loaded_) return fail(err);
    Frame reply;ExpertLoadReport report;
    if(!exchange(Kind::Load,Kind::Loaded,{},reply,std::chrono::minutes(15),err)) return false;
    if(!decode_expert_load_report(reply.payload,report,err)) return fail(err);
    out=report;
    if(report.status!=ExpertLoadStatus::Loaded) {err="expert client: worker refused resident loading";return fail(err);}
    uint64_t count=0;for(const auto& pool:report.pools) count+=pool.experts;
    if(count!=identity_.expert_count || report.source_bytes!=identity_.expert_bytes) {
        err="expert client: loaded counts disagree with bound identity";return fail(err);
    }
    loaded_=true;return true;
}
bool ExpertClient::execute(const ExpertComputeRequest& request,ExpertComputeResult& out,std::string& err) {
    out={};
    if(!loaded_ || !validate_expert_compute(request,err)) return fail(err);
    Frame reply;ExpertComputeResult result;
    const bool prefill = !request.weights.empty();
    const Kind kind = !prefill ? Kind::Execute : request.q8.empty() ? Kind::Prefill : Kind::PrefillQ8;
    if(!exchange(kind, prefill ? Kind::Prefilled : Kind::Result,
                 encode_expert_compute(request),reply,std::chrono::seconds(30),err)) return false;
    if(!decode_expert_result(reply.payload,result,err,prefill) || !validate_expert_result(request,result,err)) return fail(err);
    out=std::move(result);return true;
}
bool ExpertClient::ping(const std::vector<uint8_t>& payload,std::string& err) {
    Frame reply;
    if(!exchange(Kind::Ping,Kind::Pong,payload,reply,std::chrono::seconds(30),err)) return false;
    if(reply.payload!=payload) {err="expert client: ping payload mismatch";return fail(err);}
    return true;
}
bool ExpertClient::close(std::string& err) {
    Frame reply;
    const bool ok=exchange(Kind::Close,Kind::Closed,{},reply,std::chrono::seconds(30),err);
    terminal_=true;return ok;
}
}
