#include "basalt/core/expert_load_wire.hpp"
#include "basalt/core/expert_wire.hpp"
#include <set>

namespace basalt::core {
std::vector<uint8_t> encode_expert_load_report(const ExpertLoadReport& r) {
    std::vector<uint8_t> out;
    expert_wire::append_u32(out,(uint32_t)r.status); expert_wire::append_u32(out,(uint32_t)r.pools.size());
    for(uint64_t value:{r.source_bytes,r.verified_samples,r.peak_rss_bytes,r.elapsed_ms}) expert_wire::append_u64(out,value);
    for(const auto& p:r.pools) {
        expert_wire::append_u32(out,(uint32_t)p.gpu); expert_wire::append_u32(out,p.experts);
        for(uint64_t v:{p.bytes,p.source_bytes,p.reserved,p.before,p.after,p.minimum}) expert_wire::append_u64(out,v);
    }
    return out;
}
bool decode_expert_load_report(const std::vector<uint8_t>& bytes,ExpertLoadReport& out,std::string& err) {
    out={};
    if(bytes.size()<40 || bytes.size()>40+65*56) { err="expert load: invalid report size"; return false; }
    size_t position=0;
    const auto get=[&](size_t n) {
        uint64_t value=0; for(size_t i=0;i<n;++i) value|=uint64_t(bytes[position++])<<(8*i); return value;
    };
    ExpertLoadReport r;
    const auto status=get(4), count=get(4);
    if(status<1 || status>4 || count>65 || bytes.size()!=40+count*56) { err="expert load: malformed report"; return false; }
    r.status=(ExpertLoadStatus)status;
    r.source_bytes=get(8); r.verified_samples=get(8); r.peak_rss_bytes=get(8); r.elapsed_ms=get(8);
    std::set<int32_t> seen;
    uint64_t total=0;
    for(uint64_t i=0;i<count;++i) {
        ExpertLoadPoolReport p; const uint32_t gpu=(uint32_t)get(4);
        if(gpu>INT32_MAX && gpu!=UINT32_MAX) { err="expert load: invalid device in report"; return false; }
        p.gpu=gpu==UINT32_MAX?-1:(int32_t)gpu; p.experts=(uint32_t)get(4);
        p.bytes=get(8); p.source_bytes=get(8); p.reserved=get(8); p.before=get(8); p.after=get(8); p.minimum=get(8);
        if(!seen.insert(p.gpu).second || p.source_bytes>p.bytes || p.source_bytes>UINT64_MAX-total) {
            err="expert load: invalid pool report"; return false;
        }
        if(r.status==ExpertLoadStatus::Loaded && (p.minimum<p.reserved || p.minimum>p.before || p.minimum>p.after ||
           p.before<p.reserved || p.bytes>p.before-p.reserved)) {
            err="expert load: successful report violates memory admission"; return false;
        }
        total+=p.source_bytes; r.pools.push_back(p);
    }
    if(r.status==ExpertLoadStatus::Loaded && total!=r.source_bytes) { err="expert load: byte total mismatch"; return false; }
    out=std::move(r); return true;
}
}
