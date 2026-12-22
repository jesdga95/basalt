#include "basalt/core/expert_telemetry.hpp"
#include "basalt/core/expert_wire.hpp"
#include <mutex>
#include <set>
#include <sstream>

namespace basalt::core {
namespace {
std::mutex cache_mutex;
std::string cached;
bool text_ok(const std::string& s) {
    if(s.size()>96) return false;
    for(unsigned char c:s) if(c<32 || c>126) return false;
    return true;
}
std::string quote(const std::string& s) {
    std::string out="\"";
    for(char c:s) {if(c=='"' || c=='\\') out+='\\';out+=c;}
    return out+'"';
}
std::string number(uint64_t n,uint64_t unknown=UINT64_MAX,double scale=1) {
    if(n==unknown) return "null";
    if(scale==1) return std::to_string(n);
    std::ostringstream out;out<<double(n)/scale;return out.str();
}
}
std::string expert_cluster_metrics() {std::lock_guard<std::mutex> lock(cache_mutex);return cached;}
void cache_expert_cluster_metrics(std::string s) {std::lock_guard<std::mutex> lock(cache_mutex);cached=std::move(s);}
std::vector<uint8_t> encode_expert_telemetry(const ExpertTelemetry& s) {
    using namespace expert_wire;
    std::vector<uint8_t> out;
    append_u32(out,1);append_u32(out,s.host);append_u64(out,s.sequence);append_u32(out,s.age_ms);
    append_u32(out,s.threads);append_u32(out,s.cpu_basis_points);
    append_u64(out,s.ram_total);append_u64(out,s.ram_available);append_u32(out,(uint32_t)s.gpus.size());
    for(const auto& g:s.gpus) {
        for(uint32_t v:{g.index,g.util,g.power_mw,g.limit_mw,g.temperature,g.sm_mhz,g.mem_mhz}) append_u32(out,v);
        append_u64(out,g.used);append_u64(out,g.total);
        for(const auto* str:{&g.name,&g.uuid}) {
            append_u32(out,(uint32_t)str->size());out.insert(out.end(),str->begin(),str->end());
        }
    }
    return out;
}
bool decode_expert_telemetry(const std::vector<uint8_t>& bytes,ExpertTelemetry& out,std::string& err) {
    out={};size_t pos=0;bool ok=bytes.size()>=48 && bytes.size()<=16384;
    const auto get=[&](size_t n) {
        uint64_t v=0;if(pos+n>bytes.size()) {ok=false;return v;}
        for(size_t i=0;i<n;++i) v|=uint64_t(bytes[pos++])<<(8*i);
        return v;
    };
    const auto string=[&] {
        const auto n=get(4);std::string s;
        if(n>96 || pos+n>bytes.size()) {ok=false;return s;}
        s.assign((const char*)bytes.data()+pos,(size_t)n);pos+=(size_t)n;
        if(!text_ok(s)) ok=false;
        return s;
    };
    const auto version=get(4);ExpertTelemetry s;s.host=(uint32_t)get(4);s.sequence=get(8);
    s.age_ms=(uint32_t)get(4);s.threads=(uint32_t)get(4);s.cpu_basis_points=(uint32_t)get(4);
    s.ram_total=get(8);s.ram_available=get(8);const auto count=get(4);
    if(version!=1 || !s.sequence || count>64 || s.threads>65536 ||
       (s.cpu_basis_points!=kTelemetryUnknown && s.cpu_basis_points>10000) ||
       (s.ram_total!=UINT64_MAX && s.ram_available!=UINT64_MAX && s.ram_available>s.ram_total)) ok=false;
    std::set<uint32_t> indices;std::set<std::string> uuids;
    for(uint64_t i=0;i<count && ok;++i) {
        ExpertGpuTelemetry g;g.index=(uint32_t)get(4);g.util=(uint32_t)get(4);g.power_mw=(uint32_t)get(4);
        g.limit_mw=(uint32_t)get(4);g.temperature=(uint32_t)get(4);g.sm_mhz=(uint32_t)get(4);g.mem_mhz=(uint32_t)get(4);
        g.used=get(8);g.total=get(8);g.name=string();g.uuid=string();
        if(g.index>=64 || !indices.insert(g.index).second || (!g.uuid.empty() && !uuids.insert(g.uuid).second) ||
           (g.util!=kTelemetryUnknown && g.util>100) ||
           (g.used!=UINT64_MAX && g.total!=UINT64_MAX && g.used>g.total)) ok=false;
        s.gpus.push_back(std::move(g));
    }
    if(!ok || pos!=bytes.size()) {err="expert telemetry: malformed or oversized sample";return false;}
    out=std::move(s);return true;
}
std::string expert_telemetry_json(const ExpertTelemetry& s) {
    std::ostringstream o;
    o<<"{\"sequence\":"<<s.sequence<<",\"age_ms\":"<<s.age_ms<<",\"threads\":"<<s.threads
     <<",\"cpu\":"<<number(s.cpu_basis_points,UINT32_MAX,100)
     <<",\"ram_total\":"<<number(s.ram_total)<<",\"ram_available\":"<<number(s.ram_available)<<",\"gpus\":[";
    for(size_t i=0;i<s.gpus.size();++i) {
        const auto& g=s.gpus[i];
        o<<(i?",":"")<<"{\"index\":"<<g.index<<",\"name\":"<<quote(g.name)<<",\"uuid\":"<<quote(g.uuid)
         <<",\"util\":"<<number(g.util,UINT32_MAX)<<",\"power\":"<<number(g.power_mw,UINT32_MAX,1000)
         <<",\"power_limit\":"<<number(g.limit_mw,UINT32_MAX,1000)<<",\"temp\":"<<number(g.temperature,UINT32_MAX)
         <<",\"sm_clock\":"<<number(g.sm_mhz,UINT32_MAX)<<",\"mem_clock\":"<<number(g.mem_mhz,UINT32_MAX)
         <<",\"mem_used\":"<<number(g.used)<<",\"mem_total\":"<<number(g.total)<<"}";
    }
    o<<"]}";return o.str();
}
}
