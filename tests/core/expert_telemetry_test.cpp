#include "basalt/core/expert_telemetry.hpp"
#include "basalt/core/model_file.hpp"
#include <cstdio>

using namespace basalt::core;
namespace {
int failures=0;
void check(bool ok,const char* label) {if(!ok) {std::printf("FAIL: %s\n",label);++failures;}}
}
int main() {
    ExpertTelemetry s;s.host=7;s.sequence=1;s.threads=16;s.cpu_basis_points=3150;
    s.ram_total=1ull<<36;s.ram_available=1ull<<34;
    ExpertGpuTelemetry g;g.index=0;g.name="GPU \"test\"";g.uuid="GPU-0";g.util=96;
    g.used=1ull<<32;g.total=1ull<<34;g.power_mw=150000;g.sm_mhz=2400;g.mem_mhz=15000;s.gpus={g};
    auto bytes=encode_expert_telemetry(s);ExpertTelemetry parsed;std::string err;
    check(decode_expert_telemetry(bytes,parsed,err) && encode_expert_telemetry(parsed)==bytes,"exact round trip");
    Json json;const auto text=expert_telemetry_json(parsed);
    check(parse_json(text.data(),text.size(),json,err) && json.get("cpu")->num()==31.5 &&
          json.get("gpus")->items[0].get("name")->s==g.name &&
          json.get("gpus")->items[0].get("temp")->type==Json::Type::Null &&
          json.get("gpus")->items[0].get("sm_clock")->num()==2400 &&
          json.get("gpus")->items[0].get("mem_clock")->num()==15000,"escaped JSON and unsupported readings");
    for(size_t n=0;n<bytes.size();++n) {
        auto short_frame=bytes;short_frame.resize(n);
        check(!decode_expert_telemetry(short_frame,parsed,err) && parsed.gpus.empty(),"truncation publishes nothing");
    }
    auto bad=s;bad.gpus.push_back(g);
    check(!decode_expert_telemetry(encode_expert_telemetry(bad),parsed,err),"duplicate physical indices");
    bad=s;bad.gpus[0].name="bad\nname";
    check(!decode_expert_telemetry(encode_expert_telemetry(bad),parsed,err),"control characters refused");
    bad=s;bad.gpus[0].uuid=std::string(97,'a');
    check(!decode_expert_telemetry(encode_expert_telemetry(bad),parsed,err),"bounded identity strings");
    bad=s;bad.cpu_basis_points=10001;
    check(!decode_expert_telemetry(encode_expert_telemetry(bad),parsed,err),"invalid utilization refused");
    bad=s;bad.ram_available=bad.ram_total+1;
    check(!decode_expert_telemetry(encode_expert_telemetry(bad),parsed,err),"invalid RAM refused");
    bad=s;bad.gpus.clear();bad.cpu_basis_points=kTelemetryUnknown;
    check(decode_expert_telemetry(encode_expert_telemetry(bad),parsed,err),"no NVML is supported");
    bytes.push_back(0);
    check(!decode_expert_telemetry(bytes,parsed,err),"trailing payload refused");
    check(!decode_expert_telemetry(std::vector<uint8_t>(16385),parsed,err),"oversized payload refused");
    cache_expert_cluster_metrics("{}");check(expert_cluster_metrics()=="{}","cached publisher seam");
    std::printf("expert telemetry: %d failures\n",failures);return failures?1:0;
}
