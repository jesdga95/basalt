#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::core {
constexpr uint32_t kTelemetryUnknown = UINT32_MAX;
constexpr uint64_t kTelemetryUnknownBytes = UINT64_MAX;
struct ExpertGpuTelemetry {
    uint32_t index=0,util=kTelemetryUnknown,power_mw=kTelemetryUnknown,limit_mw=kTelemetryUnknown;
    uint32_t temperature=kTelemetryUnknown,sm_mhz=kTelemetryUnknown,mem_mhz=kTelemetryUnknown;
    uint64_t used=kTelemetryUnknownBytes,total=kTelemetryUnknownBytes;
    std::string name,uuid;
};
struct ExpertTelemetry {
    uint32_t host=0,age_ms=0,threads=0,cpu_basis_points=kTelemetryUnknown;
    uint64_t sequence=0,ram_total=kTelemetryUnknownBytes,ram_available=kTelemetryUnknownBytes;
    std::vector<ExpertGpuTelemetry> gpus;
};
using ExpertTelemetryProvider=std::function<ExpertTelemetry()>;
std::vector<uint8_t> encode_expert_telemetry(const ExpertTelemetry&);
bool decode_expert_telemetry(const std::vector<uint8_t>&,ExpertTelemetry&,std::string& err);
std::string expert_telemetry_json(const ExpertTelemetry&);
/// A single engine owns one admitted expert cluster. The serving publisher reads only this cached text.
std::string expert_cluster_metrics();
void cache_expert_cluster_metrics(std::string);
}
