#pragma once
#include "basalt/core/expert_identity.hpp"
#include "basalt/core/expert_wire.hpp"
#include "basalt/core/expert_store.hpp"
#include "basalt/core/expert_compute.hpp"
#include "basalt/core/expert_telemetry.hpp"
#include <functional>

namespace basalt::core {
struct ExpertControlSample { uint64_t bytes = 0; double round_trip_us = 0; };
struct ExpertControlReport {
    std::vector<ExpertControlSample> samples;
    ExpertLoadReport load;
    ExpertTelemetry telemetry;
    bool sampled=false;
};
struct ExpertComputeSample {ExpertComputeRequest request;ExpertComputeResult result;double round_trip_us=0;};
using ExpertComputeObserver=std::function<bool(const ExpertComputeSample&,std::string&)>;
/// Bounded control channel with optional resident loading; it exposes no inference readiness.
bool serve_expert_control(platform::TcpStream& stream, const ExpertWorkerIdentity& identity, std::string& err,
                           ExpertWeightLoader* loader = nullptr,ExpertWorkerExecutor* executor = nullptr,
                           const ExpertTelemetryProvider& telemetry={});
bool check_expert_control(platform::TcpStream& stream, const ExpertWorkerIdentity& identity,
                           ExpertControlReport& out, std::string& err, bool load = false,
                           const std::vector<ExpertComputeRequest>& requests={},const ExpertComputeObserver& observe={});
}
