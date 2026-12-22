#pragma once
#include "basalt/core/nvml.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <thread>
#include <mutex>
#include <condition_variable>

namespace basalt::program::cli {
/// One sampler per worker. The control driver reads a cache and never waits for a hardware query.
class WorkerTelemetry {
public:
    explicit WorkerTelemetry(uint32_t host):host_(host) {
        try {worker_=std::thread([this]{run();});}
        catch(...) {basalt::log::warn("worker","hardware sampler unavailable");}
    }
    ~WorkerTelemetry() {
        {std::lock_guard<std::mutex> lock(mutex_);stop_=true;changed_.notify_all();}
        if(worker_.joinable()) worker_.join();
    }
    core::ExpertTelemetry sample() {
        std::lock_guard<std::mutex> lock(mutex_);
        auto s=cached_;
        if(s.sequence) s.age_ms=(uint32_t)std::min<int64_t>(UINT32_MAX-1,
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now()-sampled_at_).count());
        return s;
    }
private:
    core::ExpertTelemetry collect() {
        core::ExpertTelemetry s;s.host=host_;s.sequence=++sequence_;
        s.threads=std::thread::hardware_concurrency();
        const auto cpu=platform::cpu_times();
        if(cpu.valid && previous_.valid && cpu.total>previous_.total && cpu.idle>=previous_.idle) {
            const auto total=cpu.total-previous_.total,idle=cpu.idle-previous_.idle;
            s.cpu_basis_points=(uint32_t)(10000.0*(1.0-double(std::min(total,idle))/double(total)));
        }
        previous_=cpu;
        const auto total=platform::total_physical_memory();
        if(total) s.ram_total=total;
        platform::HostMemory memory;
        if(platform::host_available_memory(memory)) s.ram_available=memory.available;
        s.gpus=nvml_.telemetry();return s;
    }
    void run() noexcept {
        try {nvml_.open();} catch(...) {}
        std::unique_lock<std::mutex> lock(mutex_);
        while(!stop_) {
            lock.unlock();
            const auto started=std::chrono::steady_clock::now();
            core::ExpertTelemetry s;
            try {s=collect();} catch(...) {}
            lock.lock();
            if(s.sequence) {cached_=std::move(s);sampled_at_=started;}
            changed_.wait_until(lock,started+std::chrono::seconds(1),[this]{return stop_;});
        }
    }
    uint32_t host_;uint64_t sequence_=0;
    platform::CpuTimes previous_;
    core::Nvml nvml_;
    std::mutex mutex_;std::condition_variable changed_;bool stop_=false;
    core::ExpertTelemetry cached_;
    std::chrono::steady_clock::time_point sampled_at_;
    std::thread worker_;
};
}
