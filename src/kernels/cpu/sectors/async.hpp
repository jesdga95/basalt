// Distinct private planes claimed dynamically across active workers. Runs before the doorbell thread exists.
#pragma once
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/compiler.hpp"
#include "planes.hpp"
#include <algorithm>
#include <atomic>
#include <vector>
namespace basalt::kernels {
bool resident_mxfp4(uint8_t* const*, int, bool, bool&);
namespace cpu::sectors {
struct Placement {
    std::vector<uint8_t*> host, device;
    std::atomic<size_t> next{0};
    std::atomic<bool> rejected{false};
    bool inverse = false;
    static void run(void* context, int, int, const std::atomic<bool>&) {
        auto& work = *static_cast<Placement*>(context);
        for (size_t i; (i = work.next.fetch_add(1, std::memory_order_relaxed)) < work.host.size();) {
            auto* p = work.host[i];
            if (work.inverse) revert(p);
            else if constexpr (platform::kX86) {
                if (!arrange(p)) work.rejected.store(true, std::memory_order_relaxed);
            }
        }
    }
    bool apply(ExpertPool& pool, bool undo) {
        inverse = undo;
        next.store(0, std::memory_order_relaxed);
        bool valid = true;
        const bool async = !host.empty() && pool.workers() > 1;
        if (async) pool.idle_start(run, this, (int) std::min(host.size(), (size_t) pool.active_workers()));
        const bool ok = resident_mxfp4(device.data(), (int) device.size(), inverse, valid);
        if (async) {
            if (!pool.idle_finish(this)) return false;
        } else if (!host.empty()) {
            std::atomic<bool> stop{false};
            run(this, 0, 1, stop);
        }
        if (!valid) rejected.store(true, std::memory_order_relaxed);
        return ok;
    }
};
} // namespace cpu::sectors
} // namespace basalt::kernels
