// One private plane per task. Runs before the doorbell thread exists.
#pragma once
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/platform/compiler.hpp"
#include "planes.hpp"
#include <atomic>
#include <vector>
namespace basalt::kernels {
bool resident_mxfp4(uint8_t* const*, int, bool, bool&);
namespace cpu::sectors {
struct Placement {
    std::vector<uint8_t*> host, device;
    std::atomic<bool> rejected{false};
    bool inverse = false;
    static void run(void* context, int idx, int, const std::atomic<bool>&) {
        auto& work = *static_cast<Placement*>(context);
        auto* p = work.host[idx];
        if (work.inverse) revert(p);
        else if constexpr (platform::kX86) {
            if (!arrange(p)) work.rejected.store(true, std::memory_order_relaxed);
        }
    }
    bool apply(ExpertPool& pool, bool undo) {
        inverse = undo;
        bool valid = true;
        if (!host.empty()) pool.idle_start(run, this, (int) host.size());
        const bool ok = resident_mxfp4(device.data(), (int) device.size(), inverse, valid);
        if (!host.empty() && !pool.idle_finish(this)) return false;
        if (!valid) rejected.store(true, std::memory_order_relaxed);
        return ok;
    }
};
} // namespace cpu::sectors
} // namespace basalt::kernels
