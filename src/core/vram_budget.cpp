// src/core/vram_budget.cpp - see include/basalt/core/vram_budget.hpp.
#include "basalt/core/vram_budget.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/device.hpp"
#include "basalt/platform/memory.hpp"

#include <atomic>
#include <cuda_runtime_api.h>
#include <mutex>

namespace basalt::core {

namespace {
std::atomic<uint64_t> g_vram_budget{0};
std::atomic<uint64_t> g_vram_baseline_free{0};   ///< the primary card's free VRAM when the baseline was captured
std::atomic<int> g_vram_baseline_device{-1};     ///< the CUDA ordinal the baseline was taken on
std::atomic<bool> g_vram_baseline{false};        ///< the baseline is captured (a budget was initialised)

std::mutex g_why_mu;
std::string g_why;   ///< the last failed reading's fault line, worded like device_memory's `why`

/// Records the fault of a failed reading and clears CUDA's error, the way device_memory does, so a caller that
/// does not refuse the start is not left with the error pending and a caller that refuses can name it.
void record_why(const char* call, cudaError_t e, int ordinal) {
    std::lock_guard<std::mutex> lock(g_why_mu);
    g_why = std::string(call) + ": " + cudaGetErrorString(e) + " (code " + std::to_string((int) e) + "), device " +
            std::to_string(ordinal) + " of " + std::to_string(device_count());
    (void) cudaGetLastError();
}
}  // namespace

void set_vram_budget(uint64_t bytes) { g_vram_budget = bytes; }

bool vram_budget_on() { return g_vram_budget.load() > 0; }

uint64_t vram_budget_bytes() { return g_vram_budget.load(); }

bool init_vram_budget(int primary_device, std::string& err) {
    if (!vram_budget_on()) return true;   // off: no baseline to capture
    OnDevice on(primary_device);
    size_t free_b = 0, total_b = 0;
    const bool ok = gpu_mem_info(&free_b, &total_b) == cudaSuccess && total_b > 0;
    if (!ok) {
        err = "--vram-budget-mib is set but the primary card's VRAM reading is unreadable: refusing to start";
        return false;
    }
    const uint64_t budget = g_vram_budget.load();
    if (budget > total_b) {
        err = "--vram-budget-mib " + std::to_string(budget >> 20) + " MiB exceeds GPU " + std::to_string(primary_device) +
              "'s " + std::to_string(total_b >> 20) + " MiB of VRAM";
        return false;
    }
    g_vram_baseline_free = free_b;
    g_vram_baseline_device = primary_device;
    g_vram_baseline = true;
    return true;
}

uint64_t own_vram(bool* known) {
    if (known) *known = false;
    if (!vram_budget_on() || !g_vram_baseline.load()) return 0;
    OnDevice on(g_vram_baseline_device.load());
    size_t free_b = 0, total_b = 0;
    const cudaError_t e = gpu_mem_info(&free_b, &total_b);
    if (e != cudaSuccess) {
        record_why("cudaMemGetInfo", e, g_vram_baseline_device.load());
        return 0;
    }
    const uint64_t base = g_vram_baseline_free.load();
    if (known) *known = true;
    return base > (uint64_t) free_b ? base - (uint64_t) free_b : 0;
}

uint64_t vram_room(bool* known) {
    int dev = 0;
    const cudaError_t dev_e = cudaGetDevice(&dev);
    if (dev_e != cudaSuccess) {
        record_why("cudaGetDevice", dev_e, dev);
        if (known) *known = false;
        return 0;
    }
    if (vram_budget_on() && g_vram_baseline.load() && dev == g_vram_baseline_device.load()) {
        // the primary card's reading is the budget's remaining: what the engine may still take of its own VRAM
        bool ok = false;
        const uint64_t own = own_vram(&ok);
        if (!ok) {   // own_vram recorded the fault of the reading it could not take
            if (known) *known = false;
            return 0;
        }
        if (known) *known = true;
        const uint64_t budget = g_vram_budget.load();
        return basalt::platform::budget_room(budget, own);   // the shared helper; the VRAM margin lives at the sites
    }
    // budget off (or a card the budget does not cover): the device's free VRAM, host-truth, as the planning sites
    // read it before the budget existed
    size_t free_b = 0, total_b = 0;
    const cudaError_t e = gpu_mem_info(&free_b, &total_b);
    if (e != cudaSuccess) {
        record_why("cudaMemGetInfo", e, dev);
        if (known) *known = false;
        return 0;
    }
    if (known) *known = true;
    return free_b;
}

std::string vram_room_refusal(const std::string& who) {
    std::lock_guard<std::mutex> lock(g_why_mu);
    return who + ": cannot query the free device memory: " + (g_why.empty() ? std::string("the reading failed") : g_why);
}

}  // namespace basalt::core
