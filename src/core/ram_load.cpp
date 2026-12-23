// src/core/ram_load.cpp - the RAM tier's memory: allocation, pinning and registration.
#include "basalt/core/ram_load.hpp"
#include "basalt/core/pin_calibration.hpp"
#include "basalt/platform/process.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cuda_runtime.h>
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>

namespace basalt::core {

namespace {

struct PrimaryCtxFns {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* primary_ctx_state)(CUdevice, unsigned int*, int*) = nullptr;
    bool ok = false;
};

[[maybe_unused]] const PrimaryCtxFns& primary_ctx_fns() {
    static const PrimaryCtxFns f = [] {
        PrimaryCtxFns x;
        x.ok = vmm::driver_entry("cuDeviceGet", x.device_get) &&
               vmm::driver_entry("cuDevicePrimaryCtxGetState", x.primary_ctx_state);
        return x;
    }();
    return f;
}

[[maybe_unused]] bool device_ctx_active(int ordinal) {
    const PrimaryCtxFns& f = primary_ctx_fns();
    if (!f.ok) return false;
    CUdevice cu = 0;
    unsigned int flags = 0;
    int active = 0;
    return f.device_get(&cu, ordinal) == CUDA_SUCCESS &&
           f.primary_ctx_state(cu, &flags, &active) == CUDA_SUCCESS && active != 0;
}

bool query_host_pin_budget(uint64_t& limit, std::string& why, bool current_only) {
    if constexpr (!platform::kBoundHostRegistration) {
        (void) current_only;
        return platform::pin_budget(limit, why);
    } else {
        limit = 0;
        why.clear();
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) { (void) cudaGetLastError(); return false; }
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current < 0 || current >= count) {
            (void) cudaGetLastError();
            current = -1;
        }
        std::vector<int> devices;
        if (current_only) {
            devices.push_back(current >= 0 ? current : 0);
        } else {
            for (int d = 0; d < count; ++d)
                if (d == current || device_ctx_active(d)) devices.push_back(d);
            if (devices.empty()) devices.push_back(0);
        }
        std::vector<cudaDeviceProp> props(devices.size());
        std::vector<bool> valid(devices.size(), false);
        for (size_t i = 0; i < devices.size(); ++i) {
            const int d = devices[i];
            if (cudaGetDeviceProperties(&props[i], d) != cudaSuccess) { (void) cudaGetLastError(); continue; }
            uint64_t unused = 0;
            std::string note;
            const auto& prop = props[i];
            if (!platform::pin_budget(unused, note, prop.luid, prop.luidDeviceNodeMask)) continue;
            valid[i] = true;
            // Create mapping consumers only on active or selected devices before registering portable pages,
            // without changing the caller's current device.
            const cudaError_t initialized = cudaInitDevice(d, 0, 0);
            if (initialized != cudaSuccess) {
                why = "CUDA" + std::to_string(d) + " context initialization refused: " + cudaGetErrorString(initialized);
                (void) cudaGetLastError();
                return true;
            }
        }
        const bool shared_mapping = !current_only && devices.size() > 1;
        bool known = false;
        for (size_t i = 0; i < devices.size(); ++i) {
            if (!valid[i]) continue;
            const int d = devices[i];
            const auto& prop = props[i];
            uint64_t allowance = 0;
            std::string note;
            if (!platform::pin_budget(allowance, note, prop.luid, prop.luidDeviceNodeMask, shared_mapping)) continue;
            if (!known || allowance < limit) {
                limit = allowance;
                why = "CUDA" + std::to_string(d) + " " + note;
            }
            known = true;
        }
        return known;
    }
}

}  // namespace

bool host_pin_budget(uint64_t& limit, std::string& why) {
    return query_host_pin_budget(limit, why, /*current_only=*/false);
}

bool host_vmm_pin_budget(uint64_t& limit, std::string& why, bool all_devices) {
    return query_host_pin_budget(limit, why, /*current_only=*/!all_devices);
}

std::vector<uint64_t> ram_pin_slices(std::vector<uint64_t> starts, uint64_t end, uint64_t page, uint64_t target) {
    std::vector<uint64_t> cuts{0};
    if (!end) return cuts;
    page = std::max<uint64_t>(page, 1);
    target = std::max<uint64_t>(target, 1);
    std::sort(starts.begin(), starts.end());
    for (uint64_t at : starts)
        if (at < end && at % page == 0 && at - cuts.back() >= target) cuts.push_back(at);
    cuts.push_back(end);
    return cuts;
}

const uint8_t* ram_pin_alias(const std::vector<uint64_t>& starts,
                             const std::vector<const uint8_t*>& devices, uint64_t off) {
    if (starts.size() != devices.size()) return nullptr;
    const auto next = std::upper_bound(starts.begin(), starts.end(), off);
    if (next == starts.begin()) return nullptr;
    const size_t i = (size_t) (next - starts.begin() - 1);
    return devices[i] ? devices[i] + (size_t) (off - starts[i]) : nullptr;
}

namespace {
cudaError_t register_ram(void* base, size_t bytes, unsigned flags, const uint8_t** device, const char*& operation) {
    operation = "cudaHostRegister";
    if (device) *device = nullptr;
    const cudaError_t e = cudaHostRegister(base, bytes, flags);
    if (e != cudaSuccess || !device) return e;
    operation = "cudaHostGetDevicePointer";
    void* alias = nullptr;
    const cudaError_t mapped = cudaHostGetDevicePointer(&alias, base, 0);
    if (mapped == cudaSuccess && alias) {
        *device = (const uint8_t*) alias;
        return cudaSuccess;
    }
    (void) cudaHostUnregister(base);
    return mapped == cudaSuccess ? cudaErrorInvalidValue : mapped;
}

RamPin pin_ram_bounded(void* base, uint64_t bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds,
                        bool mapped, const uint8_t** device, uint64_t remaining = ~uint64_t(0)) {
    RamPin p;
    if (device) *device = nullptr;
    uint64_t allowance = 0;
    const bool known = host_pin_budget(allowance, p.cap_why);
    if (known) remaining = std::min(remaining, allowance);
    if (remaining < bytes) {
        p.capped = true;
        p.cap = remaining;
        p.refused = "over the pin budget";
    }
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    const auto register_range = [&](uint64_t off, uint64_t n, const uint8_t*& alias) {
        void* at = (uint8_t*) base + off;
        const char* operation;
        const cudaError_t e = register_ram(at, (size_t) n, flags, device ? &alias : nullptr, operation);
        if (e == cudaSuccess) return true;
        p.refused = std::string(operation) + ": " + cudaGetErrorString(e);
        if (off != 0 || n != bytes)
            basalt::log::warn("RAM registration", "%s at %llu MiB for %llu MiB: %d (%s)", operation,
                (unsigned long long) (off >> 20), (unsigned long long) (n >> 20), (int) e, cudaGetErrorString(e));
        (void) cudaGetLastError();
        return false;
    };
    const uint8_t* alias = nullptr;
    if (bytes && !p.capped && register_range(0, bytes, alias)) {
        p.registered_bytes = bytes;
        if (device) *device = alias;
    } else if (bytes && bounds.size() >= 2) {
        p.sliced = true;
        const uint64_t page = platform::system_page_size();
        for (size_t i = 0; i + 1 < bounds.size(); ++i) {
            const uint64_t off = bounds[i], end = bounds[i + 1];
            if (off != p.registered_bytes || end <= off || end > bytes || !page || off % page || end % page ||
                (p.capped && end > p.cap)) break;
            alias = nullptr;
            if (!register_range(off, end - off, alias)) break;
            p.slice_starts.push_back(off);
            if (device) p.slice_devices.push_back(alias);
            p.registered_bytes = end;
            ++p.slices;
        }
        if (device && !p.slice_devices.empty()) *device = p.slice_devices.front();
        if (p.registered_bytes == bytes) p.refused.clear();
    }
    if (!bytes) p.refused = "over the pin budget";
    if (p.registered_bytes < lock_bytes) {
        if constexpr (platform::kBoundHostRegistration) {
            // Leave the unregistered tail pageable when host registration is bounded by an adapter budget,
            // so working-set locks do not compete for the same physical memory pool.
            p.lock_note = "none (kept pageable)";
        } else {
            p.lock_off = p.registered_bytes;
            const auto lr = platform::lock_resident((uint8_t*) base + p.lock_off, lock_bytes - p.lock_off);
            p.locked_bytes = lr.locked_bytes;
            p.lock_note = lr.note;
        }
    }
    return p;
}
}  // namespace

RamPin pin_ram(void* base, uint64_t register_bytes, uint64_t lock_bytes, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    if (platform::kBoundHostRegistration || bounds.size() >= 2)
        return pin_ram_bounded(base, register_bytes, lock_bytes, bounds, mapped, device);
    RamPin p;
    if (device) *device = nullptr;
    const unsigned flags = cudaHostRegisterPortable | (mapped ? cudaHostRegisterMapped : 0u);
    const auto lock_rest = [&](uint64_t from) {
        const platform::LockResult lr = platform::lock_resident((uint8_t*) base + from, lock_bytes - from);
        p.locked_bytes = lr.locked_bytes;
        p.lock_off = from;
        p.lock_note = lr.note;
    };
    if (register_bytes == 0) {
        p.refused = "over the pin budget";
        lock_rest(0);
        return p;
    }
    const char* operation;
    const cudaError_t e = register_ram(base, (size_t) register_bytes, flags, device, operation);
    if (e == cudaSuccess) {
        p.registered_bytes = register_bytes;
        return p;
    }
    p.refused = std::string(operation) + ": " + cudaGetErrorString(e);
    // read here: an error left set would be reported by the next unrelated call that checks
    (void) cudaGetLastError();
    lock_rest(0);
    return p;
}

void unpin_ram(void* base, const RamPin& p) {
    if (p.allocation_backed) return;
    if (p.locked_bytes > 0) platform::unlock_resident((uint8_t*) base + p.lock_off, p.locked_bytes);
    if (p.sliced) {
        for (uint64_t off : p.slice_starts) (void) cudaHostUnregister((uint8_t*) base + off);
    } else if (p.registered_bytes > 0) {
        (void) cudaHostUnregister(base);
    }
}

bool hold_ram(void* base, uint64_t bytes, std::string& note) {
    if constexpr (platform::kBoundHostRegistration) {
        const platform::LockResult lr = platform::lock_resident(base, bytes);
        note = lr.note;
        return lr.ok && lr.locked_bytes >= bytes;
    } else {
        // mapped: a card that gathers the table's rows itself reads this one registration (held_ram_device)
        const cudaError_t e = cudaHostRegister(base, (size_t) bytes, cudaHostRegisterMapped | cudaHostRegisterPortable);
        if (e == cudaSuccess) {
            note = "page-locked by the GPU driver";
            return true;
        }
        note = std::string("the GPU driver did not page-lock it: ") + cudaGetErrorString(e);
        // read here: an error left set would be reported by the next unrelated call that checks
        (void) cudaGetLastError();
        return false;
    }
}

void release_ram(void* base, uint64_t bytes) {
    if constexpr (platform::kBoundHostRegistration) {
        platform::unlock_resident(base, bytes);
    } else {
        (void) bytes;
        if (cudaHostUnregister(base) != cudaSuccess) (void) cudaGetLastError();
    }
}

const uint8_t* held_ram_device(const void* base) {
    if constexpr (platform::kBoundHostRegistration) {
        (void) base;
        return nullptr;
    } else {
        void* device = nullptr;
        if (cudaHostGetDevicePointer(&device, const_cast<void*>(base), 0) == cudaSuccess) return (const uint8_t*) device;
        (void) cudaGetLastError();   // not a registered range: huge pages the OS never pages out, held without the driver
        return nullptr;
    }
}

uint64_t ram_padded(uint64_t bytes) {
    constexpr uint64_t kHuge = 2ull << 20;
    return (bytes + kHuge - 1) / kHuge * kHuge;
}

uint8_t* alloc_ram(uint64_t bytes, bool huge) {
    const uint64_t padded = ram_padded(bytes);
    auto* p = (uint8_t*) platform::alloc_aligned((size_t) padded, 2ull << 20);
    if (p != nullptr) (huge ? platform::advise_hugepages : platform::advise_no_hugepages)(p, padded);
    return p;
}

bool pin_reaches_cma(uint64_t bytes, const platform::HostMemory& m) {
    // A CMA area below this moves too few huge pages at the pin to stall it; the tier keeps its huge pages.
    constexpr uint64_t kCmaFloor = 256ull << 20;
    const uint64_t cma = std::max(m.cma_free, m.cma_total);
    if (cma < kCmaFloor) return false;
    // what the pinnable RAM leaves once the fill is in, and what the free pages leave (page cache the fill would
    // reclaim does not keep the kernel out of the CMA pageblocks), each against what lies in them
    const bool by_room =
        m.pinnable < m.available && m.pinnable - std::min(m.pinnable, bytes) < m.available - m.pinnable;
    const uint64_t outside = m.free - std::min(m.free, m.cma_free);
    return by_room || outside - std::min(outside, bytes) < cma;
}

bool pin_reaches_cma(uint64_t bytes) {
    platform::HostMemory m;
    (void) platform::host_available_memory(m);   // a malformed cgroup file still leaves the meminfo figures
    return pin_reaches_cma(bytes, m);
}

namespace {
constexpr uint64_t kNvmlHeadroom = 512ull << 20;
constexpr uint64_t kNvmlPinRatio = 24;

uint64_t host_vmm_cap(uint64_t budget, bool shared) {
    const uint64_t total_ram = platform::total_physical_memory();
    const uint64_t safety =
        shared ? (total_ram > 0 ? std::clamp<uint64_t>(total_ram / 12, 2ull << 30, 16ull << 30) : (4ull << 30))
               : (3072ull << 20);
    return budget > safety ? budget - safety : 0;
}

struct HostVmmTrack {
    uint64_t pinned = 0;
    uint64_t initial_budget = 0;
    uint64_t initial_host_cap = ~uint64_t(0);
    uint64_t initial_vram_cap = ~uint64_t(0);
    uint64_t initial_nvml_free = ~uint64_t(0);
    uint64_t initial_cuda_free = ~uint64_t(0);
    bool initial_vram_ok = false;
    bool initial_has_nvml = false;
    std::string initial_why;
    bool budget_known = false;
    bool warned = false;
};
constexpr int kMaxTrackedDevices = 16;
std::mutex g_host_vmm_mu;
HostVmmTrack g_host_vmm_dev[kMaxTrackedDevices]{};
HostVmmTrack g_host_vmm_shared{};
}  // namespace

uint64_t host_vmm_peer_reserve(int device, uint64_t reserve, uint64_t bytes, uint64_t unit) {
    if constexpr (!platform::kBoundHostRegistration) return 0;
    OnDevice on(device);
    size_t room = 0, nvml = 0, total = 0;
    if (on.previous < 0 || gpu_mem_info(&room, &total) != cudaSuccess || !nvml_device_memory(nvml, total)) {
        (void) cudaGetLastError();
        return 0;
    }
    if (!unit || room <= reserve || reserve < kNvmlHeadroom || nvml < room) return 0;
    const uint64_t homes = room - reserve;
    const uint64_t cap = (nvml - homes - kNvmlHeadroom) * kNvmlPinRatio;
    if (bytes <= homes + cap) return 0;
    uint64_t budget = 0;
    std::string why;
    if (!host_vmm_pin_budget(budget, why, true)) return 0;
    const uint64_t host_cap = host_vmm_cap(budget, true);
    const uint64_t ram = bytes - homes;
    const uint64_t ram_room = ram_tier_room(platform::pinnable_memory(), platform::ram_reserve(), true);
    // Each byte given back adds one byte to RAM but raises the peer's pin limit by kNvmlPinRatio bytes.
    // Stop at the host limit even if part of the tier must remain pageable. Leave one unit for rounding.
    uint64_t extra = 0;
    while (cap + extra * kNvmlPinRatio < std::min(host_cap, ram + extra)) {
        const uint64_t next = extra + unit;
        if (next > room / 10 || next + unit > homes || ram + next + unit > ram_room) break;
        extra = next;
    }
    return extra;
}

RamAllocation::~RamAllocation() { reset(); }

// Check every device that can access this span, restoring the caller's device on all exits.
// A successful mapping alone does not ensure the next device allocation will succeed.
static cudaError_t check_expert_mapping(int main, const std::vector<int>& cards, uint8_t* span, std::string& why) {
    for (int d : cards) {
        const char* op = "cudaSetDevice";
        cudaError_t e = d == main ? cudaSuccess : cudaSetDevice(d);
        size_t free = 0, total = 0;
        void* probe = nullptr;
        if (e == cudaSuccess) {
            op = "cudaMemGetInfo";
            e = cudaMemGetInfo(&free, &total);
        }
        if (e == cudaSuccess) {
            op = "cudaMalloc(1 MiB)";
            e = cudaMalloc(&probe, 1ull << 20);
        }
        if (e == cudaSuccess && span) {
            op = "host VMM read";
            e = cudaMemcpy(probe, span, 1, cudaMemcpyDefault);
        }
        if (probe) {
            const auto released = cudaFree(probe);
            if (e == cudaSuccess && released != cudaSuccess) { op = "cudaFree"; e = released; }
        }
        if (e != cudaSuccess) (void) cudaGetLastError();
        if (d != main && cudaSetDevice(main) != cudaSuccess) {
            why = "cannot restore CUDA" + std::to_string(main);
            return cudaErrorInvalidDevice;
        }
        if (e != cudaSuccess) {
            why = "CUDA" + std::to_string(d) + " " + op + ": " + cudaGetErrorString(e);
            return e;
        }
    }
    return cudaSuccess;
}

// Only the probe exits here. Do not initialize any more CUDA objects or run driver destructors after OOM.
[[noreturn]] static void finish_pin_probe(uint64_t peak) {
    std::printf("PIN_PEAK_BYTES %llu\n", static_cast<unsigned long long>(peak));
    std::fflush(stdout);
    platform::hard_exit(0);
}

// Batch the first quarter of physical RAM only across layers with the same GPU permissions.
// In a fresh refinement process, rebuild the measured prefix in one allocation per contiguous peer group.
struct PinStep {
    uint64_t bytes;
    size_t layer;
    unsigned percent;
    bool bulk;
};

static std::vector<PinStep> pin_steps(const std::vector<uint64_t>& spans, const std::vector<int>& peers,
                                      uint64_t granularity) {
    std::vector<PinStep> steps;
    const auto& pin = pin_calibration;
    const uint64_t ram = platform::total_physical_memory();
    const uint64_t start = pin.bulk_start && ram >= (28ull << 30) ? ram / 4 : pin.refine_start_bytes;
    uint64_t bulk = start / granularity;
    for (size_t i = 0; i < spans.size(); ++i) {
        if (!spans[i]) continue;
        const uint64_t units = 1 + (spans[i] - 1) / granularity;
        uint64_t done = std::min(bulk, units);
        if (done) {
            bulk -= done;
            uint64_t bytes = done * granularity;
            if (!steps.empty() && (peers.empty() || peers[steps.back().layer] == peers[i])) {
                bytes += steps.back().bytes;
                steps.pop_back();
            }
            steps.push_back({bytes, i, static_cast<unsigned>(100.0 * double(done) / double(units)), true});
        }
        // The quarter-RAM start can end inside a layer. Count tenths from that exact offset.
        if (done == units) continue;
        const uint64_t offset = done;
        constexpr unsigned parts = 10;
        const unsigned stride = i >= pin.refine_layer ? 1 : parts;
        for (unsigned f = stride; f <= parts && done < units; f += stride) {
            const uint64_t delta = units / parts * f + (units % parts * f) / parts;
            const uint64_t end = offset + std::min(delta, units - offset);
            const unsigned percent = offset ? static_cast<unsigned>(100.0 * double(end) / double(units)) : f * 100 / parts;
            if (end > done) steps.push_back({(end - done) * granularity, i, percent, false});
            done = end;
        }
    }
    return steps;
}

bool RamAllocation::allocate_experts(std::vector<RamAllocation>& out, const std::vector<uint64_t>& spans,
                                     bool huge, const std::vector<int>& layer_peers, std::string& err) {
    if (!layer_peers.empty() && layer_peers.size() != spans.size()) {
        err = "expert layer and peer counts differ";
        return false;
    }
    const auto peer_at = [&](size_t layer) { return layer_peers.empty() ? -1 : layer_peers[layer]; };
    out.clear();
    out.resize(spans.size());
    const uint64_t granularity = platform::kPreferHostVmm ? vmm::host_granularity() : 0;
    auto pin = pin_calibration;
    if (pin.measuring && !granularity) finish_pin_probe(0);
    const bool managed = granularity && (pin.measuring || pin.calibrated);
    size_t kept = 0;
    if (managed) {
        int main = 0, count = 0;
        if (cudaGetDevice(&main) != cudaSuccess || main < 0 || main >= kMaxTrackedDevices ||
            cudaGetDeviceCount(&count) != cudaSuccess) {
            err = "cannot enumerate expert tier devices";
            return false;
        }
        std::vector<int> cards{main};
        for (int d : layer_peers) {
            if (d < -1 || d >= count) {
                err = "invalid expert peer device";
                return false;
            }
            if (d >= 0 && std::find(cards.begin(), cards.end(), d) == cards.end() && vmm::host_mappable(d))
                cards.push_back(d);
        }
        std::string why;
        if (check_expert_mapping(main, cards, nullptr, why) != cudaSuccess) {
            err = "before expert pinning: " + why;
            return false;
        }
        const auto action = pin.check_headroom(spans, granularity);
        if (action == PinCalibration::HeadroomAction::RaiseReserve) {
            basalt::log::warn("basalt memory", "Rejected \"pin-ram-reserve-mib\": %llu. Whole-layer allocation "
                              "would leave %.2f MiB of headroom (below 912 MiB). Using %llu MiB instead. "
                              "Resulting headroom: %.2f MiB.",
                              static_cast<unsigned long long>(pin_calibration.reserve >> 20),
                              pin_calibration.headroom(spans, granularity) / 1048576.,
                              static_cast<unsigned long long>(pin.reserve >> 20),
                              pin.headroom(spans, granularity) / 1048576.);
        } else if (action == PinCalibration::HeadroomAction::Warn) {
            basalt::log::warn("basalt memory", "Whole-layer allocation leaves %.2f MiB of pinned RAM headroom "
                              "(below 1280 MiB). Keeping \"pin-ram-reserve-mib\": %llu. "
                              "Later pinned allocations may fail.",
                              pin.headroom(spans, granularity) / 1048576.,
                              static_cast<unsigned long long>(pin.reserve >> 20));
        }
        const uint64_t limit = pin.ceiling();
        uint64_t peak = 0;
        std::vector<PinStep> steps;
        if (pin.measuring) {
            steps = pin_steps(spans, layer_peers, granularity);
            out.resize(steps.size());
        }
        for (; kept < out.size(); ++kept) {
            const size_t layer = pin.measuring ? steps[kept].layer : kept;
            const uint64_t bytes = pin.measuring ? steps[kept].bytes : spans[layer];
            if (!bytes) continue;
            const auto probe_oom = [&] {
                // A failed mapping can leave CUDA unusable. Only the server starts the next pass.
                if (steps[kept].bulk) std::puts("PIN_RETRY_SMALL");
                else if (pin.refine_layer == UINT64_MAX) std::printf("PIN_REFINE %zu\n", layer);
                finish_pin_probe(peak);
            };
            if (pin.calibrated) {
                const uint64_t remaining = limit - peak;
                if (!PinCalibration::fits(bytes, remaining, granularity)) {
                    basalt::log::info("basalt memory", "Expert pin limit: %.2f GiB (= peak - %.2f GiB). "
                                      "Use config: \"pin-ram-reserve-mib\": %llu to change this.",
                                      limit / 1073741824., pin.reserve / 1073741824.,
                                      static_cast<unsigned long long>(pin.reserve >> 20));
                    basalt::log::info("basalt memory", "Pinned expert layers: %zu out of %zu (%.2f GiB). "
                                      "The remaining layers will use pageable RAM.", kept, spans.size(), peak / 1073741824.);
                    break;
                }
            }
            RamAllocation& a = out[kept];
            int code = 0;
            a.data_ = vmm::alloc_host(bytes, a.capacity_, false, &code, peer_at(layer), &a.vmm_readers_);
            if (!a.data_) {
                if (code != CUDA_ERROR_OUT_OF_MEMORY) {
                    err = "expert host VMM allocation failed at layer " + std::to_string(layer) +
                          " (driver code " + std::to_string(code) + ")";
                    return false;
                }
                if (pin.measuring) probe_oom();
                err = "expert pinning out of memory at layer " + std::to_string(layer);
                return false;
            }
            a.bytes_ = bytes;
            a.allocation_pinned_ = true;
            a.vmm_shared_ = a.vmm_readers_.size() > 1;
            a.vmm_device_ = a.vmm_shared_ ? -1 : main;
            {
                std::lock_guard<std::mutex> lk(g_host_vmm_mu);
                auto& track = a.vmm_shared_ ? g_host_vmm_shared : g_host_vmm_dev[main];
                track.pinned += a.capacity_;
            }
            *a.data_ = 0;  // the loader has not filled this span yet
            const auto status = check_expert_mapping(main, a.vmm_readers_, a.data_, why);
            if (status != cudaSuccess) {
                if (pin.measuring && status == cudaErrorMemoryAllocation) probe_oom();
                err = "expert pinning failed: " + why;
                return false;
            }
            peak += a.capacity_;
            if (pin.measuring) {
                std::printf("PIN_PROGRESS %zu.%02u %zu %llu\n", layer + steps[kept].percent / 100,
                            steps[kept].percent % 100, spans.size(),
                            static_cast<unsigned long long>(peak));
                std::fflush(stdout);
            }
        }
        if (pin.measuring) finish_pin_probe(peak);
    }
    for (size_t i = kept; i < spans.size(); ++i) {
        if (!out[i].allocate(spans[i], !managed, huge, !layer_peers.empty())) {
            err = "cannot allocate RAM expert layer " + std::to_string(i);
            return false;
        }
        if (managed) out[i].vmm_capped_ = true;  // never register the pageable tail a second time
    }
    return true;
}

RamAllocation::RamAllocation(RamAllocation&& other) noexcept { *this = std::move(other); }

RamAllocation& RamAllocation::operator=(RamAllocation&& other) noexcept {
    if (this == &other) return *this;
    reset();
    data_ = std::exchange(other.data_, nullptr);
    bytes_ = std::exchange(other.bytes_, 0);
    capacity_ = std::exchange(other.capacity_, 0);
    allocation_pinned_ = std::exchange(other.allocation_pinned_, false);
    vmm_capped_ = std::exchange(other.vmm_capped_, false);
    vmm_shared_ = std::exchange(other.vmm_shared_, false);
    vmm_device_ = std::exchange(other.vmm_device_, -1);
    vmm_readers_ = std::move(other.vmm_readers_);
    return *this;
}

bool RamAllocation::can_copy_on(int device, const RamPin& pin) const {
    if (device < 0 || !data_ || !bytes_ || pin.registered_bytes < bytes_) return false;
    // The ordinary registration path uses cudaHostRegisterPortable. VMM grants access per device.
    return !allocation_pinned_ || std::find(vmm_readers_.begin(), vmm_readers_.end(), device) != vmm_readers_.end();
}

bool RamAllocation::allocate(uint64_t bytes, bool pin, bool huge, bool all_devices) {
    reset();
    if (!bytes) return true;
    if (bytes > SIZE_MAX - ((2ull << 20) - 1)) return false;
    if constexpr (platform::kPreferHostVmm) {
        if (pin && vmm::host_granularity() > 0) {
            std::lock_guard<std::mutex> lk(g_host_vmm_mu);
            int dev_count = 0;
            const bool multi_gpu = (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 1);
            if (!multi_gpu) (void) cudaGetLastError();
            int cur_dev = 0;
            if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0 || cur_dev >= kMaxTrackedDevices) {
                (void) cudaGetLastError();
                cur_dev = 0;
            }
            const bool shared = all_devices && multi_gpu;
            HostVmmTrack& track = shared ? g_host_vmm_shared : g_host_vmm_dev[cur_dev];
            uint64_t budget = 0;
            std::string why;
            const bool known = host_vmm_pin_budget(budget, why, /*all_devices=*/shared);
            const uint64_t host_cap = known ? host_vmm_cap(budget, shared) : ~uint64_t(0);
            uint64_t cur_safe = host_cap;
            // On WDDM, mapping host VMM pages into a GPU context can hit a hidden local VidMm residency ceiling
            // that cudaMemGetInfo() does not deduct incrementally until it abruptly fails with code 2 (out of memory).
            // Bound cumulative host VMM per track from each mapped card's real free local VRAM (NVML when available,
            // falling back to cudaMemGetInfo) so single, peer, and split all fall back cleanly to pageable RAM
            // whenever dense weights or large contexts leave tight VRAM headroom.
            const auto min_mapped_vram = [&](uint64_t& min_nvml_vf, uint64_t& min_cuda_vf, bool& has_nvml) -> bool {
                if constexpr (!platform::kBoundHostRegistration) {
                    min_nvml_vf = min_cuda_vf = ~uint64_t(0);
                    has_nvml = false;
                    return true;
                } else {
                    min_nvml_vf = min_cuda_vf = ~uint64_t(0);
                    has_nvml = true;
                    const auto check_dev = [&](int d) -> bool {
                        const bool sw = d != cur_dev;
                        if (sw && cudaSetDevice(d) != cudaSuccess) { (void) cudaGetLastError(); return false; }
                        size_t vf = 0, vt = 0;
                        const cudaError_t e = cudaMemGetInfo(&vf, &vt);
                        size_t nf = 0, nt = 0;
                        const bool nvml_ok = (e == cudaSuccess) && nvml_device_memory(nf, nt);
                        if (sw) (void) cudaSetDevice(cur_dev);
                        if (e != cudaSuccess) { (void) cudaGetLastError(); return false; }
                        min_cuda_vf = std::min<uint64_t>(min_cuda_vf, (uint64_t) vf);
                        if (nvml_ok) min_nvml_vf = std::min<uint64_t>(min_nvml_vf, (uint64_t) nf);
                        else has_nvml = false;
                        return true;
                    };
                    if (shared) {
                        for (int d = 0; d < dev_count; ++d)
                            if ((d == cur_dev || device_ctx_active(d)) && !check_dev(d)) return false;
                        return min_cuda_vf != ~uint64_t(0);
                    }
                    return check_dev(cur_dev);
                }
            };
            const auto track_name = [&]() -> std::string {
                return shared ? "shared" : ("CUDA" + std::to_string(cur_dev));
            };
            const auto vram_cap_from = [](uint64_t nvml_vf, uint64_t cuda_vf, bool has_nvml) -> uint64_t {
                if (has_nvml) return nvml_vf > kNvmlHeadroom ? (nvml_vf - kNvmlHeadroom) * kNvmlPinRatio : 0;
                constexpr uint64_t kCudaHeadroom = 256ull << 20;
                return cuda_vf > kCudaHeadroom ? (cuda_vf - kCudaHeadroom) * 64ull : 0;
            };
            if (track.pinned == 0) {
                track.initial_host_cap = host_cap;
                track.initial_why = why;
                track.initial_vram_cap = ~uint64_t(0);
                track.initial_nvml_free = ~uint64_t(0);
                track.initial_cuda_free = ~uint64_t(0);
                track.initial_vram_ok = false;
                track.initial_has_nvml = false;
                if constexpr (platform::kBoundHostRegistration) {
                    uint64_t min_nvml_vf = ~uint64_t(0), min_cuda_vf = ~uint64_t(0);
                    bool has_nvml = false;
                    if (min_mapped_vram(min_nvml_vf, min_cuda_vf, has_nvml)) {
                        const uint64_t vram_cap = vram_cap_from(min_nvml_vf, min_cuda_vf, has_nvml);
                        track.initial_vram_ok = true;
                        track.initial_has_nvml = has_nvml;
                        track.initial_nvml_free = min_nvml_vf;
                        track.initial_cuda_free = min_cuda_vf;
                        track.initial_vram_cap = vram_cap;
                        cur_safe = std::min(cur_safe, vram_cap);
                        track.budget_known = true;
                        track.initial_budget = cur_safe;
                    } else {
                        track.budget_known = true;
                        track.initial_budget = 0;
                    }
                } else {
                    (void) vram_cap_from;
                    track.budget_known = known;
                    track.initial_budget = cur_safe;
                }
            }
            uint64_t remaining = cur_safe;
            if (track.budget_known) {
                const uint64_t tracked =
                    track.initial_budget > track.pinned ? track.initial_budget - track.pinned : 0;
                remaining = std::min(remaining, tracked);
            }
            // Track cumulative host-VMM allocations per adapter (or across adapters for shared peer mappings)
            // so multi-layer loops stay below WDDM host commit and hidden local VidMm ceilings.
            if ((!track.budget_known && !known) || bytes <= remaining) {
                data_ = vmm::alloc_host(bytes, capacity_, all_devices, nullptr, -1, &vmm_readers_);
                if (data_ != nullptr) {
                    bool post_ok = true;
                    if constexpr (platform::kBoundHostRegistration) {
                        uint64_t post_nvml = ~uint64_t(0), post_cuda = ~uint64_t(0);
                        bool post_has_nvml = false;
                        post_ok = min_mapped_vram(post_nvml, post_cuda, post_has_nvml);
                    }
                    if (!post_ok) {
                        vmm::free_host(data_, capacity_);
                        vmm_readers_.clear();
                        data_ = nullptr;
                        capacity_ = 0;
                        vmm_capped_ = true;
                        track.budget_known = true;
                        if constexpr (platform::kBoundHostRegistration) {
                            uint64_t rb_nvml = ~uint64_t(0), rb_cuda = ~uint64_t(0);
                            bool rb_has_nvml = false;
                            if (min_mapped_vram(rb_nvml, rb_cuda, rb_has_nvml)) {
                                const uint64_t rb_cap = vram_cap_from(rb_nvml, rb_cuda, rb_has_nvml);
                                track.initial_budget = std::min<uint64_t>(track.pinned, rb_cap);
                                basalt::log::warn(
                                    "RAM allocation",
                                    "host VMM rollback on %s at %.2f GiB (re-derived limit %.2f GiB); keeping remaining spans pageable",
                                    track_name().c_str(), (double) track.pinned / 1073741824.0,
                                    (double) rb_cap / 1073741824.0);
                            } else {
                                track.initial_budget = track.pinned;
                                basalt::log::warn(
                                    "RAM allocation",
                                    "host VMM rollback on %s at %.2f GiB: device memory query still failing; keeping remaining spans pageable",
                                    track_name().c_str(), (double) track.pinned / 1073741824.0);
                            }
                        } else {
                            track.initial_budget = track.pinned;
                        }
                        track.warned = true;
                    } else {
                        allocation_pinned_ = true;
                        vmm_shared_ = shared;
                        vmm_device_ = shared ? -1 : cur_dev;
                        track.pinned += capacity_;
                    }
                } else {
                    vmm_capped_ = true;
                    if (!track.warned) {
                        track.warned = true;
                        basalt::log::warn(
                            "RAM allocation",
                            "host VMM allocation refused on %s at %.2f GiB (%.2f GiB requested); keeping remaining spans pageable",
                            track_name().c_str(), (double) track.pinned / 1073741824.0, (double) bytes / 1073741824.0);
                    }
                }
            } else {
                vmm_capped_ = true;
                if (!track.warned) {
                    track.warned = true;
                    auto fmt_gib = [](uint64_t v) -> std::string {
                        if (v == ~uint64_t(0)) return "unbounded";
                        char b[32];
                        std::snprintf(b, sizeof b, "%.2f GiB", (double) v / 1073741824.0);
                        return b;
                    };
                    std::string detail = "req " + fmt_gib(bytes) + ", host_cap " + fmt_gib(track.initial_host_cap);
                    if (!track.initial_why.empty()) detail += " (" + track.initial_why + ")";
                    if constexpr (platform::kBoundHostRegistration) {
                        if (track.initial_vram_ok) {
                            detail += ", nvml_free " +
                                      (track.initial_has_nvml ? fmt_gib(track.initial_nvml_free) : std::string("n/a")) +
                                      ", cuda_free " + fmt_gib(track.initial_cuda_free) + ", vram_cap " +
                                      fmt_gib(track.initial_vram_cap);
                        } else {
                            detail += ", vram_cap query-failed";
                        }
                    }
                    basalt::log::warn(
                        "RAM allocation",
                        "host VMM cap reached on %s (%.2f GiB pinned, %.2f GiB limit; %s); keeping remaining spans pageable",
                        track_name().c_str(), (double) track.pinned / 1073741824.0,
                        (double) (track.budget_known ? track.initial_budget : cur_safe) / 1073741824.0,
                        detail.c_str());
                }
            }
        }
    }
    if (!data_) {
        data_ = alloc_ram(bytes, huge);
        if (data_) capacity_ = ram_padded(bytes);
    }
    if (!data_) return false;
    bytes_ = bytes;
    return true;
}

void RamAllocation::reset() {
    if (allocation_pinned_) {
        vmm::free_host(data_, capacity_);
        std::lock_guard<std::mutex> lk(g_host_vmm_mu);
        HostVmmTrack* track = vmm_shared_ ? &g_host_vmm_shared
                                          : (vmm_device_ >= 0 && vmm_device_ < kMaxTrackedDevices
                                                 ? &g_host_vmm_dev[vmm_device_]
                                                 : nullptr);
        if (track != nullptr) {
            track->pinned = track->pinned > capacity_ ? track->pinned - capacity_ : 0;
            if (track->pinned == 0) {
                track->budget_known = false;
                track->initial_budget = 0;
                track->warned = false;
            }
        }
    } else {
        platform::free_aligned(data_);
    }
    data_ = nullptr;
    bytes_ = capacity_ = 0;
    allocation_pinned_ = false;
    vmm_capped_ = false;
    vmm_shared_ = false;
    vmm_device_ = -1;
    vmm_readers_.clear();
}

RamPin pin_ram(const RamAllocation& allocation, const std::vector<uint64_t>& bounds, bool mapped,
               const uint8_t** device) {
    if (device) *device = nullptr;
    if (!allocation.data()) return {};
    if (allocation.allocation_pinned()) {
        RamPin p;
        p.registered_bytes = allocation.capacity();
        p.allocation_backed = true;
        if (device) *device = allocation.data();
        return p;
    }
    return pin_ram(allocation.data(), allocation.capacity(), allocation.bytes(), bounds, mapped, device);
}

std::vector<RamPin> pin_ram_spans(const std::vector<RamAllocation>& allocations, bool mapped) {
    std::vector<uint8_t*> ordinary;
    std::vector<uint64_t> bytes;
    bool has_ordinary = false;
    for (const auto& a : allocations) {
        const bool skip_reg = a.allocation_pinned() || (platform::kBoundHostRegistration && a.vmm_capped());
        ordinary.push_back(skip_reg ? nullptr : a.data());
        bytes.push_back(a.bytes());
        has_ordinary = has_ordinary || ordinary.back() != nullptr;
    }
    auto pins = has_ordinary ? pin_ram_spans(ordinary, bytes, mapped) : std::vector<RamPin>(allocations.size());
    for (size_t i = 0; i < allocations.size(); ++i) {
        if (allocations[i].allocation_pinned()) {
            pins[i] = pin_ram(allocations[i], {}, mapped);
        } else if (platform::kBoundHostRegistration && allocations[i].vmm_capped()) {
            pins[i].capped = true;
            pins[i].refused = "over the pin budget";
            pins[i].lock_note = "none (kept pageable)";
        }
    }
    return pins;
}

std::vector<RamPin> pin_ram_spans(const std::vector<uint8_t*>& spans, const std::vector<uint64_t>& bytes, bool mapped) {
    uint64_t budget = 0;
    std::string why;
    const size_t n = std::min(spans.size(), bytes.size());
    const bool known = platform::kBoundHostRegistration ? host_pin_budget(budget, why) : platform::pin_budget(budget, why);
    std::vector<RamPin> pins(spans.size());
    uint64_t pinned = 0;
    if constexpr (platform::kBoundHostRegistration) {
        {
            std::lock_guard<std::mutex> lk(g_host_vmm_mu);
            if (known) {
                if (g_host_vmm_shared.budget_known) {
                    const uint64_t tracked = g_host_vmm_shared.initial_budget > g_host_vmm_shared.pinned
                                                 ? g_host_vmm_shared.initial_budget - g_host_vmm_shared.pinned
                                                 : 0;
                    budget = std::min(budget, tracked);
                }
                for (int d = 0; d < kMaxTrackedDevices; ++d) {
                    if (!g_host_vmm_dev[d].budget_known) continue;
                    const uint64_t tracked = g_host_vmm_dev[d].initial_budget > g_host_vmm_dev[d].pinned
                                                 ? g_host_vmm_dev[d].initial_budget - g_host_vmm_dev[d].pinned
                                                 : 0;
                    budget = std::min(budget, tracked);
                }
            }
        }
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            // Adapter usage can lag registration; also charge each span against the initial allowance.
            const uint64_t remaining = known ? (budget > pinned ? budget - pinned : 0) : ~uint64_t(0);
            pins[i] = pin_ram_bounded(spans[i], padded, bytes[i], {}, mapped, nullptr, remaining);
            pinned += pins[i].registered_bytes;
        }
    } else {
        uint64_t total = 0;
        for (size_t i = 0; i < n; ++i)
            if (spans[i] != nullptr) total += ram_padded(bytes[i]);
        const bool limited = known && budget < total;
        for (size_t i = 0; i < n; ++i) {
            if (spans[i] == nullptr) continue;
            const uint64_t padded = ram_padded(bytes[i]);
            const bool room = !limited || (pinned <= budget && padded <= budget - pinned);
            pins[i] = pin_ram(spans[i], room ? padded : 0, bytes[i], {}, mapped);
            pinned += pins[i].registered_bytes;
        }
    }
    return pins;
}

}  // namespace basalt::core
