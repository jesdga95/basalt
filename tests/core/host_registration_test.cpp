// Registration ownership, independent mapped aliases, host endpoints on every visible card and the hold of a CPU-read range.
#include "basalt/core/ram_load.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/elementwise.hpp"
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <utility>

namespace basalt::core {
struct RamAllocationFixture {
    // Reproduce a refused VMM allocation without exhausting the host's pin budget.
    static void cap(RamAllocation& span) { span.vmm_capped_ = true; }
};
}

namespace {
void require(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); std::exit(1); }
}
void checked(cudaError_t e, int line) {
    if (e != cudaSuccess) { std::printf("CUDA at line %d: %s\n", line, cudaGetErrorString(e)); std::exit(1); }
}
#define ck(call) checked((call), __LINE__)
void roundtrip(uint8_t* host, size_t bytes, int cards) {
    std::vector<uint8_t> expected(host, host + bytes);
    for (int d = 0; d < cards; ++d) {
        ck(cudaSetDevice(d));
        uint8_t* gpu = nullptr;
        cudaStream_t s{};
        ck(cudaMalloc(&gpu, bytes));
        ck(cudaStreamCreate(&s));
        ck(cudaMemcpyAsync(gpu, host, bytes, cudaMemcpyHostToDevice, s));
        ck(cudaStreamSynchronize(s));
        std::memset(host, 0, bytes);
        ck(cudaMemcpyAsync(host, gpu, bytes, cudaMemcpyDeviceToHost, s));
        ck(cudaStreamSynchronize(s));
        require(std::memcmp(host, expected.data(), bytes) == 0, "host endpoint roundtrip changed bytes");
        ck(cudaStreamDestroy(s));
        ck(cudaFree(gpu));
    }
    ck(cudaSetDevice(0));
}
}

int main() {
    using namespace basalt::core;
    using namespace basalt::platform;
    require(ram_pin_slices({80, 0, 32, 16, 48, 64, 32}, 80, 16, 32) ==
            std::vector<uint64_t>({0, 32, 64, 80}), "slice cuts must be sorted and page aligned");
    require(ram_pin_slices({0, 12, 24, 36, 48, 60, 72}, 72, 16, 32) ==
            std::vector<uint64_t>({0, 48, 72}), "an object straddles a registration");
    require(ram_pin_slices({}, 0, 4096, 32).size() == 1, "empty registration");
    uint8_t a[64]{}, b[64]{};
    require(ram_pin_alias({0, 32}, {a, b}, 40) == b + 8, "second slice reused the first alias");
    require(ram_pin_alias({0, 32}, {a}, 40) == nullptr, "incomplete alias table accepted");
    require(pin_reserve(0) == (1ull << 30) && pin_reserve(100ull << 30) == (5ull << 30), "budget reserve");

    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) return 77;
    ck(cudaSetDevice(0));
    uint64_t allowance = 0;
    std::string why;
    const bool known = host_pin_budget(allowance, why);
    int current = -1;
    ck(cudaGetDevice(&current));
    require(current == 0, "budget probe changed the current card");
    std::printf("portable allowance: %s %llu MiB %s\n", known ? "known" : "driver",
                (unsigned long long) (allowance >> 20), why.c_str());
    if (cards > 1) {
        ck(cudaSetDevice(1));
        (void) host_pin_budget(allowance, why);
        ck(cudaGetDevice(&current));
        require(current == 1, "budget probe switched away from the helper card");
        ck(cudaSetDevice(0));
    }

    constexpr uint64_t chunk = 2ull << 20;
    {
        std::vector<RamAllocation> spans(1);
        auto& span = spans.front();
        require(span.allocate(chunk, false), "allocate capped span");
        RamAllocationFixture::cap(span);
        const uint8_t* alias = span.data();
        auto single = pin_ram(span, {}, true, &alias);
        unpin_ram(span.data(), single);
        auto batch = pin_ram_spans(spans, true);
        unpin_ram(span.data(), batch.front());
        for (const auto* p : {&single, &batch.front()}) {
            // A refused host VMM mapping (vmm_capped) still registers the landed copy up to the driver's pin budget.
            if constexpr (basalt::platform::kBoundHostRegistration) {
                require(p->registered_bytes >= chunk && p->registered_bytes <= span.capacity() && alias,
                        "capped span was not registered");
            } else {
                require(p->registered_bytes >= chunk && alias, "unbounded registration skipped");
            }
        }
        // What the registration budget does not cover stays pageable (never locked on WDDM).
        const RamPin none = pin_ram(span.data(), 0, chunk, {}, true);
        require(!none.registered_bytes, "partial pin registered past its budget");
        if constexpr (basalt::platform::kBoundHostRegistration)
            require(!none.locked_bytes && none.lock_note == "none (kept pageable)",
                    "the unpinned remainder was not left pageable");
        unpin_ram(span.data(), none);
    }
    auto* host = alloc_ram(3 * chunk);
    require(host != nullptr, "allocate registration fixture");
    std::memset(host, 0x6d, 3 * chunk);
    const uint8_t* device = nullptr;
    RamPin whole = pin_ram(host, 3 * chunk, 3 * chunk, {}, true, &device);
    require(whole.registered_bytes == 3 * chunk && device, "whole registration has no mapped alias");
    std::printf("whole range roundtrip\n");
    roundtrip(host, 3 * chunk, cards);
    unpin_ram(host, whole);
    ck(cudaGetLastError());

    {
        // The last range belongs to another registration. Whole registration must fail without taking ownership of it.
        ck(cudaHostRegister(host + 2 * chunk, chunk, cudaHostRegisterPortable | cudaHostRegisterMapped));
        device = host;
        RamPin duplicate = pin_ram(host + 2 * chunk, chunk, 0, {}, true, &device);
        require(!duplicate.registered_bytes && !device, "failed registration retained a stale alias");
        require(duplicate.refused.find("cudaHostRegister: ") == 0, "missing registration error");
        ck(cudaGetLastError());
        RamPin sliced = pin_ram(host, 3 * chunk, 0, {0, chunk, 2 * chunk, 3 * chunk}, true, &device);
        require(sliced.sliced && sliced.slices == 2 && sliced.registered_bytes == 2 * chunk, "partial registration ownership");
        require(sliced.slice_devices.size() == 2, "mapped aliases were lost");
        for (int i = 0; i < 2; ++i) {
            void* alias = nullptr;
            ck(cudaHostGetDevicePointer(&alias, host + i * chunk, 0));
            require(ram_pin_alias(sliced.slice_starts, sliced.slice_devices, i * chunk + 19) ==
                    (const uint8_t*) alias + 19, "wrong device alias in a slice");
            uint8_t from_alias[32]{};
            ck(cudaMemcpy(from_alias, (const uint8_t*) alias + 19, sizeof from_alias, cudaMemcpyDeviceToHost));
            require(std::memcmp(from_alias, host + i * chunk + 19, sizeof from_alias) == 0, "mapped alias changed bytes");
        }
        for (int i = 0; i < 3; ++i) roundtrip(host + i * chunk, chunk, cards);
        unpin_ram(host, sliced);
        ck(cudaGetLastError());
        ck(cudaHostUnregister(host + 2 * chunk));  // remains owned by the fixture
        ck(cudaHostRegister(host, 3 * chunk, cudaHostRegisterPortable));
        ck(cudaHostUnregister(host));             // every range taken by pin_ram was released
    }
    {
        // The driver's allowance bounds the cases below; a case the live allowance cannot pay for is skipped.
        uint64_t live_allowance = 0;
        std::string live_why;
        const bool live_known = host_pin_budget(live_allowance, live_why);
        const bool room_for_two = !live_known || live_allowance >= 2 * chunk;
        const bool room_for_three = !live_known || live_allowance >= 3 * chunk;
        if (!room_for_two)
            std::printf("pin allowance %llu MiB (%s) below the 2 * chunk precondition; capped-slice and empty-bounds "
                        "cases skipped\n",
                        (unsigned long long) (live_allowance >> 20), live_why.c_str());
        if (!room_for_three)
            std::printf("pin allowance %llu MiB (%s) below the 3 * chunk precondition; full-budget case skipped\n",
                        (unsigned long long) (live_allowance >> 20), live_why.c_str());
        if (room_for_two) {
            // A budget that pays for two of three slices registers exactly those, and leaves the rest pageable.
            const std::vector<uint64_t> cuts{0, chunk, 2 * chunk, 3 * chunk};
            device = nullptr;
            const RamPin capped = pin_ram_bounded(host, 3 * chunk, 3 * chunk, cuts, true, &device, 2 * chunk);
            require(capped.capped && capped.cap == 2 * chunk, "a budget under the span caps the registration");
            require(capped.sliced && capped.slices == 2 && capped.slice_starts.size() == 2,
                    "the budget pays for two slices");
            require(capped.slice_starts == std::vector<uint64_t>({0, chunk}), "the paid slices are the leading ones");
            require(capped.registered_bytes == 2 * chunk && device, "only the paid slices are registered");
            require(capped.slice_devices.size() == 2, "the paid slices lost their mapped aliases");
            if constexpr (kBoundHostRegistration)
                require(!capped.locked_bytes && !capped.lock_off && capped.lock_note == "none (kept pageable)",
                        "the slice past the budget stays pageable, not locked");
            unpin_ram(host, capped);
            ck(cudaGetLastError());
            ck(cudaHostRegister(host, 3 * chunk, cudaHostRegisterPortable));
            ck(cudaHostUnregister(host));             // every slice pin_ram_bounded took was released

            // Empty bounds offer no cut: a budget under the span pins nothing, a full one pins all of it.
            device = host;
            const RamPin short_budget = pin_ram_bounded(host, 3 * chunk, 3 * chunk, {}, true, &device, 2 * chunk);
            require(short_budget.capped && !short_budget.registered_bytes && !short_budget.slices && !device,
                    "empty bounds pin nothing below the span's size");
            if constexpr (kBoundHostRegistration)
                require(!short_budget.locked_bytes, "an unregistered span over budget is not locked");
            unpin_ram(host, short_budget);
        }
        if (room_for_three) {
            const RamPin full_budget = pin_ram_bounded(host, 3 * chunk, 3 * chunk, {}, true, &device, 3 * chunk);
            require(!full_budget.capped && full_budget.registered_bytes == 3 * chunk && device,
                    "empty bounds pin the whole span once the budget covers it");
            unpin_ram(host, full_budget);
            ck(cudaGetLastError());
            ck(cudaHostRegister(host, 3 * chunk, cudaHostRegisterPortable));
            ck(cudaHostUnregister(host));             // the whole-range pin was released
        }
    }
    RamPin none = pin_ram(host, 0, chunk, {}, false);
    require(none.registered_bytes == 0 && none.slices == 0, "zero-byte registration was attempted");
    unpin_ram(host, none);

    {
        // slice_first: no whole-range attempt; every slice registers, aliases are independent on both
        // sides of each cut, and unpin releases every slice (the range registers whole again afterwards).
        for (int i = 0; i < 3; ++i) std::memset(host + i * chunk, 0x40 + i, (size_t) chunk);
        RamPin first = pin_ram(host, 3 * chunk, 3 * chunk, {0, chunk, 2 * chunk, 3 * chunk}, true, &device,
                               /*slice_first=*/true);
        require(first.sliced && first.slices == 3 && first.registered_bytes == 3 * chunk,
                "slice-first registration incomplete");
        require(first.slice_starts == std::vector<uint64_t>({0, chunk, 2 * chunk}), "slice-first starts wrong");
        require(first.slice_devices.size() == 3 && device == first.slice_devices.front(), "slice-first aliases lost");
        require(first.refused.empty(), "slice-first full success must clear refused");
        for (int i = 0; i < 3; ++i) {
            void* alias = nullptr;
            ck(cudaHostGetDevicePointer(&alias, host + i * chunk, 0));
            require(ram_pin_alias(first.slice_starts, first.slice_devices, i * chunk + 19) ==
                    (const uint8_t*) alias + 19, "wrong device alias in a slice-first slice");
            uint8_t from_alias[32]{};
            ck(cudaMemcpy(from_alias, (const uint8_t*) alias + 19, sizeof from_alias, cudaMemcpyDeviceToHost));
            require(std::memcmp(from_alias, host + i * chunk + 19, sizeof from_alias) == 0,
                    "slice-first alias changed bytes");
            roundtrip(host + i * chunk, chunk, cards);
        }
        unpin_ram(host, first);
        ck(cudaGetLastError());
        ck(cudaHostRegister(host, 3 * chunk, cudaHostRegisterPortable));
        ck(cudaHostUnregister(host));  // every slice taken slice-first was released
    }
    {
        // slice_first without an interior cut still tries the whole range.
        RamPin whole_first = pin_ram(host, 3 * chunk, 3 * chunk, {0, 3 * chunk}, true, &device, /*slice_first=*/true);
        require(!whole_first.sliced && whole_first.registered_bytes == 3 * chunk && device,
                "slice-first without interior cuts must fall back to the whole range");
        unpin_ram(host, whole_first);
        ck(cudaGetLastError());
    }
    {
        // The allocation overload forwards slice_first (the private complement's pin path).
        RamAllocation span;
        require(span.allocate(3 * chunk), "allocate slice-first span");
        std::memset(span.data(), 0x71, (size_t) span.bytes());
        const uint8_t* alias = nullptr;
        const RamPin pin = pin_ram(span, {0, chunk, 2 * chunk, 3 * chunk}, true, &alias, /*slice_first=*/true);
        if (span.allocation_pinned()) {
            require(pin.allocation_backed && alias == span.data(), "allocation-backed pin changed ownership");
        } else {
            require(pin.sliced && pin.slices == 3 && pin.registered_bytes == span.capacity(),
                    "allocation slice-first registration incomplete");
            require(alias == pin.slice_devices.front(), "allocation slice-first alias lost");
            // Per slice: an async copy spanning several registrations is refused by the driver.
            for (int i = 0; i < 3; ++i) roundtrip(span.data() + i * chunk, chunk, cards);
        }
        unpin_ram(span.data(), pin);
        ck(cudaGetLastError());
        span.reset();
    }

    // A filled range only the CPU reads is held whole with its bytes as they were, and let go: it registers again.
    std::memset(host, 0x3c, 3 * chunk);
    std::string held_note;
    require(hold_ram(host, 3 * chunk, held_note), "a filled range was not held");
    require(host[0] == 0x3c && host[chunk + 7] == 0x3c && host[3 * chunk - 1] == 0x3c, "the hold changed bytes");
    std::printf("held: %s\n", held_note.c_str());
    require((held_ram_device(host) != nullptr) == !basalt::platform::kBoundHostRegistration,
            "a range the driver holds has a device address, and no other does");
    release_ram(host, 3 * chunk);
    ck(cudaGetLastError());
    ck(cudaHostRegister(host, 3 * chunk, cudaHostRegisterPortable));
    ck(cudaHostUnregister(host));             // the range hold_ram took was released
    basalt::platform::free_aligned(host);

    // Both tier layouts use the same owner, including ordinary registration and move/cleanup of a loaded span.
    std::vector<RamAllocation> allocations(2);
    require(allocations[0].allocate(chunk + 1), "allocate shared expert span");
    require(allocations[1].allocate(chunk + 1, false), "allocate ordinary fallback span");
    require(!allocations[1].allocation_pinned(), "pageable allocation became allocation-pinned");
    for (auto& span : allocations) std::memset(span.data(), 0x71, (size_t) span.bytes());
    auto pins = pin_ram_spans(allocations, false);
    for (size_t i = 0; i < allocations.size(); ++i) {
        require(pins[i].registered_bytes >= allocations[i].bytes(), "shared pin did not cover its span");
        require(pins[i].allocation_backed == allocations[i].allocation_pinned(), "wrong pin ownership");
        roundtrip(allocations[i].data(), (size_t) allocations[i].bytes(), cards);
        unpin_ram(allocations[i].data(), pins[i]);
    }
    const auto* at = allocations[0].data();
    RamAllocation moved = std::move(allocations[0]);
    require(!allocations[0].data() && moved.data() == at, "allocation move copied or lost the span");
    const uint8_t* alias = nullptr;
    const RamPin mapped_pin = pin_ram(moved, {}, true, &alias);
    require(alias && mapped_pin.registered_bytes >= moved.bytes(), "shared mapped alias");
    int32_t* gpu_values = nullptr;
    ck(cudaMalloc(&gpu_values, 128));
    basalt::kernels::copy_i32_from_mapped(gpu_values, (const int32_t*) alias, 32, nullptr);
    ck(cudaGetLastError());
    int32_t values[32]{};
    ck(cudaMemcpy(values, gpu_values, sizeof values, cudaMemcpyDeviceToHost));
    require(std::memcmp(values, moved.data(), sizeof values) == 0, "GPU kernel read the wrong mapped bytes");
    ck(cudaFree(gpu_values));
    unpin_ram(moved.data(), mapped_pin);
    moved.reset();
    require(moved.data() == nullptr && moved.capacity() == 0, "allocation reset retained ownership");
    require(!moved.allocate(~uint64_t(0)) && !moved.data(), "allocation overflow");
    allocations.clear();
    ck(cudaGetLastError());

    if constexpr (kPreferHostVmm) {
        const bool host_vmm = vmm::host_granularity() > 0;
        if (!host_vmm) std::printf("host VMM unavailable; ordinary registration tested\n");
        if (host_vmm) {
            // One expert can straddle the boundary between two physical backing allocations.
            constexpr uint64_t boundary = 2ull << 30;
            RamAllocation spanning;
            require(spanning.allocate(boundary + chunk) && spanning.allocation_pinned(), "multi-piece host mapping");
            std::memset(spanning.data() + boundary - chunk, 0x2b, 2 * chunk);
            roundtrip(spanning.data() + boundary - chunk, 2 * chunk, cards);
            // A kernel on every card that can map host VMM memory reads the range, not only the card that made it: a
            // layer split's later stages read the experts' RAM copy on their own cards.
            const auto* src = spanning.data() + boundary - 64;
            for (int d = 0; d < cards; ++d) {
                if (!vmm::host_mappable(d)) continue;
                ck(cudaSetDevice(d));
                int32_t* gpu = nullptr;
                ck(cudaMalloc(&gpu, 128));
                basalt::kernels::copy_i32_from_mapped(gpu, (const int32_t*) src, 32, nullptr);
                int32_t back[32]{};
                ck(cudaMemcpy(back, gpu, sizeof back, cudaMemcpyDeviceToHost));
                require(std::memcmp(back, src, sizeof back) == 0, "GPU read across physical backing boundary");
                ck(cudaFree(gpu));
            }
            ck(cudaSetDevice(0));
        }
        for (int i = 0; host_vmm && i < 3; ++i) {
            uint64_t mapped = 0;
            uint8_t* p = vmm::alloc_host(chunk + 1, mapped);
            require(p && mapped >= chunk + 1 && mapped % vmm::host_granularity() == 0, "host mapping extent");
            std::memset(p, 0xa7, chunk + 1);
            std::printf("host VMM roundtrip %d\n", i);
            roundtrip(p, chunk + 1, cards);
            vmm::free_host(p, mapped);
        }
        if (host_vmm) {
            decltype(&cuMemGetAccess) mem_access = nullptr;
            require(vmm::driver_entry("cuMemGetAccess", mem_access), "query host mapping permissions");
            ck(cudaSetDevice(0));
            RamAllocation local_span;
            require(local_span.allocate(chunk + 1, true, true, /*all_devices=*/false) && local_span.allocation_pinned(),
                    "single-device host VMM allocation");
            std::memset(local_span.data(), 0x5c, chunk + 1);
            roundtrip(local_span.data(), chunk + 1, 1);
            for (int d = 0; d < cards; ++d) {
                if (!vmm::host_mappable(d)) continue;
                CUmemLocation location{CU_MEM_LOCATION_TYPE_DEVICE, d};
                unsigned long long flags = 0;
                require(mem_access(&flags, &location, (CUdeviceptr) local_span.data()) == CUDA_SUCCESS,
                        "read card-local RamAllocation host access");
                require(flags == (d == 0 ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_NONE),
                        "card-local RamAllocation host access");
            }
            // Two spans in one range of the caller's: each is mapped and freed by itself, and its place can be taken again.
            uint8_t* range = vmm::reserve(2 * chunk);
            require(range != nullptr, "reserve a range for two spans");
            {
                RamAllocation spans[2];
                for (int round = 0; round < 2; ++round)
                    for (int i = 0; i < 2; ++i) {
                        require(spans[i].allocate(chunk, true, true, /*all_devices=*/false, nullptr, 0, range + i * chunk) &&
                                    spans[i].allocation_pinned() && spans[i].data() == range + i * chunk,
                                "a span is mapped at its place in the range");
                        std::memset(spans[i].data(), 0x21 + i, chunk);
                        roundtrip(spans[i].data(), chunk, 1);
                    }
            }
            require(vmm::release_range(range, 2 * chunk), "the range is empty after its spans");
            uint64_t mapped = 0;
            uint8_t* p = vmm::alloc_host(chunk + 1, mapped, /*all_devices=*/false);
            require(p && mapped >= chunk + 1 && mapped % vmm::host_granularity() == 0, "single-device host mapping");
            std::memset(p, 0x3a, chunk + 1);
            roundtrip(p, chunk + 1, 1);
            for (int d = 0; d < cards; ++d) {
                if (!vmm::host_mappable(d)) continue;
                CUmemLocation location{CU_MEM_LOCATION_TYPE_DEVICE, d};
                unsigned long long flags = 0;
                require(mem_access(&flags, &location, (CUdeviceptr) p) == CUDA_SUCCESS, "read card-local host access");
                require(flags == (d == 0 ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_NONE),
                        "card-local host access");
            }
            vmm::free_host(p, mapped);
            // A model-card list scopes the mapping and its budget to those cards: an extra host-mappable card the process
            // sees for an offloaded encoder or drafter is not a reader and gets no device access.
            const std::vector<int> model_cards{0};
            uint8_t* scoped_ptr = vmm::alloc_host(chunk + 1, mapped, /*all_devices=*/true, &model_cards);
            require(scoped_ptr && mapped >= chunk + 1 && mapped % vmm::host_granularity() == 0,
                    "model-card host mapping");
            std::memset(scoped_ptr, 0x4b, chunk + 1);
            roundtrip(scoped_ptr, chunk + 1, 1);
            for (int d = 0; d < cards; ++d) {
                if (!vmm::host_mappable(d)) continue;
                CUmemLocation location{CU_MEM_LOCATION_TYPE_DEVICE, d};
                unsigned long long flags = 0;
                require(mem_access(&flags, &location, (CUdeviceptr) scoped_ptr) == CUDA_SUCCESS,
                        "read model-card host access");
                require(flags == (d == 0 ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_NONE),
                        "model-card host access excluded a card outside the model");
            }
            vmm::free_host(scoped_ptr, mapped);
            RamAllocation scoped_span;
            require(scoped_span.allocate(chunk + 1, true, true, /*all_devices=*/true, &model_cards) &&
                        scoped_span.allocation_pinned(),
                    "model-card host VMM allocation");
            std::memset(scoped_span.data(), 0x6e, chunk + 1);
            roundtrip(scoped_span.data(), chunk + 1, 1);
            for (int d = 0; d < cards; ++d) {
                if (!vmm::host_mappable(d)) continue;
                CUmemLocation location{CU_MEM_LOCATION_TYPE_DEVICE, d};
                unsigned long long flags = 0;
                require(mem_access(&flags, &location, (CUdeviceptr) scoped_span.data()) == CUDA_SUCCESS,
                        "read model-card allocation host access");
                require(flags == (d == 0 ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_NONE),
                        "model-card allocation host access excluded a card outside the model");
            }
            scoped_span.reset();
            if constexpr (kBoundHostRegistration) {
                int before = -1;
                ck(cudaGetDevice(&before));
                uint64_t scoped_limit = 0, current_limit = 0;
                std::string scoped_why, current_why;
                const bool scoped_known = host_vmm_pin_budget(scoped_limit, scoped_why, /*all_devices=*/true, &model_cards);
                const bool current_known = host_vmm_pin_budget(current_limit, current_why, /*all_devices=*/false);
                int after = -1;
                ck(cudaGetDevice(&after));
                require(after == before, "model-card budget probe changed the current card");
                require(scoped_known == current_known &&
                            (!scoped_known || (scoped_limit == current_limit && scoped_why == current_why)),
                        "model-card budget scope must match the model's cards alone");
                uint64_t avail_limit = 0;
                std::string avail_why;
                const bool avail_known =
                    host_vmm_available_budget(avail_limit, avail_why, /*all_devices=*/false, nullptr, 0);
                int after_avail = -1;
                ck(cudaGetDevice(&after_avail));
                require(after_avail == before, "available VMM budget probe changed the current card");
                require(!avail_known || !current_known || avail_limit <= current_limit,
                        "available VMM budget must not exceed host VMM pin budget");
            } else {
                uint64_t avail_limit = 99;
                std::string avail_why = "stale";
                const bool avail_known =
                    host_vmm_available_budget(avail_limit, avail_why, /*all_devices=*/false, nullptr, 0);
                require(!avail_known || avail_limit > 0, "unbounded host VMM budget probe returned zero");
            }
        }
        uint64_t mapped = 99;
        require(vmm::alloc_host(0, mapped) == nullptr && mapped == 0, "empty host mapping");
        require(vmm::alloc_host(~uint64_t(0), mapped) == nullptr && mapped == 0, "host mapping overflow");
    }
    ck(cudaGetLastError());
    std::printf("PASS: host registration and endpoints on %d cards\n", cards);
}
