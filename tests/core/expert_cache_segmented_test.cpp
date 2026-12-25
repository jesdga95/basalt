// The segmented expert cache (--vram-elastic).  A shrink gives the last segments' VRAM back to the driver and
// keeps every slot left exactly as it was (same address, same bytes); a grow maps them again at the same addresses.
// A slot at or past the live count rejects (null) until a grow maps it again.  Uniform and sized slots.
// Needs a CUDA device with virtual memory management (exits 77 without one).
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}

size_t free_vram() {
    size_t f = 0, t = 0;
    basalt::core::gpu_mem_info(&f, &t);
    return f;
}

// Drivers that charge allocations against a system commit limit may retire released virtual memory asynchronously.
size_t wait_for_freed(size_t before, size_t want, size_t tol) {
    size_t best = 0;
    for (int i = 0; i <= 160; ++i) {
        const size_t cur = free_vram();
        const size_t freed = cur > before ? cur - before : 0;
        if (freed > best) best = freed;
        if (freed + tol >= want) return freed;
        if (i < 160) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return best;
}
// slot i holds the byte (i * 7 + 1) everywhere
bool fill(basalt::core::ExpertCache& c, int64_t from, int64_t to, int64_t blob) {
    std::vector<uint8_t> b((size_t) blob);
    for (int64_t i = from; i < to; ++i) {
        std::fill(b.begin(), b.end(), (uint8_t) (i * 7 + 1));
        if (cudaMemcpy(c.device_slot((int32_t) i), b.data(), (size_t) blob, cudaMemcpyHostToDevice) != cudaSuccess)
            return false;
    }
    return true;
}

bool check(const basalt::core::ExpertCache& c, int64_t to, int64_t blob) {
    std::vector<uint8_t> b((size_t) blob);
    for (int64_t i = 0; i < to; ++i) {
        if (cudaMemcpy(b.data(), c.device_slot((int32_t) i), (size_t) blob, cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        for (const uint8_t x : b)
            if (x != (uint8_t) (i * 7 + 1)) return false;
    }
    return true;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    constexpr int64_t kBlob = 1 << 20, kSlots = 96, kSeg = 8ll << 20;
    for (int sized = 0; sized < 2; ++sized) {
        basalt::core::ExpertCache c;
        c.set_segment_bytes(kSeg);
        std::string err;
        const bool ok = sized ? c.open_sized(std::vector<int64_t>(kSlots, kBlob), 4, 64, err)
                              : c.open(kSlots, 4, 64, kBlob, err);
        if (!ok) {
            if (err.find("virtual memory management") != std::string::npos) {
                std::printf("%s: skipped\n", err.c_str());
                return 77;
            }
            return fail("open", err);
        }
        if (!c.segmented() || c.slots() != kSlots || c.mapped_bytes() < kSlots * kBlob) return fail("open sizes");
        uint8_t* const first = c.device_slot(0);
        if (!fill(c, 0, kSlots, kBlob)) return fail("fill");
        // admission follows the mapped prefix too: slots 32..39 sit in the tail the shrink below takes
        for (int64_t e = 0; e < 40; ++e)
            if (c.admit(0, e) != (int32_t) e) return fail("admit before the shrink");
        const size_t before = free_vram();
        // keep 30 MiB: rounded up to whole 8 MiB segments = 32 MiB = 32 slots (31 with kReadPast for open_sized)
        const int64_t shrunk = sized ? 31 : 32;
        if (!c.shrink(30ll << 20, err)) return fail("shrink", err);
        if (c.slots() != shrunk || c.mapped_bytes() != 32ll << 20 || c.bytes() != shrunk * kBlob)
            return fail("shrunk sizes");
        if (c.full_slots() != kSlots || c.full_bytes() != kSlots * kBlob) return fail("full sizes");
        const bool shared_commit = basalt::core::current_device_unified_memory() && basalt::platform::available_commit().has_value();
        const size_t tol = shared_commit ? (24u << 20) : (8u << 20);
        const size_t freed = wait_for_freed(before, (size_t) (64ll << 20), tol);
        if (freed + tol < (size_t) (64ll << 20)) {   // ~64 MiB back to the driver (plus system commit jitter if polled)
            std::fprintf(stderr, "freed %zu bytes\n", freed);
            return fail("VRAM not given back");
        }
        if (c.device_slot(0) != first || !check(c, shrunk, kBlob)) return fail("slots kept after the shrink");
        // the live bound: the shrunk tail's slots reject instead of handing an unmapped address to the caller
        if (c.device_slot((int32_t) (shrunk - 1)) == nullptr || c.device_slot((int32_t) shrunk) != nullptr ||
            c.device_slot(95) != nullptr)
            return fail("live bound after the shrink");
        // the residency table follows it: a tail slot is a miss, and no new expert is admitted there
        if (c.slot_of(0, shrunk - 1) != (int32_t) (shrunk - 1) || c.slot_of(0, shrunk) != basalt::core::kNotResident ||
            c.slot_of(0, 39) != basalt::core::kNotResident)
            return fail("residency after the shrink");
        if (c.admit(0, 40) != basalt::core::kNotResident) return fail("admission into the shrunk tail");
        // grow to 70 MiB: whole segments only, 64 MiB = 64 slots (63 with kReadPast for open_sized)
        const int64_t grown = sized ? 63 : 64;
        if (!c.grow(70ll << 20, err) || c.slots() != grown) return fail("grow part", err);
        if (!c.grow(1ll << 40, err) || c.slots() != kSlots || c.mapped_bytes() < kSlots * kBlob)
            return fail("grow all", err);
        if (c.device_slot(0) != first || !check(c, shrunk, kBlob)) return fail("slots kept after the grow");
        if (!fill(c, shrunk, kSlots, kBlob) || !check(c, kSlots, kBlob)) return fail("the grown slots");
        if (c.device_slot(95) == nullptr) return fail("live bound after the grow");
        const int64_t pad = sized ? (int64_t) basalt::core::ExpertCache::kReadPast : 0;
        if (c.slots_within(0) != 0 || c.slots_within(kBlob * 3 + pad) != 3 ||
            (sized && c.slots_within(kBlob * 3 + pad - 1) != 2) || c.bytes_of(5) != 5 * kBlob)
            return fail("slots_within / bytes_of");
        if (sized) {
            // Padding-only tail shrink: mapped_bytes() == full_bytes() < full_mapped_bytes() retires the final slot
            // until grow(full_mapped_bytes()) restores the kReadPast granule.
            if (c.full_mapped_bytes() <= c.full_bytes()) return fail("sized padding tail expected");
            if (!c.shrink(c.full_bytes(), err)) return fail("padding-tail shrink", err);
            if (c.mapped_bytes() != c.full_bytes() || c.mapped_bytes() >= c.full_mapped_bytes() ||
                c.slots() != kSlots - 1 || c.device_slot((int32_t) (kSlots - 1)) != nullptr)
                return fail("padding-tail shrunk state");
            if (!c.grow(c.full_bytes(), err) || c.slots() != kSlots - 1) return fail("grow(full_bytes) must not restore padding tail", err);
            if (!c.grow(c.full_mapped_bytes(), err) || c.mapped_bytes() != c.full_mapped_bytes() ||
                c.slots() != kSlots || c.device_slot((int32_t) (kSlots - 1)) == nullptr)
                return fail("grow(full_mapped_bytes) restores final slot", err);
            if (!fill(c, kSlots - 1, kSlots, kBlob) || !check(c, kSlots, kBlob)) return fail("refilled final slot");
        }
        c.close();
        if (c.valid() || c.slots() != 0) return fail("close");
    }
    // the elastic tail: large head segments, granule-sized ones over the last bytes; a shrink by whole granules
    {
        basalt::core::ExpertCache c;
        std::string err;
        constexpr int64_t kTail = 20ll << 20;
        c.set_elastic_tail(kTail);
        if (!c.open(kSlots, 4, 64, kBlob, err)) return fail("tail open", err);
        if (!c.segmented() || c.elastic_bytes() < kTail - (2ll << 20) || c.elastic_bytes() > kTail)
            return fail("tail size");
        uint8_t* const first = c.device_slot(0);
        if (!fill(c, 0, kSlots, kBlob)) return fail("tail fill");
        const int64_t keep = c.full_bytes() - c.elastic_bytes() / 2;
        if (!c.shrink(keep, err) || c.mapped_bytes() > keep + (2ll << 20) || c.mapped_bytes() < keep)
            return fail("tail shrink", err);
        if (c.slots() != c.slots_within(c.mapped_bytes()) || !check(c, c.slots(), kBlob)) return fail("tail kept");
        if (c.device_slot((int32_t) c.slots()) != nullptr) return fail("live bound after the tail shrink");
        if (!c.grow(c.full_bytes(), err) || c.slots() != kSlots || c.device_slot(0) != first) return fail("tail grow", err);
        if (!check(c, keep / kBlob, kBlob)) return fail("tail head after grow");
    }
    // admission stops at the live count, not the full count: after a shrink the tail is a miss until a grow
    {
        basalt::core::ExpertCache c;
        std::string err;
        c.set_segment_bytes(kSeg);
        if (!c.open(16, 1, 16, kBlob, err)) return fail("admit open", err);
        for (int64_t e = 0; e < 8; ++e)
            if (c.admit(0, e) != (int32_t) e) return fail("admit before the tail shrink");
        if (!c.shrink(8ll << 20, err) || c.slots() != 8) return fail("admit shrink", err);
        if (c.admit(0, 8) != basalt::core::kNotResident) return fail("admit at the live count");
        if (!c.grow(c.full_bytes(), err) || c.slots() != 16) return fail("admit grow", err);
        if (c.admit(0, 8) != 8) return fail("admit after the grow");
        // a refill after the grow names its expert again: the lookup hits, and the count follows
        if (c.slot_of(0, 5) != 5 || c.slot_of(0, 9) != basalt::core::kNotResident) return fail("residency before restore");
        if (!c.shrink(8ll << 20, err) || c.slot_of(0, 8) != basalt::core::kNotResident) return fail("restore shrink", err);
        if (c.restore(0, 8, 8)) return fail("restore into the shrunk tail");
        if (!c.grow(c.full_bytes(), err)) return fail("restore grow", err);
        if (!c.restore(0, 8, 8) || c.slot_of(0, 8) != 8) return fail("restore after the grow");
        if (c.restore(0, 16, 9) || c.restore(1, 0, 9)) return fail("restore out of range");
        c.close();
    }
    // the default (no segment size): one allocation, shrink refused
    basalt::core::ExpertCache d;
    std::string err;
    if (!d.open(8, 2, 4, kBlob, err) || d.segmented() || d.shrink(0, err)) return fail("unsegmented", err);
    std::puts("expert cache segments: shrink gives VRAM back and keeps the slots, grow maps them again");
    return 0;
}
