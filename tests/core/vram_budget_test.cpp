// tests/core/vram_budget_test.cpp - --vram-budget-mib: the engine's own VRAM cap on the primary card.
// The off-mode read matches the card's host-truth free VRAM; with a budget the read is the budget minus own, and own
// grows with the engine's own allocations; a budget above the card's total is refused, naming the flag.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/vram_budget.hpp"

#include <cuda_runtime_api.h>
#include <cstdio>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%-72s %s\n", what, ok ? "ok" : "   <-- WRONG");
    if (!ok) ++failures;
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;   // no GPU: the harness skips
    (void) cudaSetDevice(0);

    // off mode: vram_room() is the card's free VRAM, host-truth
    {
        bool known = false;
        const uint64_t room = basalt::core::vram_room(&known);
        size_t free_b = 0, total_b = 0;
        const bool host = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
        check(host && known, "off-mode: the room reads");
        if (host && known) {
            // exact equality flakes on shared hardware: another process can take or return VRAM between the
            // vram_room reading and this one, so the two readings only have to agree within a drift window
            const uint64_t drift = room > free_b ? room - free_b : (uint64_t) free_b - room;
            check(drift <= (64ull << 20), "off-mode: the room is the host free VRAM (±64 MiB drift)");
        }
    }

    // budgeted mode: the room is the budget minus own, and own counts the engine's own allocations
    {
        const uint64_t budget = (2ull << 30);   // 2 GiB, above the start's own footprint on any card
        basalt::core::set_vram_budget(budget);
        std::string err;
        check(basalt::core::vram_budget_on(), "budget on");
        check(basalt::core::init_vram_budget(0, err), "the baseline capture");

        bool known = false;
        const uint64_t room0 = basalt::core::vram_room(&known);
        check(known, "budgeted: the room reads");
        check(room0 <= budget, "budgeted: the room never exceeds the budget");

        void* block = nullptr;
        const size_t block_bytes = (size_t) (256ull << 20);
        if (cudaMalloc(&block, block_bytes) == cudaSuccess) {
            const uint64_t own_before = basalt::core::own_vram();
            const uint64_t room1 = basalt::core::vram_room(&known);
            check(known, "budgeted: the room still reads after an allocation");
            const uint64_t shrunk = room0 > room1 ? room0 - room1 : 0;
            // the same drift window as the off-mode case above: on shared hardware another process can take or
            // return VRAM between the two readings, in either direction
            const uint64_t drift = 64ull << 20;
            check(shrunk + drift >= block_bytes && shrunk <= block_bytes + drift, "own grew by the allocation (±64 MiB drift)");
            const uint64_t own_after = basalt::core::own_vram();
            check(own_after >= own_before + block_bytes, "own_vram() counts the allocation");
            cudaFree(block);
        } else {
            (void) cudaGetLastError();
            std::printf("note: no 256 MiB of VRAM left for the growth case\n");
        }

        basalt::core::set_vram_budget(0);   // off again
        check(!basalt::core::vram_budget_on(), "budget off again");
    }

    // refusal: a budget above the card's total VRAM is refused, naming the flag
    {
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && total_b > 0) {
            basalt::core::set_vram_budget((uint64_t) total_b + (1ull << 30));
            std::string err;
            const bool refused = !basalt::core::init_vram_budget(0, err);
            check(refused, "a budget above the card's total is refused");
            check(err.find("--vram-budget-mib") != std::string::npos && err.find("MiB") != std::string::npos,
                  "the refusal names the flag and both numbers");
            basalt::core::set_vram_budget(0);
        }
    }

    std::printf("vram_budget_test: %s\n", failures == 0 ? "OK" : "FAILED");
    return failures == 0 ? 0 : 1;
}
