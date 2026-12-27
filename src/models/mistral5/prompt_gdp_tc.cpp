// src/models/mistral5/prompt_gdp_tc.cpp - strip scratch allocation for the chunk-16 tensor-core GDP prompt scan.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/gdp_tc_plan.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace basalt::models::mistral5 {

bool PromptPath::alloc_gdp_tc_buf(std::string& err) {
    gdp_tc_scr_ = nullptr, gdp_tc_bytes_ = 0;
    const Geometry& g = m_.geo();
    const int chunks = gdp_tc_choose_chunks(rows_, g.gdp.n, g.gdp.heads, boundary_ >= 0);
    const uint64_t b = chunks ? gdp_scan_tc_prompt_strip_bytes(g.gdp, chunks) : 0;
    if (!b) return true;
    // The scan and the routed products already share the prompt buffers. Only use spare VRAM.
    size_t free_now = 0, total_now = 0;
    cudaError_t status = core::gpu_mem_info(&free_now, &total_now);
    if (status == cudaSuccess) {
        const uint64_t keep = m_.tier()->free_floor() + kMargin;
        if (!gdp_tc_can_own(free_now > keep ? free_now - keep : 0, core::cuda_malloc_bytes(b))) return true;
        status = cudaMalloc(&gdp_tc_scr_, b);
        if (status == cudaSuccess) {
            bufs_.owned.push_back(gdp_tc_scr_);
            gdp_tc_bytes_ = (size_t) b;
            basalt::log::info("basalt mistral5", "gdp scan tc scratch: %llu MiB (%d chunks, owned)",
                              (unsigned long long) (b >> 20), chunks);
            return true;
        }
    }
    gdp_tc_scr_ = nullptr;
    if (status == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        return true;
    }
    free_all();
    err = std::string("cannot prepare gdp scan tc scratch: ") + cudaGetErrorString(status);
    return false;
}

void PromptPath::log_gdp_tc_summary() {
    if (gdp_tc_calls_ == 0 && gdp_tc_fallbacks_ == 0) return;
    basalt::log::info("basalt mistral5", "gdp scan tc: %llu dispatched, %llu fallback",
                      (unsigned long long) gdp_tc_calls_, (unsigned long long) gdp_tc_fallbacks_);
    gdp_tc_calls_ = gdp_tc_fallbacks_ = 0;
}

}  // namespace basalt::models::mistral5
