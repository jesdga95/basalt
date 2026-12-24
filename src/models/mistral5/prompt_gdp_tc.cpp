// src/models/mistral5/prompt_gdp_tc.cpp - strip scratch allocation for the chunk-16 tensor-core GDP prompt scan.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/gdp_tc_plan.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::mistral5 {

bool PromptPath::alloc_gdp_tc_buf(bool protect, uint64_t loan, uint64_t margin, uint64_t& loan_tc, std::string& err) {
    gdp_tc_scr_ = nullptr, gdp_tc_bytes_ = 0, loan_tc = 0;
    const Geometry& g = m_.geo();
    const int chunks = gdp_tc_choose_chunks(rows_, g.gdp.n, g.gdp.heads, boundary_ >= 0);
    const uint64_t b = chunks ? gdp_scan_tc_prompt_strip_bytes(g.gdp, chunks) : 0;
    if (!b) return true;
    const uint64_t aligned = (std::max<uint64_t>(b, 16) + 255) & ~uint64_t(255);
    const uint64_t own = core::cuda_malloc_bytes(b);
    core::ExpertTier* tier = m_.tier();
    const uint64_t floor_m = (tier ? tier->free_floor() : 0) + margin;
    size_t free_now = 0, total_now = 0;
    const char* where = nullptr;
    const cudaError_t me = core::gpu_mem_info(&free_now, &total_now);
    if (me != cudaSuccess) {
        err = std::string("cannot query free memory for gdp scan tc scratch: ") + cudaGetErrorString(me);
        return false;
    }
    const uint64_t spare = free_now > floor_m ? (uint64_t) free_now - floor_m : 0;
    if (gdp_tc_can_own(spare, own)) {
        bool p_ok = true;
        void* p = core::device_take(bufs_.owned, b, p_ok);
        if (p_ok && p && ((uintptr_t) p & 15u) == 0) {
            gdp_tc_scr_ = p, gdp_tc_bytes_ = (size_t) b, where = "owned";
        } else if (!p_ok) {
            const cudaError_t last = cudaPeekAtLastError();
            if (last != cudaSuccess && last != cudaErrorMemoryAllocation) {
                err = std::string("cannot allocate gdp scan tc scratch: ") + cudaGetErrorString(last);
                return false;
            }
            if (last == cudaErrorMemoryAllocation) (void) cudaGetLastError();
        }
    }
    if (!gdp_tc_scr_) {
        const uint64_t take = gdp_tc_loan_take(protect, loan, aligned);
        uint8_t* p = take > 0 && bufs_.base ? bufs_.base + (loan - take) : nullptr;
        if (p && ((uintptr_t) p & 15u) == 0)
            loan_tc = take, gdp_tc_scr_ = p, gdp_tc_bytes_ = (size_t) b, where = "loan";
    }
    if (where)
        basalt::log::info("basalt mistral5", "gdp scan tc scratch: %llu MiB (%d chunks, %s)",
                          (unsigned long long) (b >> 20), chunks, where);
    return true;
}

}  // namespace basalt::models::mistral5
