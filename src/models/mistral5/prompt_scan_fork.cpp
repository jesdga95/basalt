// src/models/mistral5/prompt_scan_fork.cpp - prompt scan-fork buffer allocation.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/device_take.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/scan_fork_plan.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cuda_runtime.h>

#include <string>

namespace basalt::models::mistral5 {

bool PromptPath::alloc_scan_fork(bool protect, uint64_t loan_pool, uint64_t margin, uint64_t& untouched, std::string& err) {
    untouched = loan_pool;
    if (!inp_alias_ || boundary_ >= 0 || routed_) return true;   // opened for a routed read: no pass runs in these buffers
    if (selective_) return true;                                 // no layer's experts run beside a scan
    if (sliced_ && pass_cap() > 1) return true;            // its experts run between the halves of a block, not beside a scan
    const Geometry& g = m_.geo();
    const uint64_t xq_b = ExpertBufs::hidden_bytes(g, rows_);
    const uint64_t ex_b = (uint64_t) rows_ * g.n_used * g.n_latent * sizeof(float);
    const uint64_t floor_m = m_.tier()->free_floor() + margin;
    uint64_t spare = 0;
    size_t free_now = 0, total_now = 0;
    const cudaError_t mem_err = core::gpu_mem_info(&free_now, &total_now);
    if (mem_err != cudaSuccess) {
        if (mem_err != cudaErrorMemoryAllocation) {
            free_all();
            err = std::string("cannot query free memory for scan fork buffers: ") + cudaGetErrorString(mem_err);
            return false;
        }
        (void) cudaGetLastError();
    } else {
        spare = free_now > floor_m ? (uint64_t) free_now - floor_m : 0;
    }
    for (int attempt = 0; attempt < 2; ++attempt) {
        const ScanForkPlan fp = plan_scan_fork(inp_alias_, boundary_ >= 0, xq_b, ex_b, loan_pool, spare);
        if (fp.mode == ScanForkMode::None) return true;
        const size_t mark = bufs_.owned.size();
        bool opt_ok = true;
        void *xq = nullptr, *ex = nullptr;
        if (fp.mode == ScanForkMode::Owned) {
            uint8_t* slab = static_cast<uint8_t*>(core::device_take(bufs_.owned, fp.slab_bytes, opt_ok));
            if (opt_ok) xq = slab, ex = slab + fp.xq_offset;
        } else if (fp.mode == ScanForkMode::OwnedPlusLoan) {
            xq = core::device_take(bufs_.owned, fp.xq_bytes, opt_ok);
            if (opt_ok) ex = bufs_.base + fp.ex_loan_offset;
        } else {
            xq = bufs_.base + fp.xq_loan_offset, ex = bufs_.base + fp.ex_loan_offset;
        }
        if (opt_ok) {
            eb_.xq_h = xq, w_->ex_rows = static_cast<float*>(ex), own_scan_bufs_ = true;
            untouched = fp.untouched;
            if (!protect) bufs_.left = untouched;
            basalt::log::info("basalt mistral5", "un-aliased scan fork buffers: %llu MiB (%s)",
                              (unsigned long long) ((xq_b + ex_b) >> 20), scan_fork_mode_name(fp.mode));
            return true;
        }
        while (bufs_.owned.size() > mark) cudaFree(bufs_.owned.back()), bufs_.owned.pop_back();
        const cudaError_t last = cudaPeekAtLastError();
        if (last != cudaSuccess && last != cudaErrorMemoryAllocation) {
            free_all();
            err = std::string("cannot allocate scan fork buffers: ") + cudaGetErrorString(last);
            return false;
        }
        if (last == cudaErrorMemoryAllocation) (void) cudaGetLastError();
        if (spare == 0) break;
        spare = 0;   // OOM on spare VRAM: retry loan-only placement
    }
    return true;
}

}  // namespace basalt::models::mistral5
