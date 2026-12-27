// src/models/mistral5/tp_experts_sparse.hpp - Unified col-major W_down across RAM, GPU VRAM, and prefill staging.
#pragma once

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>

namespace basalt::models::mistral5::tp_ex_sparse {

// Permutes every RAM layer's W_down in place into 32-column-major groups BEFORE initial VRAM fill so RAM, GPU 0/1
// VRAM (native_down_colmajor_sparse_kernel), and prefill staging (moe_mxfp8::Product::colmajor_w4) share the exact
// same col-major bytes with zero GPU unpermuting anywhere.
inline bool enable_sparse_down(int NL, int NE, int width, int n_ff_exp, const std::vector<uint64_t>& blob_bytes,
                               std::vector<core::RamAllocation>& ram, std::vector<kernels::cpu::NativeFmt>& fmt,
                               size_t& down_off_out, size_t& down_bytes_out,
                               const std::vector<int64_t>* ram_counts = nullptr) {
    if (!(kernels::cpu::cpu_avx512_ok() || kernels::cpu::cpu_avx2_ok()) || !kernels::cpu::mxfp4_sparse_down_fits(width, n_ff_exp))
        return false;
    const size_t db = (size_t) width * (size_t) (n_ff_exp / 32) * 17;   // one MXFP4 W_down [width][n_ff_exp]
    const size_t up_b = (size_t) n_ff_exp * (size_t) (width / 32) * 17;
    for (int l = 0; l < NL; ++l)
        if (blob_bytes[(size_t) l] != up_b + db) return false;

    const int n_thr = std::min(16, std::max(1, (int) std::thread::hardware_concurrency()));
    std::atomic<int> next_l{0};
    std::vector<std::thread> ths;
    ths.reserve((size_t) n_thr);
    for (int t = 0; t < n_thr; ++t) {
        ths.emplace_back([&] {
            for (;;) {
                const int l = next_l.fetch_add(1, std::memory_order_relaxed);
                if (l >= NL) break;
                const int64_t cnt = ram_counts ? (*ram_counts)[(size_t) l] : NE;
                uint8_t* base = ram[(size_t) l].data();
                if (cnt <= 0 || !base) continue;
                const uint64_t bb = blob_bytes[(size_t) l];
                for (int64_t e = 0; e < cnt; ++e)
                    kernels::cpu::mxfp4_permute_down_colmajor(base + (size_t) e * bb + up_b, width, n_ff_exp);
            }
        });
    }
    for (std::thread& th : ths) th.join();
    for (kernels::cpu::NativeFmt& f : fmt) f.sparse_down = true;
    down_off_out = up_b;
    down_bytes_out = db;
    basalt::log::info("basalt mistral5",
                      "tensor-mode experts: unified col-major sparse W_down enabled (RAM + GPU decode + prefill, %d layers, %d threads)",
                      NL, n_thr);
    return true;
}

}  // namespace basalt::models::mistral5::tp_ex_sparse
