// src/models/deepseek41/prompt_host.cpp - see prompt_host.hpp.
#include "models/deepseek41/prompt_host.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "basalt/models/deepseek41/vision.hpp"
#include "basalt/platform/memory.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/prefill_plan.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <type_traits>

namespace basalt::models::deepseek41 {

uint64_t staged_stride(const ExpertLayer& e) {
    uint64_t unit = 1;
    auto take = [&](int t) {
        // EXL3 / STQ-Trellis types are outside ggml's type table (ggml_type_size == 0): align to 256 bytes.
        const uint64_t bs = (kernels::cpu::exl3_supported(t) || kernels::cpu::stq_pair_supported(t))
                                ? 256ull
                                : (uint64_t) ggml_type_size((ggml_type) t);
        if (bs > 1) unit = unit / std::gcd(unit, bs) * bs;
    };
    take(e.gu_type);
    take(e.d_type);
    return (e.blob_bytes + unit - 1) / unit * unit;
}

PromptHost::~PromptHost() {
    for (void* p : {(void*) ring, (void*) stage[0], (void*) stage[1], (void*) hx, (void*) hrows, (void*) engram_rows})
        if (p) cudaFreeHost(p);
    platform::free_aligned(act);
}

bool PromptHost::open(const DsModel& m, int pieces, int slots, bool vision, std::string& err) {
    const Geometry& g = m.geo();
    const size_t n = (size_t) g.n_embd;
    bool all_stq = !m.pack().experts.empty();
    for (const ExpertLayer& e : m.pack().experts) {
        slot = std::max<size_t>(slot, (size_t) staged_stride(e));
        all_stq = all_stq && layer_is_exl3(e);
    }
    const size_t stage_cap = all_stq ? 1 : (size_t) prefillp::kStageExperts;
    const int short_rows = (int) ((prefillp::kAheadPairs + g.n_used - 1) / g.n_used);
    const bool single_card = m.cards() == 1 && m.tiers().gpus.cards.size() <= 1;
    const bool wide_cpu = !all_stq && single_card && m.tiers().pool_workers != 1 && !m.tiers().reproducible &&
                          !core::any_integrated_device();
    auto pin = [&](auto*& p, size_t bytes, unsigned flags) {
        if (bytes == 0) return true;
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, flags) != cudaSuccess) return false;
        p = (std::remove_reference_t<decltype(p)>) v;
        pinned_ += bytes;
        return true;
    };
    constexpr unsigned kPortable = cudaHostAllocPortable;
    ring_pieces = pieces;
    bool ok = pin(ring, (size_t) pieces * slot, kPortable) &&
              pin(stage[0], stage_cap * slot, kPortable) &&
              pin(stage[1], stage_cap * slot, kPortable);
    auto alloc_cpu_bufs = [&](int tok_cap, int row_cap) -> bool {
        const uint64_t saved_pinned = pinned_;
        bool lok = pin(hx, (size_t) tok_cap * n * 4, kPortable) && pin(hrows, (size_t) row_cap * n * 4, kPortable);
        if (lok) act = (uint8_t*) platform::alloc_aligned(kernels::cpu::kNativeActBytes * (size_t) tok_cap, 64);
        if (lok && act) {
            share_rows = tok_cap;
            hrows_cap = row_cap;
            return true;
        }
        cudaGetLastError();
        if (hx) { cudaFreeHost(hx); hx = nullptr; }
        if (hrows) { cudaFreeHost(hrows); hrows = nullptr; }
        platform::free_aligned(act);
        act = nullptr;
        pinned_ = saved_pinned;
        return false;
    };
    if (ok) {
        if (wide_cpu) {
            ok = alloc_cpu_bufs(short_rows, prefillp::kCpuShareRows) || alloc_cpu_bufs(short_rows, prefillp::kShareRows);
        } else {
            ok = alloc_cpu_bufs(short_rows, prefillp::kShareRows);
        }
    }
    if (!ok || !act) {
        cudaGetLastError();
        err = "deepseek41: out of host memory for the prompt path's buffers";
        return false;
    }
    bytes_ = pinned_ + kernels::cpu::kNativeActBytes * (size_t) share_rows;
    // pages written once now, so the free memory the tier reads already lacks them
    auto take = [&](auto& v, size_t count) {
        v.assign(count, 0);
        bytes_ += count * sizeof(v[0]);
    };
    take(embed, (size_t) prefillp::kEmbedRows * kHcMult * n);
    const EngramInfo& en = m.pack().engram;
    if (!en.layers.empty()) {
        const size_t cols = (size_t) en.hash.n_cols();
        // pinned: the staging pieces' H2D copies must be able to run under the layers beside them
        const size_t rows_bytes = (size_t) prefillp::kEngramRows * cols * en.row_values * sizeof(float);
        if (!pin(engram_rows, rows_bytes, kPortable)) {
            err = "deepseek41: out of host memory for the Engram staging pieces";
            return false;
        }
        bytes_ += rows_bytes;
        engram_layer = (size_t) prefillp::kMaxChunk * cols * en.row_bytes;
        for (std::vector<uint8_t>& r : engram_raw) take(r, engram_layer * en.layers.size());
    }
    // a picture's decode and patch rows grow in its slot's vectors while it is read and are freed with images_done: standing
    // buffers sized for the largest picture would take RAM from the experts' homes at rest
    if (vision) images_.resize((size_t) slots);
    return true;
}

bool PromptHost::set_ring(int pieces, std::string& err) {
    if (pieces == ring_pieces) return true;
    if (ring) cudaFreeHost(ring);
    pinned_ -= (uint64_t) ring_pieces * slot;
    bytes_ -= (uint64_t) ring_pieces * slot;
    ring = nullptr;
    ring_pieces = 0;
    if (pieces > 0 && cudaHostAlloc((void**) &ring, (size_t) pieces * slot, cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        ring = nullptr;
        err = "deepseek41: out of host memory for the prompt path's ring";
        return false;
    }
    ring_pieces = pieces;
    pinned_ += (uint64_t) pieces * slot;
    bytes_ += (uint64_t) pieces * slot;
    return true;
}

PromptHost::Image* PromptHost::take_image() {
    return images_taken_ < (int) images_.size() ? &images_[(size_t) images_taken_++] : nullptr;
}

}  // namespace basalt::models::deepseek41
