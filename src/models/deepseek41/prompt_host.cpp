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

#include <cstdlib>
#include <cuda_runtime.h>

#include <algorithm>
#include <numeric>
#include <type_traits>

namespace basalt::models::deepseek41 {

uint64_t staged_stride(const ExpertLayer& e) {
    // Keep every staged expert slot (and its down_off) 16-byte aligned as well as a multiple of both block sizes,
    // so 16-byte cp.async loads in gate_up never overlap concurrent down-weight H2D writes on mixed-format layers.
    uint64_t unit = 16;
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

bool PromptHost::read_cpu_inputs(const float* x, size_t n, const std::vector<int32_t>& tokens, void* stream) const {
    const size_t count = tokens.size();
    if (count == 0) return true;
    if (count > (size_t) share_rows) return false;
    std::vector<void*> dst(count);
    std::vector<const void*> src(count);
    std::vector<size_t> bytes(count, n * sizeof(float));
    for (size_t i = 0; i < count; ++i) {
        dst[i] = hrows + i * n;
        src[i] = x + (size_t) tokens[i] * n;
    }
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    size_t first = 0;
    const auto st = (cudaStream_t) stream;
    const cudaError_t submitted = cudaMemcpyBatchAsync(dst.data(), src.data(), bytes.data(), count, &attr, &first, 1, st);
    // Drain even on a failed submission before the caller can reuse the shared pinned rows.
    const cudaError_t completed = cudaStreamSynchronize(st);
    return submitted == cudaSuccess && completed == cudaSuccess;
}

float* PromptHost::many(size_t rows, size_t n) const {
    const size_t want = rows * n * sizeof(float);
    if (want > many_bytes_) {
        if (many_) cudaFreeHost(many_);
        many_ = nullptr, many_bytes_ = 0;
        void* v = nullptr;
        if (cudaHostAlloc(&v, want + want / 4, cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        many_ = static_cast<float*>(v), many_bytes_ = want + want / 4;
    }
    return many_;
}

PromptHost::~PromptHost() {
    for (void* p : {(void*) ring, (void*) stage[0], (void*) stage[1], (void*) hrows, (void*) engram_rows, (void*) many_})
        if (p) cudaFreeHost(p);
    platform::free_aligned(act);
}

bool PromptHost::open(const DsModel& m, int pieces, int slots, bool vision, std::string& err) {
    const Geometry& g = m.geo();
    const size_t n = (size_t) g.n_embd;
    bool has_stq = false;
    bool all_stq = !m.pack().experts.empty();
    for (const ExpertLayer& e : m.pack().experts) {
        slot = std::max<size_t>(slot, (size_t) staged_stride(e));
        const bool stq = layer_is_exl3(e);
        has_stq |= stq;
        all_stq &= stq;
    }
    if (std::getenv("LAB_NEXT") != nullptr) slot = (slot + 4095) / 4096 * 4096 + 4096;   // lab: room to lay an expert as it lies in the file
    stage_cap = all_stq ? 1 : (size_t) prefillp::kStageExperts;
    if (!all_stq && std::getenv("LAB_NEXT") != nullptr) stage_cap = 4;   // lab: the experts come through the ring, the stages only take what finds no place there
    const bool wide_cpu = prefillp::adaptive_cpu_allowed(m.cards(), m.tiers().gpus.cards.size() > 1, has_stq,
                                                        m.tiers().reproducible, m.tiers().pool_workers) &&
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
    // Each distinct input serves at least one pair. Quantize all inputs before overwriting them with outputs.
    auto cpu_buffers = [&](int rows) {
        if (pin(hrows, (size_t) rows * n * sizeof(float), kPortable)) {
            act = (uint8_t*) platform::alloc_aligned(kernels::cpu::kNativeActBytes * (size_t) rows, 64);
            if (act) {
                share_rows = rows;
                return true;
            }
            cudaFreeHost(hrows);
            hrows = nullptr;
            pinned_ -= (size_t) rows * n * sizeof(float);
        }
        cudaGetLastError();
        return false;
    };
    if (ok) ok = (wide_cpu && cpu_buffers(prefillp::kCpuShareRows)) ||
                 cpu_buffers(std::min(g.n_expert, prefillp::kShareRows));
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
    take(embed, (size_t) prefillp::kEmbedRows * n);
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
        engram_layer = (size_t) prefillp::max_chunk(m.cards() > 1) * cols * en.row_bytes;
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
