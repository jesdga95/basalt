// src/core/ready_experts.cpp - the bit-plane copies of the experts the CPU computes most (ready_experts.hpp).
#include "basalt/core/ready_experts.hpp"

#include "basalt/kernels/cpu/iq_planes.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

namespace basalt::core {
namespace {
constexpr double kHalfLife = 1000.0;   // a use counts half after this many CPU-computed experts of the layer
constexpr double kMargin = 1.0;        // uses an expert must be ahead of the copy it replaces: writing one costs more than a use
constexpr int kMostShare = 4;          // at most one in this many experts of a layer: later ones are seldom used
constexpr size_t kChunk = 64ull << 20;
}  // namespace

std::unique_ptr<ReadyExperts> ReadyExperts::create(const std::vector<kernels::cpu::NativeFmt>& fmt, int n_expert, uint64_t room,
                                                   kernels::cpu::ExpertPool& pool) {
    uint64_t row = 0;
    for (const auto& f : fmt) row += kernels::cpu::iq_planes_fits(f) ? kernels::cpu::iq_planes_layout(f).bytes : 0;
    if (row == 0) return nullptr;
    const int n = (int) std::min<uint64_t>(room / 4 * 3 / row, (uint64_t) (n_expert / kMostShare));
    if (n <= 0) return nullptr;
    std::unique_ptr<ReadyExperts> r(new ReadyExperts);
    r->size_ = row * (uint64_t) n;
    platform::RegionBacking backing;
    std::string note;
    r->mem_ = (uint8_t*) platform::alloc_region(r->size_, backing, note, "", 0, r->mapping_, r->mapping_bytes_);
    if (!r->mem_) return nullptr;
    // Taken now: faulted in while the pool computes, the kernel's compaction would stall every batch.
    pool.parallel_for((int) ((r->size_ + kChunk - 1) / kChunk), [](void* ctx, int i) {
        auto& self = *(ReadyExperts*) ctx;
        const uint64_t at = (uint64_t) i * kChunk;
        std::memset(self.mem_ + at, 0, (size_t) std::min<uint64_t>(kChunk, self.size_ - at));
    }, r.get());
    r->per_layer_ = n;
    r->n_expert_ = n_expert;
    r->layers_.resize(fmt.size());
    r->place_.assign(fmt.size() * (size_t) n_expert, -1);
    r->heat_.assign(fmt.size() * (size_t) n_expert, -std::numeric_limits<double>::infinity());
    size_t at = 0;
    for (size_t l = 0; l < fmt.size(); ++l) {
        Layer& L = r->layers_[l];
        L.bytes = kernels::cpu::iq_planes_fits(fmt[l]) ? kernels::cpu::iq_planes_layout(fmt[l]).bytes : 0;
        L.offset = at;
        L.owner.assign((size_t) n, -1);
        L.held.assign((size_t) n, 0);
        at += L.bytes * (size_t) n;
    }
    return r;
}

ReadyExperts::~ReadyExperts() { platform::free_region(mapping_, mapping_bytes_); }

void ReadyExperts::use(int layer, int e, kernels::cpu::ExpertJobMulti& job) {
    Layer& L = layers_[(size_t) layer];
    if (L.bytes == 0) return;
    ++uses_;
    const size_t base = (size_t) layer * (size_t) n_expert_;
    L.tick += 1.0;
    // uses <- uses * 2^(-dt / half-life) + 1, kept as log2(uses) + t / half-life: keys of different ticks compare as they are
    const double now = L.tick / kHalfLife;
    double& h = heat_[base + (size_t) e];
    h = std::log2(std::exp2(h - now) + 1.0) + now;
    int32_t& p = place_[base + (size_t) e];
    if (p < 0) {
        int32_t v = -1;
        if (L.used < per_layer_) v = L.used++;
        else {
            double low = std::numeric_limits<double>::infinity();
            for (int32_t i = 0; i < per_layer_; ++i) {
                const double k = heat_[base + (size_t) L.owner[(size_t) i]];
                if (L.held[(size_t) i] != L.batch && k < low) {
                    low = k;
                    v = i;
                }
            }
            if (v < 0 || std::exp2(h - now) < std::exp2(low - now) + kMargin) return;
            place_[base + (size_t) L.owner[(size_t) v]] = -1;
        }
        L.owner[(size_t) v] = e;
        p = v;
        ++fills_;
        job.planes_fill = true;
    } else {
        if (L.held[(size_t) p] == L.batch) return;   // this very batch may be writing it: the blob
        ++hits_;
    }
    L.held[(size_t) p] = L.batch;
    job.planes = mem_ + L.offset + (size_t) p * L.bytes;
}

}  // namespace basalt::core
