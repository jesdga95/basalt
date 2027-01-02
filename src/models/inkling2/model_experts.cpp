// src/models/inkling2/model_experts.cpp - Inkling 2's expert loading, split and peer placement, and the copies the cards hold.
#include "models/inkling2/model_internal.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/cuda_error.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device.hpp"
#include "models/inkling2/caches.hpp"
#include "models/inkling2/model.hpp"
#include "models/inkling2/sizing.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/mapped_table.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/models/inkling2/kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/prefill/q8_gemm.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "models/inkling2/loan_layout.hpp"
#include "models/inkling2/plan_charge.hpp"
#include "models/inkling2/prompt.hpp"
#include "models/inkling2/walk.hpp"
#include "models/inkling2/wide_chunk.hpp"
#include "models/inkling2/peer_prefill_arena.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <new>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace basalt::models::inkling2 {
namespace {
// with --vram-reserve-mib: what loads after the copies are placed (kernels at their first launch, the windows' graphs),
// kept free beside the reserve until that much has loaded
constexpr uint64_t kLateRoom = 256 * kMiB;

bool is_pin_refusal(cudaError_t status) {
    return status == cudaErrorMemoryAllocation || status == cudaErrorOperatingSystem ||
           status == cudaErrorNotSupported;
}
}  // namespace

bool alloc_spill_host(uint8_t*& ptr, bool& pinned, uint64_t bytes, std::string& err, int simulated_pin_error) {
    ptr = nullptr;
    pinned = false;
    if (bytes == 0) return true;
    const cudaError_t status = simulated_pin_error != 0
                                   ? static_cast<cudaError_t>(simulated_pin_error)
                                   : cudaHostAlloc((void**) &ptr, (size_t) bytes, cudaHostAllocPortable);
    if (status == cudaSuccess) {
        pinned = true;
        return true;
    }
    if (!is_pin_refusal(status)) {
        err = "cannot allocate " + std::to_string(bytes >> 20) +
              " MiB of RAM for the experts that leave the card (" + core::cuda_error_text(status) + ")";
        return false;
    }
    if (simulated_pin_error == 0) (void) cudaGetLastError();
    std::string budget_note;
    uint64_t limit = 0;
    std::string note;
    if (core::host_pin_budget(limit, note))
        budget_note = " (estimated pin budget " + std::to_string(limit >> 20) + " MiB, " + note + ")";
    ptr = static_cast<uint8_t*>(platform::alloc_aligned((size_t) bytes, 4096));
    if (ptr != nullptr) {
        basalt::log::warn("basalt inkling2",
                          "cannot pin %llu MiB of RAM for spilled experts (%s)%s; falling back to pageable RAM",
                          (unsigned long long) (bytes >> 20), core::cuda_error_text(status).c_str(),
                          budget_note.c_str());
        return true;
    }
    err = "cannot allocate " + std::to_string(bytes >> 20) +
          " MiB of RAM for the experts that leave the card (pin failed: " + core::cuda_error_text(status) + ")" +
          budget_note + platform::commit_headroom_note();
    return false;
}

int free_spill_host(uint8_t*& ptr, bool& pinned) {
    if (ptr == nullptr) {
        pinned = false;
        return (int) cudaSuccess;
    }
    const cudaError_t status = pinned ? cudaFreeHost(ptr) : (platform::free_aligned(ptr), cudaSuccess);
    ptr = nullptr;
    pinned = false;
    return (int) status;
}

bool InklingModel::release_expert_ranges() {
    while (!ranges_.empty()) {
        Range& r = ranges_.back();
        if (!r.tail_unmapped) {
            if (!core::vmm::unmap_only(r.va + r.own, r.bytes - r.own)) return false;
            r.tail_unmapped = true;
        }
        if (r.handle) {
            if (!r.own_unmapped) {
                if (!core::vmm::unmap_only(r.va, r.own)) return false;
                r.own_unmapped = true;
            }
            if (!core::vmm::release(r.handle)) return false;
            r.handle = 0;
        }
        if (!core::vmm::release_range(r.va, r.bytes)) return false;
        ranges_.pop_back();
    }
    return true;
}

model::Result InklingModel::discard_start_experts(size_t first_buffer) {
    const auto fail = [](const std::string& e) { return model::Result{model::Status::Error, "inkling2: expert placement cleanup: " + e}; };
    const auto checked = [&](cudaError_t e, const char* call) {
        return e == cudaSuccess ? model::Result{} : fail(std::string(call) + ": " + cudaGetErrorString(e));
    };
    if (model::Result r = checked(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); !r.ok()) return r;
    while (dev_.size() > first_buffer) {
        if (model::Result r = checked(cudaFree(dev_.back()), "cudaFree"); !r.ok()) return r;
        dev_.pop_back();
    }
    if (!release_expert_ranges()) return fail("cannot release expert mappings");
    while (!staging_.empty()) {
        if (!core::vmm::release(staging_.back())) return fail("cannot release prompt staging");
        staging_.pop_back();
    }
    if (spill_host_) {
        const bool was_pinned = spill_host_pinned_;
        const cudaError_t st = (cudaError_t) free_spill_host(spill_host_, spill_host_pinned_);
        if (was_pinned) {
            if (model::Result r = checked(st, "cudaFreeHost"); !r.ok()) return r;
        }
    }
    for (LayerWeights& w : layers_) {
        w.experts = nullptr;
        w.blob_table = nullptr;
        w.slot_map = w.slot_full = nullptr;
        w.spill_host = nullptr;
        w.n_spill = 0;
    }
    spill_arena_.clear();
    copy_.clear();
    layer_copies_.clear();
    return {};
}

model::Result InklingModel::load_experts(core::LoadPlan& reads, int file, uint64_t& experts) {
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "inkling2: " + e}; };
    auto device_buf = [&](uint64_t bytes) -> uint8_t* {
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        dev_.push_back(p);
        return static_cast<uint8_t*>(p);
    };
    const uint64_t gran = spill_.any() ? core::vmm::granularity() : 0;
    if (spill_.any()) {
        copy_.assign((size_t) g.n_layers * g.n_expert, nullptr);
        layer_copies_.assign((size_t) g.n_layers, 0);
    }
    // the RAM copies, every spilled layer's in slot order, and the staging their ranges share
    std::vector<uint64_t> host_at((size_t) g.n_layers, 0);
    spill_arena_.assign((size_t) g.n_layers, nullptr);
    if (spill_.any()) {
        uint64_t host = 0;
        for (int l = 0; l < g.n_layers; ++l) {
            host_at[(size_t) l] = host;
            host += (uint64_t) spill_.n_spill[(size_t) l] * layers_[(size_t) l].expert_stride;
        }
        std::string spill_err;
        if (!alloc_spill_host(spill_host_, spill_host_pinned_, host, spill_err)) return fail(spill_err);
        std::memset(spill_host_, 0, host);
        for (uint64_t at = 0; at < spill_.staging; at += gran) {
            const unsigned long long h = core::vmm::create(gran);
            if (!h) return fail("out of device memory for the experts' prompt staging");
            staging_.push_back(h);
        }
    }
    for (int l = 0; l < g.n_layers; ++l) {
        LayerWeights& w = layers_[(size_t) l];
        const ExpertLayer& el = pack_.experts[(size_t) l];
        const uint64_t eb = (uint64_t) g.n_expert * w.expert_stride;
        std::vector<unsigned long long> table((size_t) g.n_expert);
        const std::vector<int32_t>& slot = spill_.slot.empty() ? std::vector<int32_t>() : spill_.slot[(size_t) l];
        const int dev = card_device(card_of(l));   // the layer's card (a spill runs on one card only)
        cudaSetDevice(dev);
        if (slot.empty()) {
            // the prompt path reads the last expert's down rows (n_ff 1152 columns) on to a multiple of 256 values: zeros there
            const uint64_t past = std::max<uint64_t>(
                16, std::max(prefill::mmq::read_past_bytes(el.gu_type, g.n_embd),
                             prefill::mmq::read_past_bytes(el.d_type, g.n_ff_exp)));
            if (core::vmm::supported() && card_of(l) == 0) {   // a range of its own, so that a picture can borrow its memory (lend_room)
                const uint64_t vg = core::vmm::granularity();
                Range r;
                r.bytes = r.own = (eb + past + vg - 1) / vg * vg;
                if (!(r.va = core::vmm::reserve(r.bytes))) return fail("cannot reserve the address range of layer " + std::to_string(l) + "'s experts");
                if (!(r.handle = core::vmm::map(r.va, r.own))) {
                    core::vmm::release_range(r.va, r.bytes);
                    return fail("out of device memory loading layer " + std::to_string(l) + "'s experts");
                }
                ranges_.push_back(r);
                w.experts = r.va;
            } else if (!(w.experts = device_buf(eb + past))) {
                return fail("out of device memory loading layer " + std::to_string(l) + "'s experts");
            }
            if (past) cudaMemset(w.experts + eb, 0, past);
            if (w.expert_stride == el.blob_bytes) {
                core::LoadItem it;
                it.file = file;
                it.off = pack_.experts_range.offset + el.offset;
                it.bytes = eb;
                it.dev = w.experts;
                it.device = dev;
                reads.add(it);
            } else {
                cudaMemset(w.experts, 0, eb);
                for (int e = 0; e < g.n_expert; ++e) {
                    core::LoadItem it;
                    it.file = file;
                    it.off = pack_.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                    it.bytes = el.blob_bytes;
                    it.dev = w.experts + (uint64_t) e * w.expert_stride;
                    it.device = dev;
                    reads.add(it);
                }
            }
            experts += eb;
            // the experts' addresses, for the plan
            for (int e = 0; e < g.n_expert; ++e) table[(size_t) e] = (unsigned long long) (w.experts + (uint64_t) e * w.expert_stride);
        } else {
            // the kept experts in their own backing, the RAM ones' slots over the shared staging; their blobs in pinned RAM
            const int keep = g.n_expert - spill_.n_spill[(size_t) l];
            Range r;
            r.bytes = (eb + kSlotGuard + gran - 1) / gran * gran;
            r.own = ((uint64_t) keep * w.expert_stride + gran - 1) / gran * gran;
            if (!(r.va = core::vmm::reserve(r.bytes))) return fail("cannot reserve the address range of layer " + std::to_string(l) + "'s experts");
            if (r.own && !(r.handle = core::vmm::map(r.va, r.own))) {
                core::vmm::release_range(r.va, r.bytes);
                return fail("out of device memory loading layer " + std::to_string(l) + "'s experts");
            }
            for (uint64_t at = r.own; at < r.bytes; at += gran) {
                if (core::vmm::map_handle(r.va + at, gran, staging_[(size_t) ((at - r.own) / gran)])) continue;
                core::vmm::unmap_only(r.va + r.own, at - r.own);
                if (r.handle) core::vmm::unmap(r.va, r.own, r.handle);
                core::vmm::release_range(r.va, r.bytes);
                return fail("cannot map the prompt staging under layer " + std::to_string(l) + "'s experts");
            }
            ranges_.push_back(r);
            w.experts = r.va;
            w.n_spill = spill_.n_spill[(size_t) l];
            uint8_t* host = spill_host_ + host_at[(size_t) l];
            w.spill_host = host;
            spill_arena_[(size_t) l] = host;
            if (w.expert_stride != el.blob_bytes && r.own) cudaMemset(w.experts, 0, r.own);
            for (int e = 0; e < g.n_expert; ++e) {
                const int s = slot[(size_t) e];
                core::LoadItem it;
                it.file = file;
                it.off = pack_.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                it.bytes = el.blob_bytes;
                if (s < keep) {
                    it.dev = w.experts + (uint64_t) s * w.expert_stride;
                    it.device = device_;
                    table[(size_t) e] = (unsigned long long) it.dev;
                } else if (peer_held(l, e)) {   // the second card's slot; the CPU's entry is 0 as for any expert off the card
                    it.dev = peer_->slot_ptr(peer_slot_[(size_t) l * g.n_expert + e]);
                    it.device = peer_->device();
                    table[(size_t) e] = 0;
                } else {
                    it.host = host + (uint64_t) (s - keep) * w.expert_stride;
                    table[(size_t) e] = 0;   // the CPU computes it (cpu_experts.hpp)
                }
                reads.add(it);
            }
            experts += (uint64_t) keep * w.expert_stride;
            std::vector<int32_t> by_slot = slot;   // a prompt chunk leaves the second card's experts out (-1)
            for (int e = 0; e < g.n_expert; ++e)
                if (peer_held(l, e)) by_slot[(size_t) e] = -1;
            int32_t* map = reinterpret_cast<int32_t*>(device_buf((uint64_t) g.n_expert * 4));
            if (!map || basalt::core::device_copy(map, by_slot.data(), (size_t) g.n_expert * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory loading layer " + std::to_string(l) + "'s expert slots");
            w.slot_map = map;
            int32_t* full = reinterpret_cast<int32_t*>(device_buf((uint64_t) g.n_expert * 4));
            if (!full || basalt::core::device_copy(full, slot.data(), (size_t) g.n_expert * 4, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("out of device memory loading layer " + std::to_string(l) + "'s expert slots");
            w.slot_full = full;
        }
        if (!(w.blob_table = reinterpret_cast<unsigned long long*>(device_buf(table.size() * 8))) ||
            basalt::core::device_copy(w.blob_table, table.data(), table.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess)
            return fail("out of device memory loading layer " + std::to_string(l) + "'s expert table");
    }
    cudaSetDevice(device_);
    return {};
}

model::Result InklingModel::plan_cards(const model::LoadRequest& req) {
    req_ = &req;
    std::string err;
    const bool ok = split_open(req.gpus, err);
    req_ = nullptr;
    if (!ok) return {model::Status::Error, err};
    return {};
}

model::SplitSpec InklingModel::split_spec(const model::GpuCards& c) const {
    model::SplitSpec s = split_bytes(pack_, *req_, core::vmm::supported() ? core::vmm::granularity() : 1);
    for (const model::GpuCards::Card& card : c.cards) {
        cudaSetDevice(card.device);
        size_t free_b = 0, total_b = 0;
        s.room.push_back(basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? free_b : 0);
    }
    cudaSetDevice(device_);
    return s;
}

bool InklingModel::split_place(const model::SplitCut& cut, const std::vector<int>& devices, std::string&) {
    const Geometry& g = pack_.geo;
    cut_ = cut.first[1];
    second_ = devices[1];
    split_need_ = cut.need;
    basalt::log::info("basalt inkling2", "layer split: layers 0..%d on CUDA%d, %d..%d on CUDA%d, %d hand-offs a window", cut_ - 1,
                      device_, cut_, g.n_layers - 1, second_, split_handoffs(g, cut_));
    return true;
}

std::string InklingModel::split_part(size_t card) const {
    return "with their experts and caches (" + model::gib(split_need_[card]) + ")" + (card == 0 ? ", head" : "");
}

std::string InklingModel::gpu_report(int card) const {
    if (card < 0) return {};
    if (cut_ > 0) return split_report((size_t) card);
    return peer_ ? peer_report((size_t) card) : std::string();
}

// ---- gpu-mode peer: the second card holds the hottest of the experts that spilled from the main card, in its VRAM

bool InklingModel::peer_card(size_t, int device, std::string& err) {
    const Geometry& g = pack_.geo;
    std::string e;
    auto p = std::make_unique<core::PeerExperts>();
    if (!p->open_plain(device, g.n_layers, g.n_expert, g.n_embd, g.n_ff_exp, nullptr, e)) {
        err = "gpu-mode peer: Inkling-2-Mini cannot open the second card: " + e;
        return false;
    }
    peer_ = std::move(p);
    return true;
}


uint64_t InklingModel::peer_room(size_t) const { return peer_->room(); }

prefill::ShareRates InklingModel::peer_rates() const {
    if (!rates_loaded_) {   // the cards' rates, read once; the cheap arithmetic is per call below
        const core::DeviceRates r0 = core::device_rates(device_);
        const core::DeviceRates r1 = peer_ ? core::device_rates(peer_->device()) : core::DeviceRates{};
        const bool usable = r0.link_bytes > 0 && (!peer_ || r1.link_bytes > 0);
        if (usable) {
            main_rates_ = r0;
            if (peer_) peer_rates_cached_ = r1;
            rates_loaded_ = true;
        } else if (!rates_warned_) {   // one line per process; the latch is not set, a later read may retry
            rates_warned_ = true;
            basalt::log::warn("basalt inkling2", "the peer prefill arena is disabled: the cards' link rates could not be read");
        }
    }
    const Geometry& g = pack_.geo;
    return prefill::share_rates(main_rates_.link_bytes, main_rates_.sm_hz,
                                peer_ ? peer_rates_cached_.link_bytes : 0.0,
                                peer_ ? peer_rates_cached_.sm_hz : 0.0,
                                g.n_embd, g.n_ff_exp);
}

void InklingModel::compute_prefill_arena_() {
    arena_layer_ = 0;
    if (!has_spill_) return;
    const Geometry& g = pack_.geo;
    int peer_major = 0;
    const bool peer_sm120 = !peer_ ||
                            (cudaDeviceGetAttribute(&peer_major, cudaDevAttrComputeCapabilityMajor, peer_->device()) == cudaSuccess &&
                             peer_major >= 12);
    const prefill::ShareRates r = peer_rates();
    const std::vector<int64_t> est = estimated_expert_rows(kPromptChunk, g.n_used, g.n_expert);
    int64_t pairs = 0;
    int declined = 0;
    for (const int64_t row : est) pairs += row;
    for (int l = 0; l < g.n_layers; ++l) {
        if (spill_.n_spill[(size_t) l] == 0) continue;   // no spill: the arena holds nothing for this layer
        if (peer_n(l) == 0) continue;                   // no second-card experts: nothing to fill
        const LayerWeights& w = layers_[(size_t) l];
        if (!peer_sm120 && (w.gu_type == GGML_TYPE_MXFP8 || w.d_type == GGML_TYPE_MXFP8)) {
            arena_layer_ |= 1ull << l;   // peer lacks sm_120 MXFP8 prefill kernels: host arena serves the layer on main
            continue;
        }
        std::vector<uint8_t> held((size_t) g.n_expert, 0);
        for (int e = 0; e < g.n_expert; ++e) held[(size_t) e] = peer_held(l, e) ? 1 : 0;
        std::vector<int64_t> ram_rows;
        for (const int e : peer_run_order(held)) ram_rows.push_back(est[(size_t) e]);
        const LayerArgs args = build_layer_args(ram_rows, pairs, ram_n(l), layers_[(size_t) l].expert_stride,
                                               g.n_embd, g.n_used);
        if (::basalt::models::inkling2::layer_arena(args, r).arena) arena_layer_ |= 1ull << l;   // the price took it: the arena holds the run
        else ++declined;
    }
    if (declined > 0)
        basalt::log::info("basalt inkling2", "gpu-mode peer arena: %d layers declined by the price (the crossing is not the bottleneck or the win is under the margin)", declined);
}

void InklingModel::fill_prefill_arena() {
    if (!has_spill_ || !peer_ || arena_filled_) return;
    arena_filled_ = true;
    const Geometry& g = pack_.geo;
    const int peer_dev = peer_->device();
    cudaSetDevice(peer_dev);
    int64_t filled = 0, peer_total = 0;
    double filled_bytes = 0;
    for (int l = 0; l < g.n_layers; ++l) {
        const int held = peer_n(l);
        if (held == 0) continue;
        peer_total += held;
        if (!layer_arena(l))
            continue;   // the layout gate took none: the layer stays on the second card as it is today
        const LayerWeights& w = layers_[(size_t) l];
        const int keep = g.n_expert - spill_.n_spill[(size_t) l];
        const uint64_t stride = w.expert_stride;
        const uint64_t pstride = peer_stride(l);
        uint8_t* arena = spill_arena_[(size_t) l];
        uint8_t* base = peer_base(l);
        if (arena == nullptr || base == nullptr) {
            basalt::log::warn("basalt inkling2", "gpu-mode peer arena: layer %d is not filled (its arena is unavailable) - prompts cross to the second card as they do today", l);
            arena_layer_ &= ~(1ull << l);
            continue;
        }
        std::vector<int32_t> hold_slots;   // the spill slots of the layer's second-card experts, in expert order
        std::vector<int> held_ids;
        for (int e = 0; e < g.n_expert; ++e)
            if (peer_held(l, e)) {
                hold_slots.push_back(spill_.slot[(size_t) l][(size_t) e]);
                held_ids.push_back(e);
            }
        const auto plan = fill_plan(true, hold_slots, keep, stride, pstride);   // the load-time copy's list
        std::string missing;   // the experts this layer failed to fill: one line names them
        std::vector<int> missing_ids;
        for (size_t j = 0; j < plan.size(); ++j) {
            const int e = held_ids[j];
            if (hold_slots[j] < keep || hold_slots[j] >= g.n_expert) {
                missing_ids.push_back(e);
                continue;   // out of the spill window: the layer cannot hold it whole
            }
            uint8_t* dst = arena + plan[j].dst_offset;
            const uint8_t* src = base + plan[j].src_offset;
            const cudaError_t err = cudaMemcpy(dst, src, static_cast<size_t>(plan[j].bytes), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
                missing_ids.push_back(e);
                (void) cudaGetLastError();
                continue;
            }
        }
        if (!missing_ids.empty()) {
            for (size_t i = 0; i < missing_ids.size(); ++i) {
                if (i) missing += ", ";
                missing += std::to_string(missing_ids[i]);
            }
            basalt::log::warn("basalt inkling2", "gpu-mode peer arena: layer %d experts %s not filled - prompts cross to the second card as they do today", l, missing.c_str());
            arena_layer_ &= ~(1ull << l);   // the arena must not stand in for a layer it cannot hold whole
            continue;
        }
        // every expert of the layer filled: count them
        for (int e = 0; e < g.n_expert; ++e)
            if (peer_held(l, e)) {
                ++filled;
                filled_bytes += (double) stride;
            }
    }
    cudaSetDevice(device_);
    if (filled > 0) {
        basalt::log::info("basalt inkling2", "gpu-mode peer arena: %lld of the second card's %lld experts filled into %.2f GiB of arena; prompts run part of each arena-filled layer's rows on the main card",
                          (long long) filled, (long long) peer_total, filled_bytes / (double) kGiB);
    }
}

uint64_t InklingModel::peer_stride(int l) const {
    const LayerWeights& w = layers_[(size_t) l];
    return expert_stride(w.gu_type, w.d_type, w.expert_stride, kPeerSlotAlign);
}

model::PeerSpec InklingModel::peer_spec() const {
    model::PeerSpec s;
    s.deal = model::PeerDeal::Experts;
    const size_t n_ram = spill_.ram.size();
    for (size_t i = 0; i < n_ram; ++i) {
        s.unit.push_back(peer_stride(spill_.ram[peer_ram_index(n_ram, i)].first));
    }
    s.reserve = prompt_bytes(pack_.geo) + kPeerSpare;
    return s;
}

bool InklingModel::peer_place(const model::PeerPlacement& p, std::string& err) {
    const Geometry& g = pack_.geo;
    const int ne = g.n_expert;
    std::vector<uint8_t> mine((size_t) g.n_layers * ne, 0);
    peer_n_.assign((size_t) g.n_layers, 0);
    const size_t n_ram = spill_.ram.size();
    for (size_t i = 0; i < n_ram; ++i)
        if (p.owner[i] >= 1) {
            const auto& [pl, pe] = spill_.ram[peer_ram_index(n_ram, i)];
            mine[(size_t) pl * ne + pe] = 1;
            ++peer_n_[(size_t) pl];
        }
    // the slots: layer by layer, the layer's experts in expert order, then a zeroed guard (the products read past the last
    // expert's down rows, as kSlotGuard says)
    peer_slot_.assign((size_t) g.n_layers * ne, -1);
    peer_first_.assign((size_t) g.n_layers, 0);
    std::vector<int64_t> sizes;
    for (int l = 0; l < g.n_layers; ++l) {
        peer_first_[(size_t) l] = (int32_t) sizes.size();
        for (int e = 0; e < ne; ++e)
            if (mine[(size_t) l * ne + e]) {
                peer_slot_[(size_t) l * ne + e] = (int32_t) sizes.size();
                sizes.push_back((int64_t) peer_stride(l));
            }
    }
    sizes.push_back((int64_t) kSlotGuard);
    if (!peer_->open_slots(sizes, err)) {
        err = "gpu-mode peer: " + err;
        return false;
    }
    uint64_t bytes = 0;
    for (int64_t b : sizes) bytes += (uint64_t) (b + 255) / 256 * 256;
    peer_bytes_ = bytes - (uint64_t) ((int64_t) kSlotGuard);
    cudaSetDevice(peer_->device());
    cudaMemset(peer_->slot_ptr(0), 0, bytes);   // the padding after each blob and the guard
    peer_map_.assign((size_t) g.n_layers, nullptr);
    for (int l = 0; l < g.n_layers; ++l) {
        if (peer_n_[(size_t) l] == 0) continue;
        std::vector<int32_t> map((size_t) ne, -1);
        int j = 0;
        for (int e = 0; e < ne; ++e)
            if (mine[(size_t) l * ne + e]) {
                map[(size_t) e] = j++;
                peer_->admit(l, e, peer_slot_[(size_t) l * ne + e]);
            }
        peer_n_[(size_t) l] = j;   // the count is the map's own: the held run it numbered
        void* d = nullptr;
        if (cudaMalloc(&d, (size_t) ne * 4) != cudaSuccess || basalt::core::device_copy(d, map.data(), (size_t) ne * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaSetDevice(device_);
            err = "gpu-mode peer: out of device memory for the expert maps";
            return false;
        }
        peer_bufs_.emplace_back(peer_->device(), d);
        peer_map_[(size_t) l] = static_cast<int32_t*>(d);
    }
    cudaSetDevice(device_);
    // the main card's slots: a layer's RAM experts first, the second card's last (a chunk stages the first run only)
    for (int l = 0; l < g.n_layers; ++l) {
        if (peer_n_[(size_t) l] == 0) continue;
        std::vector<int32_t>& slot = spill_.slot[(size_t) l];
        const int keep = ne - spill_.n_spill[(size_t) l];
        int ram = keep, held = ne - peer_n_[(size_t) l];
        for (int e = 0; e < ne; ++e)
            if (slot[(size_t) e] >= keep) slot[(size_t) e] = mine[(size_t) l * ne + e] ? held++ : ram++;
    }
    return true;
}

std::string InklingModel::peer_main() const {
    const int64_t all = (int64_t) pack_.geo.n_layers * pack_.geo.n_expert;
    return "dense, KV, " + std::to_string(all - spill_.spilled) + " of " + std::to_string(all) + " experts (" +
           model::gib(spill_.device) + ")";
}

model::Result InklingModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    fill_prefill_arena();   // once, after the reads landed: the peer prefill arena holds the second card's experts
    {   // Convert loaded Q8_0 w.proj and w.out blocks in-place to wgemm::q8_planes + coalesced prefill scale planes.
        const int64_t E = pack_.geo.n_embd;
        const size_t proj_b = (size_t) kProj * (size_t) (E / 32 * 34);
        const size_t out_b = (size_t) E * (size_t) (3072 / 32 * 34);
        const int64_t nb_e = E / 32;
        for (int c = 0; c < cards(); ++c) {
            if (const auto error = cudaSetDevice(card_device(c)); error != cudaSuccess) {
                cudaSetDevice(device_);
                return {model::Status::Error, std::string("inkling2: cannot select the layer's device: ") + cudaGetErrorString(error)};
            }
            if (int8_) {
                try {
                    attention_decode_int8_init();
                } catch (const std::runtime_error& error) {
                    cudaSetDevice(device_);
                    return {model::Status::Error, error.what()};
                }
            }
            void* tmp = nullptr;
            if (cudaMalloc(&tmp, std::max(proj_b, out_b)) != cudaSuccess) {
                cudaSetDevice(device_);
                return {model::Status::Error, "inkling2: out of device memory converting Q8_0 projections to planes"};
            }
            for (int l = 0; l < pack_.geo.n_layers; ++l) {
                if (card_of(l) != c) continue;
                LayerWeights& w = layers_[(size_t) l];
                kernels::wgemm::q8_planes(w.proj, kProj, E, tmp, nullptr);
                basalt::core::device_copy(w.proj, tmp, proj_b, cudaMemcpyDeviceToDevice);
                kernels::wgemm::q8_planes(w.out, E, 3072, tmp, nullptr);
                basalt::core::device_copy(w.out, tmp, out_b, cudaMemcpyDeviceToDevice);
                const uint16_t* proj_sc = reinterpret_cast<const uint16_t*>(w.proj + (size_t) kProj * (size_t) E);
                prefill::q8::transpose_scales(proj_sc, kProjQ, E, w.proj_q_sc_t, nullptr);
                prefill::q8::transpose_scales(proj_sc + (size_t) kRowK * nb_e, kProjKV, E, w.proj_k_sc_t, nullptr);
                prefill::q8::transpose_scales(proj_sc + (size_t) kRowV * nb_e, kProjKV, E, w.proj_v_sc_t, nullptr);
                const uint16_t* out_sc = reinterpret_cast<const uint16_t*>(w.out + (size_t) E * 3072);
                prefill::q8::transpose_scales(out_sc, E, 3072, w.out_sc_t, nullptr);
            }
            cudaDeviceSynchronize();
            cudaFree(tmp);
        }
        cudaSetDevice(device_);
    }
    if (dspark_)   // DSPARK HOOK: the drafter's head folds, once the reads have landed
        if (model::Result r = dspark_->finish(head_, embd_dev_, embed_norm_, nullptr); !r.ok()) return r;
    {   // Repack lm_head from Q8_0 blocks to aligned q8_planes in-place (zero extra persistent VRAM).
        const int64_t V = pack_.geo.n_vocab, E = pack_.geo.n_embd;
        const size_t head_b = (size_t) V * (size_t) (E / 32 * 34);
        cudaSetDevice(device_);
        void* tmp = nullptr;
        if (cudaMalloc(&tmp, head_b) != cudaSuccess)
            return {model::Status::Error, "inkling2: out of device memory converting lm_head to q8_planes"};
        kernels::wgemm::q8_planes(head_, V, E, tmp, nullptr);
        basalt::core::device_copy(head_, tmp, head_b, cudaMemcpyDeviceToDevice);
        cudaDeviceSynchronize();
        cudaFree(tmp);
    }
    for (auto& s : sessions)
        if (model::Result r = s->prepare(); !r.ok()) return r;
    // the asked reserve, after the whole load (the planes converted, the drafter folded, the sessions prepared): a load
    // that leaves less than the flag asks is refused rather than served at a smaller reserve, so a --vram-reserve-mib
    // that cannot be met is never silently served
    if (spare_) {
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess && free_b < spare_) {
            return {model::Status::Error,
                    basalt::core::refuse_settings("inkling2: --vram-reserve-mib " + std::to_string(spare_ / kMiB) +
                                                  " MiB cannot be met after loading: only " + std::to_string(free_b / kMiB) +
                                                  " MiB free; lower --max-context or --spec, or use a bigger card")};
        }
    }
    if (copies()) {   // the sessions' buffers are in place (their caches back only what the pool gave them): the RAM experts
                      // come back while the card has room beyond its spare
        size_t was_b = 0, free_b = 0, total_b = 0;
        basalt::core::gpu_mem_info(&was_b, &total_b);
        sync_room();
        const int64_t before = card_copies();
        const uint64_t moved = promote(held_free(kCardSpare));
        note_shortage("start");
        if (wedged()) {
            log_copy_change("startup failed", before);
            return {model::Status::Error, "inkling2: expert copy placement failed"};
        }
        basalt::core::gpu_mem_info(&free_b, &total_b);
        basalt::log::info("basalt inkling2", "elastic spill: %lld of %lld RAM experts copied back to the card (%.2f GiB), %.0f -> %.0f MiB "
                          "free; they go back to RAM, the least routed first, as a conversation's caches grow",
                          (long long) promoted(), (long long) spill_.spilled, (double) moved / (double) kGiB, (double) was_b / (double) kMiB,
                          (double) free_b / (double) kMiB);
        log_copy_change("startup", before);
    }
    loaded_ = true;
    return {};
}

bool InklingModel::copy_range() {
    if (copies_va_) return true;
    const uint64_t gran = core::vmm::granularity();
    if (spill_.ram.empty() || !gran) return false;
    std::vector<uint64_t> strides;
    for (const auto& [l, e] : spill_.ram) strides.push_back(layers_[(size_t) l].expert_stride);
    copy_lay_.gran = gran;
    copy_reserved_ = copy_layout(strides, gran).bytes();
    copy_slots_.reserve(strides.size());
    copy_lay_.at.reserve(strides.size());
    copy_lay_.end.reserve(strides.size());
    copies_va_ = core::vmm::reserve(copy_reserved_);
    return copies_va_ != nullptr;
}

// The granules past the last copy go back to the driver. One that could not be unmapped (or whose handle could not be
// released) leaves the range in an unknown state: it stays tracked for the end, and the engine stops (wedge).
bool InklingModel::trim_copies() {
    const uint64_t gran = copy_lay_.gran, keep = copy_lay_.pages(promoted());
    while (copy_maps_.size() > keep) {
        if (!core::vmm::unmap(copies_va_ + (copy_maps_.size() - 1) * gran, gran, copy_maps_.back())) {
            copies_retired_ = true;
            wedge();
            basalt::log::error("basalt inkling2", "a granule of the expert copies could not be released; restart the engine");
            return false;
        }
        copy_maps_.pop_back();
        room_ += (int64_t) gran;
    }
    return true;
}

uint64_t InklingModel::late_room() const { return spare_ || platform::gpu_memory_pages() ? kLateRoom : 0; }

model::Result InklingModel::settle_start() {
    if (!loaded_ || start_settled_ || wedged()) return {};
    const bool recount = copies() && !lent_ && !copies_retired_ && loaned() == 0;
    if (!recount && !spare_) {
        start_settled_ = true;
        return {};
    }
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {   // the count stays as it was
        (void) cudaGetLastError();
        return {model::Status::Error, "inkling2: the card's free memory could not be read after the server took its buffers"};
    }
    uint64_t free_now = free_b;
    if (recount) {
        const int64_t before = card_copies();
        room_ = (int64_t) free_b;
        if (!give_back(held_free(kCardSpare) + late_room(), [&] { return room(); }, [&] { return promoted(); },
                       [&](uint64_t bytes, uint64_t& freed) { return demote(bytes, freed); })) {
            log_copy_change("serving start failed", before);
            return {model::Status::Error, "inkling2: expert copies could not go back to RAM for the server's buffers"};
        }
        log_copy_change("serving start", before, 0, true);
        free_now = room();
    }
    if (spare_ && free_now < spare_)
        return {model::Status::Error, basalt::core::refuse_settings("inkling2: --vram-reserve-mib " + std::to_string(spare_ / kMiB) +
                                                                    " MiB cannot be met beside the server's buffers: only " +
                                                                    std::to_string(free_now / kMiB) +
                                                                    " MiB free; lower --max-context or --spec, or use a bigger card")};
    start_settled_ = true;   // only a start that succeeded: a failed one reads the card again when called again
    return {};
}

void InklingModel::sync_room() {
    size_t free_b = 0, total_b = 0;
    room_ = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess ? (int64_t) free_b : 0;
}

std::vector<size_t> InklingModel::copy_candidates() const {
    return filter_copy_candidates(
        spill_.ram, (size_t) geo().n_expert,
        [&](size_t pair) { return copy_[pair] != nullptr; },
        [&](int32_t l, int32_t e) { return peer_held(l, e); });
}

void InklingModel::learn(const std::vector<uint32_t>& lookups, int64_t rows) { heat_.learn(lookups, rows); }

uint64_t InklingModel::copy_stride(size_t pair) const {
    return layers_[pair / (size_t) geo().n_expert].expert_stride;
}

const uint8_t* InklingModel::copy_source(size_t pair) const {
    const size_t ne = geo().n_expert, l = pair / ne, e = pair % ne;
    const LayerWeights& w = layers_[l];
    if (peer_held((int) l, (int) e)) return peer_->slot_ptr(peer_slot_[pair]);   // the second card's copy: decode's source, even where the peer prefill arena also holds a host copy
    const int slot = spill_.slot[l][e] - (geo().n_expert - w.n_spill);
    return w.spill_host + (uint64_t) slot * w.expert_stride;
}

bool InklingModel::join_placement() {
    if (wedged()) return false;
    // every reader of the tables and copies (the sessions' streams, the CPU experts' merge, the loan's uploads) is done
    if (cudaDeviceSynchronize() == cudaSuccess) return true;
    wedge();
    basalt::log::error("basalt inkling2", "expert copy placement could not be confirmed; restart the engine");
    return false;
}

bool InklingModel::publish_copy(size_t pair, const void* ptr) {
    const size_t ne = geo().n_expert, l = pair / ne, e = pair % ne;
    const unsigned long long addr = ptr ? (unsigned long long) ptr : 0;
    if (basalt::core::device_copy(layers_[l].blob_table + e, &addr, sizeof(addr), cudaMemcpyHostToDevice) == cudaSuccess) return true;
    wedge();
    basalt::log::error("basalt inkling2", "an expert copy table update failed; restart the engine");
    return false;
}

uint64_t InklingModel::promote(uint64_t keep_free) {
    if (copies_retired_ || wedged() || (size_t) promoted() == spill_.ram.size()) return 0;
    return promote_pairs(by_score_desc(heat_, copy_candidates()), keep_free + late_room());
}

uint64_t InklingModel::copy_room_wanted(uint64_t keep_free) const {
    if (!copies() || lent_ || copies_retired_ || wedged()) return 0;
    uint64_t need = keep_free + late_room();
    if (const std::vector<size_t> missing = copy_candidates(); !missing.empty()) {
        need += copy_lay_.gran;   // the last granule's rounding
        for (const size_t pair : missing) need += copy_stride(pair);
    }
    return need > room() ? need - room() : 0;
}

}  // namespace basalt::models::inkling2
