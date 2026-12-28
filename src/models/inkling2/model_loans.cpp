// src/models/inkling2/model_loans.cpp - Inkling 2's expert loans, promotion, room accounting and refill.
#include "models/inkling2/model_internal.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/device.hpp"
#include "models/inkling2/caches.hpp"
#include "models/inkling2/model.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/pooled_kv.hpp"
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
// The loan's uploads queued after one decode window: well under a window's time on the bus, so they overlap decode.
constexpr uint64_t kLoanBytesPerWindow = 192 * kMiB;
// A log line that cannot be written (out of host memory) is left out: the placement step it reports stands.
template <class F>
void quiet(F&& f) noexcept {
    try {
        f();
    } catch (...) {
    }
}
}  // namespace

uint64_t InklingModel::promote_pairs(const std::vector<size_t>& pairs, uint64_t keep_free) {
    if (copies_retired_ || wedged() || pairs.empty()) return 0;
    if (!copy_range()) {   // no address range for the copies (with virtual memory management): placement leaves its rule
        map_short_ = copy_lay_.gran != 0;
        return 0;
    }
    if (!join_placement()) return 0;
    const size_t ne = geo().n_expert;
    const uint64_t gran = copy_lay_.gran;
    uint64_t moved = 0;
    for (const size_t pair : pairs) {
        const uint64_t stride = copy_stride(pair);
        const uint64_t start = copy_lay_.end.empty() ? 0 : CopyLayout::aligned(copy_lay_.end.back());
        const uint64_t mapped = (uint64_t) copy_maps_.size() * gran, end = start + stride;
        const uint64_t grow = end > mapped ? (end - mapped + gran - 1) / gran * gran : 0;
        if (room() < keep_free + grow) break;
        bool mapped_ok = true, out_of_memory = false;
        for (uint64_t g = 0; g < grow && mapped_ok; g += gran) {
            const unsigned long long h = core::vmm::map(copies_va_ + mapped + g, gran, &out_of_memory);
            if (h) {
                copy_maps_.push_back(h);
                room_ -= (int64_t) gran;
            } else {
                mapped_ok = false;
            }
        }
        if (!mapped_ok && !out_of_memory) {   // the range may hold a mapping nothing tracks
            wedge();
            basalt::log::error("basalt inkling2", "an expert copy's page could not be mapped; restart the engine");
            return moved;
        }
        if (!mapped_ok) {   // the card had less free memory than counted: the copies stop here and the count follows the card
            map_short_ = true;
            break;
        }
        uint8_t* ptr = copies_va_ + start;
        if (basalt::core::device_copy(ptr, copy_source(pair), stride, cudaMemcpyDefault) != cudaSuccess) {
            wedge();
            basalt::log::error("basalt inkling2", "an expert copy upload failed; restart the engine");
            return moved;
        }
        if (!publish_copy(pair, ptr)) return moved;
        copy_lay_.append(stride);
        copy_slots_.push_back(pair);
        copy_[pair] = ptr;
        ++layer_copies_[pair / ne];
        moved += stride;
    }
    if (join_placement()) trim_copies();   // a step that stopped part-way leaves no granule behind
    if (map_short_) {   // the count follows the card, and copies go back until it keeps `keep_free` free again
        sync_room();
        give_back(keep_free, [&] { return room(); }, [&] { return promoted(); },
                  [&](uint64_t bytes, uint64_t& freed) { return demote(bytes, freed); });
    }
    return moved;
}

void InklingModel::note_shortage(const std::string& where) {
    if (std::exchange(map_short_, false))
        basalt::log::warn("basalt inkling2", "elastic spill: placement changed by a memory shortage at %s", where.c_str());
}

void InklingModel::log_copy_change(const char* event, int64_t before, uint64_t to_map, bool always, bool warning) const {
    const int64_t after = card_copies();
    if (before == after && !always && !wedged()) return;
    size_t free_b = 0, total_b = 0;
    const std::string free_mib = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess
        ? std::to_string(free_b / kMiB) : "unknown";
    const auto log = warning || wedged() ? basalt::log::warn : basalt::log::info;
    // which experts have a copy, paid or loaned, as one number: equal runs log equal sets
    uint64_t set = 1469598103934665603ull;
    for (size_t pair = 0; pair < copy_.size(); ++pair)
        if (copy_[pair]) set = (set ^ (pair * 2 + (loan_flag_.empty() ? 0 : loan_flag_[pair]))) * 1099511628211ull;
    log("basalt inkling2", "elastic spill: %s; expert copies %lld -> %lld%s (%lld loaned after); "
        "%s MiB free, %.2f MiB paid mapped, %.2f MiB to map; copy set %016llx",
        event, (long long) before, (long long) after, wedged() ? " (tracked; placement unconfirmed)" : "",
        (long long) loaned(), free_mib.c_str(), (double) copy_maps_.size() * copy_lay_.gran / kMiB, (double) to_map / kMiB,
        (unsigned long long) set);
}

bool InklingModel::resize_reserve(uint64_t free_bytes) {
    sync_room();   // a resize is an order to look at the card again
    const uint64_t free_b = room();
    const uint64_t want = std::max(spare_ ? spare_ : kCardSpare, free_bytes);
    if (!has_spill_) {
        if (free_b < want || wedged()) return false;
        reserve_ = free_bytes;
        return true;
    }
    const int64_t before = card_copies();
    const std::string event = "VRAM reserve " + std::to_string(free_bytes / kMiB) + " MiB";
    if (free_b < want) {
        const uint64_t needed = want - free_b;
        const uint64_t reclaimable = promoted() > 0 && !lent_ && !copies_retired_ && !wedged()
            ? (uint64_t) copy_maps_.size() * copy_lay_.gran : 0;
        if (needed > reclaimable) {
            log_copy_change((event + " refused").c_str(), before, 0, true, true);
            return false;
        }
        uint64_t freed = 0;
        if (!demote(needed, freed)) {
            log_copy_change((event + " failed").c_str(), before);
            return false;
        }
    } else if (!lent_) {
        promote(want);
        note_shortage(event);
    }
    log_copy_change(event.c_str(), before, 0, reserve_ != free_bytes);
    if (wedged()) return false;
    reserve_ = free_bytes;
    return true;
}

bool InklingModel::lend(bool low) {
    const int64_t before = card_copies();
    if (low) {
        if (loaned() > 0) return false;
        uint64_t freed = 0;
        if (!demote(~0ull, freed)) {
            log_copy_change("sleep failed", before);
            return false;
        }
        lent_ = true;
    } else {
        lent_ = false;
        sync_room();   // the driver brought the rest back: the card as it is now
        promote(held_free(kCardSpare));
        note_shortage("wake");
    }
    log_copy_change(low ? "sleep" : "wake", before);
    return !wedged();
}

const uint8_t* InklingModel::ram_blob(int l, int e) const {
    const LayerWeights& w = layers_[(size_t) l];
    if (w.n_spill == 0 || copy_[(size_t) l * geo().n_expert + e] || peer_held(l, e)) return nullptr;
    const int slot = spill_.slot[(size_t) l][(size_t) e] - (geo().n_expert - w.n_spill);
    return slot < 0 ? nullptr : w.spill_host + (uint64_t) slot * w.expert_stride;
}

uint64_t InklingModel::cpu_layers() const {
    uint64_t mask = 0;
    for (size_t l = 0; l < layers_.size(); ++l)
        if (layers_[l].n_spill > (layer_copies_.empty() ? 0 : layer_copies_[l])) mask |= 1ull << l;
    return mask;
}

bool InklingModel::stage(int l, const uint8_t* want, void* stream, bool with_peer, bool from_copies) const {
    const LayerWeights& w = layers_[(size_t) l];
    if (wedged() || loaned() > 0) return false;   // a loan lives in the staging: a read takes it back first
    if (w.n_spill == 0) return true;
    const int ne = geo().n_expert, keep = ne - w.n_spill;
    const int n = with_peer ? w.n_spill : ram_n(l);   // the RAM experts' slots come first, the second card's last
    std::vector<const void*> card((size_t) w.n_spill, nullptr);   // [RAM slot] the expert's card copy, null: none
    std::vector<uint8_t> has((size_t) w.n_spill, 0);
    if (from_copies && layer_copies_[(size_t) l] > 0)
        for (int e = 0; e < ne; ++e)
            if (const int s = spill_.slot[(size_t) l][(size_t) e]; s >= keep) {
                card[(size_t) (s - keep)] = copy_[(size_t) l * ne + e];
                has[(size_t) (s - keep)] = card[(size_t) (s - keep)] != nullptr;
            }
    const cudaStream_t st = (cudaStream_t) stream;
    for (const StageOp& op : stage_plan(n, has.data(), want ? want + keep : nullptr, keep > 0)) {
        uint8_t* dst = w.experts + (uint64_t) (keep + op.slot) * w.expert_stride;
        const cudaError_t e =
            op.kind == StageOp::Guard ? cudaMemsetAsync(dst, 0, kSlotGuard, st)
            : op.kind == StageOp::Card
                ? cudaMemcpyAsync(dst, card[(size_t) op.slot], w.expert_stride, cudaMemcpyDeviceToDevice, st)
                : cudaMemcpyAsync(dst, w.spill_host + (uint64_t) op.slot * w.expert_stride, (size_t) op.n * w.expert_stride,
                                  cudaMemcpyHostToDevice, st);
        if (e != cudaSuccess) return false;
    }
    return true;
}

bool InklingModel::demote(uint64_t bytes, uint64_t& freed) {
    freed = 0;
    if (wedged()) return false;
    if (copy_slots_.empty() || bytes == 0) return true;
    const size_t ne = geo().n_expert;
    const uint64_t mapped = copy_maps_.size(), gran = copy_lay_.gran;
    const std::vector<size_t> held = by_score_desc(heat_, copy_slots_);
    // The aligned sizes add up to the same granule count in rank order and in packed slot order.
    CopyLayout ranked;
    ranked.gran = gran;
    for (const size_t pair : held) ranked.append(copy_stride(pair));
    const size_t count = (size_t) ranked.keep_for((int64_t) held.size(), mapped, bytes);
    std::vector<uint8_t> evict(copy_.size(), 0);
    for (size_t i = count; i < held.size(); ++i) evict[held[i]] = 1;

    if (!join_placement()) return false;
    // Clear evicted entries first. Keep the survivors in slot order so each moves only left and cannot overwrite a later source.
    for (const size_t pair : copy_slots_)
        if (evict[pair] && !publish_copy(pair, nullptr)) return false;

    size_t keep = 0;
    uint64_t end = 0;
    for (const size_t pair : copy_slots_) {
        if (evict[pair]) {
            copy_[pair] = nullptr;
            --layer_copies_[pair / ne];
            continue;
        }
        const uint64_t start = CopyLayout::aligned(end), stride = copy_stride(pair);
        uint8_t* dst = copies_va_ + start;
        if (dst != copy_[pair]) {
            // Device copies cannot overlap; the original RAM blob is still available.
            const bool overlaps = dst + stride > static_cast<uint8_t*>(copy_[pair]);
            if (basalt::core::device_copy(dst, overlaps ? copy_source(pair) : copy_[pair], stride, cudaMemcpyDefault) != cudaSuccess) {
                wedge();
                basalt::log::error("basalt inkling2", "expert copy compaction failed; restart the engine");
                return false;
            }
            if (!publish_copy(pair, dst)) return false;
            copy_[pair] = dst;
        }
        end = start + stride;
        copy_slots_[keep] = pair;
        copy_lay_.at[keep] = start;
        copy_lay_.end[keep++] = end;
    }
    if (keep != copy_slots_.size()) ++epoch_;
    copy_slots_.resize(keep);
    copy_lay_.at.resize(keep);
    copy_lay_.end.resize(keep);
    if (!join_placement()) return false;
    const bool ok = trim_copies();
    freed = (mapped - (uint64_t) copy_maps_.size()) * gran;
    return ok;
}

int InklingModel::rebalance(int max_swaps) {
    if (!copies() || lent_ || wedged() || copies_retired_ || copy_slots_.empty() || max_swaps <= 0) return 0;
    const size_t ne = geo().n_expert;
    const auto plan = plan_swaps(heat_, copy_slots_, copy_candidates(),
                                 [&](size_t pair) { return copy_stride(pair); }, max_swaps);
    if (plan.empty() || !join_placement()) return 0;
    int done = 0;
    for (const CopySwap& swap : plan) {
        uint8_t* ptr = static_cast<uint8_t*>(copy_[swap.out]);
        const auto at = std::lower_bound(copy_lay_.at.begin(), copy_lay_.at.end(), (uint64_t) (ptr - copies_va_));
        if (!publish_copy(swap.out, nullptr)) break;
        if (basalt::core::device_copy(ptr, copy_source(swap.in), copy_stride(swap.in), cudaMemcpyDefault) != cudaSuccess) {
            wedge();
            basalt::log::error("basalt inkling2", "an expert copy swap failed; restart the engine");
            break;
        }
        if (!publish_copy(swap.in, ptr)) break;
        copy_slots_[(size_t) (at - copy_lay_.at.begin())] = swap.in;
        copy_[swap.out] = nullptr;
        copy_[swap.in] = ptr;
        --layer_copies_[swap.out / ne];
        ++layer_copies_[swap.in / ne];
        ++done;
    }
    if (done > 0) ++epoch_;
    join_placement();
    return done;
}

bool InklingModel::set_prompt_arena(uint8_t* base, uint64_t bytes) {
    if (!base) {
        // freed only once no upload writes it and no reader of a loaned copy can still run
        if (!drain_loan_upload() || !recall_loan(nullptr))
            basalt::log::error("basalt inkling2", "the prompt arena goes while expert copies are still loaned in it");
        if (loan_stuck_) return false;
        loan_arena_ = nullptr;
        loan_arena_bytes_ = 0;
        return true;
    }
    loan_arena_ = base;
    loan_arena_bytes_ = bytes;
    loan_due_ = loan_ready();
    return true;
}

// The shared staging's granules mapped a second time, at an address range of their own: the layers' ranges (the prompt
// path's view of the staging) stay as they are.
bool InklingModel::loan_ready() {
    if (loan_state_ != 0) return loan_state_ > 0;
    if (!copies() || sessions() != 1 || cards() != 1 || !loan_arena_ || spill_.ram.empty() || !core::vmm::supported()) return false;
    loan_state_ = -1;
    if (cudaHostAlloc((void**) &loan_addr_, spill_.ram.size() * sizeof(unsigned long long), cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        loan_addr_ = nullptr;
        return false;
    }
    cudaStream_t copy = nullptr;
    cudaEvent_t uploaded = nullptr;
    if (cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming) != cudaSuccess) {
        if (copy) cudaStreamDestroy(copy);
        cudaFreeHost(loan_addr_);
        loan_addr_ = nullptr;
        cudaGetLastError();
        return false;
    }
    loan_stream_ = copy;
    loan_event_ = uploaded;
    const uint64_t gran = core::vmm::granularity();
    if (!staging_.empty() && gran) {
        const uint64_t bytes = (uint64_t) staging_.size() * gran;
        if (uint8_t* va = core::vmm::reserve(bytes)) {
            size_t done = 0;
            while (done < staging_.size() && core::vmm::map_handle(va + done * gran, gran, staging_[done])) ++done;
            if (done == staging_.size()) {
                loan_stage_ = va;
                loan_stage_bytes_ = bytes;
            } else {
                core::vmm::unmap_only(va, done * gran);
                core::vmm::release_range(va, bytes);
            }
        }
    }
    loan_flag_.assign(copy_.size(), 0);
    loan_state_ = 1;
    return true;
}


// Queues the plan's next uploads on the copy stream, `budget` bytes of them (at least one). An upload is queued whether or
// not its expert has a paid copy by then: which ones publish is decided at publication, from the placement there.
bool InklingModel::queue_loan(uint64_t budget) {
    const cudaStream_t copy = (cudaStream_t) loan_stream_;
    uint64_t bytes = 0;
    while (loan_next_ < loan_plan_.size()) {
        const auto& [pair, ptr] = loan_plan_[loan_next_];
        const uint64_t stride = copy_stride(pair);
        if (bytes && (bytes >= budget || stride > budget - bytes)) break;
        loan_inflight_ = true;
        if (cudaMemcpyAsync(ptr, copy_source(pair), stride, cudaMemcpyDefault, copy) != cudaSuccess) {
            wedge();
            basalt::log::error("basalt inkling2", "a prompt loan upload could not be queued; restart the engine");
            return false;
        }
        ++loan_next_;
        bytes += stride;
    }
    if (bytes > 0 && cudaEventRecord((cudaEvent_t) loan_event_, copy) != cudaSuccess) {
        wedge();
        basalt::log::error("basalt inkling2", "a prompt loan completion event could not be queued; restart the engine");
        return false;
    }
    return true;
}

bool InklingModel::submit_loan(int64_t publish_at) {
    if (wedged()) return false;
    if (lent_) return true;
    if (loan_due_) {   // the plan: the highest-ranked RAM experts without a copy now, packed into the regions in rank order
        loan_due_ = false;
        if (loan_state_ != 1 || !loan_arena_) return true;
        const std::array regions{loan_arena_bytes_, loan_stage_bytes_};
        std::array<uint64_t, 2> at{};
        loan_plan_.clear();
        loan_next_ = 0;
        for (const size_t pair : by_score_desc(heat_, copy_candidates())) {
            const auto slot = next_loan_slot(copy_stride(pair), regions, at);
            if (!slot) break;
            loan_plan_.push_back({pair, (slot->region == 0 ? loan_arena_ : loan_stage_) + slot->offset});
        }
        loan_list_.reserve(loan_plan_.size());
        if (!loan_plan_.empty()) loan_publish_at_ = publish_at;
    }
    return !loan_pending() || queue_loan(kLoanBytesPerWindow);
}

bool InklingModel::publish_loan(void* stream, int64_t at) {
    if (wedged()) return false;
    if (!loan_pending()) return true;
    loan_publish_at_ = -1;
    if (!queue_loan(~0ull)) return false;
    // the whole plan becomes visible here, at a position the token stream fixes, however long its uploads took
    if (loan_inflight_ && basalt::core::window_sync::host_sync((cudaEvent_t) loan_event_) != cudaSuccess) {
        wedge();
        basalt::log::error("basalt inkling2", "a prompt loan upload failed; restart the engine");
        return false;
    }
    loan_inflight_ = false;
    const int64_t before = card_copies();
    const size_t ne = geo().n_expert;
    for (const auto& [pair, ptr] : loan_plan_) {
        if (copy_[pair]) continue;   // a paid copy came after the plan: its place stays unused
        const size_t l = pair / ne, e = pair % ne;
        auto& addr = loan_addr_[loan_list_.size()];
        addr = (unsigned long long) ptr;
        // every reader of the tables runs on the decode stream or forks from it
        if (cudaMemcpyAsync(layers_[l].blob_table + e, &addr, sizeof(addr), cudaMemcpyHostToDevice,
                            (cudaStream_t) stream) != cudaSuccess) {
            wedge();
            log_copy_change("prompt loan failed", before);
            return false;
        }
        copy_[pair] = ptr;
        loan_flag_[pair] = 1;
        loan_list_.push_back(pair);
        ++layer_copies_[l];
    }
    loan_plan_.clear();
    if (before != card_copies()) ++epoch_;
    log_copy_change(("prompt loan at " + std::to_string(at)).c_str(), before);
    return true;
}

// The copy stream is idle again, or the uploads stay on record as running: their source and destination are then never
// released (the engine ends without the CUDA teardown).
bool InklingModel::drain_loan_upload() {
    if (loan_stuck_) return false;
    if (!loan_inflight_) return true;
    if (cudaStreamSynchronize((cudaStream_t) loan_stream_) == cudaSuccess) {
        loan_inflight_ = false;
        return true;
    }
    loan_stuck_ = true;
    core::gpu_left_running().store(true);
    wedge();
    basalt::log::error("basalt inkling2", "a prompt loan upload could not be drained; restart the engine");
    return false;
}

bool InklingModel::recall_loan(void* stream, const std::string& event) {
    if (wedged()) {   // nothing confirms a reader of a published loan finished: its memory is kept
        if (loaned() > 0 || loan_inflight_) loan_stuck_ = true;
        return false;
    }
    if (!drain_loan_upload()) return false;
    loan_plan_.clear();
    loan_next_ = 0;
    loan_publish_at_ = -1;
    loan_due_ = true;
    if (loaned() == 0) return true;
    const int64_t before = card_copies();
    const int ne = geo().n_expert;
    cudaStream_t st = (cudaStream_t) stream;
    if (!join_placement()) {   // a reader of the loaned copies may still run
        loan_stuck_ = true;
        return false;
    }
    // the entries go back to 0 (the CPU computes them again) before any loaned byte can be overwritten
    size_t queued = 0;
    for (auto it = loan_list_.rbegin(); it != loan_list_.rend(); ++it, ++queued) {
        const size_t i = *it;
        if (cudaMemsetAsync(layers_[i / (size_t) ne].blob_table + i % (size_t) ne, 0, 8, st) != cudaSuccess) {
            cudaGetLastError();
            break;
        }
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {   // the cleared entries are not confirmed: a reader may still run
        loan_stuck_ = true;
        wedge();
        basalt::log::error("basalt inkling2", "the prompt loan's copies could not be recalled");
        log_copy_change((event + " failed").c_str(), before);
        return false;
    }
    for (size_t k = 0; k < queued; ++k) {
        const size_t i = loan_list_.back();
        loan_list_.pop_back();
        copy_[i] = nullptr;
        loan_flag_[i] = 0;
        --layer_copies_[i / (size_t) ne];
    }
    if (queued > 0) ++epoch_;
    if (loaned() > 0) {
        wedge();
        basalt::log::error("basalt inkling2", "%lld prompt loan copies could not be recalled", (long long) loaned());
        log_copy_change((event + " failed").c_str(), before);
        return false;
    }
    log_copy_change(event.c_str(), before);
    return true;
}

Take InklingModel::take_room(uint64_t bytes) {
    wide_out_.clear();
    if (!copies() || lent_ || wedged() || loaned() > 0) return Take::Refused;
    const uint64_t paid = (uint64_t) copy_maps_.size() * copy_lay_.gran;
    if (paid < bytes) return Take::Refused;
    // the bookkeeping first, in rank order (the order the copies come back in): nothing allocates once a copy moves
    const std::vector<size_t> held = by_score_desc(heat_, copy_slots_);
    std::vector<uint8_t> kept(copy_.size(), 0);
    wide_out_.reserve(held.size());
    const int64_t before = card_copies();
    const uint64_t room0 = room();
    uint64_t freed = 0;
    if (!demote(bytes, freed)) return Take::Failed;
    left_out(held, copy_slots_, kept, wide_out_);
    quiet([&] { log_copy_change("prompt wide chunk", before, bytes); });
    if (room() < room0 + bytes)   // short of the count: the copies come back as they were
        return give_room(0) ? Take::Refused : Take::Failed;
    room_ -= (int64_t) bytes;
    return Take::Taken;
}

bool InklingModel::give_room(uint64_t bytes) noexcept {
    room_ += (int64_t) bytes;
    if (wedged()) return false;
    if (wide_out_.empty()) return true;
    const int64_t before = card_copies();
    bool back = false;
    try {   // the copies' vectors keep the capacity the copies had, so their return allocates nothing
        promote_pairs(wide_out_, 0);
        back = restored(wide_out_, [&](size_t pair) { return copy_[pair] != nullptr; }, !wedged());
    } catch (...) {
        back = false;
    }
    wide_out_.clear();
    quiet([&] {
        note_shortage("prompt wide chunk back");
        log_copy_change("prompt wide chunk back", before, 0, false, !back);
    });
    return back;
}

// [vision] ENC runs between requests and windows: once every stream is idle, nothing reads the experts until refill.
bool InklingModel::lend_room(uint64_t bytes, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!join_placement()) {
        err = "the card failed before the image encoder";
        return false;
    }
    // the region beside the card's spare and the reserve the card holds now (a reserve it could not meet stays unmet)
    // (the copies go by the counted room, then by the card's own free memory, which can be below the count; the layers
    // below by the card's: those come back byte for byte)
    const uint64_t room0 = room();
    if (lend_keep_ == 0) lend_keep_ = std::max<uint64_t>(room0, 1);
    const uint64_t clamp = image_lend_clamp(spare_ != 0, elastic_keep());
    const uint64_t want = bytes + image_lend_keep(held_free(clamp), room0, clamp);
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    if (has_spill_ && (room0 < want || free_b < want) && promoted() > 0) {
        const int64_t before = promoted();
        const int64_t before_total = card_copies();
        const auto drop = [&](uint64_t need, uint64_t& freed) {
            const bool gone = demote(need, freed);
            basalt::core::gpu_mem_info(&free_b, &total_b);
            return gone;
        };
        uint64_t freed = 0;
        const bool ok = (room0 >= want || drop(want - room0, freed)) &&
                        give_back(want, [&] { return (uint64_t) free_b; }, [&] { return promoted(); }, drop);
        lend_copies_ += before - promoted();
        log_copy_change("image encoder lend", before_total, bytes);
        if (!ok) {
            refill();
            err = "the expert copies could not go back to RAM for the image encoder";
            return false;
        }
    }
    for (size_t i = ranges_.size(); i-- > 0 && free_b < want;) {
        Range& r = ranges_[i];
        if (!r.handle) continue;
        std::unique_ptr<uint8_t[]> keep(new (std::nothrow) uint8_t[r.own]);
        if (!keep || basalt::core::device_copy(keep.get(), r.va, r.own, cudaMemcpyDeviceToHost) != cudaSuccess) {
            err = "no RAM for the experts the image encoder borrows from";
            break;
        }
        if (!core::vmm::unmap(r.va, r.own, r.handle)) {
            err = "cannot lend expert memory to the image encoder";
            break;
        }
        r.handle = 0;
        lent_ranges_.push_back({i, std::move(keep)});
        basalt::core::gpu_mem_info(&free_b, &total_b);
    }
    lend_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (free_b >= want) return true;
    refill();
    if (err.empty())
        err = "no device memory for the image encoder (" + std::to_string((unsigned long long) (bytes >> 20)) +
              " MiB) even with the experts' memory lent";
    return false;
}

void InklingModel::refill() {
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t back = 0;
    for (auto it = lent_ranges_.rbegin(); it != lent_ranges_.rend(); ++it) {
        Range& r = ranges_[it->range];
        if (!(r.handle = core::vmm::map(r.va, r.own)) ||
            basalt::core::device_copy(r.va, it->bytes.get(), r.own, cudaMemcpyHostToDevice) != cudaSuccess) {
            // nothing may run on these experts now: the card is out of memory it just had
            basalt::log::error("basalt inkling2", "the experts lent to the image encoder cannot come back to the card");
            std::abort();
        }
        back += r.own;
    }
    const size_t layers = lent_ranges_.size();
    lent_ranges_.clear();
    const int64_t before = copies() ? promoted() : 0;
    if (copies() && !lent_) {
        const int64_t before_total = card_copies();
        // back to the room the card had before the lend (a grow may have left less than the start spare), never below
        // the reserve a VRAM request holds; subtract late_room() because promote() adds it
        uint64_t keep = held_free(elastic_keep());
        if (lend_keep_) {
            const uint64_t late = late_room();
            const uint64_t prior = lend_keep_ > late ? lend_keep_ - late : 0;
            keep = std::max(prior, reserve_);
        }
        promote(keep);
        note_shortage("image encoder refill");
        log_copy_change("image encoder refill", before_total);
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (layers > 0 || lend_copies_ > 0)
        basalt::log::info("basalt inkling2", "image encoder: borrowed %lld expert copies and %zu layers' experts (%.2f GiB) in %.0f ms, "
                          "back in %.0f ms (%lld copies)",
                          (long long) lend_copies_, layers, (double) back / (double) kGiB, lend_ms_, ms, (long long) (promoted() - before));
    lend_ms_ = 0;
    lend_copies_ = 0;
    lend_keep_ = 0;
}

}  // namespace basalt::models::inkling2
