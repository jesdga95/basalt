// Checkpoint, restore and copy the cells of a Mistral 5 conversation.
#include "models/mistral5/session_internal.hpp"
#include "models/mistral5/tp_worker.hpp"

#include "basalt/core/cell_copy.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_kv_stream.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie
}

int64_t Session::reusable_prefix(int64_t positions, const core::ConversationKvReuse& reuse) const {
    // A plan for positions the live range no longer holds (trimmed, partially restored, unbacked) would be
    // admitted by cells_capture_bytes() and then refused by save_reusing_cells(); refuse it here instead, so
    // admission falls back to a fresh capture.
    if (stale_ || positions <= 0 || positions > m_.context() || positions > cells_valid_ || positions > backed_ ||
        (positions > 0 && !pk_.usable()) || restored_tokens_ <= 0 ||
        reuse.unchanged_tokens <= 0 || reuse.unchanged_tokens > reuse.captured_tokens ||
        reuse.captured_tokens > m_.context() || !reuse.stages.empty() || reuse.kv.empty() ||
        restored_image_ != reinterpret_cast<uintptr_t>(reuse.kv.data()))
        return 0;
    const size_t n_kv = kv_layers_.size();
    const size_t want_n = n_kv > 0 ? n_kv + (idx_cells_ ? 1 : 0) : 1;
    if (reuse.kv.size() != want_n) return 0;
    // Keep a 16-token overlap before the old tail (covers the MTP row rewritten at pos - 1).
    const int64_t copy_from = std::min({positions, restored_tokens_, reuse.captured_tokens, reuse.unchanged_tokens}) - 16;
    if (copy_from <= 0) return 0;
    auto ok_one = [&](size_t idx, int64_t stride) {
        const core::ConversationKv& k = reuse.kv[idx];
        return stride > 0 && k.format == kCellFormat && k.page_size == 1 && k.cells == reuse.captured_tokens &&
               k.heads == 0 && k.head_dim == stride &&
               k.k.size() == (size_t) reuse.captured_tokens * (size_t) stride &&
               k.v.empty() && k.k_scale.empty() && k.v_scale.empty() && k.pooled.empty();
    };
    if (n_kv > 0) {
        for (size_t i = 0; i < n_kv; ++i)
            if (!ok_one(i, kv_layer_cs_[i])) return 0;
        if (idx_cells_ && !ok_one(n_kv, idx_cs_)) return 0;
    } else if (!ok_one(0, cs_)) {
        return 0;
    }
    return copy_from;
}

size_t Session::cells_capture_bytes(int64_t positions, const core::ConversationKvReuse* reuse) const {
    if (positions < 0) return 0;
    const size_t n_kv = kv_layers_.size();
    const size_t want_n = n_kv > 0 ? n_kv + (idx_cells_ ? 1 : 0) : 1;
    auto stride_of = [&](size_t i) -> int64_t {
        if (n_kv > 0) return i < n_kv ? kv_layer_cs_[i] : idx_cs_;
        return cs_;
    };
    if (!reuse) {
        const core::ConversationBuffer empty;
        size_t fresh = want_n * sizeof(core::ConversationKv);
        for (size_t i = 0; i < want_n; ++i) {
            const size_t b = empty.allocation_peak((size_t) positions * (size_t) stride_of(i), false);
            if (b == SIZE_MAX || b > SIZE_MAX - fresh) return SIZE_MAX;
            fresh += b;
        }
        return fresh;
    }
    if (!reusable_prefix(positions, *reuse)) return SIZE_MAX;
    size_t peak = reuse->bytes();
    for (size_t i = 0; i < reuse->kv.size(); ++i) {
        const size_t new_bytes = (size_t) positions * (size_t) stride_of(i);
        const core::ConversationBuffer& b = reuse->kv[i].k;
        const size_t now = b.bytes(), next = b.allocation_peak(new_bytes, true);
        if (next == SIZE_MAX || next < now || next - now > SIZE_MAX - peak) return SIZE_MAX;
        peak += next - now;
    }
    return peak;
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

std::vector<size_t> Session::park_prefault_sizes(int64_t positions) const {
    // The prompt may not have backed these positions yet. Match save_park_cells()'s buffer layout.
    std::vector<size_t> sizes;
    if (positions > 0 && positions <= m_.context()) {
        if (!kv_layers_.empty()) {
            for (int64_t stride : kv_layer_cs_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) stride);
            if (idx_cells_)
                core::ConversationBuffer::append_prefault_sizes(sizes, (size_t) positions * (size_t) idx_cs_);
        } else {
            core::ConversationBuffer::append_prefault_sizes(sizes, cells_bytes(positions));
        }
    }
    return sizes;
}

namespace {
// fn(i) for every layer on up to `workers` threads, the caller's among them; fn must not throw.
template <class Fn> bool each_layer(size_t n, size_t workers, const Fn& fn) {
    std::atomic<size_t> next{0};
    std::atomic<bool> ok{true};
    const auto loop = [&] {
        for (size_t i; (i = next.fetch_add(1)) < n;)
            if (!fn(i)) ok = false;
    };
    std::vector<std::thread> pool;
    try {
        for (size_t t = 1; t < std::min(n, workers); ++t) pool.emplace_back(loop);
    } catch (const std::exception&) {   // fewer threads: the caller's takes the rest
    }
    loop();
    for (std::thread& t : pool) t.join();
    return ok;
}

// Host-VMM rows copy on a few threads from 8192 positions; shorter rows and device copies stay on cudaMemcpy on the caller's thread.
size_t copy_workers(bool host, int64_t positions) {
    return host && positions >= 8192 ? std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 8) : 1;
}
}  // namespace

model::Result Session::save_cells_from(std::vector<core::ConversationKv>& kv, int64_t positions, int64_t copy_from,
                                       core::ConversationSegmentPool* pool, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    // backed_ can exceed cells_valid_ after kv_back() or a partial restore.
    if (positions < 0 || positions > cells_valid_ || positions > backed_)
        return {model::Status::Error, "mistral5: positions that were never run"};
    if (positions > 0 && !pk_.usable()) return {model::Status::Error, "mistral5: the cell range is not backed"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    const bool reusing = copy_from > 0;
    const size_t n_kv = kv_layers_.size();
    if (!reusing) {
        kv.clear();
        kv.reserve(n_kv > 0 ? n_kv + (idx_cells_ ? 1 : 0) : 1);
    }
    size_t kept_total = 0;
    const auto prepare = [&](size_t idx, int64_t stride) {   // on this thread: the segment pool is not thread-safe
        core::ConversationKv& k = reusing ? kv[idx] : kv.emplace_back();
        if (!reusing) {
            k.format = kCellFormat;
            k.page_size = 1;
            k.head_dim = stride;
        }
        k.cells = positions;
        k.k.resize_for_overwrite((size_t) positions * (size_t) stride, reusing ? nullptr : pool, reusing);
        if (reusing) kept_total += (size_t) copy_from * (size_t) stride;
    };
    const auto copy_layer = [&](size_t idx, const uint8_t* ptr, int64_t stride, bool host) {
        const size_t offset = (size_t) copy_from * (size_t) stride;
        return kv[idx].k.visit(offset, kv[idx].k.size() - offset, [&](uint8_t* p, size_t n, size_t at) {
            if (host) return std::memcpy(p, ptr + at, n) != nullptr;
            core::map_copy_target(p, n);
            return core::device_copy(p, ptr + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    for (size_t i = 0; i < n_kv; ++i) prepare(i, kv_layer_cs_[i]);
    // KV layers are registered in pk_ first, in order (see session.cpp).
    const size_t workers = copy_workers(pk_.host_vmm(n_kv), positions - copy_from);
    if (!each_layer(n_kv, workers, [&](size_t i) { return copy_layer(i, kv_layers_[i], kv_layer_cs_[i], workers > 1); }))
        return {model::Status::Error, reusing ? "mistral5: reading the cells delta failed" : "mistral5: reading the cells failed"};
    if (n_kv > 0 && !idx_cells_) {
        if (reused_bytes) *reused_bytes = kept_total;
        return {};
    }
    const int64_t tail_cs = n_kv > 0 ? idx_cs_ : cs_;
    prepare(n_kv, tail_cs);
    if (!copy_layer(n_kv, n_kv > 0 ? idx_cells_ : cells_, tail_cs, false))
        return {model::Status::Error,
                std::string("mistral5: reading the ") + (n_kv > 0 ? "indexer cells" : "cells") + (reusing ? " delta failed" : " failed")};
    if (reused_bytes) *reused_bytes = kept_total;
    return {};
}

model::Result Session::save_park_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                       core::ConversationSegmentPool* pool) {
    return save_cells_from(kv, positions, 0, pool, nullptr);
}

model::Result Session::save_reusing_cells(std::vector<core::ConversationKv>& kv, int64_t positions,
                                          core::ConversationKvReuse& reuse, size_t* reused_bytes) {
    if (reused_bytes) *reused_bytes = 0;
    if (stale_) return {model::Status::Error, "mistral5: the conversation has no state to save"};
    if (positions < 0 || positions > backed_ || positions > cells_valid_)
        return {model::Status::Error, "mistral5: positions that were never run"};
    // Refuse before clearing the restored identity: save_cells_from re-checks usability, but only after
    // keep_restored(0) below would have dropped the reuse opportunity on a failed save.
    if (positions > 0 && !pk_.usable()) return {model::Status::Error, "mistral5: the cell range is not backed"};
    const int64_t copy_from = reusable_prefix(positions, reuse);
    keep_restored(0);
    if (!copy_from) {
        if (&kv != &reuse.kv) reuse = {};
        else {
            reuse.captured_tokens = 0;
            reuse.unchanged_tokens = 0;
            reuse.stages.clear();
        }
        return save_cells_from(kv, positions, 0, nullptr, nullptr);
    }
    reuse.unchanged_tokens = copy_from;
    if (&kv != &reuse.kv) kv = std::move(reuse.kv);
    return save_cells_from(kv, positions, copy_from, nullptr, reused_bytes);
}

// Both image and streamed restores replace the cells behind the same host-VMM attention cache.
model::Result Session::begin_cell_restore(int64_t positions) {
    if (model::Result p = privatized(0, std::max<int64_t>(positions, 1)); !p.ok()) return p;
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    // ensured() may return early when positions <= backed_ without re-checking usability: a failed trim can
    // leave the ranges unmapped while backed_ still claims them. Refuse before invalidating anything.
    if (!pk_.usable() || positions > backed_) return {model::Status::Error, "mistral5: the cell range is not backed"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (m_.tp2()) {
        bool ok1 = false;
        m_.tp_worker().run([&] { ok1 = cudaStreamSynchronize(r1_.stream) == cudaSuccess; });
        if (!ok1) return {model::Status::Error, "mistral5: the second card's stream failed"};
    }
    cells_valid_ = 0;
    keep_restored(0);
    if (!kv_layers_.empty() && !clear_tail_tags()) {
        stale_ = true;
        return {model::Status::Error, "mistral5: clearing the host-VMM KV VRAM cache tags failed"};
    }
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    const size_t want_n = !kv_layers_.empty() ? kv_layers_.size() + (idx_cells_ ? 1 : 0) : 1;
    if (kv.size() != want_n) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    // The exact serializer shape: one entry per layer (the indexer's its own), no sub-parts, no pooled rows,
    // no draft provenance - a file that differs in any of these is another model's or another layout's, and
    // is refused before a byte is written.
    auto check_one = [&](size_t idx, int64_t stride) {
        return kv[idx].format == kCellFormat && kv[idx].cells == positions && kv[idx].head_dim == stride &&
               kv[idx].page_size == 1 && kv[idx].heads == 0 && kv[idx].pooled_rows == 0 && kv[idx].idx_dim == 0 &&
               kv[idx].held_from == -1 && kv[idx].k.size() == (size_t) positions * (size_t) stride &&
               kv[idx].v.size() == 0 && kv[idx].k_scale.size() == 0 && kv[idx].v_scale.size() == 0 &&
               kv[idx].pooled.size() == 0;
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (!check_one(i, kv_layer_cs_[i])) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
        if (idx_cells_ && !check_one(kv_layers_.size(), idx_cs_))
            return {model::Status::Error, "mistral5: a parked conversation has other indexer cells"};
    } else if (!check_one(0, cs_)) {
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    }
    if (model::Result r = begin_cell_restore(positions); !r.ok()) return r;
    const size_t workers = copy_workers(pk_.host_vmm(kv_layers_.size()), positions);
    auto load = [&](size_t idx, uint8_t* ptr, int64_t stride, bool host_rows) {
        return kv[idx].k.visit(0, (size_t) positions * (size_t) stride, [&](const uint8_t* p, size_t n, size_t at) {
            if (host_rows) return std::memcpy(ptr + at, p, n) != nullptr;
            if (core::device_copy(ptr + at, p, n, cudaMemcpyHostToDevice) != cudaSuccess) return false;
            if (!m_.tp2() || ptr != cells_) return true;
            bool ok1 = false;
            m_.tp_worker().run([&] { ok1 = core::device_copy(r1_.cells + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess; });
            return ok1;
        });
    };
    if (!kv_layers_.empty()) {
        if (!each_layer(kv_layers_.size(), workers,
                        [&](size_t i) { return load(i, kv_layers_[i], kv_layer_cs_[i], workers > 1); })) {
            stale_ = true;
            return {model::Status::Error, "mistral5: writing the cells back failed"};
        }
        if (idx_cells_ && !load(kv_layers_.size(), idx_cells_, idx_cs_, false)) {
            stale_ = true;
            return {model::Status::Error, "mistral5: writing the indexer cells back failed"};
        }
        cells_valid_ = positions;
        restored_image_ = reinterpret_cast<uintptr_t>(kv.data());
        restored_tokens_ = positions;
        return {};
    }
    if (!load(0, cells_, cs_, false)) return {model::Status::Error, "mistral5: writing the cells back failed"};
    cells_valid_ = positions;
    restored_image_ = reinterpret_cast<uintptr_t>(kv.data());
    restored_tokens_ = positions;
    return {};
}

// Read where they lie: the parked conversation's cell ranges, one buffer at a time, from the session's own
// memory. The same fields save_park_cells stamps, entry for entry, so the disk image is identical whichever
// route wrote it; the ranges belong to this session alone, so no other window's write makes them `shared`.
model::Result Session::cells_source(std::vector<core::ConversationKvSource>& kv, int64_t positions) {
    if (!streams_cells()) return {model::Status::NotImplemented, "mistral5: a tensor pair's cells are copied"};
    if (stale_ || positions < 0 || positions > cells_valid_ || positions > backed_ || !pk_.usable())
        return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    const int dev = m_.device();
    auto source_one = [&](uint8_t* ptr, int64_t stride) {
        core::ConversationKvSource s;
        s.format = kCellFormat;
        s.page_size = 1;
        s.cells = positions;
        s.head_dim = stride;
        s.parts[0].size = (uint64_t) positions * (uint64_t) stride;
        s.parts[0].read = [ptr, dev](uint64_t off, uint8_t* dst, uint64_t n) {
            // dst is the store's fresh write stage: map its pages before the first device write, as
            // save_park_cells does for its own destinations (integrated GPUs fault them in one by one).
            core::map_copy_target(dst, (size_t) n);
            int previous = 0;
            if (cudaGetDevice(&previous) != cudaSuccess) return false;
            if (cudaSetDevice(dev) != cudaSuccess) return false;
            const bool ok = core::device_copy(dst, ptr + off, n, cudaMemcpyDeviceToHost) == cudaSuccess;
            const bool restored = cudaSetDevice(previous) == cudaSuccess;
            // The store's caller thread is entitled to find the device it left, even after a failed copy.
            return ok && restored;
        };
        kv.push_back(std::move(s));
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            source_one(kv_layers_[i], kv_layer_cs_[i]);
        if (idx_cells_) source_one(idx_cells_, idx_cs_);
    } else {
        source_one(cells_, cs_);
    }
    return {};
}

// Cells from a disk read that left them in its files: grow the destination exactly as the whole-image restore
// does, invalidate before the first write, and let the shared driver hold the sink contract (validated sizes,
// checked device, landing guard, completion barrier) before validity is published.
model::Result Session::restore_cells_read(const std::vector<core::ConversationKv>& shapes, core::ConversationKvRead& kv,
                                          int64_t positions) {
    if (!streams_cells()) return {model::Status::NotImplemented, "mistral5: a tensor pair's cells are copied"};
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    const size_t want_n = !kv_layers_.empty() ? kv_layers_.size() + (idx_cells_ ? 1 : 0) : 1;
    // The store's shapes: the description restore_cells checks, with empty buffers - payload sizes come from `kv`.
    if (shapes.size() != want_n) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    auto shape_ok = [&](const core::ConversationKv& sh, int64_t stride) {
        return sh.format == kCellFormat && sh.cells == positions && sh.head_dim == stride && sh.page_size == 1 &&
               sh.heads == 0 && sh.pooled_rows == 0 && sh.idx_dim == 0 && sh.held_from == -1 && sh.k.size() == 0 &&
               sh.v.size() == 0 && sh.k_scale.size() == 0 && sh.v_scale.size() == 0 && sh.pooled.size() == 0;
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            if (!shape_ok(shapes[i], kv_layer_cs_[i])) return {model::Status::Error, "mistral5: a parked conversation has other cells"};
        if (idx_cells_ && !shape_ok(shapes[kv_layers_.size()], idx_cs_))
            return {model::Status::Error, "mistral5: a parked conversation has other indexer cells"};
    } else if (!shape_ok(shapes[0], cs_)) {
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    }
    if (model::Result r = begin_cell_restore(positions); !r.ok()) return r;
    std::vector<core::ConversationKvLayer> layers(want_n);
    auto dest_one = [&](core::ConversationKvLayer& l, uint8_t* ptr, int64_t stride) {
        l.parts[0] = {ptr, (uint64_t) positions * (uint64_t) stride, 0, 0, (int) m_.device()};
    };
    if (!kv_layers_.empty()) {
        for (size_t i = 0; i < kv_layers_.size(); ++i)
            dest_one(layers[i], kv_layers_[i], kv_layer_cs_[i]);
        if (idx_cells_) dest_one(layers[kv_layers_.size()], idx_cells_, idx_cs_);
    } else {
        dest_one(layers[0], cells_, cs_);
    }
    std::string e;
    if (!core::conversation_kv_stream_restore(kv, layers, e)) {
        if (!kv_layers_.empty()) stale_ = true;
        return {model::Status::Error, "mistral5: " + e};
    }
    cells_valid_ = positions;
    return {};
}

bool Session::can_copy_cells_from(const model::ModelSession& from, int64_t positions) const {
    if (m_.tp2() || !kv_layers_.empty()) return false;
    const auto* src = dynamic_cast<const Session*>(&from);
    if (!src || src == this || &src->m_ != &m_ || !src->kv_layers_.empty() ||
        positions < 0 || positions > m_.context() ||
        src->stale_ || positions > src->cells_valid_ || positions > src->backed_ ||
        cs_ == 0 || cs_ != src->cs_ || !cells_ || !src->cells_ || !pk_.usable() || !src->pk_.usable())
        return false;
    return true;
}

model::Result Session::copy_cells_from(model::ModelSession& from, int64_t positions) {
    if (!can_copy_cells_from(from, positions))
        return {model::Status::NotImplemented, "mistral5: incompatible positional caches"};
    auto& src = static_cast<Session&>(from);
    const core::OnDevice on(m_.device());
    std::string err;
    core::CellCopyPlan plan;
    plan.add_stream(m_.device(), stream_);
    plan.add_stream(m_.device(), side_);
    plan.add_stream(m_.device(), src.stream_);
    plan.add_stream(m_.device(), src.side_);
    const size_t total_bytes = (size_t) positions * (size_t) cs_;
    if (positions > 0) plan.contiguous(cells_, src.cells_, total_bytes, m_.device(), stream_, src.stream_);
    if (!plan.valid(err) || !plan.drain(err)) {
        cells_valid_ = 0;
        keep_restored(0);
        return {model::Status::Error, "mistral5: " + err};
    }
    (void) m_.claim_idle_kv(this);
    const int64_t old_backed = backed_;
    const int64_t share_pos = core::pooled_kv_share_positions(
        positions, m_.mtp() != nullptr, src.win_pos_, src.win_rows_, src.mtp_next_);
    const auto share_error = [&]() -> model::Result {
        if (!src.pk_.usable()) {
            src.backed_ = std::min(src.backed_, src.pk_.backed());
            src.cells_valid_ = std::min(src.cells_valid_, src.backed_);
            src.stale_ = true;
        }
        stale_ = true;
        return {model::Status::Error, "mistral5: " + err};
    };
    // A live destination keeps its old pages until the new conversation's tail fits. The staged extension
    // contains aliases only. Dropping it on refusal leaves both conversations' original data in place.
    const bool staged = old_backed > 0;
    const uint64_t prefix = pk_.share_prefix_from(src.pk_, share_pos, m_.kv_pool(), err, staged);
    if (!err.empty()) return share_error();
    const int64_t need = std::max<int64_t>(positions, 1);
    if (staged) {
        bool refused = false;
        if (!privatize(prefix ? share_pos : 0, need, refused, err, true, true)) {
            pk_.trim(old_backed, m_.kv_pool());
            if (!pk_.usable()) return share_error();
            return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
        }
    }
    if (model::Result r = ensured(need); !r.ok()) {
        pk_.trim(old_backed, m_.kv_pool());
        if (!pk_.usable()) return {model::Status::Error, "mistral5: failed to drop staged KV pages"};
        return r;
    }
    if (staged && prefix) {
        (void) pk_.share_prefix_from(src.pk_, share_pos, m_.kv_pool(), err);
        if (!err.empty()) return share_error();
    }
    cells_valid_ = 0;
    keep_restored(0);
    uint64_t ptr_off = 0;
    const uint64_t shared = pk_.shared_prefix_for_ptr(src.pk_, cells_, src.cells_, ptr_off);
    const size_t skip = (size_t) std::min<uint64_t>(shared > ptr_off ? shared - ptr_off : 0, total_bytes);
    if (skip < total_bytes) {
        core::CellCopyPlan tail_plan;
        tail_plan.add_stream(m_.device(), stream_);
        tail_plan.add_stream(m_.device(), src.stream_);
        tail_plan.contiguous(cells_ + skip, src.cells_ + skip, total_bytes - skip, m_.device(), stream_, src.stream_);
        if (!tail_plan.copy(err)) {
            stale_ = true;
            return {model::Status::Error, "mistral5: " + err};
        }
    }
    cells_valid_ = positions;
    ds_.pending = 0;
    return {};
}

}  // namespace basalt::models::mistral5
