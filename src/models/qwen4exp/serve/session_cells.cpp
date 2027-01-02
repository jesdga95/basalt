#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/series.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "slot_read.hpp"
#include "split_words.hpp"
#include "../load/window_rows.hpp"
#include <utility>
#include <vector>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// ---- the cells and the running state

Result Session::kv_back(int64_t positions) { return e_.slot_kv_back(b_, positions, true); }

void Session::kv_trim(int64_t positions) {
    if (positions == 0) {
        clear_drawn();
        if (e_.solo_b_ == b_ || (b_ == 0 && e_.solo_b_ < 0)) e_.clear_solo_proposal();
    }
    e_.slot_kv_trim(b_, positions);
}

std::string Session::kv_pool_line() const { return e_.kv_line(b_); }

int Session::kv_fits_after(int64_t positions, const ModelSession& freed) {
    const auto* other = dynamic_cast<const Session*>(&freed);
    if (!other || &other->e_ != &e_) return -1;
    return e_.slot_kv_fits_after(b_, positions, other->b_);
}

std::vector<Session::CardKv> Session::kv_by_card() const { return e_.slot_kv_by_card(b_); }

std::vector<Session::CardKv> Session::kv_unmapped_by_card() const { return e_.kv_unmapped_by_card(); }

uint64_t Session::kv_room_wanted(int64_t positions) { return e_.slot_room_wanted(b_, positions); }

uint64_t Session::prompt_room_wanted(int64_t tokens) { return e_.read_room_wanted(tokens); }

void Session::kv_room_take() { e_.room_take(); }

int64_t Session::kv_ceiling() { return e_.kv_ceiling(); }
std::string Session::take_vram_line() { return std::exchange(e_.vram_line_, std::string()); }

size_t Session::running_bytes() const { return e_.running_bytes(b_); }

// A checkpoint is each card's GDN rows, then its layers' indexer tails, and the PLE's history between them on the main card:
// over another cut the same number of bytes is another order. One card has words too: a file without any may be a split's
// from before there were any.
bool Session::disk_identity_extra(std::string& out) const {
    std::vector<int64_t> first;
    for (const auto& stage : e_.stages) first.push_back(stage->lb);
    out = split_words(first);
    return true;
}

Result Session::running_state(int64_t pos, bool save, basalt::core::RunningState& s) {
    if (!save) clear_drawn();
    std::string err;
    if (!e_.slot_running_state(b_, pos, save, s, err)) return {Status::Error, err};
    return {};
}

Result Session::running_restored(int64_t pos, const uint8_t* head) {
    clear_drawn();
    if (const Result rr = e_.slot_running_restored(b_, pos, head); !rr.ok()) return rr;
    bind_gen();
    return {};
}

Result Session::running_restore_begin(int64_t) {
    std::string err;
    if (!e_.slot_restore_begin(b_, err)) return {Status::Error, err};
    return {};
}

size_t Session::cells_bytes(int64_t positions) const { return e_.slot_cells_bytes(b_, positions); }

size_t Session::cells_capture_bytes(int64_t positions, const basalt::core::ConversationKvReuse* reuse) const {
    size_t bytes = cells_bytes(positions);
    if (!reuse) return bytes;
    size_t i = 0;
    for (size_t k = 0; k <= e_.stages.size(); ++k) {
        const auto& u = e_.stage_state(k, b_);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i) {
            if (i >= reuse->kv.size()) return SIZE_MAX;
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            size_t peak = 0;
            std::string err;
            if (!basalt::core::conversation_kv_capture_bytes(reuse->kv[i], st, e_.g, positions, true, peak, err, reuse->unchanged_tokens > 0))
                return SIZE_MAX;
            const size_t fresh = basalt::core::conversation_kv_bytes(st, e_.g, positions, true);
            const size_t extra = peak > fresh ? peak - fresh : 0;
            if (extra > SIZE_MAX - bytes) return SIZE_MAX;
            bytes += extra;
        }
    }
    if (e_.tp.active) {
        const auto& u = e_.tp_slot_state(b_);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i) {
            if (i >= reuse->kv.size()) return SIZE_MAX;
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            size_t peak = 0;
            std::string err;
            if (!basalt::core::conversation_kv_capture_bytes(reuse->kv[i], st, e_.g, positions, true, peak, err, reuse->unchanged_tokens > 0))
                return SIZE_MAX;
            const size_t fresh = basalt::core::conversation_kv_bytes(st, e_.g, positions, true);
            const size_t extra = peak > fresh ? peak - fresh : 0;
            if (extra > SIZE_MAX - bytes) return SIZE_MAX;
            bytes += extra;
        }
    }
    return bytes;
}

Result Session::save_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions) {
    return save_park_cells(kv, positions, nullptr);
}

size_t Session::park_cells_bytes(int64_t positions, size_t& full_segments) const {
    full_segments = 0;
    return e_.slot_cells_bytes(b_, positions, &full_segments);
}

std::vector<size_t> Session::park_prefault_sizes(int64_t positions) const {
    std::vector<size_t> sizes;
    (void) e_.slot_cells_bytes(b_, positions, nullptr, &sizes);
    return sizes;
}

Result Session::save_park_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                  basalt::core::ConversationSegmentPool* pool) {
    std::string err;
    if (!e_.slot_save_cells(b_, kv, positions, err, pool)) return {Status::Error, err};
    return {};
}

Result Session::save_reusing_cells(std::vector<basalt::core::ConversationKv>& kv, int64_t positions,
                                     basalt::core::ConversationKvReuse& reuse, size_t* reused_bytes) {
    std::string err;
    if (!e_.slot_save_cells(b_, kv, positions, err, nullptr, &reuse, reused_bytes)) return {Status::Error, err};
    return {};
}

Result Session::restore_cells(const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) {
    clear_drawn();
    return e_.slot_restore_cells(b_, kv, positions);
}

bool Session::copies_cells() const {
    return e_.o.kv_disk.empty() && e_.o.batch > 1 && (!e_.draft_cells() || e_.batch_spec);
}

bool Session::can_copy_cells_from(const basalt::model::ModelSession& from, int64_t positions) const {
    const auto* f = dynamic_cast<const Session*>(&from);
    return f != nullptr && &f->e_ == &e_ && f->b_ != b_ && copies_cells() &&
           (!e_.draft_cells() || e_.mtp.can_copy_store(f->b_, positions));
}

Result Session::copy_cells_from(basalt::model::ModelSession& from, int64_t positions) {
    clear_drawn();
    const Session* f = dynamic_cast<const Session*>(&from);
    if (f == nullptr || &f->e_ != &e_) return {Status::Error, "cells copy only from another slot of this engine"};
    return e_.slot_copy_cells(f->b_, b_, positions);
}

int64_t Session::idle_copy_limit() const {
    if (!copies_cells() || e_.multi_gpu || e_.tp.active || !e_.stages.empty() || e_.df_on || e_.dm_on || e_.peer.valid() ||
        !e_.xpeers.empty() || !e_.batch_spec || !e_.mtp_on || e_.o.kv != "int8") return 0;
    return e_.o.short_read;
}

Result Session::copy_idle_end(basalt::model::ModelSession& from, int64_t positions) {
    if (idle_copy_limit() <= 0 || !can_copy_cells_from(from, positions))
        return {Status::Error, "cannot copy this idle slot"};
    if (auto r = copy_cells_from(from, positions); !r.ok()) return r;
    // Reuse the checkpoint layout on both sides. Only the small state header passes through host memory.
    basalt::core::RunningState src, dst;
    if (auto r = from.running_state(positions, true, src); !r.ok()) return r;
    if (auto r = running_state(positions, false, dst); !r.ok()) return r;
    if (src.head.size() != dst.head.size() || src.regions.size() != dst.regions.size())
        return {Status::Error, "idle slot state layout mismatch"};
    for (size_t i = 0; i < src.regions.size(); ++i) {
        const auto& a = src.regions[i];
        const auto& b = dst.regions[i];
        if (a.bytes != b.bytes || (a.bytes && (!a.dev || !b.dev))) return {Status::Error, "idle slot region mismatch"};
    }
    for (size_t i = 0; i < src.regions.size(); ++i) {
        const auto& a = src.regions[i];
        if (a.bytes && cudaMemcpyAsync(dst.regions[i].dev, a.dev, a.bytes, cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
            (void) cudaStreamSynchronize(nullptr);
            return {Status::Error, "copying idle slot state failed"};
        }
    }
    const auto r = running_restored(positions, src.head.data());
    // A failed restore can fall back to reading the prompt while the copies are still queued.
    if (!r.ok()) (void) cudaStreamSynchronize(nullptr);
    return r;
}

// a layer split's later stages or TP=2 rank 1 hold cells these do not reach
bool Session::streams_cells() const { return e_.n_stages <= 1 && !e_.tp.active; }

Result Session::cells_source(std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions) {
    std::string err;
    if (!streams_cells()) return {Status::NotImplemented, "a layer split's cells are copied"};
    if (!e_.slot_cells_source(b_, kv, positions, err)) return {Status::Error, err};
    return {};
}

Result Session::restore_cells_read(const std::vector<basalt::core::ConversationKv>& shapes,
                                      basalt::core::ConversationKvRead& kv, int64_t positions) {
    clear_drawn();
    if (!streams_cells()) return {Status::NotImplemented, "a layer split's cells are copied"};
    return e_.slot_restore_cells_read(b_, shapes, kv, positions);
}

int64_t Session::disk_immutable_cells(int64_t positions) const {
    if (positions <= 0) return 0;
    if (!e_.draft_cells()) return positions;
    if (!e_.batch_spec) return e_.o.batch > 1 ? 0 : positions;
    return e_.mtp.immutable_source_cells(b_, positions);
}

Result Session::inject_mongrel_kv(const basalt::core::StagedMongrelKv& staged, MongrelKvInjectResult& out) {
    const Result r = e_.slot_inject_mongrel_kv(b_, staged, out);
    if (r.ok()) reset();
    return r;
}

}  // namespace basalt::models::qwen4exp::serve
