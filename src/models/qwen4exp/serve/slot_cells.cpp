#include "admission.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/serve/kv_line.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/program/image_loan.hpp"
#include "pool_floor_room.hpp"
#include "regrow_refill.hpp"
#include "session.hpp"
#include "slot_back.hpp"

#include <unordered_set>
#include <vector>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// the cells: each stage's layers in turn, the main card's first, then the draft layer's
size_t Engine::slot_cells_bytes(int b, int64_t positions, size_t* full_segments, std::vector<size_t>* segments) {
    size_t n = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& u = stage_state(k, b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += basalt::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true, full_segments, segments);
    }
    if (tp.active) {
        const basalt::core::SessionState& u = tp_slot_state(b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += basalt::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true, full_segments, segments);
    }
    // The draft snapshot is saved afresh without the warm pool: count its bytes, never credit warm segments.
    const basalt::core::ModelGeometry& mg = mtp.geometry() != nullptr ? *mtp.geometry() : g;
    if (draft_cells()) n += basalt::core::conversation_kv_bytes(mtp.kv_state(), mg, positions, false);
    return n;
}

bool Engine::slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e,
                               basalt::core::ConversationSegmentPool* pool,
                               basalt::core::ConversationKvReuse* reuse, size_t* reused_bytes) {
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !cards_idle("saving cells", e))
        return false;
    if (reused_bytes) *reused_bytes = 0;
    size_t layers = 0;
    for (size_t k = 0; k <= stages.size(); ++k) layers += size_t(stage_state(k, b).qsa_alloc);
    if (tp.active) layers += (size_t) tp_slot_state(b).qsa_alloc;
    // Validate geometry before moving storage. The draft window is always saved afresh.
    bool keep = reuse && reuse->kv.size() == layers + (draft_cells() ? 1 : 0) &&
                reuse->unchanged_tokens > 0 && reuse->unchanged_tokens <= reuse->captured_tokens &&
                reuse->unchanged_tokens <= positions;
    size_t i = 0;
    if (keep) {
        for (size_t k = 0; k <= stages.size(); ++k) {
            const auto& u = stage_state(k, b);
            for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i) {
                std::string why;
                if (!basalt::core::conversation_kv_validate(reuse->kv[i], u.qsa_states[u.qsa_ord0 + j], g,
                                                           reuse->captured_tokens, true, why)) keep = false;
            }
        }
        if (tp.active) {
            const auto& u = tp_slot_state(b);
            for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i) {
                std::string why;
                if (!basalt::core::conversation_kv_validate(reuse->kv[i], u.qsa_states[u.qsa_ord0 + j], g,
                                                           reuse->captured_tokens, true, why)) keep = false;
            }
        }
    }
    kv.clear();
    if (keep) kv = std::move(reuse->kv);
    kv.resize(layers);
    i = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            if (!basalt::core::conversation_kv_save(kv[i++], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e,
                                                   keep ? reuse->unchanged_tokens : 0, reused_bytes, pool, keep)) return false;
        }
    }
    if (tp.active) {
        basalt::core::SessionState& u = tp_slot_state(b);
        const basalt::core::OnDevice on1(tp.dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            if (!basalt::core::conversation_kv_save(kv[i++], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e,
                                                   keep ? reuse->unchanged_tokens : 0, reused_bytes, pool, keep)) return false;
        }
    }
    if (draft_cells()) {
        const basalt::core::ModelGeometry& mg = mtp.geometry() != nullptr ? *mtp.geometry() : g;
        kv.emplace_back();
        if (batch_spec ? !mtp.save_store(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !basalt::core::conversation_kv_save(kv.back(), mtp.kv_state(), mg, positions, false, e))
            return false;
    }
    return true;
}

Result Engine::slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions) {
    std::string e;
    solo_leave(e);
    basalt::core::progress_at("restoring cells: landing the pipelined window", positions);
    if (!pipe_land(e) || !commit_settle(e)) return {Status::Error, e};   // as slot_running_state: an open commit writes the indexer's rows
    size_t layers = 0;
    for (size_t k = 0; k <= stages.size(); ++k) layers += (size_t) stage_state(k, b).qsa_alloc;
    if (tp.active) layers += (size_t) tp_slot_state(b).qsa_alloc;
    if (kv.size() != layers + (draft_cells() ? 1 : 0)) return {Status::Error, "cells of another layout"};
    const int64_t prev_cells = slot_backed_cells(b);
    basalt::core::progress_at("restoring cells: backing the slot", positions);
    if (!drop_shared_slot(b, e)) return {Status::Error, e};
    if (const Result r = slot_kv_back_floor(b, positions, prev_cells); !r.ok()) return r;
    basalt::core::progress_at("restoring cells: waiting for the cards to be idle", positions);
    if (!cards_idle("restoring cells", e)) return {Status::Error, e};
    basalt::core::progress_at("restoring cells: copying the K/V layers", positions);
    size_t i = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i)
            if (!basalt::core::conversation_kv_restore(kv[i], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e))
                return {Status::Error, e};
    }
    if (tp.active) {
        basalt::core::SessionState& u = tp_slot_state(b);
        const basalt::core::OnDevice on1(tp.dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i)
            if (!basalt::core::conversation_kv_restore(kv[i], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e))
                return {Status::Error, e};
    }
    if (draft_cells()) {   // the draft layer's cells come in through the main sequence, then into the slot's store
        const basalt::core::ModelGeometry& mg = mtp.geometry() != nullptr ? *mtp.geometry() : g;
        if (!mtp.use_main(e) || !basalt::core::conversation_kv_restore(kv.back(), mtp.kv_state(), mg, positions, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess)
            return {Status::Error, e};
        mtp.restored_main(positions, kv.back().held_from);
        if (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)) return {Status::Error, e};
    }
    basalt::core::progress_at("restoring cells: waiting for the copy to land", positions);
    if (!cards_idle("restoring cells", e)) return {Status::Error, e};
    if (solo_rule_slot_ == b || solo()) reset_solo_rule(-1);
    if (df_on) dflash2.forget_before(b, 0);
    return {};
}

// slot `from`'s cells below `positions` into slot `to`, device to device: the target K/V below a position the slot has
// passed never changes, so the source may be decoding on.  The pages past `positions` and the indexer's spare row come
// along with later contents; the checkpoint's running state, mounted after, rewrites the spare row.  The draft layer's
// store keeps only its last pages: its copy is refused once the source has run past the window (copy_store `held`).
Result Engine::slot_copy_cells(int from, int to, int64_t positions) {
    std::string e;
    if (from == to) return {Status::Error, "a slot copies no cells into itself"};
    if (draft_cells() && !batch_spec) return {Status::Error, "the draft layer's cells have no slot stores"};
    if (draft_cells() && !mtp.can_copy_store(from, positions))
        return {Status::Error, "mtp: the source sequence's draft window has left its store"};
    solo_leave(e);
    if (!slot_kv_usable_all(from, e) || !slot_kv_usable_all(to, e)) return {Status::Error, e};
    if (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !cards_idle("copying cells", e))
        return {Status::Error, e};
    const int64_t prev_cells = slot_backed_cells(to);
    // Share complete immutable physical prefix granules read-only before backing the unshared tail so the destination
    // never allocates duplicate VRAM for the shared prefix (skipped in TP mode where rank 1 holds separate KV).
    for (size_t k = 0; !tp.active && k <= stages.size(); ++k) {
        basalt::core::SessionState& s = stage_state(k, from);
        basalt::core::SessionState& t = stage_state(k, to);
        if (s.qsa_alloc != t.qsa_alloc) return {Status::Error, "cells of another layout"};
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        const bool was_empty = !t.kv_extra.empty() && basalt::core::session_kv_cells(t) == 0;
        const uint64_t was_bytes = basalt::core::session_kv_mapped_bytes(t);
        const uint64_t shared = basalt::core::session_kv_share_prefix(t, s, positions, e);
        if (!e.empty()) {
            for (size_t j = 0; j <= k; ++j) {
                const basalt::core::OnDevice on_j(j == 0 ? 0 : stages[j - 1]->dev);
                std::string re;
                (void) basalt::core::session_kv_unmap(stage_state(j, to), 0, re);
            }
            return {Status::Error, e};
        }
        if (basalt::core::session_kv_mapped_bytes(t) < was_bytes && kv_floor > 0) regrow_due_ = true;
        if (was_empty && shared > 0 && basalt::core::session_kv_cells(t) > 0 &&
            !basalt::core::slot_state_remap(t, e)) {
            for (size_t j = 0; j <= k; ++j) {
                const basalt::core::OnDevice on_j(j == 0 ? 0 : stages[j - 1]->dev);
                std::string re;
                (void) basalt::core::session_kv_unmap(stage_state(j, to), 0, re);
            }
            return {Status::Error, e};
        }
    }
    if (const Result r = slot_kv_back_floor(to, positions, prev_cells); !r.ok()) return r;
    if (const Result r = privatize_slot(to, positions); !r.ok()) return r;
    if (draft_cells() && !mtp.copy_store(from, to, positions, e, true)) return {Status::Error, e};
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& s = stage_state(k, from);
        const basalt::core::SessionState& t = stage_state(k, to);
        if (s.qsa_alloc != t.qsa_alloc) return {Status::Error, "cells of another layout"};
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < t.qsa_alloc; ++j)
            if (!basalt::core::conversation_kv_copy(s.qsa_states[s.qsa_ord0 + j], t.qsa_states[t.qsa_ord0 + j], g, positions, true, e))
                return {Status::Error, e};
    }
    if (tp.active) {
        const basalt::core::SessionState& s = tp_slot_state(from);
        const basalt::core::SessionState& t = tp_slot_state(to);
        if (s.qsa_alloc != t.qsa_alloc) return {Status::Error, "cells of another layout"};
        const basalt::core::OnDevice on1(tp.dev);
        for (int64_t j = 0; j < t.qsa_alloc; ++j)
            if (!basalt::core::conversation_kv_copy(s.qsa_states[s.qsa_ord0 + j], t.qsa_states[t.qsa_ord0 + j], g, positions, true, e))
                return {Status::Error, e};
    }
    if (!cards_idle("copying cells", e)) return {Status::Error, e};
    if (df_on) dflash2.forget_before(to, positions);
    return {};
}

// As slot_save_cells, with readers of the slot's buffers in place of copies.
bool Engine::slot_cells_source(int b, std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    if (!ver.wait_commit(e) || cudaDeviceSynchronize() != cudaSuccess) {
        if (e.empty()) e = std::string("reading cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    kv.clear();
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        kv.emplace_back();
        if (!basalt::core::conversation_kv_source(kv.back(), u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    }
    if (draft_cells()) {
        const basalt::core::ModelGeometry& mg = mtp.geometry() != nullptr ? *mtp.geometry() : g;
        kv.emplace_back();
        if (batch_spec ? !mtp.store_source(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !basalt::core::conversation_kv_source(kv.back(), mtp.kv_state(), mg, positions, false, e))
            return false;
        kv.back().shared = kv.back().shared || !batch_spec;   // the main sequence's working state, which any session drafts in
    }
    return true;
}

// As slot_restore_cells, each layer's bytes copied in as the read delivers them.
Result Engine::slot_restore_cells_read(int b, const std::vector<basalt::core::ConversationKv>& shapes,
                                       basalt::core::ConversationKvRead& kv, int64_t positions) {
    std::string e;
    solo_leave(e);
    basalt::core::progress_at("restoring cells (read): landing the pipelined window", positions);
    if (!pipe_land(e) || !commit_settle(e)) return {Status::Error, e};   // as slot_restore_cells
    basalt::core::SessionState& u = slot_state(b);
    const size_t layers = (size_t) u.qsa_alloc + (draft_cells() ? 1 : 0);
    if (shapes.size() != layers || kv.layers() != layers) return {Status::Error, "cells of another layout"};
    const int64_t prev_cells = slot_backed_cells(b);
    basalt::core::progress_at("restoring cells (read): backing the slot", positions);
    if (!drop_shared_slot(b, e)) return {Status::Error, e};
    if (const Result r = slot_kv_back_floor(b, positions, prev_cells); !r.ok()) return r;
    basalt::core::progress_at("restoring cells (read): waiting for the read to land", positions);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return {Status::Error, e};
    }
    std::vector<basalt::core::ConversationKvTarget> to;
    for (int64_t j = 0; j < u.qsa_alloc; ++j) to.push_back({&u.qsa_states[u.qsa_ord0 + j], true});
    // the draft layer's cells come in through the main sequence, then into the slot's store
    if (draft_cells()) {
        if (!mtp.use_main(e)) return {Status::Error, e};
        to.push_back({&mtp.kv_state(), false});
    }
    for (size_t j = 0; j < layers; ++j) {
        std::array<uint64_t, 5> payload{};
        for (int p = 0; p < 5; ++p) payload[(size_t) p] = kv.bytes(j, p);
        if (!basalt::core::conversation_kv_validate(shapes[j], payload, *to[j].state, g, positions, to[j].include_index, e))
            return {Status::Error, e};
    }
    basalt::core::progress_at("restoring cells (read): copying the K/V layers", positions);
    if (!basalt::core::conversation_kv_restore(kv, to, g, positions, e)) return {Status::Error, e};
    if (draft_cells()) {   // as slot_restore_cells: the main sequence holds the image's cells from its held_from
        mtp.restored_main(positions, shapes.back().held_from);
        if (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)) return {Status::Error, e};
    }
    basalt::core::progress_at("restoring cells (read): waiting for the copy to land", positions);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return {Status::Error, e};
    }
    if (solo_rule_slot_ == b || solo()) reset_solo_rule(-1);
    if (df_on) dflash2.forget_before(b, 0);
    return {};
}

}  // namespace basalt::models::qwen4exp::serve
