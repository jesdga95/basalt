// src/models/qwen4exp/serve/qfn_slots.cpp - what a slot's session asks of the engine: its state, cells, running state, prompt
// reads and the facts the shared server reports.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_read.hpp"
#include "qfn_session.hpp"
#include "slot_read.hpp"

#include <memory>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// slot b's state on stage k of a layer split (0: the main card); a start without slots (a KV format whose windows cannot
// batch) has one conversation: each card's own session
basalt::core::SessionState& QfnEngine::stage_state(size_t k, int b) {
    if (bslot_ss.empty()) return k == 0 ? ss : stages[k - 1]->ss;
    return *bslot_ss[k][(size_t) b];
}

basalt::core::SessionState& QfnEngine::slot_state(int b) { return stage_state(0, b); }

// a view of the solo session carrying slot b's state: what the prompt path works on for a prompt read into that slot
void QfnEngine::make_view(basalt::core::SessionState& v, int b, size_t stage) {
    // A start without slots has one conversation, and its state on each card is that card's own session (what
    // `zero_slot` zeroes): a stage's `qsa_ord0` names ordinals of the STAGE's state array, so taking the main card's
    // here hands the stage value-initialised states (no cells, no pools) for every layer it owns.
    const basalt::core::SessionState& t = stage_state(stage, b);
    v = stage == 0 ? ss : stages[stage - 1]->ss;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    if (stage > 0) return;   // the PLE block runs on the stage that holds layer 1
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// a request that starts at position 0 finds the slot's state as a new sequence's: zeroed, on every stage
bool QfnEngine::zero_slot(int b, std::string& e) {
    // the windows' deferred commit lands before the slot is zeroed: a bound slot's, or the main session's without slot sessions
    if ((solo_b_ == b || solo()) && !ver.wait_commit(e)) return false;
    if (!mrope_host.empty() && !vis_set(b, {}, false, e)) return false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (&u == &ss || bslot_ss.empty()) basalt::core::session_zero(u, g, nullptr, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        else basalt::core::slot_state_zero(u, g, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        if (cudaStreamSynchronize(k == 0 ? main_stream : stages[k - 1]->stream) != cudaSuccess) {
            e = std::string("zeroing slot ") + std::to_string(b) + "'s state: " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    // A subsequent solo_leave() writes solo_bound_'s PLE window back to slot_state(solo_b_); clear it here so a
    // previous conversation's last tokens do not leak into the new conversation's prefill.
    if (solo_bound_ != nullptr && solo_bound_ != &ss && solo_b_ == b) {
        solo_bound_->ple_prev[0] = -1;
        solo_bound_->ple_prev[1] = -1;
        solo_bound_->ple_token = -1;
    }
    if (df_on) dflash2.forget_before(b, 0);
    return true;
}

// ---- the elastic KV

// The cells slot state `u` needs for `positions`: the positions and the next window.
static int64_t cells_needed(const basalt::core::SessionState& u, int64_t positions) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;   // a slot's window
    return std::min<int64_t>(positions + 2 * MR + 64, u.max_cells);
}

// The cells a slot backs for `positions`. A pool slot backs what it needs and as many again as it holds, at least a quarter
// of kKvGrowCells and at most kKvGrowCells more, so a conversation that grows maps its cells a few times (each map waits for
// the work in flight and moves experts) while a short one holds little of the expert cache; the solo session takes
// kKvGrowCells at a time.
int64_t QfnEngine::slot_cells(const basalt::core::SessionState& u, int64_t positions) const {
    if (o.batch <= 0) return std::min<int64_t>(positions + kKvGrowCells, u.max_cells);
    const int64_t held = basalt::core::session_kv_cells(u);
    const int64_t grown = std::min<int64_t>(std::max<int64_t>(2 * held, kKvGrowCells / 4), positions + kKvGrowCells);
    return std::min<int64_t>(std::max<int64_t>(cells_needed(u, positions), grown), u.max_cells);
}

Result QfnEngine::slot_kv_back(int b, int64_t positions) {
    // a slot's first request brings its drafter ring set at admission: short of room it waits or is refused like its KV
    if (std::string re; !df_rings(b, re)) return {kv_short ? Status::Refused : Status::Error, re};
    if (kv_floor <= 0) return {};
    basalt::core::SessionState& u = slot_state(b);
    const int64_t need = cells_needed(u, positions);
    if (need <= basalt::core::session_kv_cells(u)) return {};
    const bool fresh = !u.kv_extra.empty() && basalt::core::session_kv_cells(u) == 0;   // a slot's state backed from nothing
    std::string ke;
    if (kv_fit(u, slot_cells(u, positions), ke, true, need)) {
        if (fresh) basalt::core::slot_state_remap(u);
        return {};
    }
    return {kv_short ? Status::Refused : Status::Error, ke};
}

void QfnEngine::slot_kv_trim(int b, int64_t positions) {
    std::string e;
    if (positions <= 0 && !mrope_host.empty()) vis_set(b, {}, false, e);
    if (kv_floor <= 0) return;
    basalt::core::SessionState& u = slot_state(b);
    const int64_t keep = positions <= 0 ? 0 : o.batch > 0 ? cells_needed(u, positions) : positions + kKvGrowCells;
    if (!kv_release(u, keep, e, false, positions <= 0 && b > 0))
        basalt::log::warn("basalt serve", "elastic KV: %s", e.c_str());
    regrow_due_ = true;
}

// the cache maps its tail again where the cells left room
void QfnEngine::room_take() {
    if (loan_return_.state.active()) return;   // keep the return's slot addresses fixed until it lands
    std::string e;
    if (regrow_due_ && !cache_regrow(e)) basalt::log::warn("basalt serve", "%s", e.c_str());
    regrow_due_ = false;
}

uint64_t QfnEngine::slot_room_wanted(int b, int64_t positions) {
    if (kv_floor <= 0) return 0;
    basalt::core::SessionState& u = slot_state(b);
    if (o.batch > 0 && cells_needed(u, positions) <= basalt::core::session_kv_cells(u)) return 0;   // no grow is due (slot_kv_back)
    const int64_t cells = o.batch > 0 ? slot_cells(u, positions) : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
    const int64_t add = std::max<int64_t>(0, (int64_t) basalt::core::session_kv_grow_bytes(u, cells));
    if (add <= 0) return 0;
    const int64_t room = room_above_reserve();
    return add > room ? (uint64_t) (add - room) : 0;
}

int64_t QfnEngine::room_above_reserve() const {
    return std::max<int64_t>(0, read_kv_vram_room(((int64_t) o.vram_reserve_mib << 20) + pool_headroom()));
}

int64_t QfnEngine::slot_kv_bytes(int b) {
    basalt::core::SessionState& u = slot_state(b);
    return (int64_t) (basalt::core::session_kv_mapped_bytes(u) + basalt::core::session_kv_bytes_for(u, 0));
}

std::string QfnEngine::kv_line(int b) {
    if (kv_floor <= 0) return "KV: whole";
    char line[200];
    std::snprintf(line, sizeof line, "elastic KV: slot %d backs %lld cells, the expert cache %lld of %lld slots", b,
                  (long long) basalt::core::session_kv_cells(slot_state(b)), (long long) xcache.slots(),
                  (long long) xcache.full_slots());
    return line;
}

// ---- the running state and the cells
//
// A layer split's later stages hold their layers' part of a slot's conversation on their own cards: their GDN rows,
// indexer tails and cells are saved and restored with the main card's, or a restore leaves them holding the conversation
// the slot served last.

// stage k's part of slot b's running state: its GDN rows, the PLE's history (on the main card, where the PLE block runs)
// and each of its layers' indexer tail
bool QfnEngine::stage_regions(size_t k, int b, std::vector<basalt::core::DeviceRegion>& out, std::string& e) {
    basalt::core::SessionState& u = stage_state(k, b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    out.clear();
    out.push_back({u.gdn_state, z.gdn});
    if (k == 0 && u.ple_hist) out.push_back({u.ple_hist, z.ple});
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        out.push_back({st.idx_tail, z.tail});
        out.push_back({st.idx_dead, z.dead});
        out.push_back({st.idx_block_pos, z.block_pos});
    }
    return true;
}

size_t QfnEngine::running_bytes(int b) {
    size_t n = kHeadBytes;
    std::vector<basalt::core::DeviceRegion> r;
    std::string err;
    for (size_t k = 0; k <= stages.size(); ++k) {
        if (!stage_regions(k, b, r, err)) return 0;
        n += basalt::core::RunningState::sum(r);
    }
    return n;
}

// every card idle: the windows' commit has landed on the main card, and a later stage's work on its own
bool QfnEngine::cards_idle(const char* what, std::string& e) {
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string(what) + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

// the head holds the PLE hash's last two tokens; the regions: the main card's part, then each later stage's on its card
bool QfnEngine::slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e) {
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    if (save && (!commit_settle(e) || !ver.wait_commit(e) || !cards_idle("running state", e))) return false;   // every stream is idle
    // the head: the PLE hash's last two tokens, the pictures' count and their rows and grids (the slot's table rows follow
    // from them)
    s.head.assign(kHeadBytes, 0);
    if (save) {
        std::memcpy(s.head.data(), u.ple_prev, 2 * sizeof(int32_t));
        const std::vector<VisImg> imgs = vis_head_imgs(b, pos);
        const int32_t n = (int32_t) imgs.size();
        std::memcpy(s.head.data() + 2 * sizeof(int32_t), &n, sizeof n);
        if (n > 0) std::memcpy(s.head.data() + 3 * sizeof(int32_t), imgs.data(), (size_t) n * sizeof(VisImg));
    }
    if (!stage_regions(0, b, s.regions, e)) return false;
    s.stream = nullptr;
    s.peer_regions.clear();
    s.further.clear();
    for (size_t k = 1; k <= stages.size(); ++k) {
        basalt::core::RunningState::LaterCard later;
        if (!stage_regions(k, b, later.regions, e)) return false;
        later.stream = stages[k - 1]->stream;
        later.device = stages[k - 1]->dev;
        if (k == 1) {
            s.peer_regions = std::move(later.regions);
            s.peer_stream = later.stream;
            s.peer_device = later.device;
        } else {
            s.further.push_back(std::move(later));
        }
    }
    return true;
}

bool QfnEngine::slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e) {
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    std::memcpy(u.ple_prev, head, 2 * sizeof(int32_t));
    if (!mrope_host.empty()) {   // the slot's pictures as the checkpoint held them
        int32_t n = 0;
        std::memcpy(&n, head + 2 * sizeof(int32_t), sizeof n);
        std::vector<VisImg> imgs((size_t) std::clamp<int32_t>(n, 0, kVisMaxImages));
        if (!imgs.empty()) std::memcpy(imgs.data(), head + 3 * sizeof(int32_t), imgs.size() * sizeof(VisImg));
        // a picture's rows past `pos` are still to be read: the rows of the table; else the shift
        const bool rows = std::any_of(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start + im.n > pos; });
        if (!vis_set(b, std::move(imgs), rows, e)) return false;
    }
    // the indexer's spare pooled row is a copy of the partial block's dead keys, on every stage
    const size_t row = (size_t) pos / (size_t) basalt::kernels::qsa_real_shapes().idx_block;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& t = stage_state(k, b);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, t, z, e)) return false;
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; z.dead > 0 && j < t.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = t.qsa_states[t.qsa_ord0 + j];
            if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) st.idx_pooled_stride, st.idx_dead, z.dead, cudaMemcpyDeviceToDevice,
                                k == 0 ? nullptr : stages[k - 1]->stream) != cudaSuccess) {
                e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
    }
    return cards_idle("running state", e);
}

// the cells: each stage's layers in turn, the main card's first, then the draft layer's
size_t QfnEngine::slot_cells_bytes(int b, int64_t positions, size_t* full_segments) {
    size_t n = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& u = stage_state(k, b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += basalt::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true, full_segments);
    }
    if (draft_cells()) n += basalt::core::conversation_kv_bytes(mtp.kv_state(), g, positions, false);
    return n;
}

bool QfnEngine::slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e,
                               basalt::core::ConversationSegmentPool* pool) {
    solo_leave(e);
    if (!ver.wait_commit(e) || !cards_idle("saving cells", e)) return false;
    kv.clear();
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            kv.emplace_back();
            if (!basalt::core::conversation_kv_save(kv.back(), u.qsa_states[u.qsa_ord0 + j], g, positions, true, e,
                                                   0, nullptr, pool)) return false;
        }
    }
    if (draft_cells()) {
        kv.emplace_back();
        if (batch_spec ? !mtp.save_store(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !basalt::core::conversation_kv_save(kv.back(), mtp.kv_state(), g, positions, false, e))
            return false;
    }
    return true;
}

bool QfnEngine::slot_save_cells_streaming(int b, std::vector<basalt::core::ConversationKv>& kv,
                                         std::vector<basalt::core::ConversationRate>& rates,
                                         std::function<bool(int64_t, uint8_t*, uint64_t, std::string&)>& blocks,
                                         int64_t positions, int64_t block_cells, uint64_t& whole_bytes,
                                         std::string& e) {
    whole_bytes = 0;
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    if (!ver.wait_commit(e) || cudaDeviceSynchronize() != cudaSuccess) {
        if (e.empty()) e = std::string("streaming cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const int64_t ib = basalt::kernels::qsa_real_shapes().idx_block;
    const int64_t tail_from = positions / block_cells * block_cells;
    kv.clear();
    rates.clear();
    std::vector<basalt::core::ConversationKvLayer> layers;
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        kv.emplace_back();
        if (!basalt::core::conversation_kv_save_tail(kv.back(), st, g, tail_from, positions, true, e)) return false;
        rates.emplace_back();
        if (!basalt::core::conversation_kv_rates(st, g, positions, true, rates.back(), e)) return false;
        layers.push_back({&st, true});
    }
    std::shared_ptr<basalt::core::ConversationKv> draft;
    if (draft_cells()) {
        if (batch_spec) {
            // A batch-spec draft keeps one K/V store per sequence: only the drafter's working state sits in the pools
            // the block seam reads, and slot `b`'s draft cells are in its store - its last pages in the ring the
            // working copy shares, the rest in the store's own pages.  Only MtpDrafter knows that layout, so its
            // save_store - what the whole-image park of this same conversation already uses - draws the layer whole
            // (#1559 R7.5): the ring's pages put back, the store's pages overlaid.  The bytes are then exactly those a
            // whole-image park writes, and its restore copies them from the main store into this slot's, so a streamed
            // park stays byte-identical to a whole one.  This is the one layer a streamed park holds in host RAM whole
            // - the drafter's, one of the conversation's qsa_alloc + 1 - so it is reported for the caller's gate; the
            // layers the seam draws block by block never land in host RAM.
            draft = std::make_shared<basalt::core::ConversationKv>();
            if (!mtp.save_store(b, positions, *draft, e)) return false;
            whole_bytes = draft->bytes();
            kv.emplace_back();
            if (!basalt::core::conversation_kv_tail_from_image(kv.back(), *draft, tail_from, e)) return false;
            rates.emplace_back();
            if (!basalt::core::conversation_kv_rates(mtp.kv_state(), g, positions, false, rates.back(), e)) return false;
            layers.push_back({nullptr, false, draft.get()});
        } else {
            if (!mtp.snapshot_main(e)) return false;
            const basalt::core::QsaState& st = mtp.kv_state();
            kv.emplace_back();
            if (!basalt::core::conversation_kv_save_tail(kv.back(), st, g, tail_from, positions, false, e)) return false;
            rates.emplace_back();
            if (!basalt::core::conversation_kv_rates(st, g, positions, false, rates.back(), e)) return false;
            layers.push_back({&st, false});
        }
    }
    // the store draws each block through this: every layer's cells device-to-slot, laid out exactly as the rates say
    // (`draft`, if there is one, outlives this call for exactly as long as the store may still draw a block)
    const auto geo = g;
    blocks = [geo, rates, layers, ib, positions, block_cells, draft](int64_t block, uint8_t* dst, uint64_t,
                                                                     std::string& error) {
        return basalt::core::conversation_kv_block_save(dst, layers.data(), layers.size(), geo, rates, ib,
                                                        block * block_cells, block_cells, positions, error);
    };
    return true;
}

bool QfnEngine::slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    size_t layers = 0;
    for (size_t k = 0; k <= stages.size(); ++k) layers += (size_t) stage_state(k, b).qsa_alloc;
    if (kv.size() != layers + (draft_cells() ? 1 : 0)) { e = "cells of another layout"; return false; }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {   // the cells come in where the slot backs them
        e = r.message;
        return false;
    }
    if (!cards_idle("restoring cells", e)) return false;
    size_t i = 0;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i)
            if (!basalt::core::conversation_kv_restore(kv[i], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    }
    if (draft_cells()) {   // the draft layer's cells come in through the main sequence, then into the slot's store
        if (!mtp.use_main(e) || !basalt::core::conversation_kv_restore(kv.back(), mtp.kv_state(), g, positions, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess)
            return false;
        mtp.restored_main(positions, kv.back().held_from);
        if (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)) return false;
    }
    if (!cards_idle("restoring cells", e)) return false;
    if (df_on) dflash2.forget_before(b, 0);
    return true;
}

// slot `from`'s cells below `positions` into slot `to`, device to device: the target K/V below a position the slot has
// passed never changes, so the source may be decoding on.  The pages past `positions` and the indexer's spare row come
// along with later contents; the checkpoint's running state, mounted after, rewrites the spare row.  The draft layer's
// store keeps only its last pages: its copy is refused once the source has run past the window (copy_store `held`).
bool QfnEngine::slot_copy_cells(int from, int to, int64_t positions, std::string& e) {
    if (from == to) { e = "a slot copies no cells into itself"; return false; }
    if (draft_cells() && !batch_spec) { e = "the draft layer's cells have no slot stores"; return false; }
    if (draft_cells() && !mtp.can_copy_store(from, positions)) {
        e = "mtp: the source sequence's draft window has left its store";
        return false;
    }
    solo_leave(e);
    if (!ver.wait_commit(e) || !cards_idle("copying cells", e)) return false;
    if (const Result r = slot_kv_back(to, positions); !r.ok()) {   // the cells come in where the slot backs them
        e = r.message;
        return false;
    }
    if (draft_cells() && !mtp.copy_store(from, to, positions, e, true)) return false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& s = stage_state(k, from);
        const basalt::core::SessionState& t = stage_state(k, to);
        if (s.qsa_alloc != t.qsa_alloc) { e = "cells of another layout"; return false; }
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < t.qsa_alloc; ++j)
            if (!basalt::core::conversation_kv_copy(s.qsa_states[s.qsa_ord0 + j], t.qsa_states[t.qsa_ord0 + j], g, positions, true, e))
                return false;
    }
    if (!cards_idle("copying cells", e)) return false;
    if (df_on) dflash2.forget_before(to, positions);
    return true;
}

bool QfnEngine::slot_restore_cells_streaming(int b, const std::vector<basalt::core::ConversationKv>& kv,
                                             const std::vector<basalt::core::ConversationRate>& rates,
                                             int64_t positions, int64_t block_cells,
                                             std::function<bool(int64_t, uint8_t*, std::string&)>& blocks, std::string& e) {
    solo_leave(e);
    if (kv.size() != rates.size()) { e = "a rate per K/V layer is required"; return false; }
    basalt::core::SessionState& u = slot_state(b);
    if ((int64_t) kv.size() != u.qsa_alloc + (draft_cells() ? 1 : 0)) { e = "cells of another layout"; return false; }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {   // the cells come in where the slot backs them
        e = r.message;
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    const int64_t ib = basalt::kernels::qsa_real_shapes().idx_block;
    const int64_t tail_from = positions / block_cells * block_cells;
    std::vector<basalt::core::ConversationKvLayer> layers;
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        if (!basalt::core::conversation_kv_restore_tail(kv[(size_t) j], u.qsa_states[u.qsa_ord0 + j], g, tail_from,
                                                        positions, true, e))
            return false;
        layers.push_back({&u.qsa_states[u.qsa_ord0 + j], true});
    }
    if (draft_cells()) {   // the draft layer's tail comes in through the main sequence
        if (!mtp.use_main(e) ||
            !basalt::core::conversation_kv_restore_tail(kv.back(), mtp.kv_state(), g, tail_from, positions, false, e))
            return false;
        layers.push_back({&mtp.kv_state(), false});
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    // serve draws each whole block through this: every layer's cells slot-to-device, laid out exactly as the rates say
    const auto geo = g;
    blocks = [geo, rates, layers, ib, positions, block_cells](int64_t block, uint8_t* src, std::string& error) {
        return basalt::core::conversation_kv_block_restore(src, layers.data(), layers.size(), geo, rates, ib,
                                                           block * block_cells, block_cells, positions, error);
    };
    return true;
}

bool QfnEngine::slot_settle_cells(int b, int64_t positions, std::string& e) {
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("settling cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int64_t j = 0; j < u.qsa_alloc; ++j)
        if (!basalt::core::conversation_kv_settle(u.qsa_states[u.qsa_ord0 + j], g, positions, e)) return false;
    if (draft_cells()) {   // the draft layer's resident refill rides the main sequence
        if (!mtp.use_main(e) || !basalt::core::conversation_kv_settle(mtp.kv_state(), g, positions, e)) return false;
        // ...and with one draft store per sequence, what landed in the main sequence belongs to slot `b`.  The whole
        // image restore makes the same hand right after writing the layer (slot_restore_cells); a streamed restore
        // writes it block by block and this is the one point after its last block, so the copy lives here.  Left in
        // the main store, slot `b`'s next turn would draft from the main conversation's K/V - and the main store's own
        // sequence would have been overwritten by `b`'s.
        if (batch_spec &&
            (cudaDeviceSynchronize() != cudaSuccess || !mtp.copy_store(mtp.main_store(), b, positions, e))) {
            if (e.empty()) e = std::string("settling cells: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

void QfnEngine::slot_set_history(int b, const int32_t* tokens, int64_t n) {
    { std::string e; solo_leave(e); }
    basalt::core::SessionState& u = slot_state(b);
    u.ple_prev[0] = n >= 2 ? tokens[n - 2] : -1;
    u.ple_prev[1] = n >= 1 ? tokens[n - 1] : -1;
}

// ---- the prompt

// Positions [r.pos, r.pos + r.n_tokens) of the slot's prompt.  `r.tokens - r.pos` is the prompt from its first token (the
// engine reads parts of one vector).  0: read; else an error in `e` (or a stop the caller found).
int64_t QfnEngine::slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, QfnSession* self) {
    solo_leave(e);
    if (!finish_loan_return(true, e)) return 1;   // the new read may reuse the same slots
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess)
        basalt::log::warn("basalt serve", "a CUDA error was pending before slot %d's read: %s", b, cudaGetErrorString(pending));
    basalt::core::SessionState& slot = slot_state(b);
    basalt::core::SessionState& view = rviews[(size_t) b];
    (void) cudaGetLastError();   // a non-sticky error an earlier call left (the encoder's) is its own, not this read's
    const int32_t* ids32 = r.tokens - r.pos;
    const int64_t last = r.pos + r.total_tokens;   // the prompt's last token: its first window feeds it
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive refill failed"; return 1; }
    if (!mrope_host.empty()) {   // a read from an earlier position drops the pictures at or past it
        std::vector<VisImg> imgs = vis_slot[(size_t) b].imgs;
        const size_t had = imgs.size();
        imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start >= r.pos && !(embedding_read_ && im.start == r.pos); }), imgs.end());
        if (imgs.size() != had && !vis_set(b, std::move(imgs), vis_slot[(size_t) b].range != 0, e)) return 1;
    }
    const bool own_table = vis_rope_offset(b) != 0;
    if (mtp_on) mtp.set_rope_offset(mtp.main_store(), vis_rope_offset(b));   // the read's draft rows: the main sequence
    read_no_split_ = own_table || sp.embd_rows != nullptr;
    make_view(view, b);
    sp.set_session(view);   // (it waits for the last read's warm-up of the PLE rows: the tokens below may go)
    // a layer split's later stages read into the slot's own state on their cards too, not their solo session
    for (size_t k = 0; k < stages.size(); ++k) {
        make_view(sviews[k][(size_t) b], b, k + 1);
        stages[k]->sp.set_session(sviews[k][(size_t) b]);
    }
    read_ids_.resize((size_t) last + 1);
    for (size_t i = 0; i < read_ids_.size(); ++i) read_ids_[i] = ids32[i];
    const int64_t* ids = read_ids_.data();
    if (mtp_on) {
        mtp.set_ple_session(&view);
        if (batch_spec && !mtp.use_store(b, e)) return 1;
        if (!reading_.count(b)) {   // the request's first part: the drafter's row subset learns the prompt
            mtp.set_prompt_len(last + 1);
            mtp.begin_request(ids, last + 1);
        }
    }
    if (df_on && !reading_.count(b)) dflash2.note_prompt(ids32, last + 1);   // its words the draft list lacks
    if (!df_rings(b, e)) return 1;
    df_read_sess = b;
    reading_.insert(b);
    sp.should_stop = [&] { return r.stop && r.stop(); };
    sp.set_ple_warm(ids, r.pos, r.pos + r.n_tokens, last);
    struct Others {
        bool& f;
        ~Others() { f = false; }
    } others{read_others_};
    read_others_ = r.others;
    // a short part (the new message of a chat that continues from a checkpoint, the assistant header) goes through the verify
    // windows, S tokens at a time: the batched path has a high fixed cost per run however few tokens it has, and lends slots it must
    // refill after. A part with picture rows needs the batched path, and so does one read while other slots decode in batch windows.
    const bool window = self != nullptr && r.n_tokens <= o.short_read && read_windows_ok(r.pos, r.pos + r.n_tokens);
    const auto read_window = [&] {
        // The last batched part is done: hand its loan back before these forced verifier windows. The
        // CPU-backed path can use the cache a batch at a time as the returned slots become resident.
        // The prompt's routes stay with the read for its usage seed, so this return goes in profile order.
        QfnRead back(*this, nullptr, nullptr, 0);
        return back.finish({}, e) && read_windows(*self, ids, r.pos, r.pos + r.n_tokens, r, e);
    };
    const auto read_prompt = [&] {
        QfnRead rd(*this, &view, ids, last);
        loan_part_complete_ = false;
        const bool ok = rd.read(r.pos, r.pos + r.n_tokens, [&](int64_t done) { if (r.progress) r.progress((int) (done - r.pos)); }, e);
        loan_part_complete_ = ok;
        // the read advanced the PLE hash's token window on the view: it is the slot's
        slot.ple_prev[0] = view.ple_prev[0];
        slot.ple_prev[1] = view.ple_prev[1];
        slot.ple_token = view.ple_token;
        return ok;
    };
    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {
        if (select) vis_select(b); else vis_unselect();
    }, read_window, read_prompt);
    sp.should_stop = nullptr;
    read_no_split_ = false;
    return ok ? 0 : 1;
}

bool QfnEngine::read_windows_ok(int64_t a, int64_t b) const {
    if (sp.embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (sp.embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) of the slot through its session's windows (solo when it runs alone, else one-segment batch windows: no loan
// of the cache and no stall of a window's worth of other slots): every token is committed and the picks are discarded, then the
// draft layer takes the windows' residuals
bool QfnEngine::read_windows(QfnSession& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r, std::string& e) {
    basalt::model::ModelSession* ms = &self;
    // without a drafter S is 1, so a read alone would take one token a window: it takes the solo windows' full width, whose
    // graphs warm_graphs captured. A row's bits do not depend on its window's width.
    const int W = mtp_on || df_on || read_others_ ? S : std::max(S, ver.solo_max_t());
    std::vector<int32_t> win((size_t) W), nxt((size_t) W);
    for (int64_t q = a; q < b;) {
        if (r.stop && r.stop()) { e = "cancelled"; return false; }
        const int T = (int) std::min<int64_t>(W, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) ids[q + t];
            nxt[(size_t) t] = (int32_t) ids[q + t + 1];
        }
        int32_t pick = 0;
        basalt::model::DecodeRequest d;
        d.tokens = win.data();
        d.n_tokens = T;
        d.pos = q;
        d.next_token = &pick;
        int keep = T;
        basalt::model::Result res = self.decode_window(d);
        if (res.ok()) res = self.decode_kept(&ms, &keep, 1);
        if (!res.ok()) { e = res.message; return false; }
        if (!commit_settle(e)) return false;
        if (mtp_on) {
            // the draft layer's PLE rows follow the slot's own state when the window ran in a batch
            if (!self.solo_now()) mtp.set_ple_session(bslot_ss[0][(size_t) self.slot()].get());
            const bool ok = mtp.prefill(ver.final_R_all(), nxt.data(), T, q, e);
            if (!self.solo_now()) mtp.set_ple_session(&rviews[(size_t) self.slot()]);
            if (!ok) return false;
        }
        q += T;
        if (r.progress) r.progress((int) (q - a));
    }
    return ver.wait_commit(e);
}

bool QfnEngine::read_finish(int b, std::vector<uint32_t>& hist, int64_t& hist_tokens, std::string& e) {
    reading_.erase(b);
    sp.set_ple_warm(nullptr, 0, 0, 0);
    if (!drive.d.usage.empty() && stages.empty() && !sp.route_hist_take(hist, hist_tokens)) hist.clear();
    QfnRead rd(*this, nullptr, nullptr, 0);
    const bool ok = rd.finish(hist, e);
    sp.set_session(ss);
    for (auto& st : stages) st->sp.set_session(st->ss);
    if (mtp_on) mtp.set_ple_session(&ss);
    return ok;
}

}  // namespace basalt::models::qwen4exp::serve
