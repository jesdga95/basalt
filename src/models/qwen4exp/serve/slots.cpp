// src/models/qwen4exp/serve/slots.cpp - what a slot's session asks of the engine: its state, cells, running state
// and the facts the shared server reports.
#include "admission.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/program/image_loan.hpp"
#include "pool_floor_room.hpp"
#include "regrow_refill.hpp"
#include "session.hpp"
#include "slot_back.hpp"

#include <vector>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// slot b's state on stage k of a layer split (0: the main card); a start without slots (a KV format whose windows cannot
// batch) has one conversation: each card's own session
basalt::core::SessionState& Engine::stage_state(size_t k, int b) {
    if (bslot_ss.empty()) return k == 0 ? ss : stages[k - 1]->ss;
    return *bslot_ss[k][(size_t) b];
}

basalt::core::SessionState& Engine::slot_state(int b) { return stage_state(0, b); }

basalt::core::SessionState& Engine::tp_slot_state(int b) {
    if (tp.bslot_ss.empty()) return tp.ss;
    return *tp.bslot_ss[(size_t) b];
}

void Engine::make_tp_view(basalt::core::SessionState& v, int b) {
    const basalt::core::SessionState& t = tp_slot_state(b);
    v = tp.ss;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

bool Engine::tp_regions(int b, std::vector<basalt::core::DeviceRegion>& out, std::string& e) {
    basalt::core::SessionState& u = tp_slot_state(b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    out.clear();
    out.push_back({u.gdn_state, z.gdn});
    if (u.ple_hist) out.push_back({u.ple_hist, z.ple});
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        out.push_back({st.idx_tail, z.tail});
        out.push_back({st.idx_dead, z.dead});
        out.push_back({st.idx_block_pos, z.block_pos});
    }
    return true;
}

// a view of the solo session carrying slot b's state: what the prompt path works on for a prompt read into that slot
void Engine::make_view(basalt::core::SessionState& v, int b, size_t stage) {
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
    v.adapter = adapter_of(b);
}

bool Engine::slot_kv_usable_all(int b, std::string& e) {
    for (size_t k = 0; k <= stages.size(); ++k) {
        if (!basalt::core::session_kv_usable(stage_state(k, b))) {
            e = "elastic KV: slot " + std::to_string(b) + "'s backing is uncertain";
            return false;
        }
    }
    return true;
}

int64_t Engine::slot_backed_cells(int b) {
    if (kv_floor <= 0) return 0;
    int64_t cells = -1;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int64_t c = basalt::core::session_kv_cells(stage_state(k, b));
        if (c < 0) return 0;
        cells = cells < 0 ? c : std::min(cells, c);
    }
    return cells > 0 ? cells : 0;
}

Result Engine::ensure_slot_backed(int b, int64_t end_pos) {
    if (std::string e; !slot_kv_usable_all(b, e)) return {Status::Error, e};
    if (kv_floor <= 0 || end_pos <= 0) return {};
    bool short_cells = false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int64_t have = basalt::core::session_kv_cells(stage_state(k, b));
        if (have >= 0 && have < end_pos) { short_cells = true; break; }
    }
    if (!short_cells) return {};
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty())
            return {Status::Error, "elastic KV: slot " + std::to_string(b) + " backing is shorter than write span " +
                                       std::to_string(end_pos) + " while a prompt loan is active"};
    return slot_kv_back_floor(b, end_pos, end_pos);
}

// Ensures every backed elastic KV granule of slot `b` overlapping `[pos, max_cells)` is privately writable.
// No-sync fast path when `pos` lies past all read-only shared prefix granules.
Result Engine::privatize_slot(int b, int64_t pos, bool trim_tail) {
    std::string e;
    if (!slot_kv_usable_all(b, e)) return {Status::Error, e};
    bool needed = false;
    for (size_t k = 0; k <= stages.size(); ++k)
        if (basalt::core::session_kv_needs_privatize(stage_state(k, b), pos)) { needed = true; break; }
    if (!needed) return {};
    const bool prior_short = kv_short;   // a successful privatization must not erase an earlier room refusal
    if (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e))) {
        kv_short = false;
        return {Status::Error, e};
    }
    const int64_t prev_cells = slot_backed_cells(b);
    bool trimmed = false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        if (!basalt::core::session_kv_needs_privatize(u, pos)) continue;
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (trim_tail && kv_floor > 0) {
            const int64_t keep = cells_needed(u, pos);
            if (basalt::core::session_kv_cells(u) > keep && basalt::core::session_kv_needs_privatize(u, keep)) {
                if (!basalt::core::session_kv_unmap(u, keep, e)) {
                    kv_short = false;
                    return {Status::Error, e};
                }
                regrow_due_ = true;
                trimmed = true;
            }
        }
        const uint64_t need = basalt::core::session_kv_privatize_bytes(u, pos);
        const int64_t fresh = std::max<int64_t>(0, (int64_t) need - pool_floor_free((int) k));
        if (fresh > 0 && kv_floor > 0 &&
            !graph_room_side(kv_side((int) k), (uint64_t) fresh, e, "copy-on-write KV prefix", &u, pool_headroom()))
            return {kv_short ? Status::Refused : Status::Error, e};
        const uint64_t keep_free = kv_floor > 0 ? ((uint64_t) o.vram_reserve_mib << 20) : 0;
        if (!basalt::core::session_kv_privatize_from(u, pos, e, keep_free)) {
            kv_short = e.rfind(basalt::core::kKvNoVram, 0) == 0;
            return {kv_short ? Status::Refused : Status::Error, e};
        }
        if (need > 0 && kv_floor > 0) kv_ceiling_note();
    }
    if (trimmed && prev_cells > 0) {
        if (const Result r = slot_kv_back_floor(b, pos, prev_cells); !r.ok()) return r;
    }
    kv_short = prior_short;
    return {};
}

// Releases any read-only shared prefix mappings held by slot `b` before overwriting from position 0 (unmapping to 0
// avoids allocating duplicate private pages for discarded prefix history).
bool Engine::drop_shared_slot(int b, std::string& e) {
    if (!slot_kv_usable_all(b, e)) return false;
    bool any = false;
    for (size_t k = 0; k <= stages.size(); ++k)
        if (basalt::core::session_kv_has_read_only(stage_state(k, b))) { any = true; break; }
    if (!any) return true;
    if (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) ||
        !cards_idle("releasing shared prefix", e))
        return false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        if (!basalt::core::session_kv_has_read_only(u)) continue;
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (!basalt::core::session_kv_unmap(u, 0, e)) return false;
        if (kv_floor > 0) regrow_due_ = true;
    }
    return true;
}

// a request that starts at position 0 finds the slot's state as a new sequence's: zeroed, on every stage
Result Engine::zero_slot(int b, int64_t keep_cells) {
    std::string e;
    kv_short = false;
    if (!slot_kv_usable_all(b, e)) return {Status::Error, e};
    // the windows' deferred commit lands before the slot is zeroed: a bound slot's, or the main session's without slot sessions
    if ((solo_b_ == b || solo()) && !ver.wait_commit(e)) return {Status::Error, e};
    if (ver.fold_on()) {   // the fold's stash lands, and every stream stops writing the slot (a window that failed after its launch)
        if (!commit_settle(e) || !ver.wait_commit(e) || !cards_idle("zeroing", e)) {
            ver.fold_zeroed(b, false);
            return {Status::Error, e};
        }
        if (!ver.fold_zero_check(b, e)) return {Status::Error, e};   // check mode: the outgoing state compared before it is erased
    }
    bool had_shared = false;
    for (size_t k = 0; k <= stages.size(); ++k)
        if (basalt::core::session_kv_has_read_only(stage_state(k, b))) { had_shared = true; break; }
    if (had_shared) {
        const int64_t prev_cells = slot_backed_cells(b);
        if (!drop_shared_slot(b, e)) return {Status::Error, e};
        if (kv_floor > 0) {
            const int64_t need = keep_cells > 0 ? keep_cells : 0;
            if (const Result r = slot_kv_back_floor(b, need, prev_cells); !r.ok()) return r;
        }
    }
    if (!mrope_host.empty() && !vis_set(b, {}, false, e)) return {Status::Error, e};
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (&u == (k == 0 ? &ss : &stages[k - 1]->ss) || bslot_ss.empty()) basalt::core::session_zero(u, g, nullptr, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        else basalt::core::slot_state_zero(u, g, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        if (cudaStreamSynchronize(k == 0 ? main_stream : stages[k - 1]->stream) != cudaSuccess) {
            e = std::string("zeroing slot ") + std::to_string(b) + "'s state: " + cudaGetErrorString(cudaGetLastError());
            ver.fold_zeroed(b, false);
            return {Status::Error, e};
        }
    }
    if (tp.active) {
        basalt::core::SessionState& u = tp_slot_state(b);
        const basalt::core::OnDevice on1(tp.dev);
        if (&u == &tp.ss || tp.bslot_ss.empty()) basalt::core::session_zero(u, g, nullptr, (void*) tp.stream);
        else basalt::core::slot_state_zero(u, g, (void*) tp.stream);
        if (cudaStreamSynchronize(tp.stream) != cudaSuccess) {
            e = std::string("zeroing slot ") + std::to_string(b) + "'s TP rank 1 state: " + cudaGetErrorString(cudaGetLastError());
            return {Status::Error, e};
        }
    }
    ver.fold_zeroed(b, true);
    // A subsequent solo_leave() writes solo_bound_'s PLE window back to slot_state(solo_b_); clear it here so a
    // previous conversation's last tokens do not leak into the new conversation's prefill.
    if (solo_bound_ != nullptr && solo_bound_ != &ss && solo_b_ == b) {
        solo_bound_->ple_prev[0] = -1;
        solo_bound_->ple_prev[1] = -1;
        solo_bound_->ple_token = -1;
        if (tp_solo_bound_ != nullptr && tp_solo_bound_ != &tp.ss) {
            tp_solo_bound_->ple_prev[0] = -1;
            tp_solo_bound_->ple_prev[1] = -1;
            tp_solo_bound_->ple_token = -1;
        }
    }
    if (solo_rule_slot_ == b || solo()) reset_solo_rule(-1);
    if (df_on) dflash2.forget_before(b, 0);
    return {};
}

// ---- the elastic KV

int64_t Engine::cells_needed(const basalt::core::SessionState& u, int64_t positions) {
    return cells_for_positions(positions, u.max_cells, basalt::kernels::kVerifySegMaxT);   // a slot's window
}

// The cells a slot backs for `positions`. A pool slot backs what it needs and as many again as it holds, at least a quarter
// of kKvGrowCells and at most kKvGrowCells more, so a conversation that grows maps its cells a few times (each map waits for
// the work in flight and moves experts) while a short one holds little of the expert cache; the solo session takes
// kKvGrowCells at a time.
int64_t Engine::slot_cells(const basalt::core::SessionState& u, int64_t positions) const {
    if (o.batch <= 0) return std::min<int64_t>(positions + kKvGrowCells, u.max_cells);
    const int64_t held = basalt::core::session_kv_cells(u);
    const int64_t shared = basalt::core::session_kv_shared_cells(u);
    if (shared > 0) {
        // Double only private growth beyond a COW-shared prefix so sharing a long prefix into an empty slot backs
        // only the needed tail instead of immediately allocating kKvGrowCells of unused private pages.
        const int64_t priv = std::max<int64_t>(0, held - shared);
        const int64_t grown = priv > 0
            ? std::min<int64_t>(held + std::max<int64_t>(priv, kKvGrowCells / 4), positions + kKvGrowCells)
            : 0;
        return std::min<int64_t>(std::max<int64_t>(cells_needed(u, positions), grown), u.max_cells);
    }
    const int64_t grown = std::min<int64_t>(std::max<int64_t>(2 * held, kKvGrowCells / 4), positions + kKvGrowCells);
    return std::min<int64_t>(std::max<int64_t>(cells_needed(u, positions), grown), u.max_cells);
}

Result Engine::slot_kv_back(int b, int64_t positions) { return slot_kv_back_floor(b, positions, 0); }

Result Engine::slot_kv_back_floor(int b, int64_t positions, int64_t min_backed_cells) {
    // the slot backs cells again: a trim still held back for it would take them; the others' free room first
    if ((size_t) b < trim_due_.size()) trim_due_[(size_t) b] = -1;
    trims_due_apply();
    if (std::string ue; !slot_kv_usable_all(b, ue)) return {Status::Error, ue};
    // a slot's first request brings its drafter ring set at admission: short of room it waits or is refused like its KV
    if (std::string re; !df_rings(b, re)) return {kv_short ? Status::Refused : Status::Error, re};
    if (kv_floor <= 0) return {};
    const auto need_for = [&](const basalt::core::SessionState& u) {
        const int64_t pos_need = positions >= 0 ? cells_needed(u, positions) : 0;
        return std::min<int64_t>(std::max<int64_t>(pos_need, min_backed_cells), u.max_cells);
    };
    const int n_sides = (int) stages.size() + 1;   // side 0 is CUDA0, k >= 1 the stages
    if (stages.empty()) {   // one card: no side to agree with, so no vectors unless a grow is due
        basalt::core::SessionState& u = stage_state((size_t) 0, b);
        if (need_for(u) <= basalt::core::session_kv_cells(u)) return {};
    }
    std::vector<SlotBacking> before((size_t) n_sides);
    // A fit can fail after mapping some arenas on its own card. A failed reset must also leave
    // a fresh slot empty so the next admission cannot skip initialization.
    const auto rollback = [&](std::string why, bool refused) -> Result {
        for (int j = n_sides - 1; j >= 0; --j) {
            const SlotBacking& side = before[(size_t) j];
            if (!side.state) continue;
            const bool poisoned = !basalt::core::session_kv_usable(*side.state);
            const int64_t back_to = poisoned ? 0 : side.cells;
            std::string re;
            if (!kv_release_side(kv_side(j), *side.state, back_to, re, false, back_to == 0 && (poisoned || b > 0)) && !poisoned) {
                refused = false;
                why += " (slot rollback failed: " + re + ")";
            }
        }
        regrow_due_ = true;
        kv_short = refused;
        return {refused ? Status::Refused : Status::Error, why};
    };
    for (int k = 0; k < n_sides; ++k) {
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        const int64_t need = need_for(u);
        const int64_t held = basalt::core::session_kv_cells(u);
        if (need <= held) continue;
        before[(size_t) k] = {&u, held, k == 0 ? home_dev() : stages[(size_t) k - 1]->dev};
        const int64_t target = std::min<int64_t>(std::max<int64_t>(need, positions >= 0 ? slot_cells(u, positions) : 0), u.max_cells);
        std::string ke;
        if (!kv_fit_side(kv_side(k), u, target, ke, true, need)) return rollback(ke, kv_short);
    }
    // kv_fit_side may trim a side to min_cells, so the sides can hold different cells: give the extra back on the larger
    // ones so every side holds the least one granted (no regrow here: room_take maps the freed room later)
    int64_t agreed = -1;
    for (int k = 0; k < n_sides; ++k) {
        const int64_t c = basalt::core::session_kv_cells(stage_state((size_t) k, b));
        if (agreed < 0 || c < agreed) agreed = c;
    }
    for (int k = 0; k < n_sides; ++k) {
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        if (basalt::core::session_kv_cells(u) <= agreed) continue;
        std::string re;
        const uint64_t was = basalt::core::session_kv_mapped_bytes(u);
        // a failed give-back only leaves that side more cells than it needs: said, not refused
        if (!kv_release_side(kv_side(k), u, agreed, re, false))
            basalt::log::warn("basalt serve", "slot %d, KV side %d keeps its extra cells: %s", b, k, re.c_str());
        if (basalt::core::session_kv_mapped_bytes(u) != was) regrow_due_ = true;
    }
    if (std::string re; !remap_fresh_sides(before, basalt::core::slot_state_remap, re)) return rollback(re, false);
    return {};
}

void Engine::slot_kv_trim(int b, int64_t positions) {
    std::string e;
    if (positions <= 0 && !mrope_host.empty()) vis_set(b, {}, false, e);
    // a conversation that leaves its slot leaves its state too (a lazily backed slot's memory goes back with its cells):
    // the fold lets go of the slot first, and nothing replays its pending rows into memory that is gone
    if (positions <= 0 && ver.fold_on()) {
        if (solo_bound_ != nullptr && solo_b_ == b) solo_leave(e);   // its solo windows end with it
        e.clear();
        if (!commit_settle(e) || !ver.wait_commit(e)) basalt::log::error("basalt serve", "slot %d's release: %s", b, e.c_str());
        e.clear();
        if (!ver.fold_release(b, e)) basalt::log::error("basalt serve", "slot %d's release: %s", b, e.c_str());
        e.clear();
    }
    if (kv_floor <= 0) return;
    // A prompt's loan is out (a read between its batched part and its window part, which parks idle conversations for
    // it): the KV cannot move until the loan is back. The trim waits for it (trims_due_apply), so a parked conversation's
    // cells go back to the expert cache then instead of staying backed for a conversation the slot no longer holds.
    bool lent = false;
    for (const PfPart& p : pf_parts) lent = lent || !p.lent.empty();
    if (b >= 0 && lent) {
        if (trim_due_.size() <= (size_t) b) trim_due_.resize((size_t) b + 1, -1);
        trim_due_[(size_t) b] = positions;
        return;
    }
    if ((size_t) b < trim_due_.size()) trim_due_[(size_t) b] = -1;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        e.clear();
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        const int64_t keep = positions <= 0 ? 0 : o.batch > 0 ? cells_needed(u, positions) : positions + kKvGrowCells;
        if (!kv_release_side(kv_side(k), u, keep, e, false, positions <= 0 && b > 0)) {
            // the string carries its own "elastic KV: " prefix when it has one; errors that never had it - an
            // "expert loan residency:" refusal, say - keep the wrapper's context
            if (e.rfind("elastic KV:", 0) != 0) e.insert(0, "elastic KV: ");
            basalt::log::warn("basalt serve", "%s", e.c_str());
        }
    }
    regrow_due_ = true;
}

// whether a trim waits for a loan to come back
bool Engine::trims_due() const {
    for (const int64_t keep : trim_due_)
        if (keep >= 0) return true;
    return false;
}

// the cache maps its tail again where the cells left room, on every side (best effort: a side that fails is logged, the others still map)
// the trims a loan held back, once it is back (between rounds and before a slot backs cells)
void Engine::trims_due_apply() {
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) return;
    for (size_t b = 0; b < trim_due_.size(); ++b) {
        if (trim_due_[b] < 0) continue;
        const int64_t keep = trim_due_[b];
        trim_due_[b] = -1;
        slot_kv_trim((int) b, keep);
    }
}

void Engine::room_take() {
    if (loan_return_.state.active()) return;   // keep the return's slot addresses fixed until it lands
    if (!stages.empty() && !pending.empty()) return;   // a swap in flight owns its slot: regrow after it lands (regrow_due_ stays set)
    if (!regrow_due_) {
        // one card: an earlier regrow fell short of the evicted experts (no room then). Try again now and then, and only
        // with no read open and no loan out, so the retry never moves the cache under a prompt's layout.
        if (!regrow_short_ || --regrow_wait_ > 0) return;
        regrow_wait_ = kRegrowRetryRounds;
        if (!reading_claims.empty()) return;
        for (const PfPart& p : pf_parts)
            if (!p.lent.empty()) return;
    }
    // a prompt's loan is out between its parts: its experts are not home yet, so regrow waits (regrow_due_ stays set)
    for (const PfPart& p : pf_parts)
        if (!stages.empty() && !p.lent.empty()) return;
    bool all = true;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        std::string e;
        if (!cache_regrow_side(kv_side(k), e)) {
            all = false;
            basalt::log::warn("basalt serve", "%s", e.c_str());
        }
    }
    regrow_due_ = !stages.empty() && !all;   // a split side that failed stays due, so the next room_take retries it
    // A single card retries while its slots still need their experts, including failed refills after a successful map.
    const bool was_short = regrow_short_;
    regrow_short_ = stages.empty() && xcache.segmented() && !vram_evicted.empty() &&
                    (xcache.mapped_bytes() < xcache.full_bytes() || regrow_refill_due(vram_evicted, xcache.slots()));
    if (regrow_short_ && (!was_short || regrow_wait_ <= 0)) regrow_wait_ = kRegrowRetryRounds;
    if (was_short && !regrow_short_)
        basalt::log::info("basalt serve", "elastic KV: the expert cache is whole again after a deferred regrow (%lld slots)",
                          (long long) xcache.slots());
}

// the most VRAM any one side's device is short of for slot b's grow and any evicted expert-cache tail
// (each device has its own room, so the sides do not add up)
uint64_t Engine::slot_room_wanted(int b, int64_t positions) {
    if (kv_floor <= 0) return 0;
    uint64_t want = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        int64_t add = 0;
        if (o.batch <= 0 || cells_needed(u, positions) > basalt::core::session_kv_cells(u)) {
            const int64_t cells = o.batch > 0 ? slot_cells(u, positions) : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
            add = std::max<int64_t>(0, kv_fresh_bytes(sd, u, cells));   // (a held floor's free pages need no room)
        }
        const int64_t unmapped =
            sd.cache->segmented() && sd.cache->mapped_bytes() < sd.cache->full_bytes() && !sd.evicted->empty()
                ? (int64_t) (sd.cache->full_bytes() - sd.cache->mapped_bytes())
                : 0;
        const int64_t need = add + unmapped;
        if (need <= 0) continue;
        const basalt::core::OnDevice on(sd.dev);
        const int64_t room = room_above_reserve(k);
        if (need > room) want = std::max<uint64_t>(want, (uint64_t) (need - room));
    }
    return want;
}

int64_t Engine::room_above_reserve(int side) const {
    return std::max<int64_t>(0, read_kv_vram_room(side, ((int64_t) o.vram_reserve_mib << 20) + pool_headroom()));
}


int Engine::slot_kv_fits_after(int b, int64_t positions, int freed_b) {
    if (kv_floor <= 0) return -1;
    std::vector<basalt::core::KvCardNeed> cards;
    cards.reserve(stages.size() + 2);
    const uint64_t gran = std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
    const uint64_t ring_need = df_on && !dflash2.has_rings(b) ? (dflash2.ring_set_bytes() + gran - 1) / gran * gran : 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        const basalt::core::SessionState& u = stage_state((size_t) k, b);
        const basalt::core::SessionState& u_freed = stage_state((size_t) k, freed_b);
        const int64_t had = basalt::core::session_kv_cells(u);
        const int64_t need_cells = cells_needed(u, positions);
        const uint64_t kv_need = need_cells > had ? basalt::core::session_kv_grow_bytes(u, need_cells) : 0;
        const uint64_t kv_freed = basalt::core::session_kv_reclaimable_bytes(u_freed, 0);
        const int64_t read_new = std::max<int64_t>(0, need_cells - had);
        const int64_t base_floor = cache_floor_slots_side(sd);
        const int64_t split_floor = k == 0 && o.batch > 1 ? split_floor_slots() : 0;
        const int peers_now = k == 0 && o.batch > 1 ? peers_with_cells(sd, u) : 0;
        const int freed_peer = &u_freed != &u && basalt::core::session_kv_cells(u_freed) > 0 ? 1 : 0;
        const int peers_after = std::max(0, peers_now - freed_peer);
        const int64_t floor_now = admission_floor_slots(base_floor, split_floor, read_new, kReadCells, peers_now);
        const int64_t floor_after = admission_floor_slots(base_floor, split_floor, read_new, kReadCells, peers_after);
        const uint64_t spare_now = (uint64_t) kv_spare_bytes(sd, floor_now);
        const uint64_t spare_after = (uint64_t) kv_spare_bytes(sd, floor_after);
        const uint64_t extra_floor = spare_after > spare_now ? spare_after - spare_now : 0;
        if (k == 0 && ring_need > 0) {
            if (sd.cache->segmented()) {
                // Drafter rings allocate via graph_room_side: driver VRAM only (never KV floor pages) and no cache
                // eviction while resident peers remain.
                const int64_t base_vram = read_kv_vram_room(0, (int64_t) o.vram_reserve_mib << 20);
                const int64_t cache_spare = (int64_t) gran * basalt::program::kv_cache_spare_granules(
                    sd.cache->mapped_bytes(), (int64_t) gran, std::min<int64_t>(base_floor, sd.cache->full_slots()),
                    [&](int64_t keep) { return sd.cache->slots_after_shrink(keep); });
                const int res_now = resident_peers_side(sd, u);
                const int res_after = res_now > 0 ? std::max(0, res_now - freed_peer) : 0;
                const uint64_t ring_now = (uint64_t) std::max<int64_t>(0, base_vram + (res_now == 0 ? cache_spare : 0));
                const uint64_t ring_after_cache = (uint64_t) std::max<int64_t>(0, base_vram + (res_after == 0 ? cache_spare : 0));
                uint64_t freed_vram = kv_freed;
                if (!kv_pools.empty() && kv_pools[0]->reservoir.active() && kv_pools[0]->reservoir.floor_bytes() > 0) {
                    const uint64_t owned_b = kv_pools[0]->reservoir.owned_bytes(), floor_b = kv_pools[0]->reservoir.floor_bytes();
                    freed_vram = std::min(kv_freed, owned_b > floor_b ? owned_b - floor_b : 0);
                }
                cards.push_back({ring_need, ring_now,
                                 (ring_after_cache > ring_now ? ring_after_cache - ring_now : 0) + freed_vram});
            }
            if (kv_need > 0) cards.push_back({kv_need + ring_need, spare_now, extra_floor + kv_freed});
        } else {
            cards.push_back({kv_need, spare_now, extra_floor + kv_freed});
        }
    }
    return basalt::core::kv_pool_fits_after(cards.data(), cards.size());
}

// ---- the running state and the cells
//
// A layer split's later stages hold their layers' part of a slot's conversation on their own cards: their GDN rows,
// indexer tails and cells are saved and restored with the main card's, or a restore leaves them holding the conversation
// the slot served last.

// stage k's part of slot b's running state: its GDN rows, the PLE's history (on the main card, where the PLE block runs)
// and each of its layers' indexer tail
bool Engine::stage_regions(size_t k, int b, std::vector<basalt::core::DeviceRegion>& out, std::string& e) {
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

size_t Engine::running_bytes(int b) {
    size_t n = kHeadBytes;
    std::vector<basalt::core::DeviceRegion> r;
    std::string err;
    for (size_t k = 0; k <= stages.size(); ++k) {
        if (!stage_regions(k, b, r, err)) return 0;
        n += basalt::core::RunningState::sum(r);
    }
    if (tp.active) {
        if (!tp_regions(b, r, err)) return 0;
        n += basalt::core::RunningState::sum(r);
    }
    return n;
}

// every card idle: the windows' commit has landed on the main card, and a later stage's work on its own
bool Engine::cards_idle(const char* what, std::string& e) {
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string(what) + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (tp.active) {
        const basalt::core::OnDevice on1(tp.dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string(what) + " (TP rank 1): " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

// the head holds the PLE hash's last two tokens; the regions: the main card's part, then each later stage's on its card
bool Engine::slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e) {
    solo_leave(e);
    if (!slot_kv_usable_all(b, e)) return false;
    if (!save && kv_floor > 0) {
        const int64_t need = std::max<int64_t>(pos, 1);
        for (size_t k = 0; k <= stages.size(); ++k) {
            const int64_t have = basalt::core::session_kv_cells(stage_state(k, b));
            if (have >= 0 && have < need) {
                e = "running state: slot " + std::to_string(b) + " is not backed through position " + std::to_string(pos);
                return false;
            }
        }
    }
    // the last window's commit lands before a restore too, not only before a save: with a drafter decode_kept leaves it open,
    // and on a layer split the later stages commit at the settle.  Left to the next read, the old window's last rows went
    // into the state the checkpoint had just put back on those cards
    if (!pipe_land(e) || !commit_settle(e)) return false;
    basalt::core::SessionState& u = slot_state(b);
    if (save && (!ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !cards_idle("running state", e)))
        return false;   // every stream is idle
    if (save && !gdn_current(b, "save", false, e)) return false;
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
    if (tp.active) {
        if (!tp_regions(b, s.peer_regions, e)) return false;
        s.peer_stream = tp.stream;
        s.peer_device = tp.dev;
    }
    return true;
}

Result Engine::slot_running_restored(int b, int64_t pos, const uint8_t* head) {
    std::string e;
    solo_leave(e);
    if (const Result pr = privatize_slot(b, pos, true); !pr.ok()) return pr;
    if (const Result br = ensure_slot_backed(b, pos); !br.ok()) return br;
    basalt::core::SessionState& u = slot_state(b);
    std::memcpy(u.ple_prev, head, 2 * sizeof(int32_t));
    if (tp.active) std::memcpy(tp_slot_state(b).ple_prev, head, 2 * sizeof(int32_t));
    if (!mrope_host.empty()) {   // the slot's pictures as the checkpoint held them
        int32_t n = 0;
        std::memcpy(&n, head + 2 * sizeof(int32_t), sizeof n);
        std::vector<VisImg> imgs((size_t) std::clamp<int32_t>(n, 0, kVisMaxImages));
        if (!imgs.empty()) std::memcpy(imgs.data(), head + 3 * sizeof(int32_t), imgs.size() * sizeof(VisImg));
        // a picture's rows past `pos` are still to be read: the rows of the table; else the shift
        const bool rows = std::any_of(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start + im.n > pos; });
        if (!vis_set(b, std::move(imgs), rows, e)) return {Status::Error, e};
    }
    // the indexer's spare pooled row is a copy of the partial block's dead keys, on every stage
    const size_t row = (size_t) pos / (size_t) basalt::kernels::qsa_real_shapes().idx_block;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& t = stage_state(k, b);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, t, z, e)) return {Status::Error, e};
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; z.dead > 0 && j < t.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = t.qsa_states[t.qsa_ord0 + j];
            if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) st.idx_pooled_stride, st.idx_dead, z.dead, cudaMemcpyDeviceToDevice,
                                k == 0 ? nullptr : stages[k - 1]->stream) != cudaSuccess) {
                e = std::string("running state: ") + cudaGetErrorString(cudaGetLastError());
                return {Status::Error, e};
            }
        }
    }
    if (tp.active) {
        const basalt::core::SessionState& t = tp_slot_state(b);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, t, z, e)) return {Status::Error, e};
        const basalt::core::OnDevice on1(tp.dev);
        for (int64_t j = 0; z.dead > 0 && j < t.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = t.qsa_states[t.qsa_ord0 + j];
            if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) st.idx_pooled_stride, st.idx_dead, z.dead, cudaMemcpyDeviceToDevice,
                                tp.stream) != cudaSuccess) {
                e = std::string("running state (TP rank 1): ") + cudaGetErrorString(cudaGetLastError());
                return {Status::Error, e};
            }
        }
    }
    if (!cards_idle("running state", e) || !ver.fold_restored(b, e)) return {Status::Error, e};
    return {};
}

bool Engine::gdn_current(int b, const char* why, bool writes, std::string& e) {
    return !ver.fold_on() || ver.fold_settle(&b, 1, why, writes, e);
}

// a restore writes the slot's state: every stream idle first, then the fold holds the slot until slot_running_restored
bool Engine::slot_restore_begin(int b, std::string& e) {
    if (!ver.fold_on()) return true;
    solo_leave(e);
    return commit_settle(e) && ver.wait_commit(e) && cards_idle("running state", e) && ver.fold_restore_begin(b, e);
}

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
    if (!pipe_land(e) || !commit_settle(e)) return {Status::Error, e};   // as slot_running_state: an open commit writes the indexer's rows
    size_t layers = 0;
    for (size_t k = 0; k <= stages.size(); ++k) layers += (size_t) stage_state(k, b).qsa_alloc;
    if (tp.active) layers += (size_t) tp_slot_state(b).qsa_alloc;
    if (kv.size() != layers + (draft_cells() ? 1 : 0)) return {Status::Error, "cells of another layout"};
    const int64_t prev_cells = slot_backed_cells(b);
    if (!drop_shared_slot(b, e)) return {Status::Error, e};
    if (const Result r = slot_kv_back_floor(b, positions, prev_cells); !r.ok()) return r;
    if (!cards_idle("restoring cells", e)) return {Status::Error, e};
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
    if (!pipe_land(e) || !commit_settle(e)) return {Status::Error, e};   // as slot_restore_cells
    basalt::core::SessionState& u = slot_state(b);
    const size_t layers = (size_t) u.qsa_alloc + (draft_cells() ? 1 : 0);
    if (shapes.size() != layers || kv.layers() != layers) return {Status::Error, "cells of another layout"};
    const int64_t prev_cells = slot_backed_cells(b);
    if (!drop_shared_slot(b, e)) return {Status::Error, e};
    if (const Result r = slot_kv_back_floor(b, positions, prev_cells); !r.ok()) return r;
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
    if (!basalt::core::conversation_kv_restore(kv, to, g, positions, e)) return {Status::Error, e};
    if (draft_cells()) {   // as slot_restore_cells: the main sequence holds the image's cells from its held_from
        mtp.restored_main(positions, shapes.back().held_from);
        if (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)) return {Status::Error, e};
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return {Status::Error, e};
    }
    if (solo_rule_slot_ == b || solo()) reset_solo_rule(-1);
    if (df_on) dflash2.forget_before(b, 0);
    return {};
}

void Engine::slot_set_history(int b, const int32_t* tokens, int64_t n) {
    { std::string e; solo_leave(e); }
    basalt::core::SessionState& u = slot_state(b);
    u.ple_prev[0] = n >= 2 ? tokens[n - 2] : -1;
    u.ple_prev[1] = n >= 1 ? tokens[n - 1] : -1;
    if (tp.active) {
        basalt::core::SessionState& u1 = tp_slot_state(b);
        u1.ple_prev[0] = u.ple_prev[0];
        u1.ple_prev[1] = u.ple_prev[1];
    }
}

}  // namespace basalt::models::qwen4exp::serve
