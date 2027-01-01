#pragma once

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp::serve {

constexpr int prompt_store(bool batch_spec, int slot, int main_store) {
    return batch_spec ? slot : main_store;
}

// Whether image encoding yields decode turns between pictures: allowed on a single-stage main card
// (with or without a single peer card), disallowed for layer split, tensor parallel, and multi-peer.
constexpr bool allow_between_images_encode_turns(bool multi_gpu, bool tp_active, bool has_xpeers) {
    return !multi_gpu && !tp_active && !has_xpeers;
}

// The positions a slot backs before a part of its prompt is read: the whole of what is left of the prompt, not this
// part's end. A later part finds the cells in place, while the cache slots an earlier one borrowed are still out.
constexpr int64_t read_positions(int64_t pos, int64_t n_tokens, int64_t total_tokens) {
    return pos + std::max(n_tokens, total_tokens);
}

// A part is read only into cells its slot backs. Admission backs them, but what comes between it and the read may give
// shared pages back (a reset, a restore, a copy or a rewind of the slot). The K/V cannot move while a loan is out: a
// part that has to back cells gives the loan back first.
template <class Backed, class GiveBack, class Back>
bool read_backed(int64_t positions, bool lent, Backed backed, GiveBack give_back, Back back) {
    if (backed(positions)) return true;
    if (lent && !give_back()) return false;
    return back(positions);
}

// Verify windows stage offset + cell and capture the base table. Only prompt reads
// index by the raw cell and need the table itself moved to the slot's rows.
template <class SetSlotTable, class WindowRead, class PromptReader>
bool slot_read_with_mrope(bool window, bool own_table, SetSlotTable set_slot_table,
                          WindowRead read_window, PromptReader read_prompt) {
    if (window) return read_window();
    if (!own_table) return read_prompt();
    set_slot_table(true);
    struct Restore {
        SetSlotTable& set;
        ~Restore() { set(false); }
    } restore{set_slot_table};
    return read_prompt();
}

// The drafter's prompt prefill stages offset + cell, as a window does, and its prefill graphs keep the table
// pointer they were given. A picture read has the table moved to the slot's rows, so the prefill runs with the
// base put back and the slot's rows restored after: a graph captured under the moved pointer would bake it and
// read the row twice as far, past the table.
template <class SetTable, class Prefill>
bool drafter_prefill_at_base(int32_t slot_off, SetTable set_table, Prefill prefill) {
    if (slot_off != 0) set_table(0);
    const bool ok = prefill();
    if (slot_off != 0) set_table(slot_off);
    return ok;
}

template <class Prefill, class Drafter, class SetTable>
bool prompt_draft_kv_write(Prefill& sp, Drafter& mtp, int owner, int64_t first_needed, const float* rows,
                           const int32_t* next, int64_t n, int64_t cell0, std::string& err, int32_t slot_off, SetTable set_table) {
    const bool batched = sp.draft_kv(mtp, owner, first_needed, rows, next, n, cell0, err);
    if (!err.empty()) return false;
    return batched || drafter_prefill_at_base(slot_off, set_table, [&] {
        return mtp.prefill_store(owner, rows, next, n, cell0, err, first_needed);
    });
}

// Whether a single-card between-rounds prompt read keeps its borrowed expert-cache tail across
// intervening decode rounds instead of refilling and re-evicting those slots on every chunk.
// Every lent expert must have a RAM copy so decode windows never read a lent expert from disk.
constexpr bool keep_between_loan(bool reproducible, bool diag_fixed_experts, int adapt_swaps, bool turns,
                                 bool has_stages, bool has_peer, bool has_xpeers, bool tp_active, bool no_pool,
                                 bool loan_cpu_misses, size_t n_parts, bool has_lent, bool has_own,
                                 bool lent_in_ram) {
    return !reproducible && !diag_fixed_experts && adapt_swaps > 0 && !turns && !has_stages && !has_peer &&
           !has_xpeers && !tp_active && !no_pool && loan_cpu_misses && n_parts == 1 && has_lent && !has_own &&
           lent_in_ram;
}

}  // namespace basalt::models::qwen4exp::serve
