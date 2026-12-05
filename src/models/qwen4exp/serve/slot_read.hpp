#pragma once

namespace basalt::models::qwen4exp::serve {

// Verify windows stage offset + cell and capture the base table. Only prompt reads
// index by the raw cell and need the table itself moved to the slot's rows.
template <class SetSlotTable, class WindowRead, class PromptRead>
bool slot_read_with_mrope(bool window, bool own_table, SetSlotTable set_slot_table,
                          WindowRead read_window, PromptRead read_prompt) {
    if (window) return read_window();
    if (!own_table) return read_prompt();
    set_slot_table(true);
    struct Restore {
        SetSlotTable& set;
        ~Restore() { set(false); }
    } restore{set_slot_table};
    return read_prompt();
}

}  // namespace basalt::models::qwen4exp::serve
