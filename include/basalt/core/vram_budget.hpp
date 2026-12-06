// include/basalt/core/vram_budget.hpp - --vram-budget-mib: the engine's own VRAM cap on the primary card.
//
// With the budget on the engine plans from the budget minus what it already holds (its own VRAM since the
// start's baseline), beside whatever VRAM other programs use.  The free-VRAM readings at the planning sites
// become the budget's remaining; the VRAM reserve (--vram-reserve-mib) stays a margin beside what the planning
// sites allocate, exactly as it does against the card's free VRAM.  The budget never raises the reserve: it only
// lowers what the engine may take.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::core {

/// The VRAM budget (--vram-budget-mib, in bytes; 0 = off) and whether it is on.
void set_vram_budget(uint64_t bytes);
bool vram_budget_on();
uint64_t vram_budget_bytes();

/// The budget's baseline capture on the primary card (after GPU selection, before any weight allocation): one
/// cudaMemGetInfo reading of the primary card's free VRAM.  False when the start must be refused, with the reason
/// in `err`: with a budget set the reading is unreadable, or the budget exceeds the card's total VRAM (both named).
bool init_vram_budget(int primary_device, std::string& err);

/// The VRAM the engine holds on the primary card since the baseline (bytes; 0 when the reading is unknown).
uint64_t own_vram(bool* known = nullptr);

/// The VRAM the engine may use on the currently selected CUDA device (bytes):
/// - budget on and this is the primary card: the budget minus own_vram() (the budget's remaining);
/// - budget on but this card is not the one the budget covers, or budget off: the device's free VRAM, host-truth
///   (the readings the planning sites took before the budget existed).
/// `known` is false when the reading is unreadable.
uint64_t vram_room(bool* known = nullptr);

/// The refusal line every planning site reports when the VRAM reading is unreadable:
/// "<who>: cannot query the free device memory: <the fault>" - the fault is what the failed `vram_room` reading
/// recorded (the CUDA call, its error and the card, worded like `device_memory`'s `why`), never CUDA's cleared
/// error.
std::string vram_room_refusal(const std::string& who);

}   // namespace basalt::core
