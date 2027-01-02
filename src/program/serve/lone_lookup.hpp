// A waiting or partially admitted slot can be absent from the scheduler's ready list.
#pragma once

namespace basalt::program::serve {

template<class Slots> bool only_decoder(const Slots& slots, int b, bool admitting) {
    const auto& selected = slots[b];
    if (admitting || !selected.active || selected.partial) return false;
    for (const auto& sl : slots)
        if (&sl != &selected && (sl.active || sl.partial)) return false;
    return true;
}

}  // namespace basalt::program::serve
