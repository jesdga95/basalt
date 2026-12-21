// include/basalt/core/green_ctx.hpp - half of the current card's SMs (a green context) and streams confined to it.
//
// Work on such a stream runs on the share's SMs only, whatever context is current: kernels, cuBLAS calls and graphs
// captured there keep the limit, and events and copies work across the share and the rest of the card as usual.
#pragma once

#include <string>

namespace basalt::core::green {

/// The most SMs at or under half of `card` that the card splits off: a multiple of `step`. 0: none, or fewer than `least`.
constexpr int half_share(int card, int step, int least) {
    const int n = card > 0 && step > 0 ? card / 2 / step * step : 0;
    return n >= least ? n : 0;
}

/// Makes the share on the current device, once per process. False, with `why`, when the toolkit or the driver has no green
/// contexts or the card cannot be split so.
bool init_half(std::string& why);
/// The SMs of the share (0: none).
int sms();
/// The SMs of the whole card (0 without a share).
int card_sms();
/// A new non-blocking stream confined to the share; null without a share or when the call fails.
void* stream();

}  // namespace basalt::core::green
