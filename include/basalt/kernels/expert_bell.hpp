// include/basalt/kernels/expert_bell.hpp - a decode window's hand-off of the routed-expert pairs off the card to the host:
// the card rings a doorbell in mapped memory once a layer's choices and inputs are out, the host computes those pairs into
// mapped rows, and the card's merge takes them once the host's ticket is done (core/tier_experts.hpp drives both ends).
#pragma once

#include <cstdint>

namespace basalt::kernels {

constexpr int kBellRows = 16;     ///< rows of a window one hand-off takes at most
constexpr int kBellPairs = 128;   ///< (row, slot) pairs of a window one hand-off takes at most

/// The hand-off's words (mapped host memory): `ring` is 1 | layer << 8 | rows << 16 once a layer's rows and choices are
/// out, `ticket` its sequence number; the host sets `done` to the ticket once the rows of the pairs off the card are in;
/// `abort` (non-zero) releases every wait.
struct MoeBell {
    alignas(64) uint32_t ring;
    uint32_t ticket;
    alignas(64) uint32_t done;
    uint32_t abort;
};

/// When a pair's expert is off the card (tab[e] == 0): advances `seq` (device), publishes the choices to ids_m and the
/// experts' inputs of the rows with such a pair to x_m (width floats each, mapped): xr[r] * w, or xr[r] when `w` is null.
/// Then the ticket and the ring.  rows <= kBellRows, rows * k <= kBellPairs, layer <= 255.
void moe_ring(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* xr, const float* w, int width,
              int layer, float* x_m, int32_t* ids_m, MoeBell* bell, uint32_t* seq, void* stream);
/// Pair p off the card takes row p of `host_rows` (mapped) into row p of `out` once the bell's done matches `seq`; the
/// card's pairs stay.
void moe_merge(const int32_t* ids, int rows, int k, const unsigned long long* tab, const float* host_rows, float* out, int width,
               MoeBell* bell, const uint32_t* seq, void* stream);

}  // namespace basalt::kernels
