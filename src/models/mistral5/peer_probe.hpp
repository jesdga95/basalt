// src/models/mistral5/peer_probe.hpp - how long each second card takes for the same expert work, so that the experts a layer
// sends to the second cards can be dealt by what each card can do (core::policy::peer_speeds, split_homes_by_speed).
#pragma once

#include <string>
#include <vector>

namespace basalt::models::mistral5 {

/// The seconds each of `devices` takes for one window of kPeerRows rows' expert work: about as many pairs, on as many experts,
/// as a second card sees at that width, through the same kernels the card runs a window with, on weights made up for the
/// purpose (the card's own memory, freed before this returns). The median of five timed runs after warm-up. Empty, with the
/// reason in `why`, when the work could not be set up or run on a card: nothing is then known about the cards' speeds.
std::vector<double> peer_probe_seconds(int n_latent, int n_ff_exp, int n_expert, int n_used, float clamp, const std::vector<int>& devices,
                                       std::string& why);

}  // namespace basalt::models::mistral5
