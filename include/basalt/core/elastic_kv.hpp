// include/basalt/core/elastic_kv.hpp - the elastic KV's shared figures: the cells a session backs at start (more come out of
// the expert cache when a request needs them and go back when it does not), the start line that states the ceiling, and
// the word that tells the server how far a growing session state goes.
#pragma once

#include "basalt/log.hpp"

#include <cstdint>
#include <string>

namespace basalt::core {

constexpr int64_t kElasticKvBase = 32768;       ///< cells a session backs at start, with a context above it
constexpr int64_t kElasticKvBaseBatch = 4096;   ///< the same for each session of a model's slots

/// The start line: `cells` fit in `sessions` sessions (`full` at full context) before the expert cache reaches the
/// `floor_slots` slots a prompt chunk needs (`all_cards`: the sum over a layer split's cards).
inline void log_elastic_kv_ceiling(int64_t cells, int sessions, int64_t full, int64_t floor_slots, bool all_cards = false) {
    basalt::log::info("basalt serve", "elastic KV: about %lld cells fit in the %d session%s (%lld at full context) before the expert cache "
                      "reaches the %lld slots%s a prompt chunk needs",
                      (long long) cells, sessions, sessions == 1 ? "" : "s", (long long) full, (long long) floor_slots,
                      all_cards ? " (all cards)" : "");
}

/// The INFO word of a session whose state grows with its conversations, said at READY: the VRAM the state on `target`
/// (LoadProgress::cuda) can still take beyond what the load reported there (`basalt load: kv`), and the tokens its
/// sessions hold together then.  The server's `kv` line prints the ceiling from it.
inline std::string kv_room_word(const std::string& target, uint64_t bytes, int64_t tokens) {
    return "kv_room=" + target + ":" + std::to_string(bytes) + ":" + std::to_string(tokens);
}

}  // namespace basalt::core
