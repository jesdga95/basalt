// src/models/qwen4exp/serve/tier_profile.cpp - tier profile operations.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "engine.hpp"

#include <functional>

namespace basalt::models::qwen4exp::serve {

// write the learned profile (between requests and at QUIT: a prompt's lent slots are back by then).  A swap
// still in flight counts as done - its expert is resident once the copy lands.  `why`: for the log.
void Engine::save_profile(const char* why) {
    if (heat.empty()) return;
    std::vector<uint8_t> resident(host_res.size(), 0);
    for (size_t i = 0; i < host_res.size(); ++i) resident[i] = host_res[i] >= 0;
    for (const auto& p : pending) resident[(size_t) p.first] = 1;
    std::string e;
    const auto ranked = basalt::core::rank_learned_profile(g.n_layers, g.n_expert, resident, heat,
                                                           profile_loaded);
    if (basalt::core::write_expert_profile(o.expert_profile_save, g.n_layers, g.n_expert, ranked, e))
        basalt::log::info("basalt serve", "expert profile saved to %s (%s)", o.expert_profile_save.c_str(),
                     why);
    else
        basalt::log::warn("basalt serve", "the expert profile was not saved: %s", e.c_str());
    profile_saved_at = Clock::now();
}

}  // namespace basalt::models::qwen4exp::serve
