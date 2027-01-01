// Checkpoint boundaries for long prefixes shared by simultaneous requests.
#include "state.hpp"
#include "prefix_anchor.hpp"

namespace basalt::program::serve {

std::vector<int64_t> Runtime::shared_prompt_cuts(const std::vector<int32_t>& ids) {
    const int64_t minimum = prefix_min();
    if (minimum <= 0) return {};
    if ((int64_t) ids.size() <= minimum) return {};
    // Cut only at boundaries shared with other currently held prompts, so a lone
    // request keeps its ordinary prompt chunking unchanged.
    std::vector<int64_t> cuts;
    std::lock_guard<std::mutex> lock(gent_mu);
    for (const auto& [handle, prompt] : prompts) {
        (void) handle;
        const int64_t shared = shared_start(ids.data(), (int64_t) ids.size(),
                                            prompt.ids.data(), (int64_t) prompt.ids.size());
        const int64_t last = (int64_t) std::min(ids.size(), prompt.ids.size()) - 1;
        const int64_t end = std::min(shared, last);
        if (end >= minimum && end < (int64_t) ids.size() - 1) cuts.push_back(end);
    }
    std::sort(cuts.begin(), cuts.end());
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
    // The ordinary checkpoint pool still owns the bound; leave room for the turn.
    const size_t keep = (size_t) o.prompt_cache - 1;
    if (cuts.size() > keep) cuts.erase(cuts.begin() + 1, cuts.end() - (std::ptrdiff_t) (keep - 1));
    return cuts;
}

}  // namespace basalt::program::serve
