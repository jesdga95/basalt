// Reconstruct every output position from the streamed IQ batches, including a heavily skewed router.
#include "models/mistral5/prompt_iq.hpp"

#include <cstdio>
#include <random>

using namespace basalt::models::mistral5::iq;

static bool check(int rows, int slots, int entries) {
    constexpr int k = 10, experts = 512;
    std::mt19937 rng(123);
    std::vector<int32_t> choices(rows * k);
    for (int i = 0; i < rows * k; ++i) choices[i] = i % k == 0 ? 2 : 3 + (int) (rng() % (experts - 3));
    const auto home = [slots](int e) { return slots ? (Home) (e % 3) : Card; };
    auto plan = group_routes(choices, experts, k, slots, home, entries);
    std::vector<int> seen(rows * k), last(experts, -1);
    Home previous = Card;
    for (auto& g : plan.groups) {
        if (g.home < previous || g.n < 1 || g.n > (g.home == Card ? kGroup : slots) ||
            g.start[0] || g.start[g.n] > entries || g.start[g.n + 1] != g.start[g.n]) return false;
        previous = g.home;
        for (int j = 0; j < g.n; ++j) {
            int e = g.id[j];
            if (home(e) != g.home || g.start[j] >= g.start[j + 1]) return false;
            for (int a = g.first + g.start[j]; a < g.first + g.start[j + 1]; ++a) {
                int pos = plan.dst.at(a);
                if (choices.at(pos) != e || seen.at(pos)++ || plan.tok.at(a) != pos / k || pos <= last[e]) return false;
                last[e] = pos;
            }
        }
    }
    return std::count(seen.begin(), seen.end(), 1) == rows * k &&
           std::count(last.begin(), last.end(), -1) + plan.used == experts;
}

int main() {
    for (int slots : {0, 1, 31, kGroup})
        for (int rows : {1, 16, 320, 321, 512, 2048, 16384})
            for (int entries : {kFileEntries, kEntries, 256})
                if (!check(rows, slots, entries)) return 1;
    // A hot file expert should occupy one slot per full batch, including a final partial batch.
    const auto file = [](int) { return File; };
    const std::vector<int32_t> hot(kFileEntries + 1, 0);
    const auto plan = group_routes(hot, 1, 1, kGroup, file, kFileEntries);
    if (plan.groups.size() != 2 || plan.groups[0].n != 1 || plan.groups[0].start[1] != kFileEntries ||
        plan.groups[1].n != 1 || plan.groups[1].first != kFileEntries || plan.groups[1].start[1] != 1) return 1;
    try {
        group_routes({0, 512}, 512, 1, 0, [](int) { return Card; });
        return 1;
    } catch (const std::runtime_error&) {}
    std::puts("mistral5_prompt_iq_test: passed");
}
