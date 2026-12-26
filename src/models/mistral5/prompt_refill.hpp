// Two staging banks. A prefix of the even bank may become the drafter's
// allocation after its last use. Both allocations have independent read pads.
#pragma once
#include <array>
#include <cstdint>
#include <cstddef>

namespace basalt::models::mistral5 {

struct PromptRefill {
    static constexpr int experts = 512, layer = 28;
    static constexpr uint64_t bytes = 3342336;
    std::array<const uint8_t*, experts> host{};
    int count = 0;

    // Only an unchanged, fully pinned draft map can be adopted. A source
    // pointer is valid throughout a solo staged pass with no tier lending.
    template<class Tier>
    bool plan(Tier& tier, int bank) {
        count = 0;
        if (bank <= 0 || bank > experts || tier.closed_wanted(0)) return false;
        int n = 0;
        for (int e = 0; e < experts; ++e) {
            host[e] = nullptr;
            if (tier.locate(layer, e).dev) continue;
            host[e] = tier.pinned_blob(layer, e);
            if (!host[e] || ++n > bank) return false;
        }
        count = n;
        return n != 0;
    }

    // The first allocation holds [0,count). The rest is one contiguous
    // range, including the entire odd bank. count==0 is the normal layout.
    uint8_t* ptr(uint8_t* first, uint8_t* rest, int bank, int b, int k, uint64_t stride) const {
        const int i = b * bank + k;
        return i < count ? first + i * stride : rest + (i - count) * stride;
    }

    // A checkpoint may leave the reply header for a second read. When
    // only window rows remain they do not use the two staging banks.
    static bool final_pass(int rows, int64_t consumed, int part, int total, bool more,
                           int64_t after, int next, int window_limit) {
        return rows >= 8192 && consumed >= rows && consumed <= part && part <= total &&
               more == (part < total) && after == 0 && next == 0 &&
               total - consumed <= window_limit;
    }
};

}  // namespace basalt::models::mistral5
