// src/models/museglimmer/image_pair_plan.hpp - admission for two independent large picture encoders.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace basalt::models::museglimmer {

struct ImagePairRoom {
    int first_patches = 0;
    int second_patches = 0;
    int max_patches = 0;
    int combined_patches = 0;
    uint64_t first_region = 0;
    uint64_t second_region = 0;
    uint64_t first_scratch = 0;
    uint64_t first_free = 0;
    uint64_t first_lend = 0;
    uint64_t first_spare = 0;
    uint64_t second_free = 0;
    uint64_t second_spare = 0;
};

inline bool needs_independent_image_pair(int first, int second, int max_each, int combined) {
    return first > 0 && second > 0 && max_each > 0 && combined > 0 && first <= max_each && second <= max_each &&
           first > combined - std::min(second, combined);
}

// Walk the tower's greedy groups. Only adjacent single-picture passes may become a pair.
// A picture that fits beside its neighbour stays in that combined pass, even at the tail.
inline std::vector<size_t> independent_image_pairs(std::span<const int> patches, int max_each, int combined) {
    std::vector<size_t> pairs;
    if (max_each < 1 || combined < 1) return pairs;
    bool pending = false;
    for (size_t i = 0; i < patches.size();) {
        const size_t begin = i;
        int held = 0;
        do {
            const int n = patches[i];
            if (n < 1 || n > max_each) return {};
            if (i > begin && n > combined - held) break;
            held += n;
            ++i;
        } while (i < patches.size());
        const bool single = i == begin + 1;
        if (single && pending) {
            pairs.push_back(begin - 1);
            pending = false;
        } else {
            pending = single;
        }
    }
    return pairs;
}

inline bool pair_session(bool one_session, int cards, bool distinct_devices, bool staged) {
    return one_session && cards == 2 && distinct_devices && staged;
}

inline bool admit_image_pair(const ImagePairRoom& r) {
    if (!needs_independent_image_pair(r.first_patches, r.second_patches, r.max_patches, r.combined_patches) ||
        r.first_region < 1 || r.second_region < 1)
        return false;
    if (r.first_region > r.first_scratch) {
        if (r.first_lend > std::numeric_limits<uint64_t>::max() - r.first_free ||
            r.first_spare > std::numeric_limits<uint64_t>::max() - r.first_region ||
            r.first_free + r.first_lend < r.first_region + r.first_spare)
            return false;
    }
    if (r.second_spare > std::numeric_limits<uint64_t>::max() - r.second_region) return false;
    return r.second_free >= r.second_region + r.second_spare;
}

enum class ImageOrder { Decline, Forward, Reverse };

inline ImageOrder image_order(ImagePairRoom& r) {
    if (admit_image_pair(r)) return ImageOrder::Forward;
    // Only the first card can borrow prompt storage. Try both assignments before declining.
    std::swap(r.first_patches, r.second_patches);
    std::swap(r.first_region, r.second_region);
    if (admit_image_pair(r)) return ImageOrder::Reverse;
    return ImageOrder::Decline;
}

}  // namespace basalt::models::museglimmer
