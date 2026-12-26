#include "models/museglimmer/image_pair_plan.hpp"

#include <cstdio>
#include <limits>

using namespace basalt::models::museglimmer;

int main() {
    ImagePairRoom r{9000, 8000, 16000, 16000, 10, 20, 10, 0, 0, 0, 120, 100};
    int fail = 0;
    const auto check = [&](bool want, const char* name) {
        const bool got = admit_image_pair(r);
        if (got != want) std::printf("FAIL %s\n", name), ++fail;
    };
    const auto groups = [&](std::vector<int> patches, std::vector<size_t> want) {
        if (independent_image_pairs(patches, 16, 16) != want) {
            std::printf("FAIL: planned pairs for %zu pictures\n", patches.size());
            ++fail;
        }
    };
    groups({}, {});
    groups({16}, {});
    groups({16, 16}, {0});
    groups({16, 16, 16, 16}, {0, 2});
    groups({16, 16, 16, 16, 16}, {0, 2});
    groups({16, 12, 4}, {});
    groups({4, 12, 16, 16, 8, 8, 16, 16}, {2, 6});
    groups({16, 4, 4, 4, 4, 16}, {});
    groups({16, 16, 0}, {});
    groups({17, 16}, {});
    groups(std::vector<int>(32, 16), {0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30});
    check(true, "two large pictures with exact room");
    r.first_patches = 8000;
    check(false, "pictures that fit one tower pass");
    r.first_patches = 9000;
    r.second_patches = 16001;
    check(false, "picture exceeds the tower limit");
    r.second_patches = 8000;
    r.combined_patches = 8000;
    check(true, "each picture fits alone when the combined workspace is narrower");
    r.combined_patches = 16000;
    r.first_scratch = 9;
    check(false, "first region does not fit reserved scratch");
    r.first_free = 4;
    r.first_lend = 8;
    r.first_spare = 2;
    check(true, "first region fits after its prompt allocation is lent");
    r.first_free = r.first_lend = r.first_spare = 0;
    r.first_scratch = 10;
    r.second_free = 119;
    check(false, "second card preserves its spare");
    r.second_free = 120;
    if (!pair_session(true, 2, true, true) || pair_session(false, 2, true, true) || pair_session(true, 1, true, true) ||
        pair_session(true, 2, false, true) || pair_session(true, 2, true, false))
        ++fail;
    r.first_scratch = 0;
    r.first_free = 1;
    r.first_lend = 11;
    r.first_spare = 2;
    check(true, "exact fit after lending");
    r.first_region = std::numeric_limits<uint64_t>::max();
    check(false, "first region and spare overflow");
    r.first_region = 10;
    r.first_free = std::numeric_limits<uint64_t>::max();
    r.first_lend = 1;
    check(false, "free room and lent bytes overflow");
    r.first_scratch = 10;
    r.second_region = std::numeric_limits<uint64_t>::max();
    r.second_spare = 1;
    check(false, "region and spare overflow");
    ImagePairRoom alt{8000, 9000, 16000, 16000, 10, 20, 20, 0, 0, 0, 110, 100};
    if (image_order(alt) != ImageOrder::Reverse || alt.first_patches != 9000 || alt.second_region != 10) ++fail;
    if (image_order(alt) != ImageOrder::Forward) ++fail;
    alt.second_free = 109;
    if (image_order(alt) != ImageOrder::Decline) ++fail;
    std::printf("image_pair_plan_test: %s\n", fail ? "FAILED" : "ok");
    return fail ? 1 : 0;
}
