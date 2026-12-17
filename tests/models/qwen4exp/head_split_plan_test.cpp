// tests/models/qwen4exp/head_split_plan_test.cpp - the vocabulary head split rows from the cards rates and the peer link rate (host only).
#include "basalt/models/qwen4exp/decode/head_split.hpp"

#include <cstdio>

using basalt::models::qwen4exp::head_split_rows;

static int g_fail = 0;
#define CHECK(c)                                                                          \
    do {                                                                                  \
        if (!(c)) {                                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);             \
            ++g_fail;                                                                     \
        }                                                                                 \
    } while (0)

int main() {
    constexpr double kRb = 2176.0, kBw = 896e9;
    constexpr int kV = 248320;
    // a fast link and a short window: CUDA0 keeps the share the two streaming times give, in whole 256 row blocks
    CHECK(head_split_rows(kRb, kBw, kBw, 25e9, 3, kV) == 144640);
    // the same cards on a slow link with a full window: the two crossings dominate and the split is refused
    CHECK(head_split_rows(kRb, kBw, kBw, 7.2e9, 16, kV) == 0);
    // a slow link with a short window still splits, with CUDA0 keeping more rows than on the fast link
    CHECK(head_split_rows(kRb, kBw, kBw, 7.2e9, 3, kV) == 174592);
    // a peer whose memory bandwidth is a quarter of the main card takes no split
    CHECK(head_split_rows(kRb, kBw, kBw / 4, 25e9, 3, kV) == 0);
    // an unknown rate on either side refuses the split
    CHECK(head_split_rows(kRb, kBw, kBw, 0.0, 3, kV) == 0);
    CHECK(head_split_rows(kRb, 0.0, kBw, 25e9, 3, kV) == 0);
    CHECK(head_split_rows(kRb, kBw, 0.0, 25e9, 3, kV) == 0);
    // zero tokens prices as one token; a vocabulary under one block keeps no split
    CHECK(head_split_rows(kRb, kBw, kBw, 25e9, 0, kV) == head_split_rows(kRb, kBw, kBw, 25e9, 1, kV));
    CHECK(head_split_rows(kRb, kBw, kBw, 25e9, 3, 256) == 0);
    std::printf("head_split_plan_test: %s\n", g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
