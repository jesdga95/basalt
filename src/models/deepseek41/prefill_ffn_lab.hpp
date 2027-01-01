// src/models/deepseek41/prefill_ffn_lab.hpp - lab: the switches that the files of a prompt's experts share.
#pragma once

#include "models/deepseek41/prefill_ffn_internal.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::deepseek41 {

// lab: see routed()
inline double prompt_skip() {
    static const double v = [] { const char* p = std::getenv("LAB_PROMPT_SKIP"); return p != nullptr ? std::atof(p) : 0.0; }();
    return v;
}
// lab: LAB_TILES=1: a launch's tiles as wide as costs least; 2: that, and IQ1_S experts through their own kernels (iq1s_tiles.hpp), with those the card holds beside the staged ones of a launch
inline int lab_tiles() {
    static const int n = [] { const char* v = std::getenv("LAB_TILES"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}
// the width of the tiles (moe_mmq.hpp, Product::opt_rows) that costs least for a launch's experts: a tile costs a fixed part, its weights unpacked, and a part for each column, filled or not
// (us measured on a 16 GB card; only their ratio counts)
inline int64_t best_tile(const std::vector<std::vector<int32_t>>& by, const int* used, int nb) {
    constexpr double kTile = 20.0, kColumn = 1.0;
    int64_t best = 0;
    double least = 0.0;
    for (int64_t w : {8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128}) {
        double all = 0.0;
        for (int q = 0; q < nb; ++q) all += (double) (((int64_t) by[(size_t) used[q]].size() + w - 1) / w) * (kTile + kColumn * (double) w);
        if (best == 0 || all < least) best = w, least = all;
    }
    return best;
}
inline int early_up_most() {
    static const int n = [] { const char* v = std::getenv("LAB_EARLY_UP"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}
inline int next_most() {
    static const int n = [] { const char* v = std::getenv("LAB_NEXT"); return v != nullptr ? std::atoi(v) : -1; }();
    return n;
}
// LAB_PROMPT_VOTES=N: while the cards work on a layer the drive reads the N experts of the next one, at most, that this layer's rows would weigh the heaviest there. More would stand in
// the way of what that layer turns out to need.
inline int prompt_votes_most() {
    static const int n = [] { const char* v = std::getenv("LAB_PROMPT_VOTES"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}

inline bool stage_ok(cudaError_t rc, std::string& err) {
    if (rc == cudaSuccess) return true;
    err = std::string("deepseek41: staging prompt experts: ") + cudaGetErrorString(rc);
    return false;
}

}  // namespace basalt::models::deepseek41
