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
// LAB_PROMPT_POWER=4: the experts are judged by the sum of the fourth powers of their parts of the tokens' weights instead of the weight itself, and LAB_PROMPT_SKIP is a part of that
// sum: what is lost follows the fourth power, so many light uses matter less than one heavy one
inline int prompt_power() {
    static const int v = [] { const char* p = std::getenv("LAB_PROMPT_POWER"); return p != nullptr ? std::clamp(std::atoi(p), 1, 4) : 1; }();
    return v;
}
// the largest part of its own weight a word may lose, and the same for special marks and a conversation's first words
inline double prompt_loss() {
    static const double v = [] { const char* p = std::getenv("LAB_PROMPT_LOSS"); return p != nullptr ? std::atof(p) : 1.0; }();
    return v;
}
inline double prompt_mark() {
    static const double v = [] { const char* p = std::getenv("LAB_PROMPT_MARK"); return p != nullptr ? std::atof(p) : 0.0; }();
    return v;
}
// lab: LAB_TILES=1: a launch's tiles as wide as costs least; 2: that, and IQ1_S experts through their own kernels (iq1s_tiles.hpp), with those the card holds beside the staged ones of a launch
inline int lab_tiles() {
    static const int n = [] { const char* v = std::getenv("LAB_TILES"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}
// the width of the tiles (moe_mmq.hpp, Product::opt_rows) that costs least for a launch's experts: a tile costs a fixed part, its weights unpacked, and a part for each column, filled or not
// (us measured on a 16 GB card; only their ratio counts)
inline int64_t best_tile(const std::vector<int>& rows) {
    static const std::pair<double, double> c = [] {
        double a = 20.0, b = 1.0;
        if (const char* v = std::getenv("LAB_TILE_COST")) std::sscanf(v, "%lf,%lf", &a, &b);
        return std::make_pair(a, b);
    }();
    int64_t best = 0;
    double least = 0.0;
    for (int64_t w : {8, 16, 24, 32, 40, 48, 64, 80, 96, 112, 128}) {
        double all = 0.0;
        for (int r : rows) all += (double) ((r + w - 1) / w) * (c.first + c.second * (double) w);
        if (best == 0 || all < least) best = w, least = all;
    }
    return best;
}
inline int early_up_most() {
    static const int n = [] { const char* v = std::getenv("LAB_EARLY_UP"); return v != nullptr ? std::atoi(v) : 0; }();
    return n;
}
// lab: LAB_GUESS_DEPTH=N: the reads for the next layer's guessed experts wait behind the needed ones, with N pieces of 1 MB in flight at most: an expert that is needed all of a sudden stood behind up to 48 MB of guesses, 16 ms (0: as it was, one queue)
inline int guess_depth() {
    static const int n = [] { const char* v = std::getenv("LAB_GUESS_DEPTH"); return v != nullptr ? std::atoi(v) : 0; }();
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
