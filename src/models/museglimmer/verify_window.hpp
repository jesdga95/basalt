// src/models/museglimmer/verify_window.hpp - the number of nodes a solo window verifies.
#pragma once

#include "basalt/kernels/dense_ops.hpp"

#include <algorithm>
#include <cstdint>

namespace basalt::models::museglimmer {

// The walk is best first. A prefix is a tree, and the sum of its nodes' path
// probabilities estimates how many drafts the target keeps. Compare tokens
// per window time, including the anchor, at a few reusable graph shapes.
class VerifyWindow {
    int64_t anchor_ = -1;
    int width_ = 0;
    bool verified_ = false;
    float forecast_ = 0, expected_ = 0, accepted_ = 0;

public:
    // A suffix lookup, a pruned tree or a forced row is not a drafter observation.
    void verified(int64_t pos, int rows) { verified_ = pos == anchor_ && rows == width_; }

    int select(int64_t pos, const kernels::DraftTree& tree) {
        if (pos < 8192 || tree.n_nodes != 16) {
            *this = {};
            return std::min(tree.n_nodes, 16);
        }
        // The next anchor advances by the path actually committed, including
        // the old anchor. Calibrate the hit rate against the mass offered at
        // the selected width so that a shorter tree cannot inflate the rate.
        const int64_t kept = pos - anchor_ - 1;
        if (verified_ && kept >= 0 && kept < width_) {
            accepted_ = 0.875f * accepted_ + (float) kept;
            expected_ = 0.875f * expected_ + forecast_;
        } else {
            accepted_ = expected_ = 0;
        }
        const float scale = std::clamp((accepted_ + 4) / (expected_ + 4), 0.5f, 1.5f);
        anchor_ = pos;
        verified_ = false;

        // A chain uses plain attention in tree_window. A fork pays for tree
        // attention over the same context. Times are in milliseconds.
        struct Shape {
            int rows;
            float base, chain_per_128k, tree_per_128k;
        };
        constexpr Shape shapes[] = {{2, 11.5f, 3.2f, 3.2f}, {4, 11.6f, 3.2f, 6.5f},
                                    {8, 12.0f, 4.2f, 13.0f}, {16, 13.0f, 5.5f, 18.5f}};
        const float keys = (float) pos / 131072.0f;
        float path[16] = {1}, mass = 0, best = 0;
        width_ = 16;
        int i = 1;
        for (const auto& shape : shapes) {
            for (; i < shape.rows; ++i) {
                path[i] = path[tree.parent[i]] * tree.edge_p[i];
                mass += path[i];
            }
            const int last = shape.rows - 1;
            const bool chain = tree.depth[last] == last;
            const float cost = shape.base + keys * (chain ? shape.chain_per_128k : shape.tree_per_128k);
            const float rate = (1 + std::min((float) last, scale * mass)) / cost;
            if (rate >= best) {
                best = rate;
                width_ = shape.rows;
                forecast_ = mass;
            }
        }
        return width_;
    }
};

}  // namespace basalt::models::museglimmer
