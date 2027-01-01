// src/model/batch_window.cpp - a batch window's segments and rows (batch_window.hpp).
#include "basalt/model/batch_window.hpp"

namespace basalt::model {

bool BatchWindow::build(const DecodeRequest* reqs, int n, int cap, int64_t context, std::string& err) {
    segs.clear();
    tokens.clear();
    positions.clear();
    rows = 0;
    max_pos = 0;
    if (n < 1 || n > kernels::kWindowSegsMax) {
        err = "a batch of " + std::to_string(n) + " windows";
        return false;
    }
    for (int i = 0; i < n; ++i) {
        const DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || r.tokens == nullptr) {
            err = "an empty window in a batch";
            return false;
        }
        if (r.pos < 0 || r.pos + r.n_tokens > context) {
            err = "a window of the batch runs past the context";
            return false;
        }
        segs.push_back({rows, r.n_tokens, r.pos});
        for (int t = 0; t < r.n_tokens; ++t) {
            tokens.push_back(r.tokens[t]);
            positions.push_back((int32_t) (r.pos + t));
        }
        rows += r.n_tokens;
        max_pos = std::max<int64_t>(max_pos, r.pos + r.n_tokens - 1);
    }
    if (rows > cap) {
        err = "a batch of " + std::to_string(rows) + " rows (at most " + std::to_string(cap) + ")";
        return false;
    }
    return true;
}

kernels::WindowSegs BatchWindow::device_segs() const {
    kernels::WindowSegs s;
    s.n = (int32_t) segs.size();
    for (size_t i = 0; i < segs.size(); ++i) s.row0[i] = segs[i].row0;
    s.row0[segs.size()] = rows;
    return s;
}

}  // namespace basalt::model
