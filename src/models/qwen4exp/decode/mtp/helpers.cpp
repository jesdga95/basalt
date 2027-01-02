#include "common.hpp"

namespace basalt::core::mtp_detail {

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

basalt::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    return s;
}

bool read_file(const FileRange& r, std::vector<uint8_t>& out) {
    if (r.empty()) return false;
    std::string err;
    return read_range(r, out, err);
}


}
