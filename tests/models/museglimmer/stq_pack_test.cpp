// tests/models/museglimmer/stq_pack_test.cpp - CPU-only loader checks for dense STQ_PAIR1 packs:
// open_pack accepts the stq section + stq.layout + meta.stq, validates type ids 192..212, rate_n,
// geometry and blob bytes, and rejects malformed STQ entries. Needs a pack (argument or
// BASALT_MUSEGLIMMER_STQ_PACK); exits 77 without one.
#include "models/museglimmer/pack.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt;
namespace mg = basalt::models::museglimmer;

namespace {
int g_failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_failures;
    }
}
}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("BASALT_MUSEGLIMMER_STQ_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (pack.empty()) {
        std::printf("skip: no STQ pack (argument or BASALT_MUSEGLIMMER_STQ_PACK)\n");
        return 77;
    }
    mg::Pack p;
    std::string err;
    const bool ok = mg::open_pack(pack, p, err);
    check(ok, "open_pack accepts a dense STQ pack");
    if (!ok) {
        std::printf("open_pack error: %s\n", err.c_str());
        return 1;
    }
    check(p.has_stq, "the pack reports STQ_PAIR1 or EXL3_MUL1 tensors");
    const int64_t E = p.geo.n_embd, F = p.geo.n_ff;
    const int64_t qd = (int64_t) p.geo.n_head * p.geo.hd, kd = (int64_t) p.geo.n_kv * p.geo.hd;
    check(p.geo.n_layers > 0 && E % 256 == 0 && F % 256 == 0, "Muse Glimmer geometry valid");
    int n = 0, k2 = 0;
    check(mg::stq_pair_type(192, n) && n == 24, "type 192 is rate 24");
    check(mg::stq_pair_type(200, n) && n == 40, "type 200 is rate 40");
    check(mg::stq_pair_type(212, n) && n == 64, "type 212 is rate 64");
    check(!mg::stq_pair_type(191, n) && !mg::stq_pair_type(213, n), "types outside 192..212 are not PAIR1");
    check(mg::exl3_dense_type(162, k2) && k2 == 2, "type 162 is EXL3 k2=2 (1.0 bpw)");
    check(mg::exl3_dense_type(167, k2) && k2 == 7, "type 167 is EXL3 k2=7 (3.5 bpw)");
    check(mg::exl3_dense_type(170, k2) && k2 == 10, "type 170 is EXL3 k2=10 (5.0 bpw)");
    check(mg::exl3_dense_type(176, k2) && k2 == 16, "type 176 is EXL3 k2=16 (8.0 bpw)");
    check(!mg::exl3_dense_type(169, k2) && !mg::exl3_dense_type(177, k2), "invalid EXL3 k2 types rejected");
    check(mg::stq_pair_blob_bytes(6656, 4096, 24) == (uint64_t) (6656ull * 4096ull * 24 / 128 + 2 * (4096 + 6656)),
          "blob bytes formula");
    check(mg::exl3_dense_blob_bytes(6656, 4096, 10) == (uint64_t) (6656ull * 4096ull * 10 / 16 + 2 * (4096 + 6656)),
          "EXL3 blob bytes formula");

    struct Proj {
        const char* name;
        int64_t rows, K;
    };
    std::vector<Proj> projs;
    if (p.find("blk.0.attn_qgkv.weight")) {
        projs.push_back({"blk.0.attn_qgkv.weight", 2 * qd + 2 * kd, E});
    } else {
        projs.push_back({"blk.0.attn_q.weight", qd, E});
        projs.push_back({"blk.0.attn_gate.weight", qd, E});
        projs.push_back({"blk.0.attn_k.weight", kd, E});
        projs.push_back({"blk.0.attn_v.weight", kd, E});
    }
    projs.push_back({"blk.0.attn_output.weight", E, qd});
    projs.push_back({"blk.0.ffn_gate.weight", F, E});
    projs.push_back({"blk.0.ffn_up.weight", F, E});
    projs.push_back({"blk.0.ffn_down.weight", E, F});

    int stq_found = 0;
    for (const auto& pr : projs) {
        const mg::TensorRef* t = p.find(pr.name);
        check(t != nullptr, pr.name);
        if (!t) continue;
        int rate = 0, ek2 = 0;
        if (mg::stq_pair_type(t->type, rate)) {
            ++stq_found;
            check(t->section == "stq", "STQ tensor lives in section stq");
            check(t->rate_n == rate && rate >= 24 && rate <= 64 && rate % 2 == 0, "STQ tensor type_id/rate_n valid (192..212)");
            check(t->exl3_k2 == 0, "STQ tensor has exl3_k2 == 0");
            check(t->shape.size() == 2 && (int64_t) t->shape[0] == pr.K && (int64_t) t->shape[1] == pr.rows,
                  "STQ tensor shape [K, rows]");
            check(t->bytes == mg::stq_pair_blob_bytes(pr.rows, pr.K, rate), "STQ tensor blob bytes");
        } else if (mg::exl3_dense_type(t->type, ek2)) {
            ++stq_found;
            check(t->section == "stq", "EXL3 tensor lives in section stq");
            check(t->exl3_k2 == ek2 && t->rate_n == 8 * ek2, "EXL3 tensor exl3_k2/rate_n valid");
            check(t->shape.size() == 2 && (int64_t) t->shape[0] == pr.K && (int64_t) t->shape[1] == pr.rows,
                  "EXL3 tensor shape [K, rows]");
            check(t->bytes == mg::exl3_dense_blob_bytes(pr.rows, pr.K, ek2), "EXL3 tensor blob bytes");
        }
    }
    check(stq_found > 0, "at least one layer-0 projection is STQ_PAIR1 or EXL3_MUL1");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
