// tests/models/museglimmer/stq_pack_test.cpp - CPU-only loader checks for dense STQ_PAIR1 packs:
// open_pack accepts the stq section + stq.layout + meta.stq, validates type ids 192..212 (W16) and 217..227
// (W18), rate_n, geometry and blob bytes, and rejects malformed STQ entries. Needs a pack (argument or
// BASALT_MUSEGLIMMER_STQ_PACK); exits 77 without one.
#include "models/museglimmer/pack.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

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
    check(p.has_stq, "the pack reports STQ_PAIR1 tensors");
    check(p.geo.n_layers == 52 && p.geo.n_embd == 6656 && p.geo.n_ff == 19968, "Muse Glimmer geometry");
    int n = 0;
    check(mg::stq_pair_type(192, n) && n == 24, "type 192 is rate 24");
    check(mg::stq_pair_type(200, n) && n == 40, "type 200 is rate 40");
    check(mg::stq_pair_type(212, n) && n == 64, "type 212 is rate 64");
    check(mg::stq_pair_type(217, n) && n == 44, "type 217 is W18 rate 44");
    check(mg::stq_pair_type(227, n) && n == 64, "type 227 is W18 rate 64");
    check(!mg::stq_pair_type(191, n) && !mg::stq_pair_type(213, n) && !mg::stq_pair_type(216, n) &&
              !mg::stq_pair_type(228, n),
          "types outside the dense W16/W18 ranges are not PAIR1");
    check(mg::stq_pair_blob_bytes(6656, 4096, 24) == (uint64_t) (6656ull * 4096ull * 24 / 128 + 2 * (4096 + 6656)),
          "blob bytes formula");
    const struct {
        const char* name;
        int64_t rows, K;
    } projs[] = {
        {"blk.0.attn_qgkv.weight", 8704, 6656},
        {"blk.0.attn_output.weight", 6656, 4096},
        {"blk.0.ffn_gate.weight", 19968, 6656},
        {"blk.0.ffn_up.weight", 19968, 6656},
        {"blk.0.ffn_down.weight", 6656, 19968},
    };
    int stq_found = 0;
    for (const auto& pr : projs) {
        const mg::TensorRef* t = p.find(pr.name);
        check(t != nullptr, pr.name);
        if (!t) continue;
        int rate = 0;
        if (mg::stq_pair_type(t->type, rate)) {
            ++stq_found;
            check(t->section == "stq", "STQ tensor lives in section stq");
            check(t->rate_n == rate && rate >= 24 && rate <= 64 && rate % 2 == 0, "STQ tensor type_id/rate_n valid");
            check(t->shape.size() == 2 && (int64_t) t->shape[0] == pr.K && (int64_t) t->shape[1] == pr.rows,
                  "STQ tensor shape [K, rows]");
            check(t->bytes == mg::stq_pair_blob_bytes(pr.rows, pr.K, rate), "STQ tensor blob bytes");
        }
    }
    check(stq_found > 0, "at least one layer-0 projection is STQ_PAIR1");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
