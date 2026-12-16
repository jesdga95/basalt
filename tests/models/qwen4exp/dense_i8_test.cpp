// tests/models/qwen4exp/dense_i8_test.cpp - which card holds each int8 projection (meta.dense_i8) and where in its block:
// a layer's tensors go to the card that runs the layer, those outside every layer to CUDA0, and the cards' blocks
// partition the whole (host only, no pack file).
#include "models/qwen4exp/load/dense_i8.hpp"

#include <cstdio>
#include <cstring>
#include <set>
#include <string>

using namespace basalt;
using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    // four layers' tensors (one 256 x 384 with its 384 scales, one 128 x 128), one outside every layer, one the draft
    // layer's (not in the dense index)
    const char* text = R"({"section": "dense_i8", "tensors": {
        "blk.0.attn_qkv.weight": {"offset": 0, "scales_offset": 98304, "in": 256, "out": 384},
        "blk.0.ssm_out.weight": {"offset": 99840, "scales_offset": 116224, "in": 128, "out": 128},
        "blk.1.attn_qkv.weight": {"offset": 116736, "scales_offset": 215040, "in": 256, "out": 384},
        "blk.2.attn_qkv.weight": {"offset": 216576, "scales_offset": 314880, "in": 256, "out": 384},
        "blk.3.attn_qkv.weight": {"offset": 316416, "scales_offset": 414720, "in": 256, "out": 384},
        "blk.12.ffn_up_shexp.weight": {"offset": 416256, "scales_offset": 432640, "in": 128, "out": 128},
        "output_hc_down.weight": {"offset": 433152, "scales_offset": 449536, "in": 128, "out": 128},
        "mtp.fc_hidden.weight": {"offset": 450048, "scales_offset": 466432, "in": 128, "out": 128}}})";
    core::Json meta;
    std::string err;
    check(core::parse_json(text, std::strlen(text), meta, err), "the record parses");
    const std::set<std::string> index = {"blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.1.attn_qkv.weight",
                                         "blk.2.attn_qkv.weight", "blk.3.attn_qkv.weight", "blk.12.ffn_up_shexp.weight",
                                         "output_hc_down.weight"};
    DenseI8 d;
    check(d.open(&meta, index, err), "opens");
    check(d.tensors().size() == 7, "the draft layer's tensor is left to the drafter");
    check(d.section() == "dense_i8", "names its section");

    check(DenseI8::layer_of("blk.12.ffn_up_shexp.weight") == 12 && DenseI8::layer_of("blk.0.attn_qkv.weight") == 0,
          "a tensor's layer is its blk.N");
    check(DenseI8::layer_of("output_hc_down.weight") == -1 && DenseI8::layer_of("blk.x.weight") == -1 &&
              DenseI8::layer_of("blk.3") == -1,
          "anything else is outside every layer");

    const uint64_t big = 256 * 384 + 1536, small = 128 * 128 + 512;   // codes then scales, each to 256 bytes
    std::vector<uint64_t> per;
    uint64_t outside = 0;
    d.bytes_by_layer(16, per, outside);
    check(per.size() == 16 && per[0] == big + small && per[1] == big && per[3] == big && per[12] == small &&
              per[4] == 0 && outside == small,
          "bytes by layer and outside every layer");

    // a split at layer 2: CUDA0 runs [0, 2) and holds what is outside, the stage runs [2, 16)
    const uint64_t b0 = d.bytes(0, 2, true), b1 = d.bytes(2, 16, false);
    check(b0 == big + small + big + small, "CUDA0's block: its layers and the tensor outside them");
    check(b1 == big + big + small, "the stage's block: its layers only");
    check(b0 + b1 == d.bytes(0, 16, true), "the two blocks partition the whole");
    check(d.bytes(2, 2, false) == 0 && d.place_plan(2, 2, false).empty(), "an empty range holds nothing");

    const auto p0 = d.place_plan(0, 2, true), p1 = d.place_plan(2, 16, false);
    std::set<std::string> seen;
    bool packed = true, aligned = true, owned = true;
    for (const auto* p : {&p0, &p1}) {
        uint64_t at = 0;
        for (const DenseI8::Placed& x : *p) {
            packed = packed && x.at == at;
            aligned = aligned && x.at % DenseI8::kAlign == 0 && x.t->codes_bytes() % DenseI8::kAlign == 0;
            at += x.t->bytes();
            seen.insert(x.t->name);
            owned = owned && (p == &p0 ? x.t->layer < 2 : x.t->layer >= 2);
        }
        packed = packed && at == (p == &p0 ? b0 : b1);
    }
    check(packed, "each block's tensors lie back to back and fill it");
    check(aligned, "codes and scales start at 256-byte offsets");
    check(owned, "each tensor sits on the card that runs its layer (CUDA0 the one outside)");
    check(seen == index, "every tensor of the index is placed once");
    check(p1.size() == 3 && p1[0].t->name == "blk.12.ffn_up_shexp.weight" && p1[1].t->name == "blk.2.attn_qkv.weight" &&
              p1[1].at == small && p1[2].at == small + big,
          "the stage's block in the record's name order");

    // three cards: [0, 1), [1, 3), [3, 16)
    check(d.bytes(0, 1, true) + d.bytes(1, 3, false) + d.bytes(3, 16, false) == d.bytes(0, 16, true),
          "three cards' blocks partition the whole");

    DenseI8 e;
    check(e.open(nullptr, index, err) && e.empty() && e.bytes(0, 16, true) == 0, "a pack without dense_i8: nothing");
    const char* bad = R"({"section": "dense_i8", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384}}})";
    core::Json bm;
    check(core::parse_json(bad, std::strlen(bad), bm, err), "the bad record parses");
    err.clear();
    check(!e.open(&bm, index, err) && err.find("scales_offset") != std::string::npos, "a tensor without its scales is refused");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
