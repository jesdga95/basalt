// tests/models/qwen4exp/load/dense_stq_test.cpp - which card holds each dense STQ-Trellis projection (meta.dense_stq)
// and where in its block, the record's validation, and the weight table's STQ attachment: a layer's tensors go to the
// card that runs the layer, those outside every layer to CUDA0, and the cards' blocks partition the whole.  The byte
// counts below are hand-computed from the record's shapes, not from the helpers under test (host only, no pack file).
#include "models/qwen4exp/load/dense_stq.hpp"

#include "basalt/core/weights.hpp"

#include <cstdio>
#include <cstring>
#include <set>
#include <string>

namespace basalt::core {
// builds a table row by row for the set_stq tests (WeightTable's friend, as in tests/core/layout_check_test.cpp)
struct WeightTableFixture {
    static void put(WeightTable& t, const std::string& name, int64_t ne0, int64_t ne1) {
        WeightRef r;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = ne0 * ne1;
        t.table_[name] = r;
    }
    static WeightRef* row(WeightTable& t, const std::string& name) { return &t.table_.at(name); }
};
}  // namespace basalt::core

using namespace basalt;
using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

// hand-computed bytes of one tensor: trellis = out * in * rate_n / 128, suh = in * 2, svh = out * 2, all to 256 bytes
// (every valid shape's blob is already a multiple of 256: in and out are multiples of 128, rate_n even).
//   256x384 rate 24 (type 192): 384*256*24/128 = 18432, + 512 + 768          = 19712
//   256x384 rate 26 (type 193): 384*256*26/128 = 19968, + 512 + 768          = 21248
//   128x128 rate 64 (type 227): 128*128*64/128 = 8192,  + 256 + 256          = 8704
//   128x128 rate 44 (type 217): 128*128*44/128 = 5632,  + 256 + 256          = 6144
//   128x128 rate 24 (type 192): 128*128*24/128 = 3072,  + 256 + 256          = 3584
static constexpr uint64_t b24 = 19712, b26 = 21248, b64 = 8704, b44 = 6144, b24s = 3584;

int main() {
    // four layers' tensors of three rates and two shapes, one outside every layer, one the draft layer's (not in the
    // dense index); each tensor's offset is the running sum of the ones before it, so the record packs back to back
    const char* text = R"({"section": "dense_stq", "tensors": {
        "blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192},
        "blk.0.ssm_out.weight": {"offset": 19712, "in": 128, "out": 128, "type_id": 227},
        "blk.1.attn_qkv.weight": {"offset": 28416, "in": 256, "out": 384, "type_id": 193},
        "blk.2.attn_qkv.weight": {"offset": 49664, "in": 256, "out": 384, "type_id": 192},
        "blk.3.attn_qkv.weight": {"offset": 69376, "in": 256, "out": 384, "type_id": 192},
        "blk.12.ffn_up_shexp.weight": {"offset": 89088, "in": 128, "out": 128, "type_id": 217},
        "output_hc_down.weight": {"offset": 95232, "in": 128, "out": 128, "type_id": 192},
        "mtp.fc_hidden.weight": {"offset": 98816, "in": 128, "out": 128, "type_id": 192}}})";
    core::Json meta;
    std::string err;
    check(core::parse_json(text, std::strlen(text), meta, err), "the record parses");
    const std::set<std::string> index = {"blk.0.attn_qkv.weight", "blk.0.ssm_out.weight", "blk.1.attn_qkv.weight",
                                         "blk.2.attn_qkv.weight", "blk.3.attn_qkv.weight", "blk.12.ffn_up_shexp.weight",
                                         "output_hc_down.weight"};
    DenseStq d;
    check(d.open(&meta, index, err), "opens");
    check(d.tensors().size() == 7, "the draft layer's tensor is left to the drafter");
    check(d.section() == "dense_stq", "names its section");
    check(!d.empty(), "the plan is not empty");

    check(DenseStq::layer_of("blk.12.ffn_up_shexp.weight") == 12 && DenseStq::layer_of("blk.0.attn_qkv.weight") == 0,
          "a tensor's layer is its blk.N");
    check(DenseStq::layer_of("output_hc_down.weight") == -1 && DenseStq::layer_of("blk.x.weight") == -1 &&
              DenseStq::layer_of("blk.3") == -1,
          "anything else is outside every layer");

    // the type map's bounds: 192..212 are W16 (rate 24..64 even), 217..227 W18 (rate 44..64 even); 213..216 (the W16
    // n16..22 ids) and anything outside are not dense types
    int rate_n = 0, window = 0;
    check(DenseStq::stq_pair_type(192, rate_n, window) && rate_n == 24 && window == 16 &&
              DenseStq::stq_pair_type(212, rate_n, window) && rate_n == 64 && window == 16 &&
              DenseStq::stq_pair_type(217, rate_n, window) && rate_n == 44 && window == 18 &&
              DenseStq::stq_pair_type(227, rate_n, window) && rate_n == 64 && window == 18,
          "the dense type ids map to their rate and window");
    check(!DenseStq::stq_pair_type(191, rate_n, window) && !DenseStq::stq_pair_type(213, rate_n, window) &&
              !DenseStq::stq_pair_type(216, rate_n, window) && !DenseStq::stq_pair_type(228, rate_n, window),
          "the ids outside the dense ranges are refused");

    // the hand-computed bytes of each tensor, field by field
    const DenseStq::Tensor& t0 = d.tensors()[0];   // std::map order: blk.0.attn_qkv first
    check(t0.name == "blk.0.attn_qkv.weight" && t0.in == 256 && t0.out == 384 && t0.type_id == 192 && t0.rate_n == 24 &&
              t0.window == 16 && t0.trellis_bytes() == 18432 && t0.suh_bytes() == 512 && t0.svh_bytes() == 768 &&
              t0.blob_bytes() == b24 && t0.bytes() == b24,
          "256x384 rate 24: 18432 + 512 + 768 = 19712 bytes");
    bool fields = true;
    for (const DenseStq::Tensor& t : d.tensors()) {
        const uint64_t want = t.name == "blk.1.attn_qkv.weight"        ? b26
                              : t.name == "blk.0.ssm_out.weight"       ? b64
                              : t.name == "blk.12.ffn_up_shexp.weight" ? b44
                              : t.layer < 0                             ? b24s
                                                                        : b24;
        fields = fields && t.bytes() == want && t.rate_n >= 24 && t.rate_n <= 64 && (t.rate_n & 1) == 0 &&
                   (t.window == 16 || t.window == 18);
    }
    check(fields, "every tensor's bytes match its hand-computed count");

    std::vector<uint64_t> per;
    uint64_t outside = 0;
    d.bytes_by_layer(16, per, outside);
    check(per.size() == 16 && per[0] == b24 + b64 && per[1] == b26 && per[2] == b24 && per[3] == b24 && per[12] == b44 &&
              per[4] == 0 && outside == b24s,
          "bytes by layer and outside every layer");

    // a split at layer 2: CUDA0 runs [0, 2) and holds what is outside, the stage runs [2, 16)
    const uint64_t b0 = d.bytes(0, 2, true), b1 = d.bytes(2, 16, false);
    check(b0 == b24 + b64 + b26 + b24s, "CUDA0's block: its layers and the tensor outside them");
    check(b1 == b44 + b24 + b24, "the stage's block: its layers only");
    check(b0 + b1 == d.bytes(0, 16, true), "the two blocks partition the whole");
    check(d.bytes(2, 2, false) == 0 && d.place_plan(2, 2, false).empty(), "an empty range holds nothing");

    const auto p0 = d.place_plan(0, 2, true), p1 = d.place_plan(2, 16, false);
    std::set<std::string> seen;
    bool packed = true, aligned = true, owned = true;
    for (const auto* p : {&p0, &p1}) {
        uint64_t at = 0;
        for (const DenseStq::Placed& x : *p) {
            packed = packed && x.at == at;
            aligned = aligned && x.at % DenseStq::kAlign == 0 && x.t->bytes() % DenseStq::kAlign == 0;
            at += x.t->bytes();
            seen.insert(x.t->name);
            owned = owned && (p == &p0 ? x.t->layer < 2 : x.t->layer >= 2);
        }
        packed = packed && at == (p == &p0 ? b0 : b1);
    }
    check(packed, "each block's tensors lie back to back and fill it");
    check(aligned, "every tensor starts at a 256-byte offset");
    check(owned, "each tensor sits on the card that runs its layer (CUDA0 the one outside)");
    check(seen == index, "every tensor of the index is placed once");
    // the record's name order (std::map): blk.12 sorts before blk.2 ('1' < '2'), blk.1. before blk.12.
    check(p1.size() == 3 && p1[0].t->name == "blk.12.ffn_up_shexp.weight" && p1[0].at == 0 &&
              p1[1].t->name == "blk.2.attn_qkv.weight" && p1[1].at == b44 &&
              p1[2].t->name == "blk.3.attn_qkv.weight" && p1[2].at == b44 + b24,
          "the stage's block in the record's name order");
    check(p0.size() == 4 && p0[0].t->name == "blk.0.attn_qkv.weight" && p0[1].t->name == "blk.0.ssm_out.weight" &&
              p0[1].at == b24 && p0[2].t->name == "blk.1.attn_qkv.weight" && p0[2].at == b24 + b64 &&
              p0[3].t->name == "output_hc_down.weight" && p0[3].at == b24 + b64 + b26,
          "CUDA0's block in the record's name order");

    // three cards: [0, 1), [1, 3), [3, 16) - the cards' layer counts differ from the whole's
    check(d.bytes(0, 1, true) + d.bytes(1, 3, false) + d.bytes(3, 16, false) == d.bytes(0, 16, true),
          "three cards' blocks partition the whole");

    // the scratch bounds: the widest input and output a card holds
    int64_t max_in = 0, max_out = 0;
    d.max_dims(0, 2, true, max_in, max_out);
    check(max_in == 256 && max_out == 384, "CUDA0's scratch bounds: in 256, out 384");
    d.max_dims(2, 16, false, max_in, max_out);
    check(max_in == 256 && max_out == 384, "the stage's scratch bounds: in 256, out 384");
    d.max_dims(4, 4, false, max_in, max_out);
    check(max_in == 0 && max_out == 0, "a card that holds nothing has no bounds");

    check(DenseStq::holds(*d.tensors().begin(), 0, 2, true) && !DenseStq::holds(*d.tensors().begin(), 2, 16, false),
          "holds: a layer's tensor to its card");
    const DenseStq::Tensor& out_t = d.tensors()[6];   // output_hc_down.weight, the last in the map order
    check(out_t.layer == -1 && DenseStq::holds(out_t, 0, 16, true) && !DenseStq::holds(out_t, 0, 16, false),
          "holds: the tensor outside every layer to CUDA0");

    // zero regression: a pack without meta.dense_stq holds nothing and costs nothing
    DenseStq e;
    check(e.open(nullptr, index, err) && e.empty() && e.bytes(0, 16, true) == 0 && e.place_plan(0, 16, true).empty(),
          "a pack without dense_stq: nothing");
    e.bytes_by_layer(16, per, outside);
    check(per.size() == 16 && outside == 0, "a pack without dense_stq: no bytes anywhere");

    // the record's validation: every refusal names what is wrong
    struct Bad {
        const char* text;
        const char* want;   // a fragment of the expected message
    };
    const Bad bads[] = {
        {R"({"tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192}}})",
         "no section or tensors"},
        {R"({"section": "dense_stq", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384}}})",
         "lacks its offset, in, out or type_id"},
        {R"({"section": "dense_stq", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 213}}})",
         "not an STQ-PAIR1 dense type"},
        {R"({"section": "dense_stq", "tensors": {"blk.0.attn_qkv.weight": {"offset": 255, "in": 256, "out": 384, "type_id": 192}}})",
         "256-byte aligned"},
        {R"({"section": "dense_stq", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 192, "out": 384, "type_id": 192}}})",
         "multiple of 128"},
        {R"({"section": "dense_stq", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 0, "type_id": 192}}})",
         "positive multiple of 128"},
        {R"({"section": "dense_stq", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192, "rate_n": 26}}})",
         "gives 24"},
        {R"({"section": "dense_stq", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192, "window": 18}}})",
         "gives 16"},
        {R"({"section": "dense_stq", "hadamard": 64, "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192}}})",
         "hadamard must be 128"},
        {R"({"section": "dense_stq", "tile_order": "row_major", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192}}})",
         "pair_major"},
        {R"({"section": "dense_stq", "codebook_digest": "deadbeef", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192}}})",
         "c089b4eb"},
        {R"({"section": "dense_stq", "codebook": "pair2-w16-v1", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192}}})",
         "pair1-w16-v1"},
        {R"({"section": "dense_stq", "codebook": "pair1-w18-v1", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192}}})",
         "does not match the tensor windows"},
        {R"({"section": "dense_stq", "codebook": "pair1-w16-v1", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 217}}})",
         "does not match the tensor windows"},
        {R"({"section": "dense_stq", "codebook": "pair1-w16-v1", "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192}, "blk.0.ssm_out.weight": {"offset": 19712, "in": 128, "out": 128, "type_id": 217}}})",
         "expected pair1-w16+w18-v1"},
    };
    for (const Bad& b : bads) {
        core::Json bm;
        if (!core::parse_json(b.text, std::strlen(b.text), bm, err)) {
            check(false, "a bad record parses");
            continue;
        }
        err.clear();
        DenseStq x;
        check(!x.open(&bm, index, err) && err.find(b.want) != std::string::npos, b.want);
    }
    // a stated rate_n/window that matches its type is accepted
    const char* ok_meta = R"({"section": "dense_stq", "hadamard": 128, "tile_order": "pair_major",
        "codebook_digest": "c089b4eb", "codebook": "pair1-w16+w18-v1",
        "tensors": {"blk.0.attn_qkv.weight": {"offset": 0, "in": 256, "out": 384, "type_id": 192, "rate_n": 24, "window": 16},
                    "blk.0.ssm_out.weight": {"offset": 19712, "in": 128, "out": 128, "type_id": 227, "rate_n": 64, "window": 18}}})";
    core::Json om;
    check(core::parse_json(ok_meta, std::strlen(ok_meta), om, err), "the stated record parses");
    err.clear();
    DenseStq ok_plan;
    check(ok_plan.open(&om, {"blk.0.attn_qkv.weight", "blk.0.ssm_out.weight"}, err) && ok_plan.tensors().size() == 2 &&
              ok_plan.tensors()[0].rate_n == 24 && ok_plan.tensors()[0].window == 16 &&
              ok_plan.tensors()[1].rate_n == 64 && ok_plan.tensors()[1].window == 18,
          "stated rate_n and window matching their type are accepted");
    {
        int64_t mi = -1, mo = -1, mf = -1;
        ok_plan.prompt_bounds(0, 4, true, mi, mo, mf);
        check(mi == 256 && mo == 384 && mf == 0, "prompt_bounds reports max_in/max_out and 0 max_ff without ffn_gate");
        ok_plan.prompt_bounds(1, 4, false, mi, mo, mf);
        check(mi == 0 && mo == 0 && mf == 0, "prompt_bounds returns zeros on a split stage with no STQ tensors");
        const char* ff_meta = R"({"section": "dense_stq", "tensors": {
            "blk.0.ssm_out.weight": {"offset": 0, "in": 6144, "out": 2560, "type_id": 192},
            "blk.2.ffn_gate_shexp.weight": {"offset": 256, "in": 2560, "out": 1024, "type_id": 192}}})";
        core::Json fm;
        DenseStq fp;
        check(core::parse_json(ff_meta, std::strlen(ff_meta), fm, err) &&
                  fp.open(&fm, {"blk.0.ssm_out.weight", "blk.2.ffn_gate_shexp.weight"}, err),
              "ffn_gate prompt_bounds fixture opens");
        fp.prompt_bounds(0, 4, true, mi, mo, mf);
        check(mi == 6144 && mo == 2560 && mf == 1024, "prompt_bounds scans full pack max_in/max_out/max_ff");
        fp.prompt_bounds(0, 2, true, mi, mo, mf);
        check(mi == 6144 && mo == 2560 && mf == 0, "prompt_bounds isolates stage [0,2)");
        fp.prompt_bounds(2, 4, false, mi, mo, mf);
        check(mi == 2560 && mo == 1024 && mf == 1024, "prompt_bounds isolates stage [2,4)");
    }

    // the weight table's attachment: one form per row, the rate and window validated at the boundaries
    core::WeightTable wt;
    core::WeightTableFixture::put(wt, "blk.0.attn_qkv.weight", 256, 384);
    core::WeightTableFixture::put(wt, "blk.0.ssm_out.weight", 128, 128);
    core::WeightTableFixture::put(wt, "blk.1.attn_qkv.weight", 256, 384);
    core::WeightTableFixture::put(wt, "blk.2.attn_qkv.weight", 256, 384);
    core::WeightTableFixture::put(wt, "blk.3.attn_qkv.weight", 256, 384);
    check(!wt.find("blk.0.attn_qkv.weight")->has_stq(), "a fresh row has no STQ form");
    check(!wt.set_stq("blk.9.no_such.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 24, 16,
                      nullptr),
          "a row that does not exist is refused");
    check(!wt.set_stq("blk.0.attn_qkv.weight", nullptr, (const uint16_t*) 1, (const uint16_t*) 1, 24, 16, nullptr) &&
              !wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, nullptr, (const uint16_t*) 1, 24, 16, nullptr) &&
              !wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, nullptr, 24, 16, nullptr),
          "a null trellis, suh or svh is refused");
    // the rate boundaries: W16 takes 24..64 even, W18 44..64 even; odd, below and above are refused
    check(!wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 23, 16,
                      nullptr),
          "rate 23 is below the W16 range");
    check(!wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 25, 16,
                      nullptr),
          "an odd rate is refused");
    check(!wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 65, 16,
                      nullptr),
          "rate 65 is above the range");
    check(!wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 42, 18,
                      nullptr),
          "rate 42 is below the W18 range");
    check(!wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 24, 17,
                      nullptr),
          "window 17 is neither 16 nor 18");
    check(wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 24, 16,
                     (const void*) 7),
          "rate 24 window 16 attaches");
    const core::WeightRef* r0 = wt.find("blk.0.attn_qkv.weight");
    check(r0->has_stq() && r0->stq_rate_n == 24 && r0->stq_window == 16 && r0->stq_scratch == (const void*) 7 &&
              r0->stq_trellis == (const uint8_t*) 1 && r0->stq_suh == (const uint16_t*) 1 &&
              r0->stq_svh == (const uint16_t*) 1,
          "the row carries the trellis, scales, rate, window and scratch");
    check(!wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 2, (const uint16_t*) 2, (const uint16_t*) 2, 26, 16,
                      nullptr),
          "a second STQ form on the same row is refused");
    // one form per row: an int8 or native row takes no STQ
    check(wt.set_i8("blk.1.attn_qkv.weight", (const void*) 1, (const void*) 2) &&
              !wt.set_stq("blk.1.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 24,
                          16, nullptr),
          "an int8 row takes no STQ form");
    check(wt.set_native("blk.2.attn_qkv.weight", (const void*) 1, 3, nullptr) &&
              !wt.set_stq("blk.2.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 24,
                          16, nullptr),
          "a native row takes no STQ form");
    check(wt.set_stq("blk.3.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 64, 18,
                     nullptr),
          "rate 64 window 18 attaches");
    check(wt.find("blk.3.attn_qkv.weight")->has_stq() && wt.find("blk.3.attn_qkv.weight")->stq_rate_n == 64,
          "the W18 row carries its rate");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}