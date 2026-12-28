// src/models/hy4flash/dfly_test.cpp - CPU tests of the DFly2 drafter's host side: the pack record, the tensors it must hold
// (the real checkpoint's shapes), the source row, the draft loop, the flags, and the exactness of verification: whatever
// drafts a window holds, the stream equals plain decoding's, greedy or drawn, against a fake target.
#include "models/hy4flash/dfly_internal.hpp"
#include "models/hy4flash/engram.hpp"

#include "basalt/model/flags.hpp"
#include "basalt/program/options.hpp"
#include "model_file_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::hy4flash;

static int g_fail = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::fprintf(stderr, "dfly_test: FAILED %s (line %d)\n", #c, __LINE__); \
            ++g_fail;                                                             \
        }                                                                         \
    } while (0)

namespace {

// tencent/Hy4-flash, model.dfly_layers.* of the last shard (safetensors order), layer 0 and the heads
struct Real {
    const char* name;
    std::vector<uint64_t> shape;
};
const std::vector<Real>& real_layer0() {
    static const std::vector<Real> v = {
        {"input_layernorm.weight", {3072}},
        {"mlp.down_proj.weight", {3072, 9216}},
        {"mlp.gate_proj.weight", {9216, 3072}},
        {"mlp.up_proj.weight", {9216, 3072}},
        {"post_attention_layernorm.weight", {3072}},
        {"self_attn.kv_a_layernorm.weight", {512}},
        {"self_attn.kv_a_proj_with_mqa.weight", {576, 3072}},
        {"self_attn.kv_b_proj.weight", {14336, 512}},
        {"self_attn.learnable_sink_param", {32}},
        {"self_attn.linear_gate.weight", {8192, 3072}},
        {"self_attn.o_proj.weight", {3072, 8192}},
        {"self_attn.post_proj_norm.weight", {3072}},
        {"self_attn.q_a_layernorm.weight", {1024}},
        {"self_attn.q_a_proj.weight", {1024, 3072}},
        {"self_attn.q_b_proj.weight", {8192, 1024}},
    };
    return v;
}
const std::vector<Real>& real_head() {
    static const std::vector<Real> v = {
        {"confidence_head.proj.bias", {1}},
        {"confidence_head.proj.weight", {1, 3072}},
        {"final_norm.weight", {3072}},
        {"hidden_correction.down_proj.weight", {3072, 3072}},
        {"hidden_correction.embed_norm.weight", {3072}},
        {"hidden_correction.gate_proj.weight", {3072, 6144}},
        {"hidden_correction.hidden_norm.weight", {3072}},
        {"hidden_correction.up_proj.weight", {3072, 6144}},
        {"mtp_fusion.eh_proj.weight", {3072, 6144}},
        {"mtp_fusion.enorm.weight", {3072}},
        {"mtp_fusion.gate", {3072}},
        {"mtp_fusion.hnorm.weight", {3072}},
    };
    return v;
}

std::map<std::string, DflyTensor> real_tensors(int layers) {
    std::map<std::string, DflyTensor> m;
    auto add = [&](const std::string& n, const std::vector<uint64_t>& s) {
        uint64_t e = 1;
        for (uint64_t d : s) e *= d;
        m[n] = {0, e * 2, s};
    };
    for (int i = 0; i < layers; ++i)
        for (const Real& r : real_layer0()) add(std::to_string(i) + "." + r.name, r.shape);
    for (const Real& r : real_head()) add(r.name, r.shape);
    return m;
}

std::string meta_text(const std::map<std::string, DflyTensor>& t, const std::string& extra = "", bool gguf = false) {
    std::string s = "{\"section\":\"dfly\",\"layers\":5,\"mask_token_id\":120009,\"target_kv_layers\":[25,29,33,37,41],"
                    "\"target_index_layers\":[25,29,33,37,41],\"target_index_topk\":2048,\"context_local_window\":0," + extra +
                    "\"tensors\":{";
    bool first = true;
    uint64_t off = gguf ? 1024 : 1000;
    for (const auto& [n, x] : t) {
        if (gguf) off = (off + 31) / 32 * 32;
        const char* dtype = x.type == GGML_TYPE_Q8_0 ? "Q8_0" : x.type == kTypeF32 ? "F32" : "BF16";
        s += std::string(first ? "" : ",") + "\"" + n + "\":{\"dtype\":\"" + dtype + "\",\"shape\":[";
        for (size_t i = 0; i < x.shape.size(); ++i) s += (i ? "," : "") + std::to_string(x.shape[i]);
        s += "],\"offset\":" + std::to_string(off) + ",\"bytes\":" + std::to_string(x.bytes) + "}";
        off += x.bytes;
        first = false;
    }
    return s + "}}";
}

bool parse(const std::string& text, DflyPack& out, std::string& err, uint64_t sec = 1u << 21, uint64_t bytes = 2ull << 30) {
    core::Json j;
    if (!core::parse_json(text.data(), text.size(), j, err)) return false;
    return parse_dfly_meta(j, sec, bytes, out, err);
}

std::map<std::string, DflyTensor> logit_tensors() {
    auto tensors = real_tensors(5);
    for (const char* suffix : {"hidden_norm.weight", "embed_norm.weight", "gate_proj.weight", "up_proj.weight"}) {
        const std::string name = std::string("hidden_correction.") + suffix;
        tensors[std::string("logit_correction.") + suffix] = tensors.at(name);
        tensors.erase(name);
    }
    tensors.erase("hidden_correction.down_proj.weight");
    tensors["mtp_fusion.gate1"] = tensors["mtp_fusion.gate2"] = tensors.at("mtp_fusion.gate");
    tensors["logit_correction.down_proj.weight"] = {0, 128 * 3072 * 2, {128, 3072}};
    tensors["logit_correction.out_proj.weight"] = {0, 120832 * 128 * 2, {120832, 128}};
    tensors["logit_correction.slot_scale"] = {0, 14, {7}};
    tensors["confidence_head.proj.weight"] = {0, 6400, {1, 3200}};
    return tensors;
}

const std::string logit_meta = "\"logit_correction_rank\":128,\"vocab_size\":120832,";

void test_device_layout() {
    using core::Conv;
    struct Layout { int type; Conv conv; uint64_t bytes; };
    const Layout layouts[] = {
        {kTypeBF16, Conv::Copy, 64}, {kTypeF32, Conv::Bf16ToF32, 128},
        {kTypeQ4_0, Conv::Bf16ToQ4_0, 18}, {GGML_TYPE_Q8_0, Conv::Bf16ToQ8_0, 34},
    };
    for (const auto& [type, conv, bytes] : layouts) {
        DflySpec s{"weight", {2, 32}, type};
        CHECK(s.whole_rows() && s.bytes() == 2 * bytes);
        CHECK(s.conversion(kTypeBF16) == conv);
        s.shape = {4, 16};
        CHECK(s.whole_rows() == (type == kTypeBF16 || type == kTypeF32));
    }
}

void test_optional_section() {
    core::fixture::TempDir dir;
    const auto target = core::fixture::write_model(dir.path / "target.basalt", {{"meta", "{}"}});
    const auto missing = core::fixture::write_model(dir.path / "missing.basalt", {{"meta", R"({"dfly2":{}})"}});
    Pack pack;
    std::string err;
    DflyPack p;
    p.present = true;
    CHECK(pack.file.open(target, err) && pack.file.load_meta(err));
    CHECK(read_dfly_pack(pack, p, err) && !p.present);
    CHECK(pack.file.open(missing, err) && pack.file.load_meta(err));
    CHECK(!read_dfly_pack(pack, p, err) && err.find("no dfly section") != std::string::npos);
}

void check_target(DflyDims d) {
    Pack pack;
    Geometry& g = pack.geo;
    g.n_layers = 42;
    g.n_embd = 3072;
    g.n_vocab = 120832;
    g.idx_top_k = 2048;
    g.swa.assign(g.n_layers, false);
    g.indexed.assign(g.n_layers, true);
    g.heads.assign(g.n_layers, 32);
    std::string err;
    pack.tensors["output.weight"].type = kTypeBF16;
    CHECK(dfly_check_target(pack, d, err));
    for (int type : {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ3_S, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K}) {
        pack.tensors["output.weight"].type = type;
        CHECK(dfly_check_target(pack, d, err) == (d.lc_rank != 0));
        if (!d.lc_rank) CHECK(err.find("requires DFly2.1") != std::string::npos);
    }
    pack.tensors["output.weight"].type = kTypeBF16;
    g.swa[d.kv_layers.front()] = true;
    CHECK(!dfly_check_target(pack, d, err));
}

void test_logit_correction_record() {
    const auto tensors = logit_tensors();
    DflyPack p;
    std::string err;
    CHECK(parse(meta_text(tensors, logit_meta), p, err));
    CHECK(dfly_check_shapes(p.tensors, p.dims, err));
    CHECK(p.dims.max_drafts() == 7 && p.dims.query_rows(7) == 7 && dfly_specs(p.dims).size() == 91);
    int q4_count = 0;
    for (const auto& s : dfly_specs(p.dims)) {   // rounded as DFly2's: the attention's gate and output and the MLP to Q4_0
        q4_count += s.type == kTypeQ4_0;
        if (s.name == "0.mlp.down_proj.weight" || s.name == "0.self_attn.o_proj.weight") CHECK(s.type == kTypeQ4_0);
        if (s.name == "0.self_attn.q_a_proj.weight" || s.name == "logit_correction.out_proj.weight") CHECK(s.type == GGML_TYPE_Q8_0);
    }
    CHECK(q4_count == 5 * p.dims.layers);
    CHECK(!p.dims.gguf_q8 && p.dims.gate_mlp_type() == kTypeQ4_0);
    CHECK(!parse(meta_text(tensors, "\"logit_correction_rank\":64,\"vocab_size\":120832,"), p, err));
    CHECK(parse(meta_text(tensors), p, err) && !dfly_check_shapes(p.tensors, p.dims, err));
    for (const char* name : {"mtp_fusion.gate2", "logit_correction.slot_scale", "confidence_head.proj.weight",
                             "logit_correction.out_proj.weight"}) {
        CHECK(parse(meta_text(tensors, logit_meta), p, err));
        p.tensors[name].shape.back()--;
        CHECK(!dfly_check_shapes(p.tensors, p.dims, err));
    }
}

void test_gguf_record() {
    auto tensors = logit_tensors();
    for (int i = 0; i < 5; ++i) {
        const std::string prefix = std::to_string(i) + ".self_attn.";
        tensors.erase(prefix + "kv_b_proj.weight");
        tensors[prefix + "k_b_proj.weight"].shape = {32, 512, 192};
        tensors[prefix + "v_b_proj.weight"].shape = {32, 256, 512};
    }
    for (auto& [name, t] : tensors) {
        uint64_t elems = 1;
        for (auto dim : t.shape) elems *= dim;
        t.type = t.shape.size() > 1 && name != "confidence_head.proj.weight" ? GGML_TYPE_Q8_0 : kTypeF32;
        t.bytes = t.type == GGML_TYPE_Q8_0 ? elems / 32 * 34 : elems * 4;
    }
    const std::string fmt = "\"format\":\"gguf-q8_0\",";
    const std::string text = meta_text(tensors, fmt + logit_meta, true);
    DflyPack p;
    std::string err;
    CHECK(parse(text, p, err) && dfly_check_shapes(p.tensors, p.dims, err));
    CHECK(p.dims.gguf_q8 && p.dims.gate_mlp_type() == GGML_TYPE_Q8_0);
    uint64_t bytes = 0;
    int q8 = 0, f32 = 0;
    for (const auto& s : dfly_specs(p.dims)) {
        const auto& t = p.tensors.at(s.name);
        CHECK(t.type == s.type && s.conversion(t.type) == core::Conv::Copy);
        q8 += s.type == GGML_TYPE_Q8_0;
        f32 += s.type == kTypeF32;
        bytes += s.bytes();
    }
    CHECK(q8 == 55 && f32 == 41 && bytes == 905612448);
    const auto size = dfly_weight_bytes(p.dims);
    CHECK(size.payload == bytes && size.allocation == 961243136);
    check_target(p.dims);
    auto bad = p.tensors;
    bad["0.self_attn.k_b_proj.weight"].shape = {32, 192, 512};
    CHECK(!dfly_check_shapes(bad, p.dims, err));
    bad = p.tensors;
    bad["0.self_attn.v_b_proj.weight"].bytes--;
    CHECK(!dfly_check_shapes(bad, p.dims, err));
    bad = p.tensors;
    bad["0.mlp.down_proj.weight"].type = kTypeF32;
    CHECK(!dfly_check_shapes(bad, p.dims, err));
    bad = p.tensors;
    bad["final_norm.weight"].type = kTypeBF16;
    CHECK(!dfly_check_shapes(bad, p.dims, err));
    bad = p.tensors;
    bad["extra.weight"] = bad.at("final_norm.weight");
    CHECK(!dfly_check_shapes(bad, p.dims, err));
    CHECK(!parse(text, p, err, 0, 1024));
    std::string unaligned = text;
    unaligned.replace(unaligned.find("\"offset\":1024"), 13, "\"offset\":1025");
    CHECK(!parse(unaligned, p, err));
    CHECK(!parse(meta_text(tensors, fmt, true), p, err));
    CHECK(!parse(meta_text(tensors, logit_meta, true), p, err));
}

void test_pack_record() {
    const auto tensors = real_tensors(5);
    DflyPack p;
    std::string err;
    CHECK(parse(meta_text(tensors), p, err, 4096));
    CHECK(p.present);
    CHECK(p.dims.layers == 5 && p.dims.mask_id == 120009 && p.dims.topk == 2048);
    CHECK(p.dims.kv_layers == (std::vector<int>{25, 29, 33, 37, 41}));
    CHECK(p.tensors.size() == 87);   // the checkpoint's count: 5 x 15 + 12
    CHECK(p.tensors.begin()->second.offset >= 4096 + 1000);   // offsets are the section's plus the record's
    CHECK(dfly_check_shapes(p.tensors, p.dims, err));
    CHECK(p.dims.E == 3072 && p.dims.q_lora == 1024 && p.dims.heads == 32 && p.dims.ffn == 9216 && p.dims.hc_ffn == 3072);
    check_target(p.dims);
    // the drafter's bytes: 0.85B parameters in BF16 is the 1.69 GB the model card gives
    uint64_t bytes = 0;
    for (const DflySpec& s : dfly_specs(p.dims)) bytes += s.elems() * 2;
    CHECK(dfly_specs(p.dims).size() == 87);
    int q4_count = 0;
    for (const auto& s : dfly_specs(p.dims)) q4_count += s.type == kTypeQ4_0;
    CHECK(q4_count == 5 * p.dims.layers);
    CHECK(!p.dims.gguf_q8 && p.dims.gate_mlp_type() == kTypeQ4_0);
    CHECK(bytes > 1'680'000'000ull && bytes < 1'700'000'000ull);

    // absent, a wrong shape, a missing tensor, a window of the context, a layer count that disagrees: refused or not present
    CHECK(parse("null", p, err) && !p.present);
    auto bad = tensors;
    bad["3.mlp.up_proj.weight"].shape = {9216, 3071};
    CHECK(parse(meta_text(bad), p, err) && !dfly_check_shapes(p.tensors, p.dims, err));
    bad = tensors;
    bad["0.self_attn.linear_gate.weight"].shape = {100, 3072};   // not a multiple of 256
    CHECK(parse(meta_text(bad), p, err) && !dfly_check_shapes(p.tensors, p.dims, err));
    bad = tensors;
    bad["final_norm.weight"].shape = {0};
    CHECK(parse(meta_text(bad), p, err) && !dfly_check_shapes(p.tensors, p.dims, err));
    bad = tensors;
    bad.erase("mtp_fusion.gate");
    CHECK(parse(meta_text(bad), p, err) && !dfly_check_shapes(p.tensors, p.dims, err));
    CHECK(!parse(meta_text(tensors).replace(meta_text(tensors).find("\"context_local_window\":0"), 24, "\"context_local_window\":64"), p, err));
    std::string s = meta_text(tensors);
    s.replace(s.find("\"layers\":5"), 10, "\"layers\":4");
    CHECK(!parse(s, p, err));
    s = meta_text(tensors);
    s.replace(s.find("\"dtype\":\"BF16\""), 14, "\"dtype\":\"F32\"");
    CHECK(!parse(s, p, err));
}

void test_draft_count() {
    DflyDims d;
    for (int rank : {0, 128}) {
        d.lc_rank = rank;
        const int limit = rank ? 7 : 5;
        CHECK(d.draft_count(8, 0, 64) == limit);
        CHECK(d.draft_count(0, 0, 64) == 0);
        CHECK(d.draft_count(8, 64, 64) == 0);
        CHECK(d.draft_count(8, 63, 64) == 0);
        CHECK(d.draft_count(1, 62, 64) == 1);
        CHECK(d.draft_count(2, 60, 64) == 2);
        CHECK(d.draft_count(8, 60, 64) == 3);
        CHECK(d.draft_count(8, 63 - limit, 64) == limit);
    }
}

void test_source_row() {
    unsigned sel[kDflyTapRows] = {};
    const unsigned all = (1u << 5) - 1;
    // a window began at position 100 and kept rows 0..2 whole, row 3's hidden state only
    for (int r = 0; r < 3; ++r) sel[r] = all;
    sel[3] = all & ~(1u << 2);
    const unsigned hid = 0xFu;
    CHECK(dfly_source_row(100, hid, sel, 5, 101) == 0);   // the token at 101 was chosen by the row at 100
    CHECK(dfly_source_row(100, hid, sel, 5, 103) == 2);
    CHECK(dfly_source_row(100, hid, sel, 5, 104) == -1);  // row 3 lacks a selection
    CHECK(dfly_source_row(100, hid, sel, 5, 100) == -1);  // the row before the window is not kept
    CHECK(dfly_source_row(100, hid, sel, 5, 200) == -1);
    CHECK(dfly_source_row(100, 0x3u, sel, 5, 103) == -1);  // no hidden state for row 2
    CHECK(dfly_source_row(-1, hid, sel, 5, 1) == -1);      // invalidated
}

void test_sampled_chance() {
    CHECK(std::abs(dfly_sampled_chance(0.5f, 0.5f) - 0.2f) < 1e-6f);
    for (float c : {0.f, 0.1f, 0.5f, 0.9f, 1.f}) {
        float prev = 0.f;
        for (float p : {0.f, 0.1f, 0.5f, 0.9f, 1.f}) {
            const float q = dfly_sampled_chance(c, p);
            CHECK(q > prev && q < 1.f);
            CHECK(q == dfly_sampled_chance(p, c));
            prev = q;
        }
    }
}

void test_draft_loop() {
    // draft j sees the token before it: the anchor, then each draft
    std::vector<int32_t> seen;
    int32_t ids[5];
    float conf[5];
    int made = -1;
    CHECK(dfly_draft_loop(
        5, 7,
        [&](int j, int32_t prev, int32_t& tok, float& c, bool&) {
            seen.push_back(prev);
            tok = 10 * (j + 1) + (int32_t) seen.size();
            c = 0.5f + 0.1f * (float) j;
            return true;
        },
        ids, conf, made));
    CHECK(seen == (std::vector<int32_t>{7, 11, 22, 33, 44}) && made == 5);
    CHECK(ids[4] == 55 && std::fabs(conf[3] - 0.8f) < 1e-6f);
    CHECK(!dfly_draft_loop(3, 0, [](int j, int32_t, int32_t&, float&, bool&) { return j < 1; }, ids, conf, made));
    // a step that ends the block: the drafts before it are kept, no step runs after it
    seen.clear();
    CHECK(dfly_draft_loop(
        5, 7,
        [&](int j, int32_t prev, int32_t& tok, float&, bool& go) {
            seen.push_back(prev);
            if (j == 2) go = false;
            else tok = 100 + j;
            return true;
        },
        ids, conf, made));
    CHECK(made == 2 && ids[1] == 101 && seen == (std::vector<int32_t>{7, 100, 101}));
}

void test_flags() {
    core::fixture::TempDir dir;
    const auto current = core::fixture::write_model(dir.path / "hy41.basalt",
        {{"meta", R"({"dfly2":{"logit_correction_rank":128}})"}, {"dfly", "weights"}});
    const auto original = core::fixture::write_model(dir.path / "hy4.basalt",
        {{"meta", R"({"dfly2":{"layers":5}})"}, {"dfly", "weights"}});
    const auto target = core::fixture::write_model(dir.path / "target.basalt", {{"meta", "{}"}});
    const auto window = [](const std::string& path, int lookup, int spec = -1) {
        program::CommonOptions o;
        o.model = path;
        o.suffix_draft = lookup;
        if (spec >= 0) { o.spec_given = true; o.spec = spec; }
        dfly_finish_flags(o);
        return o.spec;
    };
    CHECK(window(current, 0) == 8);
    CHECK(window(original, 0) == 6);
    CHECK(window(target, 0) == 0);
    CHECK(window(current, 1) == 8);
    CHECK(window(original, 1) == 8);
    CHECK(window(current, 0, 4) == 4);
    CHECK(window(current, 0, 0) == 0);

    // no pack: with --suffix-draft 0 a given --spec without an oracle is dropped, none stays 0; with prompt lookup on it opens at kDflyMaxWindow
    program::CommonOptions p;
    p.spec = 6;
    p.spec_given = true;
    p.suffix_draft = 0;
    dfly_finish_flags(p);
    CHECK(p.spec == 0);
    program::CommonOptions q;
    q.suffix_draft = 0;
    dfly_finish_flags(q);
    CHECK(q.spec == 0);
    program::CommonOptions s;
    dfly_finish_flags(s);
    CHECK(s.spec == kDflyMaxWindow);
    program::CommonOptions r;
    r.spec = 6;
    r.spec_given = true;
    r.suffix_draft = 0;
    r.spec_oracle = "t.txt";
    dfly_finish_flags(r);
    CHECK(r.spec == 6);
}

// ---- exact verification --------------------------------------------------------------------------------------------------

constexpr int kVocab = 23;

// The fake target: row i's logits are a function of the whole token history up to it, so a wrong draft in a window changes
// every later row, like a real model's. The pick is the argmax, or a draw keyed by the output position (a counter-based
// draw: the token at output index k is drawn from (seed, k) whatever the window it is made in).
struct FakeTarget {
    uint64_t seed;
    bool sampled;
    static uint64_t mix(uint64_t x) {
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull; x ^= x >> 33;
        return x;
    }
    std::vector<double> logits(const std::vector<int32_t>& hist) const {
        uint64_t h = seed;
        for (size_t i = hist.size() > 3 ? hist.size() - 3 : 0; i < hist.size(); ++i) h = mix(h * 31 + (uint64_t) hist[i] + 1);
        std::vector<double> l(kVocab);
        for (int v = 0; v < kVocab; ++v) l[(size_t) v] = (double) (mix(h + (uint64_t) v * 977) % 10000) / 1000.0;
        return l;
    }
    int32_t pick(const std::vector<int32_t>& hist, int64_t out_index) const {
        const std::vector<double> l = logits(hist);
        if (!sampled) return (int32_t) (std::max_element(l.begin(), l.end()) - l.begin());
        // Gumbel-max with noise from (seed, output index, token): the row's own draw
        int best = 0;
        double bv = -1e300;
        for (int v = 0; v < kVocab; ++v) {
            const double u = ((double) (mix(seed ^ mix((uint64_t) out_index * 131 + (uint64_t) v)) >> 11) + 0.5) / 9007199254740992.0;
            const double sc = l[(size_t) v] - std::log(-std::log(u));
            if (sc > bv) { bv = sc; best = v; }
        }
        return best;
    }
};

// Plain decoding: one row a step.
std::vector<int32_t> plain(const FakeTarget& t, std::vector<int32_t> prompt, int n) {
    std::vector<int32_t> out, hist = prompt;
    for (int k = 0; k < n; ++k) {
        const int32_t tok = t.pick(hist, k);
        out.push_back(tok);
        hist.push_back(tok);
    }
    return out;
}

// The window loop of the engine (src/program/generate/adapter.cpp): the window is the last pick and the drafts; row i's pick
// follows the window's first i + 1 tokens; the longest prefix of drafts the rows confirm is kept, with the row after it.
std::vector<int32_t> drafted(const FakeTarget& t, std::vector<int32_t> prompt, int n, int block, std::mt19937& rng, double quality,
                             long& offered, long& accepted) {
    std::vector<int32_t> out, hist = prompt;
    int32_t next = t.pick(hist, 0);
    out.push_back(next);
    while ((int) out.size() < n) {
        // the drafter: a draft is the true continuation with probability `quality`, else any token; each draft sees the one before
        const int nd = std::uniform_int_distribution<int>(0, block - 1)(rng);
        std::vector<float> c((size_t) block);
        std::vector<int32_t> truth_hist = hist;
        truth_hist.push_back(next);
        std::vector<int32_t> ids((size_t) block);
        int made = 0;
        dfly_draft_loop(
            nd, next,
            [&](int j, int32_t prev, int32_t& tok, float& chance, bool&) {
                (void) prev;
                const int64_t at = (int64_t) out.size() + j;
                const int32_t truth = t.pick(truth_hist, at);   // what plain decoding picks next
                truth_hist.push_back(truth);
                tok = std::bernoulli_distribution(quality)(rng) ? truth : std::uniform_int_distribution<int32_t>(0, kVocab - 1)(rng);
                chance = 0.5f;
                return true;
            },
            ids.data(), c.data(), made);
        std::vector<int32_t> window = {next};
        window.insert(window.end(), ids.begin(), ids.begin() + nd);
        // row i: the pick after hist + window[0..i], drawn at the output index of the token it picks
        std::vector<int32_t> rows;
        std::vector<int32_t> h = hist;
        for (int i = 0; i <= nd; ++i) {
            h.push_back(window[(size_t) i]);
            rows.push_back(t.pick(h, (int64_t) out.size() + i));
        }
        int a = 0;
        while (a < nd && window[(size_t) a + 1] == rows[(size_t) a]) ++a;
        offered += nd;
        accepted += a;
        hist.push_back(next);
        for (int i = 0; i < a; ++i) hist.push_back(window[(size_t) i + 1]);
        for (int i = 0; i <= a && (int) out.size() < n; ++i) out.push_back(rows[(size_t) i]);
        next = rows[(size_t) a];
    }
    out.resize((size_t) n);
    return out;
}

void test_exact_verify() {
    long offered = 0, accepted = 0;
    for (int sampled = 0; sampled < 2; ++sampled) {
        for (uint64_t seed = 1; seed <= 40; ++seed) {
            const FakeTarget t{seed, sampled != 0};
            std::mt19937 rng((uint32_t) seed);
            std::vector<int32_t> prompt = {3, 1, 4, 1, 5};
            const std::vector<int32_t> want = plain(t, prompt, 60);
            for (double q : {0.0, 0.4, 0.9, 1.0}) {
                for (int block : {2, 4, 6}) {
                    const std::vector<int32_t> got = drafted(t, prompt, 60, block, rng, q, offered, accepted);
                    if (got != want) {
                        std::fprintf(stderr, "dfly_test: stream differs (sampled %d, seed %llu, quality %.1f, block %d)\n", sampled,
                                     (unsigned long long) seed, q, block);
                        ++g_fail;
                        return;
                    }
                }
            }
        }
    }
    CHECK(offered > 1000 && accepted > 100 && accepted < offered);   // the windows really held drafts, some right, some wrong
}

void test_engram_bounds() {
    EngramInfo en;
    en.present = true;
    en.n_gram = 3;
    en.n_head = 2;
    en.pad_token_id = 0;
    en.token_map = {1, 2, 3, 4};
    en.mult = {3, 5, 7};
    en.primes = {11, 13, 17, 19};
    en.offsets = {0, 100, 200, 300};
    uint32_t ids[4] = {};
    float valid = 0.f;
    engram_ids(en, 0, 2, 1, 3, 5, false, ids, valid);
    CHECK(valid == 1.f);
    CHECK(ids[0] < 11 && ids[1] >= 100 && ids[1] < 113 && ids[2] >= 200 && ids[2] < 217 && ids[3] >= 300 && ids[3] < 319);

    // n_gram > 3 must not read past prev[2] / toks[4]
    EngramInfo bad_gram = en;
    bad_gram.n_gram = 4;
    bad_gram.mult = {3, 5, 7, 11};
    bad_gram.primes = {11, 13, 17, 19, 23, 29};
    bad_gram.offsets = {0, 100, 200, 300, 400, 500};
    valid = 1.f;
    uint32_t ids6[6] = {};
    engram_ids(bad_gram, 0, 2, 1, 3, 5, false, ids6, valid);
    CHECK(valid == 0.f);

    // n_gram < 2, n_head <= 0, and negative or out-of-range layer index must fail safely
    EngramInfo small_gram = en;
    small_gram.n_gram = 1;
    valid = 1.f;
    engram_ids(small_gram, 0, 2, 1, 3, 5, false, ids, valid);
    CHECK(valid == 0.f);

    EngramInfo zero_head = en;
    zero_head.n_head = 0;
    valid = 1.f;
    engram_ids(zero_head, 0, 2, 1, 3, 5, false, ids, valid);
    CHECK(valid == 0.f);

    valid = 1.f;
    engram_ids(en, -1, 2, 1, 3, 5, false, ids, valid);
    CHECK(valid == 0.f);

    valid = 1.f;
    engram_ids(en, 1, 2, 1, 3, 5, false, ids, valid);
    CHECK(valid == 0.f);

    // zero prime must not divide by zero
    EngramInfo zero_prime = en;
    zero_prime.primes[1] = 0;
    valid = 0.f;
    engram_ids(zero_prime, 0, 2, 1, 3, 5, false, ids, valid);
    CHECK(valid == 1.f && ids[1] == 100);

    // out-of-range pad_token_id (positive or negative) must not read OOB
    EngramInfo bad_pad = en;
    bad_pad.pad_token_id = 999;
    valid = 0.f;
    engram_ids(bad_pad, 0, 2, 1, 3, 0, false, ids, valid);
    CHECK(valid == 1.f);

    bad_pad.pad_token_id = -1;
    valid = 0.f;
    engram_ids(bad_pad, 0, 2, 1, 3, 0, false, ids, valid);
    CHECK(valid == 1.f);
}

// Optional real packs exercise the same section offsets, load conversions and tensor sizes as the device plan.
void test_pack_file(const char* path) {
    Pack pack;
    std::string err;
    if (!open_pack(path, pack, err)) {
        std::printf("FAIL: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    DflyPack p;
    if (!read_dfly_pack(pack, p, err) || !p.present) {
        std::printf("FAIL: %s: %s\n", path, err.empty() ? "missing drafter" : err.c_str());
        ++g_fail;
        return;
    }
    for (const auto& s : dfly_specs(p.dims)) {
        const auto& t = p.tensors.at(s.name);
        CHECK(core::conv_out_bytes(s.conversion(t.type), t.bytes) == s.bytes());
    }
    std::printf("%s: %zu draft tensors\n", path, p.tensors.size());
}

}  // namespace

int main(int argc, char** argv) {
    test_device_layout();
    test_optional_section();
    test_pack_record();
    test_logit_correction_record();
    test_gguf_record();
    test_engram_bounds();
    test_draft_count();
    test_source_row();
    test_sampled_chance();
    test_draft_loop();
    test_flags();
    test_exact_verify();
    for (int i = 1; i < argc; ++i) test_pack_file(argv[i]);
    if (g_fail) return 1;
    std::printf("dfly_test: ok\n");
    return 0;
}
