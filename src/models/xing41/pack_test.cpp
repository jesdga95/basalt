// src/models/xing41/pack_test.cpp - CPU unit tests for Xing4.1-Flash metadata and experts.layout parsing.
#include "models/xing41/meta.hpp"
#include "models/xing41/pack.hpp"

#include "basalt/ggml/ggml.h"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::xing41;

namespace {

int g_fail = 0;
void check(bool ok, const char* msg) {
    if (!ok) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

Geometry make_release_geo() {
    Geometry g;
    g.n_layers = 45;
    g.n_dense = 3;
    g.n_embd = 4096;
    g.n_ff = 18432;
    g.n_vocab = 131072;
    g.context_length = 1048576;
    g.n_expert = 256;
    g.n_used = 8;
    g.n_shared = 1;
    g.n_ff_exp = 2048;
    // Matches Xing4.1-Flash config.json: full on 0, 1, 5, 9, ..., 41 (12 full, 33 shared)
    g.indexer_types.assign(45, 0);
    g.indexer_types[0] = 1;
    for (int l = 1; l < 45; l += 4) g.indexer_types[(size_t) l] = 1;
    return g;
}

void test_index_share_geometry() {
    const Geometry g = make_release_geo();
    check(g.num_full_indexers() == 12, "release geometry has 12 full indexers");
    check(g.is_full_indexer(0) && g.is_full_indexer(1) && !g.is_full_indexer(2) && !g.is_full_indexer(4) &&
              g.is_full_indexer(5) && g.is_full_indexer(41) && !g.is_full_indexer(44),
          "IndexShare full/shared pattern matches config.json");
    check(g.is_dense_mlp(0) && g.is_dense_mlp(2) && !g.is_dense_mlp(3), "first 3 layers are dense MLP");
    check(g.qk_head_dim() == 192, "qk_head_dim = 128 + 64 = 192");
}

void test_experts_layout_nvfp4() {
    Geometry g;
    g.n_layers = 6;
    g.n_dense = 1;
    g.n_expert = 16;
    g.n_used = 4;
    g.n_embd = 256;
    g.n_ff_exp = 128;

    // Anti-tautology ground truth:
    // NVFP4 (type 40): 36 bytes per 64 weights.
    // gate [128, 256] = 128 * (256/64) * 36 = 18432 B
    // up   [128, 256] = 18432 B
    // down [256, 128] = 256 * (128/64) * 36 = 18432 B
    // + 16-byte fp32 scale tail {s_gate, s_up, s_down, 0} -> 55312 B/expert
    const uint64_t blob = 55312;
    const uint64_t layer_stride = blob * 16;   // 884992 B/layer
    const uint64_t section_bytes = layer_stride * 5;
    std::string text = "# experts v7\n";
    for (int l = 1; l < 6; ++l) {
        text += std::to_string(l) + " " + std::to_string(GGML_TYPE_NVFP4) + " " + std::to_string(GGML_TYPE_NVFP4) +
                " " + std::to_string((uint64_t) (l - 1) * layer_stride) + " " + std::to_string(blob) + " " +
                std::to_string(GGML_TYPE_NVFP4) + "\n";
    }
    std::vector<ExpertLayer> out;
    std::string err;
    check(parse_experts_layout(text, g, section_bytes, out, err), "valid v7 NVFP4 layout parses");
    check(!out[0].present && out[1].present && out[5].present, "dense layer 0 absent, MoE layers 1..5 present");
    check(out[1].gu_type == GGML_TYPE_NVFP4 && out[1].d_type == GGML_TYPE_NVFP4, "NVFP4 types preserved");
    check(out[5].offset == 4 * layer_stride && out[5].blob_bytes == 55312, "exact layer 5 offset and blob_bytes");

    // Boundary refusal: 1 byte short section must fail
    err.clear();
    check(!parse_experts_layout(text, g, section_bytes - 1, out, err), "truncated experts section refused");

    // Missing layer refusal
    err.clear();
    std::string short_text = "# experts v7\n1 40 40 0 55312 40\n";
    check(!parse_experts_layout(short_text, g, section_bytes, out, err), "missing MoE layers refused");

    // Mismatched gate/up type refusal
    err.clear();
    std::string bad_up = "# experts v7\n1 40 40 0 55312 39\n";
    check(!parse_experts_layout(bad_up, g, section_bytes, out, err), "mismatched gate/up type refused");

    // Dense layer entry refusal
    err.clear();
    std::string bad_dense = "# experts v7\n0 40 40 0 55312 40\n";
    check(!parse_experts_layout(bad_dense, g, section_bytes, out, err), "expert entry for dense layer refused");

    // Unsupported F32 expert type refusal
    err.clear();
    std::string bad_f32 = "# experts v7\n1 0 0 0 55312 0\n";
    check(!parse_experts_layout(bad_f32, g, section_bytes, out, err), "F32 expert type refused");
}

void test_meta_validation(const char* backing_file) {
    std::vector<std::shared_ptr<VirtualGguf>> keep;
    auto make_gguf = [&](std::initializer_list<uint64_t> idx_types, const char* tag) {
        auto v = std::make_shared<VirtualGguf>();
        v->data_path = backing_file;
        keep.push_back(v);
        auto set_u = [&](const std::string& k, uint64_t val) {
            MetaValue mv;
            mv.type = MetaType::U64;
            mv.u = val;
            v->meta[k] = mv;
        };
        auto set_s = [&](const std::string& k, const std::string& val) {
            MetaValue mv;
            mv.type = MetaType::STRING;
            mv.s = val;
            v->meta[k] = mv;
        };
        MetaValue arr;
        arr.type = MetaType::ARRAY;
        arr.elem = MetaType::U64;
        arr.count = idx_types.size();
        for (uint64_t x : idx_types) {
            MetaValue item;
            item.type = MetaType::U64;
            item.u = x;
            arr.items.push_back(item);
        }
        v->meta["xing41.attention.indexer.types"] = arr;
        set_s("general.architecture", "xing41");
        set_u("xing41.block_count", 6);
        set_u("xing41.leading_dense_block_count", 1);
        set_u("xing41.embedding_length", 256);
        set_u("xing41.feed_forward_length", 512);
        set_u("xing41.vocab_size", 1024);
        set_u("xing41.context_length", 4096);
        set_u("xing41.expert_count", 16);
        set_u("xing41.expert_used_count", 4);
        set_u("xing41.expert_shared_count", 1);
        set_u("xing41.expert_feed_forward_length", 128);
        set_u("xing41.attention.head_count", 16);
        set_u("xing41.attention.q_lora_rank", 256);
        set_u("xing41.attention.kv_lora_rank", 512);
        set_u("xing41.attention.qk_nope_head_dim", 128);
        set_u("xing41.attention.qk_rope_head_dim", 64);
        set_u("xing41.attention.v_head_dim", 128);
        set_u("xing41.attention.indexer.head_count", 64);
        set_u("xing41.attention.indexer.head_dim", 128);
        set_u("xing41.attention.indexer.top_k", 16);
        const std::string key = std::string("__xing41_test_") + tag;
        gguf_register_virtual(key, v);
        return key;
    };

    {
        GgufFile g(make_gguf({1, 1, 0, 0, 0, 1}, "ok"));
        check(validate_meta(g).empty(), "valid xing41 metadata passes validate_meta");
        const model::ModelDesc d = describe_meta(g);
        check(d.arch == "xing41" && d.n_layers == 6 && d.n_embd == 256 && d.n_expert == 16 && d.n_expert_used == 4 &&
                  d.n_ff_exp == 128 && d.n_vocab == 1024 && d.context_length == 4096,
              "describe_meta fills all ModelDesc fields accurately");
    }
    {
        GgufFile g(make_gguf({0, 1, 0, 0, 0, 1}, "bad0"));
        check(!validate_meta(g).empty(), "shared indexer on layer 0 is refused");
    }
    {
        GgufFile g(make_gguf({1, 1, 0}, "short"));
        check(!validate_meta(g).empty(), "short indexer.types array is refused");
    }
}

void test_open_real_pack(const char* pack_path) {
    Pack p;
    std::string err;
    check(open_pack(pack_path, p, err), ("open_pack failed: " + err).c_str());
    if (!err.empty()) return;
    check(p.geo.n_layers == 6 && p.geo.n_dense == 1, "opened tiny pack has 6 layers, 1 dense");
    check(p.geo.n_embd == 256 && p.geo.n_vocab == 1024, "opened tiny pack embd=256, vocab=1024");
    check(p.geo.kv_lora == 512 && p.geo.qk_nope == 128 && p.geo.qk_rope == 64 && p.geo.v_dim == 128,
          "opened tiny pack has real MLA dims");
    check(p.geo.num_full_indexers() == 3, "opened tiny pack has 3 full indexers");
    check(p.geo.indexer_slot[0] == 0 && p.geo.indexer_slot[1] == 1 && p.geo.indexer_slot[2] == -1 &&
              p.geo.indexer_slot[4] == -1 && p.geo.indexer_slot[5] == 2,
          "IndexShare slot mapping 0,1,-1,-1,-1,2");
    check(p.find("token_embd.weight") != nullptr && p.find("output.weight") != nullptr &&
              p.find("output_norm.weight") != nullptr,
          "global tensors present");
    check(p.find(0, "indexer.wq_b.weight") != nullptr && p.find(2, "indexer.wq_b.weight") == nullptr &&
              p.find(5, "indexer.wq_b.weight") != nullptr,
          "indexer tensors present only on full layers");
    check(p.find(6, "attn_norm.weight") == nullptr, "MTP layer 6 excluded from pack");
    check(!p.experts[0].present && p.experts[1].present && p.experts[5].present, "experts present on layers 1..5");
}

void test_experts_layout_stq_v8() {
    Geometry g;
    g.n_layers = 3;
    g.n_dense = 1;
    g.n_expert = 4;
    // Mixed W16 (192=n24, 196=n32, 200=n40) and W18 (219=n48) PAIR1 experts in v8 layout
    const std::string good =
        "# experts v8\n"
        "1 219 219 0 4000 219\n"
        "e 1 0 192 192 192 2000\n"
        "e 1 1 196 196 196 2600\n"
        "e 1 2 200 200 200 3200\n"
        "e 1 3 219 219 219 4000\n"
        "2 166 166 11800 3000 166\n";
    std::vector<ExpertLayer> out;
    std::string err;
    check(parse_experts_layout(good, g, 11800 + 4 * 3000, out, err), ("valid STQ v8 failed: " + err).c_str());
    check(is_stq_layer(out[1]) && out[1].has_per_expert(), "layer 1 is v8 per-expert STQ");
    check(out[1].gu_type_of(0) == 192 && out[1].gu_type_of(3) == 219, "v8 per-expert types preserved");
    check(out[1].blob_offset(0) == 0 && out[1].blob_offset(1) == 2000 && out[1].blob_offset(2) == 4600 &&
              out[1].blob_offset(3) == 7800,
          "v8 cumulative offsets exact");
    check(out[1].total_bytes(4) == 11800, "v8 total_bytes exact");
    check(is_stq_layer(out[2]) && !out[2].has_per_expert() && out[2].gu_type_of(2) == 166,
          "layer 2 uniform EXL3 accepted alongside v8 PAIR1");

    // Duplicate expert must fail
    const std::string dup =
        "# experts v8\n"
        "1 219 219 0 4000 219\n"
        "e 1 0 192 192 192 2000\n"
        "e 1 0 196 196 196 2600\n"
        "e 1 2 200 200 200 3200\n"
        "e 1 3 219 219 219 4000\n"
        "2 166 166 11800 3000 166\n";
    check(!parse_experts_layout(dup, g, 100000, out, err), "duplicate v8 expert rejected");

    // Mixed EXL3 + PAIR1 inside one layer must fail
    const std::string mixed =
        "# experts v8\n"
        "1 219 219 0 4000 219\n"
        "e 1 0 166 166 166 2000\n"
        "e 1 1 196 196 196 2600\n"
        "e 1 2 200 200 200 3200\n"
        "e 1 3 219 219 219 4000\n"
        "2 166 166 11800 3000 166\n";
    check(!parse_experts_layout(mixed, g, 100000, out, err), "mixed EXL3/PAIR1 within one layer rejected");

    // Widest blob mismatch must fail
    const std::string bad_max =
        "# experts v8\n"
        "1 219 219 0 5000 219\n"
        "e 1 0 192 192 192 2000\n"
        "e 1 1 196 196 196 2600\n"
        "e 1 2 200 200 200 3200\n"
        "e 1 3 219 219 219 4000\n"
        "2 166 166 11800 3000 166\n";
    check(!parse_experts_layout(bad_max, g, 100000, out, err), "mismatched v8 slot max bytes rejected");
}

void test_dense_stq_type_parser() {
    int rn = 0, win = 0;
    check(parse_dense_stq_type(192, rn, win) && rn == 24 && win == 16, "W16 n24 parsed");
    check(parse_dense_stq_type(212, rn, win) && rn == 64 && win == 16, "W16 n64 parsed");
    check(parse_dense_stq_type(217, rn, win) && rn == 44 && win == 18, "W18 n44 parsed");
    check(parse_dense_stq_type(227, rn, win) && rn == 64 && win == 18, "W18 n64 parsed");
    check(!parse_dense_stq_type(213, rn, win), "sub-24 W16 n16 rejected for dense_stq");
    check(!parse_dense_stq_type(216, rn, win), "sub-24 W16 n22 rejected for dense_stq");
    check(!parse_dense_stq_type(8, rn, win) && !parse_dense_stq_type(228, rn, win), "non-PAIR1 types rejected");
}

}  // namespace

int main(int argc, char** argv) {
    test_index_share_geometry();
    test_experts_layout_nvfp4();
    test_experts_layout_stq_v8();
    test_dense_stq_type_parser();
    test_meta_validation(argv[0]);
    if (argc > 1) test_open_real_pack(argv[1]);
    if (g_fail) {
        std::printf("xing41_pack_test: %d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("xing41_pack_test: ok\n");
    return 0;
}
