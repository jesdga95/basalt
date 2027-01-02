// tests/models/museglimmer/stq_pack_test.cpp - CPU-only loader checks for dense STQ_PAIR1 packs, no external pack
// needed: type ids 192..212 (W16) and 217..227 (W18) with their rates and blob bytes, and open_pack's strict
// codebook validation on synthetic packs - meta.stq.codebook must name exactly the windows the pack's STQ tensors
// hold (W16 only, W18 only, or both), and the stq.layout header must carry the same codebook, pair_major and the
// digest.  A real pack given as argument or in BASALT_MUSEGLIMMER_STQ_PACK is checked on top of that.
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/model_format.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/platform/clock.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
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

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("basalt-mg-stq-pack-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

struct Sec {
    std::string name;
    std::string data;
};

/// Writes a model file with the given sections, each at a multiple of kSectionAlign (as tests/core/model_file_test.cpp).
std::string write_model(const fs::path& path, const std::vector<Sec>& secs) {
    std::vector<char> file((size_t) core::kHeaderBytes, 0);
    core::FileHeader h{};
    std::memcpy(h.magic, core::kModelMagic, 8);
    h.version = core::kModelVersion;
    h.n_sections = (uint32_t) secs.size();
    for (size_t i = 0; i < secs.size(); ++i) {
        const uint64_t off = (file.size() + core::kSectionAlign - 1) / core::kSectionAlign * core::kSectionAlign;
        file.resize((size_t) off, 0);
        file.insert(file.end(), secs[i].data.begin(), secs[i].data.end());
        core::SectionEntry e{};
        std::memcpy(e.name, secs[i].name.data(), secs[i].name.size());
        e.offset = off;
        e.bytes = secs[i].data.size();
        std::memcpy(file.data() + sizeof h + i * sizeof e, &e, sizeof e);
    }
    h.file_bytes = file.size();
    std::memcpy(file.data(), &h, sizeof h);
    std::ofstream(path, std::ios::binary).write(file.data(), (std::streamsize) file.size());
    return path.string();
}

/// One synthetic STQ tensor: rows=128, K=256 (shape [K, rows]), at `offset` within the stq section.  The blob bytes
/// are hand-computed as rows*K*n/128 + 2*(K+rows) with 2*(256+128) = 768:
///   W16 n=24: 128*256*24/128 + 768 = 6144 + 768 = 6912
///   W18 n=44: 128*256*44/128 + 768 = 11264 + 768 = 12032
struct StqTensor {
    const char* name;
    int type_id;
    int rate_n;
    uint64_t offset;
    uint64_t bytes;
};

const StqTensor kW16 = {"blk.0.attn_output.weight", 192, 24, 0, 6912};
const StqTensor kW18 = {"blk.0.ffn_down.weight", 217, 44, 8192, 12032};
/// W18 PAIR1 ids 224..227 sit inside the dense EXL3 type block (224..240): 226 = n 62 and 227 = n 64 must open as PAIR1.
///   W18 n=62: 128*256*62/128 + 768 = 15872 + 768 = 16640
///   W18 n=64: 128*256*64/128 + 768 = 16384 + 768 = 17152
const StqTensor kW18n62 = {"blk.0.ffn_down.weight", 226, 62, 8192, 16640};
const StqTensor kW18n64 = {"blk.0.ffn_gate.weight", 227, 64, 32768, 17152};

/// The meta of a minimal valid Muse Glimmer pack (one layer, 256-wide embeddings, two heads of 128, 256 tokens)
/// holding the given STQ tensors and declaring the given meta.stq codebook.
std::string build_meta(const std::vector<const StqTensor*>& ts, const std::string& codebook) {
    std::string s =
        R"({"format":"basalt","arch":"museglimmer","gguf_kv":{)"
        R"("museglimmer.block_count":1,"museglimmer.embedding_length":256,"museglimmer.feed_forward_length":256,)"
        R"("museglimmer.attention.head_count":2,"museglimmer.attention.head_count_kv":1,)"
        R"("museglimmer.attention.key_length":128,"museglimmer.attention.sliding_window":2048,)"
        R"("museglimmer.attention.sliding_window_pattern":[true],)"
        R"("museglimmer.attention.layer_norm_rms_epsilon":1e-05,"museglimmer.attention.post_norm_epsilon":1e-08,)"
        R"("museglimmer.attention.q_scale":1.0,"museglimmer.rope.freq_base":500000.0,)"
        R"("museglimmer.output_multiplier":1.0,"museglimmer.final_logit_softcapping":30.0,)"
        R"("museglimmer.image_token_id":0,"museglimmer.context_length":4096,)"
        R"("tokenizer.ggml.tokens":[)";
    for (int i = 0; i < 256; ++i) {
        if (i) s += ",";
        s += "\"t" + std::to_string(i) + "\"";
    }
    s += "]},\"tensors\":{";
    for (size_t i = 0; i < ts.size(); ++i) {
        const StqTensor& t = *ts[i];
        if (i) s += ",";
        s += std::string("\"") + t.name + "\":{\"type\":\"STQ_PAIR1\",\"type_id\":" + std::to_string(t.type_id) +
             ",\"shape\":[256,128],\"bytes\":" + std::to_string(t.bytes) + ",\"offset\":" + std::to_string(t.offset) +
             ",\"section\":\"stq\",\"rate_n\":" + std::to_string(t.rate_n) + "}";
    }
    s += "},\"stq\":{\"format\":\"stq dense pair1 v1\",\"codebook\":\"" + codebook +
         "\",\"codebook_digest\":\"c089b4eb\",\"tile_order\":\"pair_major\",\"hadamard\":128}}";
    return s;
}

/// An stq.layout section: the header line (its tokens on line 0 or on a following comment line) and one data row per
/// tensor (name type_id rows K n trellis_bytes vec_bytes blob_bytes offset); the loader reads only the header.
std::string build_layout(const std::vector<const StqTensor*>& ts, const std::string& tokens, bool tokens_on_line0) {
    std::string s = "# stq dense pair1 v1";
    if (tokens_on_line0) s += " " + tokens;
    s += "\n";
    if (!tokens_on_line0) s += "# " + tokens + "\n";
    const uint64_t vec = 2 * (256 + 128);
    for (const StqTensor* tp : ts) {
        const StqTensor& t = *tp;
        s += std::string(t.name) + " " + std::to_string(t.type_id) + " 128 256 " + std::to_string(t.rate_n) + " " +
             std::to_string(t.bytes - vec) + " " + std::to_string(vec) + " " + std::to_string(t.bytes) + " " +
             std::to_string(t.offset) + "\n";
    }
    return s;
}

std::string tokens_for(const std::string& cb, bool hadamard) {
    return "codebook=" + cb + " tile_order=pair_major digest=c089b4eb" + (hadamard ? " hadamard=128" : "");
}

struct Scenario {
    const char* what;
    std::vector<const StqTensor*> tensors;
    std::string meta_cb;
    std::string layout_tokens;
    bool tokens_on_line0;
    bool expect_ok;
};
}  // namespace

int main(int argc, char** argv) {
    // the type-id ranges and rates, unconditionally
    int n = 0;
    check(mg::stq_pair_type(192, n) && n == 24, "type 192 is rate 24");
    check(mg::stq_pair_type(200, n) && n == 40, "type 200 is rate 40");
    check(mg::stq_pair_type(212, n) && n == 64, "type 212 is rate 64");
    check(mg::stq_pair_type(217, n) && n == 44, "type 217 is W18 rate 44");
    check(mg::stq_pair_type(227, n) && n == 64, "type 227 is W18 rate 64");
    check(!mg::stq_pair_type(191, n) && !mg::stq_pair_type(213, n) && !mg::stq_pair_type(216, n) &&
              !mg::stq_pair_type(228, n),
          "types outside the dense W16/W18 ranges are not PAIR1");
    // the blob bytes against hand-computed literals: rows*K*n/128 + 2*(K+rows)
    check(mg::stq_pair_blob_bytes(128, 128, 24) == 3584, "blob bytes 128x128 n24 = 128*128*24/128 + 2*256 = 3584");
    check(mg::stq_pair_blob_bytes(6656, 4096, 24) == 5133312,
          "blob bytes 6656x4096 n24 = 6656*4096*24/128 + 2*(4096+6656) = 5133312");
    check(mg::stq_pair_blob_bytes(128, 256, 24) == 6912 && mg::stq_pair_blob_bytes(128, 256, 44) == 12032,
          "blob bytes 128x256: n24 = 6912, W18 n44 = 12032");

    // synthetic packs: open_pack's strict codebook validation, unconditionally
    TempDir d;
    const std::vector<const StqTensor*> w16{&kW16}, w18{&kW18}, mixed{&kW16, &kW18};
    const std::vector<const StqTensor*> w18_62{&kW18n62}, w18_64{&kW18n64};
    const Scenario scenarios[] = {
        // accepted: the codebook names exactly the windows the pack's tensors hold
        {"W16-only pack, pair1-w16-v1", w16, "pair1-w16-v1", tokens_for("pair1-w16-v1", true), true, true},
        {"W18-only pack, pair1-w18-v1", w18, "pair1-w18-v1", tokens_for("pair1-w18-v1", false), false, true},
        {"mixed W16+W18 pack, pair1-w16+w18-v1", mixed, "pair1-w16+w18-v1", tokens_for("pair1-w16+w18-v1", true),
         true, true},
        // W18 PAIR1 ids 224..227 fall inside the dense EXL3 type block: 226 (n 62) and 227 (n 64) stay PAIR1
        {"W18 n=62 (type 226) pack, pair1-w18-v1", w18_62, "pair1-w18-v1", tokens_for("pair1-w18-v1", false), false,
         true},
        {"W18 n=64 (type 227) pack, pair1-w18-v1", w18_64, "pair1-w18-v1", tokens_for("pair1-w18-v1", false), false,
         true},
        // refused: the stq.layout header disagrees with meta.stq
        {"W16 pack, layout codebook pair1-w18-v1", w16, "pair1-w16-v1", tokens_for("pair1-w18-v1", false), true,
         false},
        {"W16 pack, layout codebook pair1-w16+w18-v1", w16, "pair1-w16-v1", tokens_for("pair1-w16+w18-v1", false),
         true, false},
        // refused: meta.stq and stq.layout name a window mix the pack's tensors do not hold
        {"W16-only tensors, pair1-w18-v1", w16, "pair1-w18-v1", tokens_for("pair1-w18-v1", false), true, false},
        {"W18-only tensors, pair1-w16-v1", w18, "pair1-w16-v1", tokens_for("pair1-w16-v1", false), true, false},
        {"W16-only tensors, pair1-w16+w18-v1", w16, "pair1-w16+w18-v1", tokens_for("pair1-w16+w18-v1", false), true,
         false},
        {"mixed tensors, pair1-w16-v1", mixed, "pair1-w16-v1", tokens_for("pair1-w16-v1", false), true, false},
        {"mixed tensors, pair1-w18-v1", mixed, "pair1-w18-v1", tokens_for("pair1-w18-v1", false), true, false},
        // refused: an unknown codebook and a duplicate codebook= token in the header
        {"layout codebook pair1-w99-v1", w16, "pair1-w16-v1", tokens_for("pair1-w99-v1", false), true, false},
        {"duplicate codebook= tokens", w16, "pair1-w16-v1",
         "codebook=pair1-w16-v1 codebook=pair1-w18-v1 tile_order=pair_major digest=c089b4eb", true, false},
    };
    for (size_t si = 0; si < sizeof scenarios / sizeof scenarios[0]; ++si) {
        const Scenario& sc = scenarios[si];
        uint64_t stq_bytes = 0;
        for (const StqTensor* tp : sc.tensors) stq_bytes = std::max(stq_bytes, tp->offset + tp->bytes);
        const std::string path = write_model(
            d.path / ("stq_" + std::to_string(si) + ".basalt"),
            {{"meta", build_meta(sc.tensors, sc.meta_cb)},
             {"gguf", std::string(256, '\0')},
             {"stq", std::string((size_t) stq_bytes, '\0')},
             {"stq.layout", build_layout(sc.tensors, sc.layout_tokens, sc.tokens_on_line0)}});
        mg::Pack p;
        std::string err;
        const bool ok = mg::open_pack(path, p, err);
        if (sc.expect_ok) {
            check(ok, sc.what);
            if (!ok) {
                std::printf("  open_pack error: %s\n", err.c_str());
                continue;
            }
            check(p.has_stq, "the synthetic pack reports STQ_PAIR1 tensors");
            check(p.geo.n_layers == 1 && p.geo.n_vocab == 256, "the synthetic geometry reads");
            for (const StqTensor* tp : sc.tensors) {
                const mg::TensorRef* t = p.find(tp->name);
                check(t != nullptr, tp->name);
                if (!t) continue;
                check(t->section == "stq" && t->rate_n == tp->rate_n && t->bytes == tp->bytes &&
                          t->type == tp->type_id,
                      "the synthetic tensor reads");
            }
        } else {
            check(!ok, sc.what);
            check(!err.empty(), "the refusal carries an error");
            if (!err.empty()) std::printf("  refused: %s\n", err.c_str());
        }
    }

    // negative control: a non-PAIR1 id inside the dense 224..240 block is still refused (type 240 = 224 + 16, dk2 16)
    {
        const StqTensor kNotAdmitted = {"blk.0.ffn_down.weight", 240, 0, 0, 8192};
        const std::vector<const StqTensor*> refused{&kNotAdmitted};
        const std::string path = write_model(
            d.path / "dense_id_240.basalt",
            {{"meta", build_meta(refused, "pair1-w16-v1")},
             {"gguf", std::string(256, '\0')},
             {"stq", std::string(8192, '\0')},
             {"stq.layout", build_layout(refused, tokens_for("pair1-w16-v1", true), true)}});
        mg::Pack p;
        std::string err;
        const bool ok = mg::open_pack(path, p, err);
        check(!ok && err.find("k2 16 not admitted") != std::string::npos,
              "a non-PAIR1 dense id in the 224..240 block (type 240, dk2 16) is still refused");
        if (!err.empty()) std::printf("  refused (expected): %s\n", err.c_str());
    }

    // synthetic STQ drafter packs: trunk-format independence (NVFP4, MXFP8, STQ), slab packing, and memory accounting
    {
        auto draft_kv = []() -> std::string {
            return R"("museglimmer.dflash.block_count":1,"museglimmer.dflash.block_size":16,)"
                   R"("museglimmer.dflash.mask_token_id":1,"museglimmer.dflash.target_layers":[1,13,25,37,49],)"
                   R"("museglimmer.dflash.conv_kernel":2,"museglimmer.dflash.conv_group":16,)"
                   R"("museglimmer.dflash.selector_rank":128,"museglimmer.dflash.selector_top_k":16,)"
                   R"("museglimmer.dflash.sliding_window":2048,"museglimmer.dflash.attention.head_count":2,)"
                   R"("museglimmer.dflash.attention.head_count_kv":1,"museglimmer.dflash.attention.key_length":128,)"
                   R"("museglimmer.dflash.feed_forward_length":256,"museglimmer.dflash.rope.freq_base":500000.0,)"
                   R"("museglimmer.dflash.attention.layer_norm_rms_epsilon":1e-05,)";
        };
        auto build_drafter_pack = [&](const fs::path& out_path, bool mx8_trunk, bool stq_trunk, bool all_ctx_stq,
                                      bool bad_conv_shape) -> std::string {
            std::string s =
                R"({"format":"basalt","arch":"museglimmer","gguf_kv":{)" + draft_kv() +
                R"("museglimmer.block_count":1,"museglimmer.embedding_length":256,"museglimmer.feed_forward_length":256,)"
                R"("museglimmer.attention.head_count":2,"museglimmer.attention.head_count_kv":1,)"
                R"("museglimmer.attention.key_length":128,"museglimmer.attention.sliding_window":2048,)"
                R"("museglimmer.attention.sliding_window_pattern":[true],)"
                R"("museglimmer.attention.layer_norm_rms_epsilon":1e-05,"museglimmer.attention.post_norm_epsilon":1e-08,)"
                R"("museglimmer.attention.q_scale":1.0,"museglimmer.rope.freq_base":500000.0,)"
                R"("museglimmer.output_multiplier":1.0,"museglimmer.final_logit_softcapping":30.0,)"
                R"("museglimmer.image_token_id":0,"museglimmer.context_length":4096,)"
                R"("tokenizer.ggml.tokens":[)";
            for (int i = 0; i < 256; ++i) {
                if (i) s += ",";
                s += "\"t" + std::to_string(i) + "\"";
            }
            s += "]},\"tensors\":{";
            bool first = true;
            uint64_t stq_off = 0;
            auto add_sep = [&] {
                if (!first) s += ",";
                first = false;
            };
            auto add_mx8 = [&](const std::string& name, int64_t rows, int64_t K) {
                add_sep();
                s += "\"" + name + "\":{\"type\":\"MXFP8\",\"type_id\":46,\"shape\":[" + std::to_string(K) + "," +
                     std::to_string(rows) + "],\"bytes\":" + std::to_string(mg::mx8_bytes(rows, K)) +
                     ",\"offset\":0,\"section\":\"gguf\"}";
            };
            auto add_stq = [&](const std::string& name, int64_t rows, int64_t K, int rate_n) {
                const uint64_t b = mg::stq_pair_blob_bytes(rows, K, rate_n);
                const int tid = 192 + (rate_n - 24) / 2;
                add_sep();
                s += "\"" + name + "\":{\"type\":\"STQ_PAIR1\",\"type_id\":" + std::to_string(tid) + ",\"shape\":[" +
                     std::to_string(K) + "," + std::to_string(rows) + "],\"bytes\":" + std::to_string(b) +
                     ",\"offset\":" + std::to_string(stq_off) + ",\"section\":\"stq\",\"rate_n\":" +
                     std::to_string(rate_n) + "}";
                stq_off = (stq_off + b + 255) & ~uint64_t(255);
            };
            auto add_bf16 = [&](const std::string& name, const std::vector<int64_t>& sh) {
                uint64_t elem = 1;
                for (int64_t v : sh) elem *= (uint64_t) v;
                add_sep();
                s += "\"" + name + "\":{\"type\":\"BF16\",\"type_id\":30,\"shape\":[";
                for (size_t i = 0; i < sh.size(); ++i) s += (i ? "," : "") + std::to_string(sh[i]);
                s += "],\"bytes\":" + std::to_string(elem * 2) + ",\"offset\":0,\"section\":\"gguf\"}";
            };
            if (mx8_trunk) {
                add_mx8("token_embd.weight", 256, 256);
                add_mx8("output.weight", 256, 256);
                add_mx8("blk.0.attn_qgkv.weight", 768, 256);
                add_mx8("blk.0.attn_output.weight", 256, 256);
                add_mx8("blk.0.ffn_gate_up.weight", 512, 256);
                add_mx8("blk.0.ffn_down.weight", 256, 256);
            }
            if (stq_trunk) add_stq("blk.0.attn_output.weight", 256, 256, 48);
            for (int j = 0; j < mg::kTaps; ++j) {
                if (all_ctx_stq || j > 0) add_stq("dflash.fc." + std::to_string(j) + ".weight", 256, 256, 44);
                else add_bf16("dflash.fc.0.weight", {256, 256});   // stand-in non-STQ tensor to exercise mixed ctx
            }
            add_stq("dflash.blk.0.attn_q.weight", 256, 256, 44);
            add_stq("dflash.blk.0.attn_k.weight", 128, 256, 44);
            add_stq("dflash.blk.0.attn_v.weight", 128, 256, 44);
            add_stq("dflash.blk.0.attn_output.weight", 256, 256, 44);
            add_stq("dflash.blk.0.ffn_gate.weight", 256, 256, 32);
            add_stq("dflash.blk.0.ffn_up.weight", 256, 256, 32);
            add_stq("dflash.blk.0.ffn_down.weight", 256, 256, 32);
            if (bad_conv_shape)
                add_stq("dflash.blk.0.attn_conv.weight", 64, 256, 44);   // 64 not divisible by 128 -> must refuse
            else
                add_stq("dflash.blk.0.attn_conv.weight", 128, 256, 44);
            add_stq("dflash.selector.hidden.weight", 128, 256, 48);
            add_bf16("dflash.selector.pred", {128, 256});
            add_bf16("dflash.selector.succ", {128, 256});
            add_bf16("dflash.hidden_norm.weight", {256});
            s += R"(},"stq":{"format":"stq dense pair1 v1","codebook":"pair1-w16-v1",)"
                 R"("codebook_digest":"c089b4eb","tile_order":"pair_major","hadamard":128}})";
            const std::string layout =
                "# stq dense pair1 v1 codebook=pair1-w16-v1 tile_order=pair_major digest=c089b4eb hadamard=128\n";
            return write_model(out_path, {{"meta", s},
                                          {"gguf", std::string(256, '\0')},
                                          {"stq", std::string((size_t) std::max<uint64_t>(stq_off, 256), '\0')},
                                          {"stq.layout", layout}});
        };

        // 1. NVFP4 trunk + pure STQ drafter
        {
            mg::Pack p;
            std::string err;
            const bool ok = mg::open_pack(build_drafter_pack(d.path / "nvfp4_stqd.basalt", false, false, true, false), p, err);
            check(ok, "NVFP4 trunk + STQ drafter opens");
            check(p.has_stq && !p.has_stq_trunk && !p.stq_trunk() && p.has_stq_drafter && !p.drafter_blas,
                  "NVFP4 trunk + pure STQ drafter flags separate trunk and drafter");
            model::LoadRequest req;
            req.sessions = 1;
            req.draft = true;
            req.spec = mg::kRows;
            check(mg::verify_rows(p, req, false) == mg::kLookupRows,
                  "NVFP4 trunk + STQ drafter keeps full 64-row lookup window");
            mg::DraftSlab slab;
            check(mg::make_draft_slab(p, slab) && slab.offsets.size() == 14 && slab.slab_bytes > 0,
                  "make_draft_slab packs all 14 STQ drafter tensors into one slab");
            // Drafter off (--spec 0): zero extra PromptPath bytes vs non-STQ pack
            check(mg::PromptPath::bytes(p.geo, false, false, false, 0, false, 0, false, true, false) ==
                      mg::PromptPath::bytes(p.geo, false, false, false, 0, false, 0, false, false, true),
                  "STQ drafter costs zero extra PromptPath bytes when drafting is disabled");
            // Pure STQ drafter on split PromptPath skips wb_ and blas_ws_ (saves VRAM vs NVFP4 drafter)
            const uint64_t pp_nv_split = mg::PromptPath::bytes(p.geo, true, false, false, 0, false, 0, true, false, true);
            const uint64_t pp_stq_split = mg::PromptPath::bytes(p.geo, true, false, false, 0, false, 0, true, true, false);
            check(pp_stq_split < pp_nv_split, "pure STQ drafter PromptPath skips cuBLAS workspace and wb_ on split cards");
            // Single-card STQ drafter keeps dact_ outside qp_at so stq_.hi_in never aliases dact_, while still skipping wb_/blas_ws_
            const uint64_t pp_stq_single = mg::PromptPath::bytes(p.geo, true, false, false, 0, false, 0, false, true, false);
            check(pp_stq_single == pp_stq_split && pp_stq_single < pp_nv_split,
                  "pure STQ drafter skips wb_/blas_ws_ and keeps dact_ separate from STQ prompt scratch");
            // DraftSlab accounting matches exact slab + non-STQ sum, and saves 2 MiB rounding on >1 MiB matrices
            uint64_t non_stq = 0;
            for (const auto& [nm, t] : p.tensors) {
                if (!nm.starts_with("dflash.")) continue;
                int rn = 0;
                if (mg::stq_pair_type(t.type, rn)) continue;
                non_stq += core::cuda_malloc_bytes(t.type == mg::kTypeBF16 && t.shape.size() != 2 ? t.bytes * 2 : t.bytes);
            }
            check(mg::drafter_card_bytes(p) == core::cuda_malloc_bytes(slab.slab_bytes) + non_stq,
                  "drafter_card_bytes matches DraftSlab plus non-STQ drafter tensors exactly");
            mg::Pack big;
            big.has_stq = big.has_stq_drafter = true;
            for (int j = 0; j < 5; ++j) {
                mg::TensorRef r;
                r.name = "dflash.fc." + std::to_string(j) + ".weight";
                r.type = 202;   // W16 n=44
                r.rate_n = 44;
                r.section = "stq";
                r.shape = {6656, 6656};
                r.bytes = mg::stq_pair_blob_bytes(6656, 6656, 44);   // ~14.53 MiB each -> 16 MiB unslabbed
                big.tensors.emplace(r.name, std::move(r));
            }
            const uint64_t big_unslabbed = 5 * core::cuda_malloc_bytes(mg::stq_pair_blob_bytes(6656, 6656, 44));
            check(mg::drafter_card_bytes(big) < big_unslabbed,
                  "DraftSlab saves 2 MiB page-rounding overhead on real-sized STQ drafter matrices");
            mg::Pack native;
            for (int j = 0; j < 5; ++j) {
                mg::TensorRef t;
                t.name = "dflash.fc." + std::to_string(j) + ".weight";
                t.type = mg::kTypeNvfp4Planes;
                t.shape = {6656, 6656};
                t.bytes = kernels::nvfp4p::bytes(6656, 6656);
                native.tensors[t.name] = t;
            }
            auto& scale = native.tensors["dflash.fc.0.scale"];
            scale.type = mg::kTypeF32, scale.bytes = 4;
            check(mg::make_draft_slab(native, slab) && slab.offsets.size() == 5 &&
                      !slab.offsets.contains("dflash.fc.0.scale"), "native projections share a slab without their scales");
            const auto one = native.tensors.at("dflash.fc.0.weight").bytes;
            check(slab.slab_bytes == 5 * one && mg::drafter_card_bytes(native) ==
                      core::cuda_malloc_bytes(5 * one) + core::cuda_malloc_bytes(4), "native projections round once");
            native.tensors["dflash.fc.0.weight"] = big.tensors.at("dflash.fc.0.weight");
            native.has_stq = native.has_stq_drafter = true;
            check(mg::make_draft_slab(native, slab) && slab.offsets.size() == 5 &&
                      mg::drafter_card_bytes(native) == core::cuda_malloc_bytes(slab.slab_bytes) + core::cuda_malloc_bytes(4),
                  "mixed drafter counts both formats once");
        }
        // 2. MXFP8 (8-bit) trunk + pure STQ drafter
        {
            mg::Pack p;
            std::string err;
            const bool ok = mg::open_pack(build_drafter_pack(d.path / "mx8_stqd.basalt", true, false, true, false), p, err);
            check(ok, "MXFP8 8-bit trunk + STQ drafter opens");
            check(p.mx8 && p.has_stq && !p.stq_trunk() && p.stq_drafter() && !p.drafter_blas,
                  "MXFP8 trunk + STQ drafter keeps mx8 trunk flag and pure STQ drafter");
        }
        // 3. STQ trunk + pure STQ drafter
        {
            mg::Pack p;
            std::string err;
            const bool ok = mg::open_pack(build_drafter_pack(d.path / "stq_stqd.basalt", false, true, true, false), p, err);
            check(ok, "STQ trunk + STQ drafter opens");
            check(p.has_stq && p.stq_trunk() && p.stq_drafter() && !p.drafter_blas,
                  "STQ trunk + STQ drafter sets both trunk and drafter flags");
            model::LoadRequest req;
            req.sessions = 1;
            req.draft = true;
            req.spec = mg::kRows;
            check(mg::verify_rows(p, req, false) == 2 * mg::kRows, "STQ trunk + STQ drafter keeps 32-row lookup window");
        }
        // 4. Mixed context drafter (one non-STQ fc) keeps drafter_blas = true
        {
            mg::Pack p;
            std::string err;
            const bool ok = mg::open_pack(build_drafter_pack(d.path / "mix_stqd.basalt", false, false, false, false), p, err);
            check(ok && p.stq_drafter() && p.drafter_blas, "partial STQ drafter keeps drafter_blas enabled");
        }
        // 5. Malformed STQ conv shape (64 not divisible by 128) cleanly refused
        {
            mg::Pack p;
            std::string err;
            const bool ok = mg::open_pack(build_drafter_pack(d.path / "bad_stqd.basalt", false, false, true, true), p, err);
            check(!ok && !err.empty(), "STQ drafter tensor with shape not divisible by 128 is refused");
        }
    }

    // synthetic dense-EXL3 packs: open_pack's dense EXL3 branch sets has_stq_trunk (pack.cpp:420), so a pack
    // whose only dense tensors are EXL3 trunk matrices still reads stq_trunk()
    {
        auto build_exl3_pack = [&](const fs::path& out_path, bool hybrid, bool with_stq_drafter) -> std::string {
            const uint64_t attn_bytes = mg::dense_exl3_blob_bytes(256, 256, 8, 1);
            const uint64_t head_bytes = mg::dense_exl3_blob_bytes(256, 256, 12, 1);
            std::string s =
                R"({"format":"basalt","arch":"museglimmer","gguf_kv":{)"
                R"("museglimmer.block_count":1,"museglimmer.embedding_length":256,"museglimmer.feed_forward_length":256,)"
                R"("museglimmer.attention.head_count":2,"museglimmer.attention.head_count_kv":1,)"
                R"("museglimmer.attention.key_length":128,"museglimmer.attention.sliding_window":2048,)"
                R"("museglimmer.attention.sliding_window_pattern":[true],)"
                R"("museglimmer.attention.layer_norm_rms_epsilon":1e-05,"museglimmer.attention.post_norm_epsilon":1e-08,)"
                R"("museglimmer.attention.q_scale":1.0,"museglimmer.rope.freq_base":500000.0,)"
                R"("museglimmer.output_multiplier":1.0,"museglimmer.final_logit_softcapping":30.0,)"
                R"("museglimmer.image_token_id":0,"museglimmer.context_length":4096,)"
                R"("tokenizer.ggml.tokens":[)";
            for (int i = 0; i < 256; ++i) {
                if (i) s += ",";
                s += "\"t" + std::to_string(i) + "\"";
            }
            s += "]},\"tensors\":{"
                 R"("blk.0.attn_output.weight":{"type":"EXL3","type_id":232,"shape":[256,256],"bytes":)" +
                 std::to_string(attn_bytes) + R"(,"offset":0,"section":"exl3","n_parts":1},)"
                 R"("output.weight":{"type":"EXL3","type_id":236,"shape":[256,256],"bytes":)" +
                 std::to_string(head_bytes) + R"(,"offset":)" + std::to_string(attn_bytes) +
                 R"(,"section":"exl3","n_parts":1})";
            if (with_stq_drafter) {
                s += R"(,"dflash.fc.0.weight":{"type":"STQ_PAIR1","type_id":192,"shape":[256,128],"bytes":)" +
                     std::to_string(mg::stq_pair_blob_bytes(128, 256, 24)) +
                     R"(,"offset":0,"section":"stq","rate_n":24})";
            }
            const std::string exl3_region =
                R"({"format":"exl3 dense mul1 v1","codebook":"mul1","tile_order":"pair_major","mult":"83dcd12d","hadamard":128})";
            if (hybrid) {
                s += R"(},"hybrid":{"regions":{"exl3":)" + exl3_region;
                if (with_stq_drafter)
                    s += R"(,"stq":{"format":"stq dense pair1 v1","codebook":"pair1-w16-v1","codebook_digest":"c089b4eb","tile_order":"pair_major","hadamard":128})";
                s += "}}";
            } else {
                s += "},\"exl3\":" + exl3_region;
            }
            s += "}";
            std::vector<Sec> secs = {{"meta", s},
                                     {"gguf", std::string(256, '\0')},
                                     {"exl3", std::string((size_t) (attn_bytes + head_bytes), '\0')},
                                     {"exl3.layout",
                                      "# exl3 dense mul1 v1 codebook=mul1 tile_order=pair_major hadamard=128 mult=83dcd12d\n"}};
            if (with_stq_drafter) {
                secs.push_back({"stq", std::string(8192, '\0')});
                secs.push_back({"stq.layout",
                                "# stq dense pair1 v1 codebook=pair1-w16-v1 tile_order=pair_major digest=c089b4eb "
                                "hadamard=128\n"});
            }
            return write_model(out_path, secs);
        };
        auto exl3_trunk_checks = [](const mg::Pack& p) {
            check(p.has_stq_trunk && p.stq_trunk(), "dense EXL3 pack sets has_stq_trunk and stq_trunk()");
            check(!p.stq_drafter(), "dense EXL3 pack without dflash tensors is not a drafter pack");
            check(p.has_stq && mg::has_dense_exl3(p) && mg::dense_head(p), "dense EXL3 pack reports has_stq/dense");
            check(mg::dense_exl3_head_k2(p) == 12, "dense EXL3 head k2 is 12");
            const mg::TensorRef* a = p.find("blk.0.attn_output.weight");
            check(a && a->section == "exl3" && a->k2 == 8 && a->n_parts == 1, "attn_output reads EXL3 k2=8 n_parts=1");
            const mg::TensorRef* h = p.find("output.weight");
            check(h && h->section == "exl3" && h->k2 == 12 && h->n_parts == 1, "output.weight reads EXL3 k2=12 n_parts=1");
        };
        // 1. top-level meta.exl3, no drafter tensors
        {
            mg::Pack p;
            std::string err;
            const bool ok = mg::open_pack(build_exl3_pack(d.path / "exl3_top.basalt", false, false), p, err);
            check(ok, "dense EXL3 pack with top-level meta.exl3 opens");
            if (!ok) std::printf("open_pack error: %s\n", err.c_str());
            else exl3_trunk_checks(p);
        }
        // 2. hybrid meta.hybrid.regions.exl3, no drafter tensors
        {
            mg::Pack p;
            std::string err;
            const bool ok = mg::open_pack(build_exl3_pack(d.path / "exl3_hybrid.basalt", true, false), p, err);
            check(ok, "dense EXL3 pack with hybrid regions.exl3 opens");
            if (!ok) std::printf("open_pack error: %s\n", err.c_str());
            else exl3_trunk_checks(p);
        }
        // 3. hybrid regions.exl3 + regions.stq with an STQ dflash tensor: has_stq_trunk must come from the
        //    dense EXL3 branch, not from a non-dflash STQ tensor (none exists here)
        {
            mg::Pack p;
            std::string err;
            const bool ok = mg::open_pack(build_exl3_pack(d.path / "exl3_hybrid_drafter.basalt", true, true), p, err);
            check(ok, "dense EXL3 pack with hybrid regions.stq drafter opens");
            if (!ok) std::printf("open_pack error: %s\n", err.c_str());
            else {
                check(p.has_stq_trunk, "EXL3 trunk + STQ dflash: has_stq_trunk set by the dense EXL3 branch");
                check(p.stq_trunk() && p.stq_drafter(), "EXL3 trunk + STQ dflash: stq_trunk() and stq_drafter()");
                const mg::TensorRef* a = p.find("blk.0.attn_output.weight");
                check(a && a->k2 == 8, "EXL3 trunk + STQ dflash: attn_output still reads k2=8");
            }
        }
    }

    // a real pack, when one is given (argument or BASALT_MUSEGLIMMER_STQ_PACK)
    const char* env = std::getenv("BASALT_MUSEGLIMMER_STQ_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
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
        int stq_found = 0, exl3_found = 0;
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
            const int k2 = basalt::kernels::cpu::dense_exl3_k2(t->type);
            if (k2 > 0) {   // a hybrid dense EXL3 pack (exl3 attention + NVFP4 MLP) through the same real-pack check
                ++exl3_found;
                const bool qgkv = mg::dense_exl3_is_qgkv(pr.name);
                check(t->section == "exl3", "dense EXL3 tensor lives in section exl3");
                check((k2 == 8 || k2 == 12) && t->k2 == k2, "dense EXL3 k2 admitted and recorded");
                check(t->shape.size() == 2 && (int64_t) t->shape[0] == pr.K && (int64_t) t->shape[1] == pr.rows,
                      "dense EXL3 tensor shape [K, rows]");
                check(t->n_parts == (qgkv ? 4 : 1), "dense EXL3 n_parts (attn_qgkv 4, others 1)");
                check(t->bytes == mg::dense_exl3_blob_bytes(pr.rows, pr.K, k2, t->n_parts), "dense EXL3 tensor blob bytes");
            }
        }
        check(stq_found + exl3_found > 0, "at least one layer-0 projection is dense STQ_PAIR1 or dense EXL3");
        if (exl3_found > 0) {
            const mg::TensorRef* h = p.find("output.weight");
            check(h && mg::dense_exl3_head_k2(p) == 12 && h->n_parts == 1 && h->section == "exl3",
                  "dense EXL3 lm head output.weight k2=12 n_parts=1");
            check(mg::dense_head(p) && mg::has_dense_exl3(p) && p.has_stq, "dense EXL3 pack sets has_stq and dense_head");
        }
        std::printf("real pack: %d STQ_PAIR1 and %d dense EXL3 layer-0 projections\n", stq_found, exl3_found);
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
