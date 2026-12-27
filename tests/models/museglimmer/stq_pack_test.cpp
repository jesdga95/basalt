// tests/models/museglimmer/stq_pack_test.cpp - CPU-only loader checks for dense STQ_PAIR1 packs, no external pack
// needed: type ids 192..212 (W16) and 217..227 (W18) with their rates and blob bytes, and open_pack's strict
// codebook validation on synthetic packs - meta.stq.codebook must name exactly the windows the pack's STQ tensors
// hold (W16 only, W18 only, or both), and the stq.layout header must carry the same codebook, pair_major and the
// digest.  A real pack given as argument or in BASALT_MUSEGLIMMER_STQ_PACK is checked on top of that.
#include "models/museglimmer/pack.hpp"

#include "basalt/core/model_format.hpp"

#include <algorithm>
#include <chrono>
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

/// One synthetic STQ or EXL3 tensor: rows=128, K=256 (shape [K, rows]), at `offset` within the stq section.  The blob
/// bytes are hand-computed as rows*K*n/128 + 2*(K+rows) with 2*(256+128) = 768:
///   W16 n=24:      128*256*24/128 + 768 =  6144 + 768 =  6912
///   W18 n=44:      128*256*44/128 + 768 = 11264 + 768 = 12032
///   EXL3 k2=10:    128*256*80/128 + 768 = 20480 + 768 = 21248
struct StqTensor {
    const char* name;
    const char* type_name;
    int type_id;
    int rate_n;
    int exl3_k2;
    uint64_t offset;
    uint64_t bytes;
};

const StqTensor kW16 = {"blk.0.attn_output.weight", "STQ_PAIR1", 192, 24, 0, 0, 6912};
const StqTensor kW18 = {"blk.0.ffn_down.weight", "STQ_PAIR1", 217, 44, 0, 8192, 12032};
const StqTensor kExl3 = {"blk.0.ffn_down.weight", "EXL3_MUL1", 170, 80, 10, 8192, 21248};

/// The meta of a minimal valid Muse Glimmer pack (one layer, 256-wide embeddings, two heads of 128, 256 tokens)
/// holding the given STQ/EXL3 tensors and declaring the given meta.stq format and codebook.
std::string build_meta(const std::vector<const StqTensor*>& ts, const std::string& codebook,
                       const std::string& format = "stq dense pair1 v1") {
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
        s += std::string("\"") + t.name + "\":{\"type\":\"" + t.type_name + "\",\"type_id\":" +
             std::to_string(t.type_id) + ",\"shape\":[256,128],\"bytes\":" + std::to_string(t.bytes) +
             ",\"offset\":" + std::to_string(t.offset) + ",\"section\":\"stq\",\"rate_n\":" +
             std::to_string(t.rate_n);
        if (t.exl3_k2 > 0) s += ",\"exl3_k2\":" + std::to_string(t.exl3_k2);
        s += "}";
    }
    s += "},\"stq\":{\"format\":\"" + format + "\",\"codebook\":\"" + codebook + "\"";
    if (format == "stq dense pair1 v1") s += ",\"codebook_digest\":\"c089b4eb\"";
    s += ",\"tile_order\":\"pair_major\",\"hadamard\":128}}";
    return s;
}

/// An stq.layout section: the header line (its tokens on line 0 or on a following comment line) and one data row per
/// tensor (name type_id rows K n trellis_bytes vec_bytes blob_bytes offset); the loader reads only the header.
std::string build_layout(const std::vector<const StqTensor*>& ts, const std::string& tokens, bool tokens_on_line0,
                         const std::string& header = "# stq dense pair1 v1") {
    std::string s = header;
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
    std::string meta_format;
    std::string meta_cb;
    std::string layout_header;
    std::string layout_tokens;
    bool tokens_on_line0;
    bool expect_ok;
    bool expect_exl3;
};
}  // namespace

int main(int argc, char** argv) {
    // the type-id ranges and rates, unconditionally
    int n = 0, k2 = 0;
    check(mg::stq_pair_type(192, n) && n == 24, "type 192 is rate 24");
    check(mg::stq_pair_type(200, n) && n == 40, "type 200 is rate 40");
    check(mg::stq_pair_type(212, n) && n == 64, "type 212 is rate 64");
    check(mg::stq_pair_type(217, n) && n == 44, "type 217 is W18 rate 44");
    check(mg::stq_pair_type(227, n) && n == 64, "type 227 is W18 rate 64");
    check(!mg::stq_pair_type(191, n) && !mg::stq_pair_type(213, n) && !mg::stq_pair_type(216, n) &&
              !mg::stq_pair_type(228, n),
          "types outside the dense W16/W18 ranges are not PAIR1");
    check(mg::exl3_dense_type(162, k2) && k2 == 2, "type 162 is EXL3 k2=2 (1.0 bpw)");
    check(mg::exl3_dense_type(167, k2) && k2 == 7, "type 167 is EXL3 k2=7 (3.5 bpw)");
    check(mg::exl3_dense_type(170, k2) && k2 == 10, "type 170 is EXL3 k2=10 (5.0 bpw)");
    check(mg::exl3_dense_type(176, k2) && k2 == 16, "type 176 is EXL3 k2=16 (8.0 bpw)");
    check(!mg::exl3_dense_type(161, k2) && !mg::exl3_dense_type(169, k2) && !mg::exl3_dense_type(177, k2),
          "invalid EXL3 k2 types rejected");
    // the blob bytes against hand-computed literals: rows*K*n/128 + 2*(K+rows)
    check(mg::stq_pair_blob_bytes(128, 128, 24) == 3584, "blob bytes 128x128 n24 = 128*128*24/128 + 2*256 = 3584");
    check(mg::stq_pair_blob_bytes(6656, 4096, 24) == 5133312,
          "blob bytes 6656x4096 n24 = 6656*4096*24/128 + 2*(4096+6656) = 5133312");
    check(mg::stq_pair_blob_bytes(128, 256, 24) == 6912 && mg::stq_pair_blob_bytes(128, 256, 44) == 12032,
          "blob bytes 128x256: n24 = 6912, W18 n44 = 12032");
    check(mg::exl3_dense_blob_bytes(6656, 4096, 10) == (uint64_t) (6656ull * 4096ull * 10 / 16 + 2 * (4096 + 6656)),
          "EXL3 blob bytes formula 6656x4096 k2=10");
    check(mg::exl3_dense_blob_bytes(128, 256, 10) == 21248, "EXL3 blob bytes 128x256 k2=10 = 21248");

    // synthetic packs: open_pack's strict codebook validation, unconditionally
    TempDir d;
    const std::string p1_fmt = "stq dense pair1 v1", p1_hdr = "# stq dense pair1 v1";
    const std::string ex_fmt = "exl3 dense mul1 v1", ex_hdr = "# exl3 dense mul1 v1";
    const std::vector<const StqTensor*> w16{&kW16}, w18{&kW18}, mixed{&kW16, &kW18}, exl3{&kExl3}, mix_ex{&kW16, &kExl3};
    const Scenario scenarios[] = {
        // accepted: the codebook names exactly the windows the pack's tensors hold
        {"W16-only pack, pair1-w16-v1", w16, p1_fmt, "pair1-w16-v1", p1_hdr, tokens_for("pair1-w16-v1", true), true,
         true, false},
        {"W18-only pack, pair1-w18-v1", w18, p1_fmt, "pair1-w18-v1", p1_hdr, tokens_for("pair1-w18-v1", false), false,
         true, false},
        {"mixed W16+W18 pack, pair1-w16+w18-v1", mixed, p1_fmt, "pair1-w16+w18-v1", p1_hdr,
         tokens_for("pair1-w16+w18-v1", true), true, true, false},
        {"EXL3-only pack, mul1", exl3, ex_fmt, "mul1", ex_hdr, "codebook=mul1 tile_order=pair_major hadamard=128",
         false, true, true},
        // refused: the stq.layout header disagrees with meta.stq
        {"W16 pack, layout codebook pair1-w18-v1", w16, p1_fmt, "pair1-w16-v1", p1_hdr,
         tokens_for("pair1-w18-v1", false), true, false, false},
        {"W16 pack, layout codebook pair1-w16+w18-v1", w16, p1_fmt, "pair1-w16-v1", p1_hdr,
         tokens_for("pair1-w16+w18-v1", false), true, false, false},
        {"EXL3 pack, wrong layout header", exl3, ex_fmt, "mul1", p1_hdr,
         "codebook=mul1 tile_order=pair_major hadamard=128", false, false, false},
        {"EXL3 pack, wrong layout codebook", exl3, ex_fmt, "mul1", ex_hdr,
         "codebook=pair1-w16-v1 tile_order=pair_major hadamard=128", false, false, false},
        {"mixed PAIR1+EXL3 pack refused", mix_ex, ex_fmt, "mul1", ex_hdr,
         "codebook=mul1 tile_order=pair_major hadamard=128", false, false, false},
        // refused: meta.stq and stq.layout name a window mix the pack's tensors do not hold
        {"W16-only tensors, pair1-w18-v1", w16, p1_fmt, "pair1-w18-v1", p1_hdr, tokens_for("pair1-w18-v1", false), true,
         false, false},
        {"W18-only tensors, pair1-w16-v1", w18, p1_fmt, "pair1-w16-v1", p1_hdr, tokens_for("pair1-w16-v1", false), true,
         false, false},
        {"W16-only tensors, pair1-w16+w18-v1", w16, p1_fmt, "pair1-w16+w18-v1", p1_hdr,
         tokens_for("pair1-w16+w18-v1", false), true, false, false},
        {"mixed tensors, pair1-w16-v1", mixed, p1_fmt, "pair1-w16-v1", p1_hdr, tokens_for("pair1-w16-v1", false), true,
         false, false},
        {"mixed tensors, pair1-w18-v1", mixed, p1_fmt, "pair1-w18-v1", p1_hdr, tokens_for("pair1-w18-v1", false), true,
         false, false},
        // refused: an unknown codebook and a duplicate codebook= token in the header
        {"layout codebook pair1-w99-v1", w16, p1_fmt, "pair1-w16-v1", p1_hdr, tokens_for("pair1-w99-v1", false), true,
         false, false},
        {"duplicate codebook= tokens", w16, p1_fmt, "pair1-w16-v1", p1_hdr,
         "codebook=pair1-w16-v1 codebook=pair1-w18-v1 tile_order=pair_major digest=c089b4eb", true, false, false},
    };
    for (size_t si = 0; si < sizeof scenarios / sizeof scenarios[0]; ++si) {
        const Scenario& sc = scenarios[si];
        uint64_t stq_bytes = 0;
        for (const StqTensor* tp : sc.tensors) stq_bytes = std::max(stq_bytes, tp->offset + tp->bytes);
        const std::string path = write_model(
            d.path / ("stq_" + std::to_string(si) + ".basalt"),
            {{"meta", build_meta(sc.tensors, sc.meta_cb, sc.meta_format)},
             {"gguf", std::string(256, '\0')},
             {"stq", std::string((size_t) stq_bytes, '\0')},
             {"stq.layout", build_layout(sc.tensors, sc.layout_tokens, sc.tokens_on_line0, sc.layout_header)}});
        mg::Pack p;
        std::string err;
        const bool ok = mg::open_pack(path, p, err);
        if (sc.expect_ok) {
            check(ok, sc.what);
            if (!ok) {
                std::printf("  open_pack error: %s\n", err.c_str());
                continue;
            }
            check(p.has_stq && p.has_exl3 == sc.expect_exl3, "the synthetic pack reports STQ/EXL3 flags");
            check(p.geo.n_layers == 1 && p.geo.n_vocab == 256, "the synthetic geometry reads");
            for (const StqTensor* tp : sc.tensors) {
                const mg::TensorRef* t = p.find(tp->name);
                check(t != nullptr, tp->name);
                if (!t) continue;
                check(t->section == "stq" && t->rate_n == tp->rate_n && t->exl3_k2 == tp->exl3_k2 &&
                          t->bytes == tp->bytes && t->type == tp->type_id,
                      "the synthetic tensor reads");
            }
        } else {
            check(!ok, sc.what);
            check(!err.empty(), "the refusal carries an error");
            if (!err.empty()) std::printf("  refused: %s\n", err.c_str());
        }
    }

    // a real pack, when one is given (argument or BASALT_MUSEGLIMMER_STQ_PACK)
    const char* env = std::getenv("BASALT_MUSEGLIMMER_STQ_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    if (!pack.empty()) {
        mg::Pack p;
        std::string err;
        const bool ok = mg::open_pack(pack, p, err);
        check(ok, "open_pack accepts a dense STQ/EXL3 pack");
        if (!ok) {
            std::printf("open_pack error: %s\n", err.c_str());
            return 1;
        }
        check(p.has_stq, "the pack reports STQ_PAIR1 or EXL3_MUL1 tensors");
        const int64_t E = p.geo.n_embd, F = p.geo.n_ff;
        const int64_t qd = (int64_t) p.geo.n_head * p.geo.hd, kd = (int64_t) p.geo.n_kv * p.geo.hd;
        check(p.geo.n_layers > 0 && E % 256 == 0 && F % 256 == 0, "Muse Glimmer geometry valid");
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
                check(t->rate_n == rate && rate >= 24 && rate <= 64 && rate % 2 == 0, "STQ tensor type_id/rate_n valid");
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
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
