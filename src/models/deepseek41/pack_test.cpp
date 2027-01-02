// src/models/deepseek41/pack_test.cpp - CPU unit tests for DeepSeek-V4.1 open_pack validation:
// geometry bounds, tensor table bounds, experts.layout duplicate/zero/bounds checks, and Engram
// row types (IQ4_NL, Q5_K, Q6_K, MXFP4, MXFP8, Q2_0, Q4_K) and hash/section bounds. No GPU.
#include "models/deepseek41/pack.hpp"

#include "basalt/core/model_format.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "models/deepseek41/engram_rows.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace basalt::models::deepseek41;

namespace {

int g_fail = 0;

void check(bool ok, const char* what, const std::string& detail = {}) {
    if (!ok) {
        if (detail.empty()) std::printf("FAIL: %s\n", what);
        else std::printf("FAIL: %s (%s)\n", what, detail.c_str());
        ++g_fail;
    }
}

std::string utf8_path(const std::filesystem::path& p) {
    const std::u8string u = p.u8string();
    return std::string(reinterpret_cast<const char*>(u.data()), u.size());
}

struct TempPack {
    std::filesystem::path path;
    ~TempPack() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
    std::string str() const { return utf8_path(path); }
};

using SectionSpec = std::pair<std::string, std::vector<uint8_t>>;

bool write_pack(const std::filesystem::path& path, const std::vector<SectionSpec>& secs) {
    using namespace basalt::core;
    std::vector<uint8_t> head((size_t) kHeaderBytes, 0);
    FileHeader h{};
    std::memcpy(h.magic, kModelMagic, sizeof kModelMagic);
    h.version = kModelVersion;
    h.n_sections = (uint32_t) secs.size();

    uint64_t off = kSectionAlign;
    std::vector<uint64_t> offs;
    offs.reserve(secs.size());
    for (size_t i = 0; i < secs.size(); ++i) {
        SectionEntry e{};
        const size_t nlen = secs[i].first.size() < sizeof e.name ? secs[i].first.size() : sizeof e.name;
        std::memcpy(e.name, secs[i].first.data(), nlen);
        e.offset = off;
        e.bytes = secs[i].second.size();
        std::memcpy(head.data() + sizeof(FileHeader) + i * sizeof(SectionEntry), &e, sizeof e);
        offs.push_back(off);
        const uint64_t end = off + e.bytes;
        off = ((end + kSectionAlign - 1) / kSectionAlign) * kSectionAlign;
        if (off == offs.back()) off += kSectionAlign;
    }
    h.file_bytes = off;
    std::memcpy(head.data(), &h, sizeof h);

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(head.data()), (std::streamsize) head.size());
    for (size_t i = 0; i < secs.size(); ++i) {
        if (secs[i].second.empty()) continue;
        f.seekp((std::streamoff) offs[i]);
        f.write(reinterpret_cast<const char*>(secs[i].second.data()), (std::streamsize) secs[i].second.size());
    }
    if (h.file_bytes > 0) {
        const char zero = 0;
        f.seekp((std::streamoff) (h.file_bytes - 1));
        f.write(&zero, 1);
    }
    return (bool) f;
}

std::vector<uint8_t> bytes_of(const std::string& s) {
    return std::vector<uint8_t>(s.begin(), s.end());
}

struct Spec {
    std::string geometry =
        R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,)"
        R"("expert_feed_forward_length":256,"expert_shared_count":1,"attention.compress_ratios":[0,2]})";
    std::string gguf_kv =
        R"({"tokenizer.ggml.tokens":["a","b","c","d"],"deepseek41.engram.token_map":[0,1,2,3]})";
    std::string tensors =
        R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"offset":0,"bytes":64}})";
    bool include_engram_meta = true;
    std::string engram_meta =
        R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
        R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
        R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
    std::string layout = "# experts v5\n0 19 16 0 32\n1 19 16 128 32\n";
    size_t gguf_bytes = 256;
    size_t experts_bytes = 256;
    bool include_experts_section = true;
    size_t engram_bytes = 5 * 144;
    bool include_engram_section = true;
    bool include_exl3_meta = false;
    std::string exl3_meta;

    std::vector<SectionSpec> sections() const {
        std::string meta = "{\"arch\":\"deepseek41\",\"geometry\":" + geometry +
                           ",\"gguf_kv\":" + gguf_kv + ",\"tensors\":" + tensors;
        if (include_engram_meta) meta += ",\"engram\":" + engram_meta;
        if (include_exl3_meta) meta += ",\"exl3\":" + exl3_meta;
        meta += "}";
        std::vector<SectionSpec> s;
        s.push_back({"meta", bytes_of(meta)});
        s.push_back({"gguf", std::vector<uint8_t>(gguf_bytes, 0)});
        if (include_experts_section) s.push_back({"experts", std::vector<uint8_t>(experts_bytes, 0)});
        s.push_back({"experts.layout", bytes_of(layout)});
        if (include_engram_section) s.push_back({"engram", std::vector<uint8_t>(engram_bytes, 0)});
        return s;
    }
};

int g_case_id = 0;

bool try_open(const Spec& sp, Pack& p, std::string& err) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    TempPack tp{dir / ("ds41_pack_test_" + std::to_string(++g_case_id) + ".basalt")};
    if (!write_pack(tp.path, sp.sections())) {
        err = "write_pack failed";
        return false;
    }
    return open_pack(tp.str(), p, err);
}

void expect_reject(const Spec& sp, const char* label, const std::string& needle) {
    Pack p;
    std::string err;
    const bool ok = try_open(sp, p, err);
    check(!ok && err.find(needle) != std::string::npos, label, ok ? "unexpectedly accepted" : err);
    check(!p.engram.present, label, "engram.present stayed set after failure");
}

// Dense EXL3 (mul1) pack cases: type 224 + k2, blobs [trellis output_major | suh fp16 | svh fp16], meta.exl3.
// Synthetic geometry: 2 layers, embedding_length 5120 (= kAttnEmbd), 64 tokens (the head's rows are whole 64), n_ff_exp
// 256 with one shared expert (nf = 256). Each dense tensor carries the per-name dim the loader enforces; every tensor
// sits at offset 0 so the section is sized for the largest single blob (the tests validate the table, not the payloads).
constexpr uint64_t kExl3NEmbd = 5120, kExl3NFf = 256, kExl3Vocab = 64;
const char* kExl3Meta =
    R"({"format":"exl3 dense mul1 v1","codebook":"mul1","tile_order":"output_major","hadamard":128,"mult":"83dcd12d"})";

struct Exl3Dim {
    uint64_t k, rows;
};

// The per-name dims of the dense EXL3 contract (real pack): attn_kv [5120,512], attn_q_a [5120,1280],
// attn_q_b [1280,32768], attn_output_b [8192,5120], slices [4096,1024], shexp gate/up [5120,256], down [256,5120],
// output.weight [5120,64].
Exl3Dim dense_exl3_dim(const std::string& name) {
    if (name == "output.weight") return {kExl3NEmbd, kExl3Vocab};
    if (name.compare(0, 4, "blk.") != 0) return {256, 64};
    const std::string suf = name.substr(name.find('.', 4) + 1);
    if (suf == "attn_kv.weight") return {kExl3NEmbd, 512};
    if (suf == "attn_q_a.weight") return {kExl3NEmbd, 1280};
    if (suf == "attn_q_b.weight") return {1280, 32768};
    if (suf == "attn_output_b.weight") return {8192, kExl3NEmbd};
    if (suf == "attn_output_a.weight") return {4096, 8192};   // legacy single layout: refused under dense EXL3
    if (suf.rfind("attn_output_a.slice.", 0) == 0) return {4096, 1024};
    if (suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight") return {kExl3NEmbd, kExl3NFf};
    if (suf == "ffn_down_shexp.weight") return {kExl3NFf, kExl3NEmbd};
    return {256, 64};
}

std::string dense_exl3_tensor(const std::string& name, int type, bool short_bytes = false, Exl3Dim dim = {0, 0}) {
    using namespace basalt::kernels;
    const Exl3Dim d = dim.k ? dim : dense_exl3_dim(name);
    const int k2 = dense_exl3_k2(type);
    uint64_t bytes = k2 ? dense_exl3_blob_bytes((int64_t) d.k, dense_exl3_rows_padded((int64_t) d.rows), k2) : 64;
    if (short_bytes) bytes -= 2;
    return "\"" + name + "\":{\"type_id\":" + std::to_string(type) + ",\"shape\":[" + std::to_string(d.k) + "," +
           std::to_string(d.rows) + "],\"offset\":0,\"bytes\":" + std::to_string(bytes) + "}";
}

// The full dense EXL3 set (2 layers): the eight attn_output_a slices, or the legacy single attn_output_a.weight when
// `single_form`; `l1_attn_kv_type` overrides layer 1's attn_kv type; `corrupt_bytes` names a tensor whose declared bytes
// are short by 2; `omit_slice_of` omits slice 7 of that layer; `wrong` names a tensor whose shape is overridden to
// [wk, wr] with self-consistent blob bytes; `extra` adds one tensor member; `head_type` overrides output.weight's type.
std::string dense_exl3_tensors(bool single_form = false, int l1_attn_kv_type = 236, const char* corrupt_bytes = nullptr,
                               int omit_slice_of = -1, const char* wrong = nullptr, uint64_t wk = 0, uint64_t wr = 0,
                               const std::string& extra = {}, int head_type = 236) {
    std::vector<std::string> v;
    v.push_back(R"("token_embd.weight":{"type_id":14,"shape":[5120,64],"offset":0,"bytes":64})");
    const auto tens = [&](const std::string& name, int type) {
        const Exl3Dim d = wrong && name == wrong ? Exl3Dim{wk, wr} : Exl3Dim{0, 0};
        return dense_exl3_tensor(name, type, corrupt_bytes && name == corrupt_bytes, d);
    };
    for (int l = 0; l < 2; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        v.push_back(tens(b + "attn_kv.weight", l == 1 ? l1_attn_kv_type : 236));
        v.push_back(tens(b + "attn_q_a.weight", 236));
        v.push_back(tens(b + "attn_q_b.weight", 236));
        v.push_back(tens(b + "attn_output_b.weight", 240));
        if (single_form) {
            v.push_back(tens(b + "attn_output_a.weight", 236));
        } else {
            for (int g = 0; g < 8; ++g)
                if (!(l == omit_slice_of && g == 7))
                    v.push_back(tens(b + "attn_output_a.slice." + std::to_string(g) + ".weight", 236));
        }
        v.push_back(tens(b + "ffn_gate_shexp.weight", 240));
        v.push_back(tens(b + "ffn_up_shexp.weight", 240));
        v.push_back(tens(b + "ffn_down_shexp.weight", 240));
    }
    v.push_back(tens("output.weight", head_type));
    if (!extra.empty()) v.push_back(extra);
    std::string s = "{";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + v[i];
    return s + "}";
}

Spec dense_exl3_spec(const std::string& tensors) {
    Spec sp;
    sp.geometry =
        R"({"block_count":2,"embedding_length":5120,"expert_count":4,"expert_used_count":2,)"
        R"("expert_feed_forward_length":256,"expert_shared_count":1,"attention.compress_ratios":[0,2]})";
    std::string toks = "[";
    for (int i = 0; i < (int) kExl3Vocab; ++i) toks += std::string(i ? ",\"t" : "\"t") + std::to_string(i) + "\"";
    toks += "]";
    sp.gguf_kv = "{\"tokenizer.ggml.tokens\":" + toks + ",\"deepseek41.engram.token_map\":[0,1,2,3]}";
    sp.tensors = tensors;
    sp.gguf_bytes = 48ull << 20;   // the largest dense blob (attn_output_b [8192,5120] k2=16) is ~40 MiB
    sp.include_exl3_meta = true;
    sp.exl3_meta = kExl3Meta;
    return sp;
}

}  // namespace

int main() {
    // 1. Valid packs across all seven supported Engram row types.
    struct RowTypeCase {
        int type;
        size_t row_bytes;
        const char* name;
    };
    const RowTypeCase types[] = {
        {kEngramIq4Nl, 144, "IQ4_NL"},
        {kEngramQ5K, 176, "Q5_K"},
        {kEngramQ6K, 210, "Q6_K"},
        {kEngramMxfp4, 136, "MXFP4"},
        {kEngramMxfp8, 264, "MXFP8"},
        {kEngramQ2_0, 72, "Q2_0"},
        {kEngramQ4K, 144, "Q4_K"},
    };
    for (const RowTypeCase& tc : types) {
        Spec sp;
        sp.engram_meta =
            "{\"section\":\"engram\",\"rows\":5,\"row_values\":256,\"row_bytes\":" + std::to_string(tc.row_bytes) +
            ",\"type_id\":" + std::to_string(tc.type) +
            ",\"ple.layers\":[1],\"ple.ngram_size\":3,\"ple.heads_per_ngram\":1,\"engram.pad_token_id\":2,"
            "\"ple.layer_multipliers\":[7,11,13],\"ple.head_vocab_sizes\":[2,3],\"ple.head_offsets\":[0,2]}";
        sp.engram_bytes = 5 * tc.row_bytes;
        Pack p;
        std::string err;
        const bool ok = try_open(sp, p, err);
        check(ok && p.engram.present && p.engram.type == tc.type && p.engram.row_bytes == (uint32_t) tc.row_bytes &&
                  p.engram.rows == 5 && p.geo.n_vocab == 4,
              tc.name, err);
    }

    // 2. Valid pack without Engram and with experts.layout v7 (up == gu).
    {
        Spec sp;
        sp.include_engram_meta = false;
        sp.include_engram_section = false;
        sp.layout = "# experts v7\n0 19 16 0 32 19\n1 19 16 128 32 19\n";
        Pack p;
        std::string err;
        const bool ok = try_open(sp, p, err);
        check(ok && !p.engram.present && p.experts.size() == 2 && p.experts[1].offset == 128, "valid no-engram v7", err);
    }

    // 3. Geometry rejections.
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":300,"expert_count":4,"expert_used_count":2,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":1})";
        expect_reject(sp, "n_embd not multiple of 32", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":16,"expert_used_count":9,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":1})";
        expect_reject(sp, "n_used > 8", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":5,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":1})";
        expect_reject(sp, "n_used > n_expert", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,)"
            R"("expert_feed_forward_length":100,"expert_shared_count":1})";
        expect_reject(sp, "n_ff_exp not multiple of 32", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":-1})";
        expect_reject(sp, "negative n_shared", "meta.geometry");
    }
    {
        Spec sp;
        sp.geometry =
            R"({"block_count":2,"embedding_length":256,"expert_count":4,"expert_used_count":2,)"
            R"("expert_feed_forward_length":256,"expert_shared_count":1,"attention.compress_ratios":[0,-2]})";
        expect_reject(sp, "negative compress ratio", "compress ratio");
    }
    {
        Spec sp;
        sp.gguf_kv = R"({"deepseek41.engram.token_map":[0,1,2,3]})";
        expect_reject(sp, "missing vocabulary", "vocabulary");
    }

    // 4. Tensor table rejections.
    {
        Spec sp;
        sp.tensors = R"({"bad":123})";
        expect_reject(sp, "tensor not an object", "not an object");
    }
    {
        Spec sp;
        sp.tensors = R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"bytes":64}})";
        expect_reject(sp, "tensor missing offset", "offset");
    }
    {
        Spec sp;
        sp.tensors = R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"offset":200,"bytes":64}})";
        expect_reject(sp, "tensor runs past section", "past the end");
    }

    // 5. Experts section and layout rejections.
    {
        Spec sp;
        sp.include_experts_section = false;
        expect_reject(sp, "missing experts section", "missing experts section");
    }
    {
        Spec sp;
        sp.layout = "# experts v5\n0 19 16 0 0\n1 19 16 128 32\n";
        expect_reject(sp, "zero blob_bytes", "bad line");
    }
    {
        Spec sp;
        sp.layout = "# experts v5\n0 19 16 0 32\n0 19 16 128 32\n";
        expect_reject(sp, "duplicate expert layer", "duplicate layer");
    }
    {
        Spec sp;
        sp.layout = "# experts v5\n0 19 16 0 32\n1 19 16 200 32\n";
        expect_reject(sp, "expert layer past section end", "bad line");
    }

    // 6. Engram rejections.
    {
        Spec sp;
        sp.engram_meta = R"({"section":"engram","row_values":256,"row_bytes":144,"type_id":20})";
        expect_reject(sp, "engram missing rows", "missing rows");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":272,"type_id":8,)"
            R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
        sp.engram_bytes = 5 * 272;
        expect_reject(sp, "unsupported engram type Q8_0", "IQ4_NL, Q5_K, Q6_K, MXFP4, MXFP8, Q2_0 and Q4_K");
    }
    // wrong row_bytes for Q2_0 (4 * 18 = 72) and Q4_K (one 144-byte super-block)
    for (const auto& [type, want_bytes, wrong_bytes, label] :
         std::vector<std::tuple<int, size_t, size_t, const char*>>{{42, 72, 144, "Q2_0"},
                                                                   {12, 144, 72, "Q4_K"}}) {
        Spec sp;
        sp.engram_meta = "{\"section\":\"engram\",\"rows\":5,\"row_values\":256,\"row_bytes\":" +
                         std::to_string(wrong_bytes) + ",\"type_id\":" + std::to_string(type) +
                         R"(,"ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
                         R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
        sp.engram_bytes = 5 * want_bytes;
        expect_reject(sp, label, "the Engram rows are type " + std::to_string(type));
    }
    // row values that are not whole blocks of Q2_0 (64) or Q4_K (256)
    for (const auto& [type, rv, label] : std::vector<std::tuple<int, int, const char*>>{{42, 63, "Q2_0"},
                                                                                         {12, 128, "Q4_K"}}) {
        Spec sp;
        sp.engram_meta = "{\"section\":\"engram\",\"rows\":5,\"row_values\":" + std::to_string(rv) +
                         R"(,"row_bytes":144,"type_id":)" + std::to_string(type) +
                         R"(,"ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
                         R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
        sp.engram_bytes = 5 * 144;
        expect_reject(sp, label, "rows of 256 values are read");
    }
    {
        Spec sp;
        sp.engram_bytes = 4 * 144;
        expect_reject(sp, "engram rows exceed section bytes", "exceed its section");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[2],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
        expect_reject(sp, "engram layer out of range", "layer out of range");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[1],"ple.ngram_size":10,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[1,2,3,4,5,6,7,8,9,10],"ple.head_vocab_sizes":[1,1,1,1,1,1,1,1,1],)"
            R"("ple.head_offsets":[0,0,0,0,0,0,0,0,0]})";
        expect_reject(sp, "engram n_gram > 9", "n-gram geometry");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[0,3],"ple.head_offsets":[0,2]})";
        expect_reject(sp, "engram zero head vocab size", "zero head vocab size");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":2,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,4],"ple.head_offsets":[0,2]})";
        expect_reject(sp, "engram head range exceeds table rows", "exceeds table rows");
    }
    {
        Spec sp;
        sp.engram_meta =
            R"({"section":"engram","rows":5,"row_values":256,"row_bytes":144,"type_id":20,)"
            R"("ple.layers":[1],"ple.ngram_size":3,"ple.heads_per_ngram":1,"engram.pad_token_id":99,)"
            R"("ple.layer_multipliers":[7,11,13],"ple.head_vocab_sizes":[2,3],"ple.head_offsets":[0,2]})";
        expect_reject(sp, "engram pad_token_id out of range", "pad_token_id");
    }

    // 7. v8 per-expert layout (STQ-Trellis mixed rates).
    {
        Spec sp;
        // layer 0: 4 experts with sizes 64, 48, 32, 32 (total 176, max 64); layer 1: uniform 4 * 32 = 128
        sp.layout = "# experts v8: layer gu_type d_type offset max_blob_bytes up_type (n_expert 4, total 304)\n"
                    "0 208 208 0 64 208\n"
                    "e 0 3 192 192 192 32\n"
                    "e 0 0 208 208 208 64\n"
                    "e 0 1 200 196 200 48\n"
                    "e 0 2 192 192 192 32\n"
                    "1 192 192 176 32 192\n";
        sp.experts_bytes = 304;
        Pack p;
        std::string err;
        check(try_open(sp, p, err), "v8 mixed per-expert + uniform pack opens", err);
        if (p.experts.size() == 2) {
            const ExpertLayer& l0 = p.experts[0];
            const ExpertLayer& l1 = p.experts[1];
            check(l0.has_per_expert() && !l1.has_per_expert(), "v8 per-expert flag per layer");
            check(l0.blob_bytes == 64 && l0.total_bytes(4) == 176, "v8 layer 0 slot and total bytes");
            check(l0.blob_offset(0) == 0 && l0.blob_offset(1) == 64 && l0.blob_offset(2) == 112 &&
                      l0.blob_offset(3) == 144,
                  "v8 layer 0 cumulative offsets");
            check(l0.gu_type_of(1) == 200 && l0.d_type_of(1) == 196 && l0.blob_size(1) == 48,
                  "v8 layer 0 mixed gu/d expert");
            check(l1.blob_offset(2) == 176 + 64 && l1.total_bytes(4) == 128, "v8 uniform layer 1");
        }
    }
    {
        Spec sp;
        sp.layout = "# experts v8\n"
                    "0 208 208 0 64 208\n"
                    "e 0 0 208 208 208 64\n"
                    "e 0 1 192 192 192 32\n"
                    "e 0 2 192 192 192 32\n"
                    "1 192 192 128 32 192\n";
        sp.experts_bytes = 256;
        expect_reject(sp, "v8 missing expert line", "missing expert");
    }
    {
        Spec sp;
        sp.layout = "# experts v8\n"
                    "0 208 208 0 64 208\n"
                    "e 0 0 208 208 200 64\n"
                    "e 0 1 192 192 192 32\n"
                    "e 0 2 192 192 192 32\n"
                    "e 0 3 192 192 192 32\n"
                    "1 192 192 160 32 192\n";
        sp.experts_bytes = 288;
        expect_reject(sp, "v8 gate/up type mismatch", "gate and up differ");
    }
    {
        Spec sp;
        sp.layout = "# experts v8\n"
                    "0 208 208 0 80 208\n"
                    "e 0 0 208 208 208 64\n"
                    "e 0 1 192 192 192 32\n"
                    "e 0 2 192 192 192 32\n"
                    "e 0 3 192 192 192 32\n"
                    "1 192 192 160 32 192\n";
        sp.experts_bytes = 288;
        expect_reject(sp, "v8 slot bytes mismatch", "widest expert");
    }

    // Native-width dense tensor type validation (#1898)
    {
        Spec sp;
        sp.tensors =
            R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"offset":0,"bytes":32},)"
            R"("output_norm.weight":{"type_id":0,"shape":[256],"offset":32,"bytes":16},)"
            R"("blk.0.hc_attn_fn.weight":{"type_id":0,"shape":[256,24],"offset":48,"bytes":16},)"
            R"("blk.0.attn_compressor_kv.weight":{"type_id":30,"shape":[256,16],"offset":64,"bytes":16},)"
            R"("blk.0.indexer.attn_k.weight":{"type_id":30,"shape":[256,16],"offset":80,"bytes":16},)"
            R"("blk.0.ffn_gate_inp.weight":{"type_id":30,"shape":[256,4],"offset":96,"bytes":16},)"
            R"("blk.1.ffn_gate_inp.weight":{"type_id":0,"shape":[256,4],"offset":112,"bytes":16},)"
            R"("blk.0.attn_kv.weight":{"type_id":8,"shape":[256,16],"offset":128,"bytes":16}})";
        Pack p;
        std::string err;
        check(try_open(sp, p, err), "valid F32/BF16 native tensors + F32/BF16 router + Q8_0 attn_kv accepted", err);
    }
    for (const auto& [tname, tid, want] : std::vector<std::tuple<const char*, int, const char*>>{
             {"blk.0.hc_attn_fn.weight", 8, "expected F32 (type 0)"},
             {"blk.1.hc_ffn_fn.weight", 30, "expected F32 (type 0)"},
             {"blk.0.attn_norm.weight", 30, "expected F32 (type 0)"},
             {"blk.0.exp_probs_b_vl.bias", 8, "expected F32 (type 0)"},
             {"output_norm.weight", 8, "expected F32 (type 0)"},
             {"blk.0.ffn_gate_inp.weight", 8, "expected F32 (type 0) or BF16 (type 30)"},
             {"blk.0.attn_compressor_kv.weight", 8, "expected BF16 (type 30)"},
             {"blk.0.attn_compressor_gate.weight", 0, "expected BF16 (type 30)"},
             {"blk.0.indexer.attn_k.weight", 8, "expected BF16 (type 30)"},
             {"blk.0.indexer.attn_q_b.weight", 0, "expected BF16 (type 30)"},
             {"blk.0.indexer.proj.weight", 8, "expected BF16 (type 30)"},
         }) {
        Spec sp;
        sp.tensors = std::string(R"({"token_embd.weight":{"type_id":14,"shape":[256,4],"offset":0,"bytes":32},")") +
                     tname + R"(":{"type_id":)" + std::to_string(tid) + R"(,"shape":[256,4],"offset":32,"bytes":32}})";
        expect_reject(sp, tname, want);
    }

    // is_router_weight and f32_range_is_bf16 validation
    {
        check(is_router_weight("blk.0.ffn_gate_inp.weight"), "is_router_weight matches layer router");
        check(is_router_weight("blk.39.ffn_gate_inp.weight"), "is_router_weight matches last layer router");
        check(!is_router_weight("ffn_gate_inp.weight"), "is_router_weight requires prefix");
        check(!is_router_weight("blk.0.ffn_gate_inp.weight.bias"), "is_router_weight requires suffix");

        const auto dir = std::filesystem::temp_directory_path();
        TempPack tf{dir / ("ds41_bf16_check_" + std::to_string(++g_case_id) + ".bin")};
        // > 256 KiB payload to cross the chunk boundary, with odd element count at tail and single non-BF16 at end
        constexpr size_t kExact = 65539;
        std::vector<uint32_t> vals(kExact + 1);
        for (size_t i = 0; i < kExact; ++i) vals[i] = ((uint32_t) (0x3f80u + (i & 0x7fu))) << 16;
        vals[kExact] = 0x3f800001u;
        {
            std::ofstream os(tf.path, std::ios::binary);
            os.write(reinterpret_cast<const char*>(vals.data()), (std::streamsize) (vals.size() * sizeof(uint32_t)));
        }
        const int fd = basalt::platform::open_fd_utf8(utf8_path(tf.path));
        check(fd >= 0, "open bf16 tmp");
        if (fd >= 0) {
            bool exact = false;
            std::string err;
            check(f32_range_is_bf16(fd, 0, kExact * 4, exact, err) && exact, "exact bf16 across chunk + odd tail");
            check(f32_range_is_bf16(fd, 0, (kExact + 1) * 4, exact, err) && !exact, "non-zero low-16 rejected at tail");
            check(f32_range_is_bf16(fd, kExact * 4, 4, exact, err) && !exact, "single non-bf16 float rejected");
            check(f32_range_is_bf16(fd, 0, 0, exact, err) && !exact, "empty range returns exact=false");
            check(f32_range_is_bf16(fd, 0, 6, exact, err) && !exact, "unaligned bytes returns exact=false");
            check(f32_range_is_bf16(-1, 0, 16, exact, err) && !exact, "negative fd returns exact=false");
            basalt::platform::close_fd(fd);
        }
    }
    // Dense EXL3 (mul1) pack validation (wave ds41-dense-mul1-repack)
    {
        Spec sp = dense_exl3_spec(dense_exl3_tensors());
        Pack p;
        std::string err;
        check(try_open(sp, p, err), "dense EXL3 slices pack opens", err);
        const TensorRef *kv = p.find("blk.0.attn_kv.weight"), *sl = p.find("blk.1.attn_output_a.slice.7.weight"),
                        *ob = p.find("blk.0.attn_output_b.weight"), *head = p.find("output.weight"),
                        *old = p.find("blk.0.attn_output_a.weight");
        check(kv && kv->type == 236 && sl && sl->type == 236 && ob && ob->type == 240 && head && head->type == 236 &&
                  !old,
              "dense EXL3 slices pack types carried in p.tensors");
    }
    // The legacy single attn_output_a.weight is the old grouped layout: refused whenever dense EXL3 is present.
    expect_reject(dense_exl3_spec(dense_exl3_tensors(/*single_form=*/true)),
                  "dense EXL3 rejects single attn_output_a.weight", "attn_output_a.slice.0..7.weight slices");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, -1, nullptr, 0, 0,
                                                     "\"blk.0.attn_output_a.weight\":{\"type_id\":236,"
                                                     "\"shape\":[4096,8192],\"offset\":0,\"bytes\":25190400}")),
                  "dense EXL3 rejects single dense attn_output_a beside slices", "attn_output_a.slice.0..7.weight slices");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, -1, nullptr, 0, 0,
                                                     "\"blk.0.attn_output_a.weight\":{\"type_id\":8,"
                                                     "\"shape\":[4096,1024],\"offset\":0,\"bytes\":64}")),
                  "dense EXL3 rejects single non-dense attn_output_a beside slices", "blk.0.attn_output_a.weight");
    {
        Spec sp = dense_exl3_spec(dense_exl3_tensors());
        sp.include_exl3_meta = false;
        expect_reject(sp, "dense EXL3 missing meta.exl3", "meta.exl3");
    }
    {
        Spec sp = dense_exl3_spec(dense_exl3_tensors());
        sp.exl3_meta =
            R"({"format":"exl3 dense mul1 v1","codebook":"mul1","tile_order":"pair_major","hadamard":128,"mult":"83dcd12d"})";
        expect_reject(sp, "dense EXL3 wrong tile_order", "tile_order");
    }
    {
        Spec sp = dense_exl3_spec(dense_exl3_tensors());
        sp.exl3_meta = R"({"format":"exl3 dense mul1 v1","codebook":"mul1","tile_order":"output_major","hadamard":128,"mult":"00000000"})";
        expect_reject(sp, "dense EXL3 wrong mult", "mult");
    }
    {
        Spec sp = dense_exl3_spec(dense_exl3_tensors());
        sp.exl3_meta = R"({"format":"exl3 dense mul1 v1","codebook":"mul1","tile_order":"output_major","hadamard":64,"mult":"83dcd12d"})";
        expect_reject(sp, "dense EXL3 wrong hadamard", "hadamard");
    }
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, "blk.1.attn_q_a.weight")), "dense EXL3 wrong blob bytes",
                  "blk.1.attn_q_a.weight");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, 0)), "dense EXL3 7 of 8 slices", "attn_output_a");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 8)), "dense EXL3 non-uniform layer 1", "layer 1");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, -1, nullptr, 0, 0,
                                                     "\"blk.0.attn_output_a.slice.8.weight\":{\"type_id\":236,"
                                                     "\"shape\":[256,64],\"offset\":0,\"bytes\":25344}")),
                  "dense EXL3 forbidden slice 8", "attn_output_a.slice.8.weight");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, -1, nullptr, 0, 0,
                                                     "\"blk.0.engram_kv.weight\":{\"type_id\":236,"
                                                     "\"shape\":[256,64],\"offset\":0,\"bytes\":25344}")),
                  "dense EXL3 forbidden engram_kv", "engram_kv.weight");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, -1, nullptr, 0, 0,
                                                     "\"blk.0.attn_compressor_kv.weight\":{\"type_id\":236,"
                                                     "\"shape\":[256,64],\"offset\":0,\"bytes\":25344}")),
                  "dense EXL3 forbidden compressor_kv", "expected BF16 (type 30)");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, -1, nullptr, 0, 0, {}, 8)),
                  "dense EXL3 head not EXL3", "output.weight");
    // Self-consistent blob bytes but the wrong per-name shape against the geometry (aligned dims).
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, -1, "blk.0.attn_kv.weight", 5120, 1024)),
                  "dense EXL3 attn_kv wrong rows", "expected [5120, 512]");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, -1, "blk.1.ffn_up_shexp.weight", 5120, 512)),
                  "dense EXL3 ffn_up_shexp wrong rows", "expected [5120, 256]");
    expect_reject(dense_exl3_spec(dense_exl3_tensors(false, 236, nullptr, -1, "output.weight", 5120, 128)),
                  "dense EXL3 output.weight wrong rows", "expected [5120, 64]");

    // validate_mmq_expert_layer: uniform layers, per-expert uniform layers, unsupported per-expert types, mixed types, malformed tables
    {
        auto mock_fits = [](int t, int64_t rows) { return (t == 12 || t == 14) && rows > 0; };
        std::string verr;

        ExpertLayer uniform;
        uniform.gu_type = 12;
        uniform.d_type = 14;
        check(validate_mmq_expert_layer(uniform, 0, 2304, 5120, mock_fits, verr), "uniform MMQ layer accepted");

        ExpertLayer bad_uniform = uniform;
        bad_uniform.d_type = 99;
        check(!validate_mmq_expert_layer(bad_uniform, 3, 2304, 5120, mock_fits, verr) &&
                  verr.find("layer 3") != std::string::npos,
              "unsupported uniform MMQ layer rejected");

        ExpertLayer per_ok = uniform;
        per_ok.expert_gu_type = {12, 12, 12};
        per_ok.expert_d_type = {14, 14, 14};
        per_ok.expert_bytes = {64, 64, 64};
        per_ok.expert_off = {0, 64, 128};
        check(validate_mmq_expert_layer(per_ok, 1, 2304, 5120, mock_fits, verr), "matching per-expert MMQ layer accepted");

        ExpertLayer per_unsup = per_ok;
        per_unsup.expert_gu_type[2] = 99;
        check(!validate_mmq_expert_layer(per_unsup, 4, 2304, 5120, mock_fits, verr) &&
                  verr.find("layer 4 expert 2") != std::string::npos,
              "unsupported per-expert MMQ type rejected");

        ExpertLayer per_mixed = per_ok;
        per_mixed.expert_d_type[1] = 12;
        check(!validate_mmq_expert_layer(per_mixed, 5, 2304, 5120, mock_fits, verr) &&
                  verr.find("layer 5 expert 1") != std::string::npos && verr.find("mixed") != std::string::npos,
              "mixed per-expert MMQ format rejected");

        ExpertLayer per_malformed = per_ok;
        per_malformed.expert_d_type.pop_back();
        check(!validate_mmq_expert_layer(per_malformed, 6, 2304, 5120, mock_fits, verr) &&
                  verr.find("malformed") != std::string::npos,
              "malformed per-expert MMQ table rejected");
    }

    if (g_fail == 0) std::printf("ds41_pack_test: ok\n");
    return g_fail ? 1 : 0;
}
