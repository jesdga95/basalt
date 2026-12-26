// tests/models/qwen4exp/lora_negative_test.cpp - every way --lora can say no, and why each one must:
// each refusal returns false with a reason naming what it refused (the file, the key, the tensor, the geometry); the
// metadata survives its parser; rslora/DoRA adapters are named rather than silently mis-scaled. Host only.
#include "lora_fixture.hpp"

#include "basalt/core/model_file.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace li = basalt::models::qwen4exp::lora_internal;
namespace fx = basalt::tests::lora_fixture;
namespace fs = std::filesystem;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// a refusal must have happened AND name its cause. `refused` is the negated operation result, as callers pass it:
// true when the operation returned false.
static void expect_refuse(bool refused, const std::string& err, const std::string& needle, const std::string& what) {
    check(refused && err.find(needle) != std::string::npos, what + (refused ? " [" + err + "]" : " [accepted]"));
}

// write raw bytes as a file.
static bool write_raw(const fs::path& p, const std::string& bytes, std::string& err) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot write '" + p.string() + "'";
        return false;
    }
    f.write(bytes.data(), (std::streamoff) bytes.size());
    return (bool) f;
}

// a header-length-prefixed file with an arbitrary header body and no data section.
static std::string st_file(uint64_t hdr_len, const std::string& header_body) {
    std::string out(8, '\0');
    for (int i = 0; i < 8; ++i) out[i] = (char)((hdr_len >> (8 * i)) & 0xFF);
    out += header_body;
    return out;
}

// one BF16 tensor named "t" with a tiny payload and the given metadata, so the parser's empty-file rule stays out of
// the way. Written through the same writer the positive test uses, read back as bytes.
static std::string minimal_st_impl(const std::string* metadata_json) {
    const std::vector<fx::TensorSpec> t = {{"t", "BF16", {2}, {0x00, 0x3F, 0x00, 0x3F}}};
    std::string err;
    const fs::path tmp = fs::temp_directory_path() / "basalt_lora_negative_tmp.st";
    if (!fx::write_safetensors(tmp.string(), t, metadata_json, err)) return std::string();
    std::ifstream f(tmp, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

// the forms the cases below use: a header body as a literal, or no metadata at all.
static std::string minimal_st(const std::string& metadata_json) { return minimal_st_impl(&metadata_json); }
static std::string minimal_st(std::nullptr_t) { return minimal_st_impl(nullptr); }

int main() {
    const fs::path dir = fs::temp_directory_path() / "basalt_lora_negative_test";
    std::filesystem::remove_all(dir);
    fs::create_directories(dir);
    std::string err;

    // ---- the file itself
    {
        std::vector<uint8_t> out;
        expect_refuse(!li::read_file((dir / "no_such_file.safetensors").string(), out, err), err, "cannot open",
                      "a missing file");
    }
    {
        const fs::path p = dir / "tiny.st";
        write_raw(p, std::string(4, '\0'), err);
        std::vector<uint8_t> out;
        expect_refuse(!li::read_file(p.string(), out, err), err, "too small to be a safetensors file", "a 4-byte file");
    }

    // malformed headers: length first, then the body. Lengths are computed from the bodies so none is off by one;
    // only the two bad-length cases state theirs.
    {
        std::vector<uint8_t> buf;
        uint64_t db = 0;
        std::map<std::string, li::Entry> entries;
        basalt::core::Json md;
        auto parse_bytes = [&](const std::string& s) {
            entries.clear();
            buf.assign(s.begin(), s.end());
            return li::parse_safetensors(buf, entries, db, md, err);
        };
        auto st_of = [](const std::string& body) { return st_file(body.size(), body); };

        expect_refuse(!parse_bytes(st_file(0, "{}")), err, "invalid safetensors header length", "a zero-length header");
        expect_refuse(!parse_bytes(st_file(1ull << 40, "{}")), err, "invalid safetensors header length",
                      "a header longer than the file");
        expect_refuse(!parse_bytes(std::string(4, '\0')), err, "too small to be a safetensors file",
                      "a buffer too small for even a length");
        expect_refuse(!parse_bytes(st_of("{oops")), err, "safetensors JSON header", "a header that is not JSON");
        expect_refuse(!parse_bytes(st_of("[1,2]")), err, "not an object", "a header that is a list");

        expect_refuse(!parse_bytes(st_of("{\"x\": 5}")), err, "is not an object", "an entry that is not an object");
        expect_refuse(!parse_bytes(st_of("{\"x\":{\"shape\":[2],\"data_offsets\":[0,4]}}")), err,
                      "missing dtype/shape/data_offsets", "an entry without its dtype");
        expect_refuse(!parse_bytes(st_of("{\"x\":{\"dtype\":\"BF16\",\"shape\":[\"a\"],\"data_offsets\":[0,4]}}")), err,
                      "non-integer shape", "an entry whose shape is not numbers");
        expect_refuse(!parse_bytes(st_of("{\"x\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[0,999]}}")), err,
                      "out-of-range data_offsets", "an entry whose offsets leave the file");
        expect_refuse(!parse_bytes(st_of("{\"x\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[4,0]}}")), err,
                      "out-of-range data_offsets", "an entry whose offsets run backwards");

        const std::string meta_only = "{\"__metadata__\":{\"format\":\"pt\"}}";   // metadata and nothing else
        expect_refuse(!parse_bytes(st_of(meta_only)), err, "holds no tensors", "a file whose only entry is its metadata");

        {   // a header length near UINT64_MAX must be refused by the guard itself: adding 8 would wrap past every bound.
            std::string raw(10, '\0');
            for (int i = 0; i < 8; ++i) raw[i] = (char) 0xFF;
            expect_refuse(!parse_bytes(raw), err, "invalid safetensors header length",
                          "a header length of UINT64_MAX in a 10-byte buffer");
        }
    }

    // ---- rank/alpha: what the file states, and what PEFT's sibling config states. Each case gets its own directory
    // so a stale adapter_config.json cannot leak between them.
    int subdir = 0;
    auto fresh_dir = [&]() {
        const fs::path d = dir / ("case" + std::to_string(subdir++));
        fs::create_directories(d);
        return d;
    };

    {   // nothing stated anywhere: the refusal must name both sources it looked in.
        const fs::path d = fresh_dir();
        const fs::path f = d / "a.safetensors";
        write_raw(f, minimal_st(nullptr), err);
        std::vector<uint8_t> buf;
        std::map<std::string, li::Entry> entries;
        uint64_t db = 0;
        basalt::core::Json md;
        check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err), "the bare file parses");
        int64_t r = 0;
        double a = 0;
        expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, "lacks a usable rank/alpha",
                      "a file with no metadata and no config");
        check(err.find("adapter_config.json") != std::string::npos, "the refusal names the sibling config it looked for");
    }
    {   // half-stated: only rank in the header.
        const fs::path d = fresh_dir();
        const fs::path f = d / "a.safetensors";
        write_raw(f, minimal_st("{\"rank\":\"8\"}"), err);
        std::vector<uint8_t> buf;
        std::map<std::string, li::Entry> entries;
        uint64_t db = 0;
        basalt::core::Json md;
        check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err), "the half file parses");
        int64_t r = 0;
        double a = 0;
        expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, "lacks a usable rank/alpha",
                      "a header with rank but no alpha and no config");
    }
    {   // stated but not usable: zero/negative/non-numeric rank; alpha unusable in any form.
        for (const char* md_json : {"{\"rank\":\"0\",\"alpha\":\"8\"}", "{\"rank\":\"-3\",\"alpha\":\"8\"}",
                                    "{\"rank\":\"abc\",\"alpha\":\"8\"}", "{\"rank\":0,\"alpha\":8}",
                                    "{\"rank\":\"4\",\"alpha\":\"abc\"}", "{\"rank\":\"4\",\"alpha\":0}",
                                    "{\"rank\":\"4\",\"alpha\":\"nan\"}"}) {
            const fs::path d = fresh_dir();
            const fs::path f = d / "a.safetensors";
            write_raw(f, minimal_st(md_json), err);
            std::vector<uint8_t> buf;
            std::map<std::string, li::Entry> entries;
            uint64_t db = 0;
            basalt::core::Json md;
            check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err),
                  std::string("the ") + md_json + " file parses");
            int64_t r = 0;
            double a = 0;
            expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, "lacks a usable rank/alpha",
                          std::string("a header stating ") + md_json);
        }
    }
    {   // PEFT's own save shape with rslora: refused by name rather than merged at the wrong scale.
        const fs::path d = fresh_dir();
        const fs::path f = d / "a.safetensors";
        write_raw(f, minimal_st("{\"format\":\"pt\"}"), err);
        std::ofstream(d / "adapter_config.json") << R"({"peft_type":"LORA","r":8,"lora_alpha":16,"use_rslora":true})";
        std::vector<uint8_t> buf;
        std::map<std::string, li::Entry> entries;
        uint64_t db = 0;
        basalt::core::Json md;
        check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err), "the rslora file parses");
        int64_t r = 0;
        double a = 0;
        expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, "rslora", "an rslora adapter");
    }
    {   // DoRA carries a magnitude vector v1 does not merge: refused by name.
        const fs::path d = fresh_dir();
        const fs::path f = d / "a.safetensors";
        write_raw(f, minimal_st("{\"format\":\"pt\"}"), err);
        std::ofstream(d / "adapter_config.json") << R"({"peft_type":"LORA","r":8,"lora_alpha":16,"use_dora":true})";
        std::vector<uint8_t> buf;
        std::map<std::string, li::Entry> entries;
        uint64_t db = 0;
        basalt::core::Json md;
        check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err), "the DoRA file parses");
        int64_t r = 0;
        double a = 0;
        expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, "DoRA", "a DoRA adapter");
    }
    {   // a config that is not JSON at all: the refusal carries its parse error.
        const fs::path d = fresh_dir();
        const fs::path f = d / "a.safetensors";
        write_raw(f, minimal_st(nullptr), err);
        std::ofstream(d / "adapter_config.json") << "{oops";
        std::vector<uint8_t> buf;
        std::map<std::string, li::Entry> entries;
        uint64_t db = 0;
        basalt::core::Json md;
        check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err), "the file parses");
        int64_t r = 0;
        double a = 0;
        expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, "adapter_config.json",
                      "a sibling config that is not JSON");
    }
    {   // the header states usable numbers and the sibling config says rslora: the mode decides before the values do.
        const fs::path d = fresh_dir();
        const fs::path f = d / "a.safetensors";
        write_raw(f, minimal_st("{\"rank\":\"8\",\"alpha\":\"16\"}"), err);
        std::ofstream(d / "adapter_config.json") << R"({"peft_type":"LORA","r":4,"lora_alpha":8,"use_rslora":true})";
        std::vector<uint8_t> buf;
        std::map<std::string, li::Entry> entries;
        uint64_t db = 0;
        basalt::core::Json md;
        check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err),
              "the header-with-numbers file parses");
        int64_t r = 0;
        double a = 0;
        expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, "rslora",
                      "usable header numbers beside an rslora config");
    }
    {   // per-module patterns beside usable header numbers: the shape decides before the values do.
        for (const char* cfg_json : {R"({"r":4,"lora_alpha":8,"alpha_pattern":{"q_proj":"16"}})",
                                      R"({"r":4,"lora_alpha":8,"rank_pattern":{"k_proj":"2"}})"}) {
            const std::string tok = std::string(cfg_json).find("alpha_pattern") != std::string::npos
                                        ? "alpha_pattern"
                                        : "rank_pattern";
            const fs::path d = fresh_dir();
            const fs::path f = d / "a.safetensors";
            write_raw(f, minimal_st("{\"rank\":\"8\",\"alpha\":\"16\"}"), err);
            std::ofstream(d / "adapter_config.json") << cfg_json;
            std::vector<uint8_t> buf;
            std::map<std::string, li::Entry> entries;
            uint64_t db = 0;
            basalt::core::Json md;
            check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err),
                  "the pattern file parses");
            int64_t r = 0;
            double a = 0;
            expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, tok,
                          std::string("a config setting ") + tok);
        }
    }
    {   // empty pattern dicts state nothing per-module: the config's numbers stand.
        const fs::path d = fresh_dir();
        const fs::path f = d / "a.safetensors";
        write_raw(f, minimal_st(nullptr), err);
        std::ofstream(d / "adapter_config.json") << R"({"r":4,"lora_alpha":8,"alpha_pattern":{},"rank_pattern":{}})";
        std::vector<uint8_t> buf;
        std::map<std::string, li::Entry> entries;
        uint64_t db = 0;
        basalt::core::Json md;
        check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err),
              "the empty-pattern file parses");
        int64_t r = 0;
        double a = 0;
        check(li::resolve_rank_alpha(f.string(), md, r, a, err) && r == 4 && a == 8,
              "empty patterns leave the config's numbers usable (4/8)");
    }
    {   // the config path exists but cannot be opened as a file: its shape is unknowable, so refuse instead of
        // treating it as absent - even beside header numbers that would otherwise resolve.
        const fs::path d = fresh_dir();
        const fs::path f = d / "a.safetensors";
        write_raw(f, minimal_st("{\"rank\":\"8\",\"alpha\":\"16\"}"), err);
        fs::create_directory(d / "adapter_config.json");   // a directory where the config belongs: exists, unopenable
        std::vector<uint8_t> buf;
        std::map<std::string, li::Entry> entries;
        uint64_t db = 0;
        basalt::core::Json md;
        check(li::read_file(f.string(), buf, err) && li::parse_safetensors(buf, entries, db, md, err),
              "the usable-numbers file parses");
        int64_t r = 0;
        double a = 0;
        expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, "cannot open",
                      "an unreadable config beside usable header numbers");
        expect_refuse(!li::read_file(d.string(), buf, err), err, "cannot open", "a directory given as the adapter");
        fs::remove(d / "adapter_config.json");
        std::error_code ec;
        fs::create_symlink("adapter_config.json", d / "adapter_config.json", ec);   // a link to itself: no status to read
        if (!ec)
            expect_refuse(!li::resolve_rank_alpha(f.string(), md, r, a, err), err, "cannot open",
                          "a config without a readable status beside usable header numbers");
    }

    // ---- key naming and pairing. collect_pairs reads names only; each case hands it exactly the keys under test.
    auto refuses_key = [&](const std::string& key, int64_t n_layers, const std::string& needle, const std::string& what) {
        std::map<std::string, li::LoraPair> pairs;
        std::map<std::string, li::Entry> entries;
        entries[key] = li::Entry{};
        std::string e2;
        expect_refuse(!li::collect_pairs(entries, n_layers, pairs, e2), e2, needle, what);
    };
    refuses_key("encoder.layer.0.attention.self.query.lora_A.weight", 48, "not a model.layers",
                "a BERT-style key (the doc's example) is refused by its own name");
    refuses_key("model.layers.99.self_attn.q_proj.lora_A.weight", 48, "of this 48-layer model",
                "layer 99 of a 48-layer model");
    refuses_key("model.layers.99999999999999999999.self_attn.q_proj.lora_A.weight", 48, "of this 48-layer model",
                "a layer number too large to be one");
    refuses_key("model.layers.x.self_attn.q_proj.lora_A.weight", 48, "<n>.<module> tensor of this",
                "a layer segment with no digits");
    refuses_key("model.layers.0x.self_attn.q_proj.lora_A.weight", 48, "<n>.<module> tensor of this",
                "digits not followed by the module's dot");
    refuses_key("model.layers.0.mlp.gate_proj.lora_A.weight", 48, "not a merge target in v1",
                "a gate projection outside the shared expert");
    refuses_key("model.layers.0.mlp.experts.7.down_proj.lora_B.weight", 48, "not a merge target in v1",
                "a routed expert's projection");

    {   // B without its A, and A without its B.
        std::map<std::string, li::LoraPair> pairs;
        std::map<std::string, li::Entry> entries;
        entries["model.layers.0.self_attn.q_proj.lora_B.weight"] = li::Entry{};
        std::string e2;
        expect_refuse(!li::collect_pairs(entries, 48, pairs, e2), e2, "lora_B but no lora_A", "a lone lora_B");

        pairs.clear();
        entries = {};
        entries["model.layers.0.self_attn.q_proj.lora_A.weight"] = li::Entry{};
        expect_refuse(!li::collect_pairs(entries, 48, pairs, e2), e2, "lora_A but no lora_B", "a lone lora_A");
    }
    {   // the same tensor written in both naming forms at once: two A's cannot map to one canonical name.
        std::map<std::string, li::LoraPair> pairs;
        std::map<std::string, li::Entry> entries;
        entries["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"] = li::Entry{};
        entries["model.layers.0.self_attn.q_proj.lora_A"] = li::Entry{};
        std::string e2;
        expect_refuse(!li::collect_pairs(entries, 48, pairs, e2), e2, "two lora_A tensors map to the same",
                      "a wrapped and a bare A for one module");
    }
    {   // tensors that are not adapters at all: refused by name, never skipped.
        std::map<std::string, li::LoraPair> pairs;
        std::map<std::string, li::Entry> entries;
        entries["model.layers.0.self_attn.q_proj.weight"] = li::Entry{};   // a base tensor, not an adapter's
        entries["short"] = li::Entry{};
        std::string e2;
        expect_refuse(!li::collect_pairs(entries, 48, pairs, e2), e2, "is not a lora_A/lora_B tensor",
                      "a file holding a base weight instead of A/B tensors");
    }
    {   // a real pair beside pieces v1 cannot merge: the file refuses whole rather than starting merged in part.
        std::map<std::string, li::LoraPair> pairs;
        std::map<std::string, li::Entry> entries;
        entries["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"] = li::Entry{};
        entries["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"] = li::Entry{};
        const std::string junk = "model.layers.2.mlp.shared_expert.gate_proj.modules_to_save.default.weight";
        entries[junk] = li::Entry{};   // sorted after the wrapped pair, so the merge cannot pass it by
        std::string e2;
        expect_refuse(!li::collect_pairs(entries, 48, pairs, e2), e2, junk,
                      "a valid pair beside a modules_to_save copy");
    }

    // ---- one pair's tensors against the projection they would merge into.
    {
        li::Entry ae;   // BF16 [4][16], exactly its byte size
        ae.dtype = "BF16";
        ae.shape = {4, 16};
        ae.begin = 0;
        ae.end = 2 * 4 * 16;
        li::Entry be;   // BF16 [8][4]
        be.dtype = "BF16";
        be.shape = {8, 4};
        be.begin = 512;
        be.end = 512 + 2 * 8 * 4;
        std::string e2;

        check(li::pair_tensors_ok("blk.0.attn_q.weight", ae, be, 16, 8, 4, e2), "a correct pair passes");

        li::Entry bad_dtype = ae;
        bad_dtype.dtype = "F32";
        expect_refuse(!li::pair_tensors_ok("blk.0.attn_q.weight", bad_dtype, be, 16, 8, 4, e2), e2,
                      "v1 merges BF16 only", "an F32 A matrix");
        check(e2.find("F32/BF16") != std::string::npos, "the dtype refusal names both matrices");

        li::Entry bad_a = ae;
        bad_a.shape = {5, 16};
        expect_refuse(!li::pair_tensors_ok("blk.0.attn_q.weight", bad_a, be, 16, 8, 4, e2), e2,
                      "expected [rank=4, in=16]", "an A whose rank is wrong");
        check(e2.find("[5, 16]") != std::string::npos, "the shape refusal shows the shape it found");

        li::Entry bad_b = be;
        bad_b.shape = {8, 3};
        expect_refuse(!li::pair_tensors_ok("blk.0.attn_q.weight", ae, bad_b, 16, 8, 4, e2), e2,
                      "expected [out=8, rank=4]", "a B whose rank is wrong");

        li::Entry short_bytes = ae;
        short_bytes.end = short_bytes.end - 2;
        expect_refuse(!li::pair_tensors_ok("blk.0.attn_q.weight", short_bytes, be, 16, 8, 4, e2), e2,
                      "byte sizes disagree with their shapes", "A/B bytes that disagree with their shapes");

        li::Entry flat = ae;
        flat.shape = {64};
        expect_refuse(!li::pair_tensors_ok("blk.0.attn_q.weight", flat, be, 16, 8, 4, e2), e2,
                      "expected [rank=4, in=16]", "a one-dimensional A");

        {   // dimensions whose products wrap must be refused before any comparison: rank 2^62 over in=4 and out=8
            // makes both expected byte counts wrap to zero, which empty payloads would otherwise match.
            li::Entry ha = ae;
            ha.shape = {(int64_t) 1 << 62, 4};
            ha.begin = 0;
            ha.end = 0;   // an empty payload the wrapped counts would accept
            li::Entry hb = be;
            hb.shape = {8, (int64_t) 1 << 62};
            hb.begin = 512;
            hb.end = 512;
            expect_refuse(!li::pair_tensors_ok("blk.0.attn_q.weight", ha, hb, 4, 8, (int64_t) 1 << 62, e2), e2,
                          "overflow the expected byte counts", "a rank whose products wrap past UINT64_MAX");
        }
    }

    // ---- non-finite weights are refused before anything lands, as the converter refuses them.
    {
        const float finite[4] = {1.5f, -2.0f, 0.0f, 3.5f};
        std::string e2;
        check(li::finite_ok("blk.0.attn_q.weight", finite, 4, e2), "an all-finite matrix passes");

        const float with_nan[3] = {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f};
        expect_refuse(!li::finite_ok("blk.0.attn_q.weight", with_nan, 3, e2), e2, "non-finite weight at index 1",
                      "a NaN in the decoded matrix");

        const float with_inf[2] = {1.0f, std::numeric_limits<float>::infinity()};
        expect_refuse(!li::finite_ok("blk.5.attn_qkv.weight", with_inf, 2, e2), e2, "non-finite weight at index 1",
                      "an Inf in the decoded matrix");
    }

    // ---- the stored order against the model's geometry.
    {
        const li::ModuleRule* qkv = nullptr;
        const li::ModuleRule* cols = nullptr;
        const li::ModuleRule* plain = nullptr;
        for (const li::ModuleRule& r : li::kRules) {
            if (!std::strcmp(r.suffix, "linear_attn.in_proj_qkv")) qkv = &r;
            if (!std::strcmp(r.suffix, "linear_attn.out_proj")) cols = &r;
            if (!std::strcmp(r.suffix, "self_attn.q_proj")) plain = &r;
        }
        check(qkv && cols && plain, "the rule table holds the three orders under test");
        std::string e2;
        int64_t first = -1;

        check(li::gdn_order_ok(*qkv, 2, 4, 8, 64, 16, first, e2) && first == 32,
              "consistent geometry passes and yields first=2*k*d");
        expect_refuse(!li::gdn_order_ok(*qkv, 0, 4, 8, 64, 16, first, e2), e2, "unusable", "a zero key-head count");
        expect_refuse(!li::gdn_order_ok(*qkv, 3, 4, 8, 64, 16, first, e2), e2, "unusable",
                      "value heads that are not a multiple of key heads");
        expect_refuse(!li::gdn_order_ok(*qkv, 2, 4, 8, 72, 16, first, e2), e2, "does not match the model's GDN geometry",
                      "rows that are not a whole number of value heads");
        expect_refuse(!li::gdn_order_ok(*qkv, 2, 4, 8, 32, 16, first, e2), e2, "does not match the model's GDN geometry",
                      "rows ending exactly at first");

        check(li::gdn_order_ok(*cols, 2, 4, 8, 8, 32, first, e2) && first == 0,
              "columns of v*d pass with first=0");
        expect_refuse(!li::gdn_order_ok(*cols, 2, 4, 8, 8, 31, first, e2), e2, "does not match the model's GDN geometry",
                      "columns that are not a whole number of value heads");

        check(li::gdn_order_ok(*plain, 0, 0, 0, 8, 16, first, e2) && first == 0,
              "an unpermuted tensor needs no geometry at all");
    }

    // ---- the PEFT unwrap itself: exactly the two decorations, nothing else.
    {
        std::string bare;
        li::peft_unwrap("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", bare);
        check(bare == "model.layers.0.self_attn.q_proj.lora_A", "the wrapper prefix and the .weight suffix come off");
        li::peft_unwrap("model.layers.0.self_attn.k_proj.lora_B", bare);
        check(bare == "model.layers.0.self_attn.k_proj.lora_B", "a bare key passes through untouched");
        li::peft_unwrap("model.layers.0.self_attn.q_proj.lora_A.weights", bare);
        check(bare == "model.layers.0.self_attn.q_proj.lora_A.weights", ".weights is not .weight: nothing is stripped");
        li::peft_unwrap("base_model.model.encoder.layer.0.x", bare);
        check(bare == "encoder.layer.0.x", "the prefix comes off even where no A/B follows");
    }

    // ---- the file is validated before the model loads: these refusals arrive with no card in the loop.
    {
        expect_refuse(!li::validate_adapter_file((dir / "never_written.safetensors").string(), 48, err), err,
                      "cannot open", "a wrong path refuses before any loading starts");

        const fs::path d1 = fresh_dir();   // a base weight instead of adapters
        check(fx::write_safetensors((d1 / "a.safetensors").string(),
                                    {{"model.layers.0.self_attn.q_proj.weight", "BF16", {2}, {0, 0, 0, 0}}},
                                    "{\"rank\":\"8\",\"alpha\":\"16\"}", err),
              "the base-weight file writes");
        expect_refuse(!li::validate_adapter_file((d1 / "a.safetensors").string(), 48, err), err,
                      "is not a lora_A/lora_B tensor", "a non-adapter file refuses before loading");

        const fs::path d2 = fresh_dir();   // wrong dtype on real-looking keys
        check(fx::write_safetensors((d2 / "a.safetensors").string(),
                                    {{"model.layers.0.self_attn.q_proj.lora_A.weight", "F32", {4, 16}, {}},
                                     {"model.layers.0.self_attn.q_proj.lora_B.weight", "F32", {8, 4}, {}}},
                                    "{\"rank\":\"8\",\"alpha\":\"16\"}", err),
              "the F32 file writes");
        expect_refuse(!li::validate_adapter_file((d2 / "a.safetensors").string(), 48, err), err, "v1 merges BF16 only",
                      "an F32 adapter refuses before loading");

        const fs::path d3 = fresh_dir();   // rslora config beside otherwise-valid numbers
        check(fx::write_safetensors((d3 / "a.safetensors").string(),
                                    {{"model.layers.0.self_attn.q_proj.lora_A.weight", "BF16", {4, 16},
                                      {0, 0, 0, 0, 0, 0, 0, 0}},
                                     {"model.layers.0.self_attn.q_proj.lora_B.weight", "BF16", {8, 4}, {}}},
                                    "{\"rank\":\"8\",\"alpha\":\"16\"}", err),
              "the rslora-mode file writes");
        std::ofstream(d3 / "adapter_config.json") << R"({"r":4,"lora_alpha":8,"use_rslora":true})";
        expect_refuse(!li::validate_adapter_file((d3 / "a.safetensors").string(), 48, err), err, "rslora",
                      "an rslora adapter refuses before loading");

        const fs::path d4 = fresh_dir();   // and a clean file passes the eager validation outright.
        std::vector<uint8_t> a_bytes(2 * 4 * 16, 0), b_bytes(2 * 8 * 4, 0);
        check(fx::write_safetensors((d4 / "a.safetensors").string(),
                                    {{"model.layers.0.self_attn.q_proj.lora_A.weight", "BF16", {4, 16}, a_bytes},
                                     {"model.layers.0.self_attn.q_proj.lora_B.weight", "BF16", {8, 4}, b_bytes}},
                                    "{\"rank\":\"8\",\"alpha\":\"16\"}", err),
              "the clean file writes");
        check(li::validate_adapter_file((d4 / "a.safetensors").string(), 48, err),
              "a clean adapter validates before loading");
    }

    // ---- metadata that outlives its parser. 400 files, each with its own rank and
    // alpha; every parse keeps only what it copied out, the heap is churned between them, then the FILES ARE DELETED -
    // whatever still reads correctly came out of parsing alone.
    {
        const fs::path d = dir / "lifetime";
        fs::create_directories(d);
        std::vector<basalt::core::Json> collected;
        bool all_ok = true;
        for (int i = 0; i < 400 && all_ok; ++i) {
            const int rank_i = i + 1, alpha_i = 2 * (i + 1);
            std::string md_json = "{\"format\":\"pt\",\"rank\":\"" + std::to_string(rank_i) + "\",\"alpha\":\"" +
                                  std::to_string(alpha_i) + "\"}";
            const std::vector<fx::TensorSpec> t = {{"t", "BF16", {2}, {0x00, 0x3F, 0x00, 0x3F}}};
            const fs::path f = d / ("f" + std::to_string(i) + ".safetensors");
            if (!fx::write_safetensors(f.string(), t, &md_json, err)) { all_ok = false; break; }

            std::vector<uint8_t> buf;
            std::map<std::string, li::Entry> entries;
            uint64_t db = 0;
            basalt::core::Json md;
            if (!li::read_file(f.string(), buf, err) || !li::parse_safetensors(buf, entries, db, md, err)) {
                all_ok = false;
                break;
            }
            int64_t r = 0;   // read now AND after the files are gone: both must hold
            double a = 0;
            if (!li::meta_number(&md, "rank", r) || !li::meta_positive(&md, "alpha", a) || r != rank_i ||
                a != alpha_i) {
                all_ok = false;
                break;
            }
            collected.push_back(md);   // what apply_lora holds: the owned copy, not a view into the parse
            if ((i % 32) == 0) { std::vector<uint8_t> churn(1u << 20, (uint8_t) i); (void) churn; }
        }
        check(all_ok && collected.size() == 400, "400 parses with distinct metadata all succeed and read true");

        std::filesystem::remove_all(d);   // the files are gone: nothing may lean on them now
        bool owned = true;
        for (size_t i = 0; i < collected.size(); ++i) {
            int64_t r = 0;
            double a = 0;
            if (!li::meta_number(&collected[i], "rank", r) || !li::meta_positive(&collected[i], "alpha", a) ||
                r != (int64_t) i + 1 || a != 2 * ((int64_t) i + 1)) {
                owned = false;
                break;
            }
        }
        check(owned, "every parse's metadata still holds its own rank/alpha after the files are deleted");
    }

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}