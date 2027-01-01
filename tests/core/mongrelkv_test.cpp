// tests/core/mongrelkv_test.cpp - CPU unit, official conformance, RoPE, security, layout, and cache-isolation tests.
#include "basalt/core/model_file.hpp"
#include "basalt/core/mongrelkv.hpp"
#include "basalt/core/mongrelkv_parallel.hpp"

#include <mongrelkv.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::core;

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
    ++g_failures;
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
}

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) fail(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + \
                          (msg));                                                          \
    } while (0)

std::string to_hex_lower(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(n * 2, '\0');
    for (size_t i = 0; i < n; ++i) {
        out[i * 2] = kHex[p[i] >> 4];
        out[i * 2 + 1] = kHex[p[i] & 0xF];
    }
    return out;
}

std::string sha256_hex(const void* data, size_t len) {
    uint8_t digest[32] = {};
    mk_sha256(static_cast<const uint8_t*>(data), len, digest);
    return to_hex_lower(digest, 32);
}

std::string crc32_hex(const void* data, size_t len) {
    uint32_t c = mk_crc32(static_cast<const uint8_t*>(data), len);
    char buf[16];
    std::snprintf(buf, sizeof buf, "%08x", (unsigned) c);
    return std::string(buf);
}

bool read_all_bytes(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const auto sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize((size_t) sz);
    if (sz > 0) f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good() || f.eof();
}

void write_all_bytes(const fs::path& p, const void* data, size_t len) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(data), (std::streamsize) len);
    CHECK(f.good(), "write_all_bytes failed: " + p.string());
}

void write_text(const fs::path& p, const std::string& text) {
    write_all_bytes(p, text.data(), text.size());
}

std::string b64_encode(const std::vector<uint8_t>& in) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2) / 3) * 4);
    for (size_t i = 0; i < in.size(); i += 3) {
        uint32_t v = ((uint32_t) in[i]) << 16;
        if (i + 1 < in.size()) v |= ((uint32_t) in[i + 1]) << 8;
        if (i + 2 < in.size()) v |= (uint32_t) in[i + 2];
        out.push_back(kTab[(v >> 18) & 0x3F]);
        out.push_back(kTab[(v >> 12) & 0x3F]);
        out.push_back(i + 1 < in.size() ? kTab[(v >> 6) & 0x3F] : '=');
        out.push_back(i + 2 < in.size() ? kTab[v & 0x3F] : '=');
    }
    return out;
}

fs::path find_conformance_dir() {
    if (const char* env = std::getenv("MONGRELKV_CONFORMANCE_DIR")) {
        if (env[0] != '\0' && fs::is_directory(env)) return fs::path(env);
    }
    if (const char* env = std::getenv("MONGRELKV_DIR")) {
        fs::path cand = fs::path(env) / "conformance";
        if (fs::is_directory(cand)) return cand;
    }
#ifdef BASALT_MONGRELKV_CONFORMANCE_DIR
    if (BASALT_MONGRELKV_CONFORMANCE_DIR[0] != '\0' && fs::is_directory(BASALT_MONGRELKV_CONFORMANCE_DIR)) {
        return fs::path(BASALT_MONGRELKV_CONFORMANCE_DIR);
    }
#endif
    fs::path cur = fs::current_path();
    for (int depth = 0; depth < 6; ++depth) {
        for (const fs::path& cand : {
                 cur / "mongrelkv" / "conformance",
                 cur.parent_path() / "mongrelkv" / "conformance",
                 cur / "MongrelKV" / "conformance",
                 cur.parent_path() / "MongrelKV" / "conformance",
                 cur / "build" / "_deps" / "mongrelkv-src" / "conformance",
                 cur / "_deps" / "mongrelkv-src" / "conformance",
             }) {
            if (fs::is_directory(cand)) return cand;
        }
        if (!cur.has_parent_path() || cur == cur.parent_path()) break;
        cur = cur.parent_path();
    }
    return {};
}

std::string mkkv_dequant_fp32_sha256(const mk_mkkv_page_t& p) {
    mk_sha256_ctx_t ctx;
    mk_sha256_init(&ctx);
    for (size_t li = 0; li < p.n_layers; ++li) {
        const mk_mkkv_layer_view_t& l = p.layers[li];
        const size_t n = (size_t) p.n_tokens * p.n_kv_heads * l.head_dim;
        std::vector<float> k(n), v(n);
        CHECK(mk_mkkv_dequantize_layer(&p, li, k.data(), v.data(), n) == MK_OK,
              "mk_mkkv_dequantize_layer failed");
        mk_sha256_update(&ctx, reinterpret_cast<const uint8_t*>(k.data()), n * sizeof(float));
        mk_sha256_update(&ctx, reinterpret_cast<const uint8_t*>(v.data()), n * sizeof(float));
    }
    uint8_t digest[32] = {};
    mk_sha256_final(&ctx, digest);
    return to_hex_lower(digest, 32);
}

void mhsp_restored_digests(const mk_mhsp_page_t& p, std::string& state_sha, std::string& kv_sha, std::string& ple_sha) {
    mk_sha256_ctx_t sctx, kctx, pctx;
    mk_sha256_init(&sctx);
    mk_sha256_init(&kctx);
    mk_sha256_init(&pctx);
    const size_t n_kv = (size_t) p.envelope.n_pos * p.header.n_kv_heads * p.header.head_dim;
    for (size_t i = 0; i < p.n_layer_rows; ++i) {
        const mk_mhsp_layer_t& l = p.layers[i];
        if (l.gdn_state != nullptr && l.gdn_state_len > 0) {
            mk_sha256_update(&sctx, reinterpret_cast<const uint8_t*>(l.gdn_state), l.gdn_state_len * sizeof(float));
        }
        if (l.k_bytes != nullptr && l.v_bytes != nullptr && l.kv_bytes_len > 0) {
            std::vector<float> k(n_kv), v(n_kv);
            CHECK(mk_hybrid_kv_dequantize(l.k_bytes, l.kv_bytes_len, p.header.kv_type,
                                          p.envelope.n_pos, p.header.n_kv_heads, p.header.head_dim,
                                          k.data(), n_kv) == MK_OK, "MHSP QSA K dequant failed");
            CHECK(mk_hybrid_kv_dequantize(l.v_bytes, l.kv_bytes_len, p.header.kv_type,
                                          p.envelope.n_pos, p.header.n_kv_heads, p.header.head_dim,
                                          v.data(), n_kv) == MK_OK, "MHSP QSA V dequant failed");
            mk_sha256_update(&kctx, reinterpret_cast<const uint8_t*>(k.data()), n_kv * sizeof(float));
            mk_sha256_update(&kctx, reinterpret_cast<const uint8_t*>(v.data()), n_kv * sizeof(float));
        }
    }
    if (p.ple_conv != nullptr && p.ple_conv_len > 0) {
        mk_sha256_update(&pctx, reinterpret_cast<const uint8_t*>(p.ple_conv), p.ple_conv_len * sizeof(float));
    }
    uint8_t d1[32] = {}, d2[32] = {}, d3[32] = {};
    mk_sha256_final(&sctx, d1);
    mk_sha256_final(&kctx, d2);
    mk_sha256_final(&pctx, d3);
    state_sha = to_hex_lower(d1, 32);
    kv_sha = to_hex_lower(d2, 32);
    ple_sha = to_hex_lower(d3, 32);
}

void chsp_restored_digests(const mk_chsp_page_t& p, std::string& ssm_sha, std::string& kv_sha, std::string& hidden_sha) {
    mk_sha256_ctx_t sctx, kctx, hctx;
    mk_sha256_init(&sctx);
    mk_sha256_init(&kctx);
    mk_sha256_init(&hctx);
    for (size_t i = 0; i < p.n_mamba_layers; ++i) {
        const mk_chsp_mamba_layer_t& ml = p.mamba_layers[i];
        mk_sha256_update(&sctx, reinterpret_cast<const uint8_t*>(ml.ssm_state), ml.ssm_len * sizeof(float));
    }
    const size_t n_kv = (size_t) p.envelope.n_pos * p.header.n_kv_heads * p.header.head_dim;
    for (size_t i = 0; i < p.n_attn_layers; ++i) {
        const mk_chsp_attn_layer_t& al = p.attn_layers[i];
        std::vector<float> k(n_kv), v(n_kv);
        CHECK(mk_hybrid_kv_dequantize(al.k_bytes, al.kv_bytes_len, p.header.kv_type,
                                      p.envelope.n_pos, p.header.n_kv_heads, p.header.head_dim,
                                      k.data(), n_kv) == MK_OK, "CHSP Attn K dequant failed");
        CHECK(mk_hybrid_kv_dequantize(al.v_bytes, al.kv_bytes_len, p.header.kv_type,
                                      p.envelope.n_pos, p.header.n_kv_heads, p.header.head_dim,
                                      v.data(), n_kv) == MK_OK, "CHSP Attn V dequant failed");
        mk_sha256_update(&kctx, reinterpret_cast<const uint8_t*>(k.data()), n_kv * sizeof(float));
        mk_sha256_update(&kctx, reinterpret_cast<const uint8_t*>(v.data()), n_kv * sizeof(float));
    }
    if (p.last_hidden != nullptr && p.last_hidden_len > 0) {
        mk_sha256_update(&hctx, reinterpret_cast<const uint8_t*>(p.last_hidden), p.last_hidden_len * sizeof(float));
    }
    uint8_t d1[32] = {}, d2[32] = {}, d3[32] = {};
    mk_sha256_final(&sctx, d1);
    mk_sha256_final(&kctx, d2);
    mk_sha256_final(&hctx, d3);
    ssm_sha = to_hex_lower(d1, 32);
    kv_sha = to_hex_lower(d2, 32);
    hidden_sha = to_hex_lower(d3, 32);
}

void test_official_conformance(const fs::path& conf_dir) {
    std::vector<uint8_t> vec_raw;
    CHECK(read_all_bytes(conf_dir / "vectors.json", vec_raw), "read vectors.json");
    Json root;
    std::string jerr;
    CHECK(parse_json(reinterpret_cast<const char*>(vec_raw.data()), vec_raw.size(), root, jerr),
          "parse vectors.json: " + jerr);

    // 1. Positive fixtures (all 11)
    const Json* pos = root.get("positive");
    CHECK(pos != nullptr && pos->is_array() && pos->items.size() == 11, "expected 11 positive conformance vectors");
    for (const Json& entry : pos->items) {
        const std::string id = entry.get("id")->s;
        const std::string fmt = entry.get("format")->s;
        const std::string rel = entry.get("path")->s;
        const std::string exp_sha = entry.get("sha256")->s;
        const std::string exp_crc_hex = entry.get("crc32_hex")->s;
        const uint32_t exp_crc = (uint32_t) entry.get("crc32")->u64();
        std::vector<uint8_t> blob;
        CHECK(read_all_bytes(conf_dir / rel, blob), "read positive fixture " + id);
        CHECK(sha256_hex(blob.data(), blob.size()) == exp_sha, "SHA-256 mismatch on " + id);
        CHECK(crc32_hex(blob.data(), blob.size()) == exp_crc_hex, "CRC32 mismatch on " + id);

        if (fmt == "MKKV") {
            mk_mkkv_page_t page{};
            CHECK(mk_mkkv_parse(blob.data(), blob.size(), 0, &page) == MK_OK, "mk_mkkv_parse failed on " + id);
            const std::string got_fp32 = mkkv_dequant_fp32_sha256(page);
            CHECK(got_fp32 == entry.get("dequant_f32_le_sha256")->s, "MKKV dequant FP32 SHA mismatch on " + id);
            mk_mkkv_page_free(&page);

            MongrelKvConfig cfg;
            cfg.allowed_dirs.push_back(conf_dir.string());
            MongrelKvRequest req;
            req.page_path = rel;
            req.expected_sha256_hex = exp_sha;
            req.expected_crc32 = exp_crc;
            StagedMongrelKv staged;
            std::string err;
            CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "stage MKKV " + id + ": " + err);
            CHECK(staged.format == MK_FORMAT_MKKV, "staged format MKKV for " + id);
        } else if (fmt == "MHSP") {
            mk_mhsp_page_t page{};
            CHECK(mk_mhsp_decode(blob.data(), blob.size(), &page) == MK_OK, "mk_mhsp_decode failed on " + id);
            std::string state_sha, kv_sha, ple_sha;
            mhsp_restored_digests(page, state_sha, kv_sha, ple_sha);
            CHECK(state_sha == entry.get("decoded_state_f32_le_sha256")->s, "MHSP state SHA mismatch on " + id);
            CHECK(kv_sha == entry.get("decoded_kv_f32_le_sha256")->s, "MHSP KV SHA mismatch on " + id);
            CHECK(ple_sha == entry.get("ple_conv_f32_le_sha256")->s, "MHSP PLE SHA mismatch on " + id);
            mk_mhsp_page_free(&page);

            MongrelKvConfig cfg;
            cfg.allowed_dirs.push_back(conf_dir.string());
            MongrelKvRequest req;
            req.page_path = rel;
            req.expected_sha256_hex = exp_sha;
            req.expected_crc32 = exp_crc;
            StagedMongrelKv staged;
            std::string err;
            CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "stage MHSP " + id + ": " + err);
            CHECK(staged.format == MK_FORMAT_MHSP, "staged format MHSP for " + id);
            if (id == "mhsp_v1") {
                for (mk_hybrid_recurrent_quant_t rq : {MK_RECURRENT_FP32, MK_RECURRENT_INT8_G32, MK_RECURRENT_BF16}) {
                    std::vector<uint8_t> enc;
                    CHECK(mongrelkv_encode_mhsp_page(staged.mhsp, rq, enc, err), "encode MHSP round-trip: " + err);
                    mk_mhsp_page_t dec{};
                    CHECK(mk_mhsp_decode(enc.data(), enc.size(), &dec) == MK_OK, "decode re-encoded MHSP");
                    CHECK(dec.envelope.n_pos == staged.mhsp.envelope.n_pos && dec.tok_hist_len == staged.mhsp.tok_hist.size(),
                          "re-encoded MHSP metadata preserved");
                    mk_mhsp_page_free(&dec);
                }
            }
        } else if (fmt == "CHSP") {
            mk_chsp_page_t page{};
            CHECK(mk_chsp_decode(blob.data(), blob.size(), &page) == MK_OK, "mk_chsp_decode failed on " + id);
            std::string ssm_sha, kv_sha, hidden_sha;
            chsp_restored_digests(page, ssm_sha, kv_sha, hidden_sha);
            CHECK(ssm_sha == entry.get("decoded_ssm_f32_le_sha256")->s, "CHSP SSM SHA mismatch on " + id);
            CHECK(kv_sha == entry.get("decoded_kv_f32_le_sha256")->s, "CHSP KV SHA mismatch on " + id);
            CHECK(hidden_sha == entry.get("last_hidden_f32_le_sha256")->s, "CHSP hidden SHA mismatch on " + id);
            mk_chsp_page_free(&page);

            // Basalt does not run NemotronH/Cascade: staging CHSP MUST fail closed!
            MongrelKvConfig cfg;
            cfg.allowed_dirs.push_back(conf_dir.string());
            MongrelKvRequest req;
            req.page_path = rel;
            StagedMongrelKv staged;
            std::string err;
            CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "CHSP must fail closed in Basalt: " + id);
            CHECK(err.find("CHSP") != std::string::npos || err.find("unsupported") != std::string::npos,
                  "CHSP error explains unsupported architecture: " + err);
        }
    }

    // 2. Negative fixtures (all 24 + negative_security corrupt_crc32)
    const Json* neg = root.get("negative");
    CHECK(neg != nullptr && neg->is_array() && neg->items.size() >= 24, "expected >= 24 negative conformance vectors");
    for (const Json& entry : neg->items) {
        const std::string id = entry.get("id")->s;
        const std::string rel = entry.get("path")->s;
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(conf_dir.string());
        MongrelKvRequest req;
        req.page_path = rel;
        StagedMongrelKv staged;
        std::string err;
        CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "negative fixture MUST fail closed: " + id);
    }
    const Json* neg_sec = root.get("negative_security");
    CHECK(neg_sec != nullptr && neg_sec->is_array(), "expected negative_security array");
    for (const Json& entry : neg_sec->items) {
        if (entry.get("id")->s == "corrupt_crc32") {
            MongrelKvConfig cfg;
            cfg.allowed_dirs.push_back(conf_dir.string());
            MongrelKvRequest req;
            req.page_path = entry.get("page_path")->s;
            req.expected_crc32 = (uint32_t) entry.get("expected_crc32")->u64();
            StagedMongrelKv staged;
            std::string err;
            CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "corrupt_crc32 must fail closed");
        }
    }

    // 3. Official RoPE fixtures (all 3: gemma4_proportional, neox, norm)
    const Json* rope_arr = root.get("rope");
    CHECK(rope_arr != nullptr && rope_arr->is_array() && rope_arr->items.size() == 3, "expected 3 RoPE vectors");
    for (const Json& entry : rope_arr->items) {
        const std::string id = entry.get("id")->s;
        const std::string style_s = entry.get("style")->s;
        const uint32_t n_vectors = (uint32_t) entry.get("n_vectors")->u64();
        const uint32_t head_dim = (uint32_t) entry.get("head_dim")->u64();
        const uint32_t rotary_dim = (uint32_t) entry.get("rope_dim")->u64();
        const double theta = entry.get("rope_base")->num();
        const double freq_scale = entry.get("freq_scale")->num();
        const int64_t delta = entry.get("delta_pos")->i64();
        std::vector<uint8_t> in_bytes, exp_bytes;
        CHECK(read_all_bytes(conf_dir / entry.get("input_f32_path")->s, in_bytes), "read RoPE input " + id);
        CHECK(read_all_bytes(conf_dir / entry.get("expected_f32_path")->s, exp_bytes), "read RoPE expected " + id);
        CHECK(sha256_hex(in_bytes.data(), in_bytes.size()) == entry.get("input_sha256")->s, "RoPE input SHA " + id);
        CHECK(sha256_hex(exp_bytes.data(), exp_bytes.size()) == entry.get("expected_sha256")->s, "RoPE expected SHA " + id);
        const size_t n_floats = (size_t) n_vectors * head_dim;
        CHECK(in_bytes.size() == n_floats * sizeof(float) && exp_bytes.size() == n_floats * sizeof(float), "RoPE byte len");
        std::vector<float> buf(n_floats), exp(n_floats);
        std::memcpy(buf.data(), in_bytes.data(), in_bytes.size());
        std::memcpy(exp.data(), exp_bytes.data(), exp_bytes.size());
        std::vector<float> orig = buf;

        mk_rope_style_t style = MK_ROPE_PROPORTIONAL;
        if (style_s == "neox") style = MK_ROPE_NEOX;
        else if (style_s == "norm") style = MK_ROPE_NORM;

        // Test through Basalt's mongrelkv_rebase_mkkv_rope() guard wrapper!
        StagedMkkvPage sp;
        sp.n_tokens = n_vectors;
        sp.n_kv_heads = 1;
        StagedMkkvLayer layer;
        layer.layer_id = 5;
        layer.head_dim = (uint16_t) head_dim;
        layer.is_global = true;
        layer.k_f32 = buf;
        layer.v_f32.assign(buf.size(), 0.0f);
        sp.layers.push_back(std::move(layer));
        std::string rerr;
        CHECK(mongrelkv_rebase_mkkv_rope(sp, delta, style, rotary_dim, theta, freq_scale, false, 0.0, rerr),
              "RoPE rebase " + id + ": " + rerr);

        const std::vector<float>& got = sp.layers[0].k_f32;
        double max_abs = 0.0;
        for (size_t i = 0; i < buf.size(); ++i) {
            max_abs = std::max(max_abs, std::abs((double) got[i] - (double) exp[i]));
        }
        CHECK(max_abs < 1e-6, "RoPE max_abs exceeded 1e-6 on " + id + ": " + std::to_string(max_abs));

        if (style == MK_ROPE_PROPORTIONAL && rotary_dim < head_dim) {
            const uint32_t half = head_dim / 2;
            const uint32_t rot_pairs = rotary_dim / 2;
            for (uint32_t t = 0; t < n_vectors; ++t) {
                const size_t base = (size_t) t * head_dim;
                for (uint32_t d = rot_pairs; d < half; ++d) {
                    CHECK(std::memcmp(&got[base + d], &orig[base + d], sizeof(float)) == 0,
                          "gemma4_proportional mutated unrotated low dim");
                    CHECK(std::memcmp(&got[base + half + d], &orig[base + half + d], sizeof(float)) == 0,
                          "gemma4_proportional mutated unrotated high dim");
                }
            }
        }
    }

    // RoPE fail-closed guards (spec/MKKV-v2.md §6)
    {
        StagedMkkvPage sp;
        sp.n_tokens = 1;
        sp.n_kv_heads = 1;
        StagedMkkvLayer l;
        l.layer_id = 0;
        l.head_dim = 8;
        l.is_global = false;
        l.k_f32.assign(8, 1.0f);
        sp.layers.push_back(l);
        sp.has_local_swa_layers = true;
        std::string err;
        CHECK(!mongrelkv_rebase_mkkv_rope(sp, 10, MK_ROPE_NEOX, 8, 10000.0, 1.0, false, 0.0, err),
              "local SWA RoPE rebase must fail closed");
        sp.has_local_swa_layers = false;
        sp.layers[0].is_global = true;
        CHECK(!mongrelkv_rebase_mkkv_rope(sp, 10, MK_ROPE_NEOX, 8, 10000.0, 1.0, true, 0.0, err),
              "post-RoPE K-norm rebase must fail closed");
        CHECK(!mongrelkv_rebase_mkkv_rope(sp, 10, MK_ROPE_NEOX, 8, 10000.0, 1.0, false, 1.0, err),
              "YaRN ext_factor != 0 rebase must fail closed");
    }

    // 4. Security fixtures: golden HMAC + bound bundle
    {
        const Json& sec = *root.get("security");
        const Json& hg = *sec.get("hmac_golden");
        std::vector<uint8_t> gm_raw;
        CHECK(read_all_bytes(conf_dir / hg.get("manifest_path")->s, gm_raw), "read golden_manifest.json");
        const std::string gkey = hg.get("hmac_key_utf8")->s;
        CHECK(mk_verify_manifest_json_hmac(gm_raw.data(), gm_raw.size(),
                                           reinterpret_cast<const uint8_t*>(gkey.data()), gkey.size()) == MK_OK,
              "golden_manifest.json HMAC verification failed");
        const std::string wrong_key = "wrong-hmac-key";
        CHECK(mk_verify_manifest_json_hmac(gm_raw.data(), gm_raw.size(),
                                           reinterpret_cast<const uint8_t*>(wrong_key.data()), wrong_key.size()) != MK_OK,
              "wrong HMAC key must fail closed");

        // Bound bundle end-to-end through mongrelkv_load_and_stage
        const Json& bb = *sec.get("bound_bundle");
        const fs::path tmp_key = fs::temp_directory_path() / "basalt_mk_bundle_hmac_key.txt";
        write_text(tmp_key, bb.get("hmac_key_utf8")->s + "\n");

        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(conf_dir.string());
        cfg.hmac_key_file = tmp_key.string();
        cfg.base_fingerprint_file = (conf_dir / bb.get("base_fingerprint_path")->s).string();

        MongrelKvRequest req;
        req.page_path = bb.get("page_path")->s;
        req.manifest_path = bb.get("manifest_path")->s;
        req.expected_sha256_hex = bb.get("expected_page_sha256")->s;
        req.expected_crc32 = (uint32_t) bb.get("expected_crc32")->u64();
        req.expected_system_prompt_sha256 = bb.get("expected_system_prompt_sha256")->s;
        req.expected_is_oscar_rv_folded = bb.get("expected_is_oscar_rv_folded")->b;
        StagedMongrelKv staged;
        std::string err;
        CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "bound bundle load failed: " + err);
        CHECK(staged.format == MK_FORMAT_MKKV, "bound bundle format MKKV");
        CHECK(staged.cache_salt.rfind("mongrelkv:", 0) == 0 && staged.cache_salt.size() == 74, "bound bundle cache salt");

        // Wrong system prompt SHA-256 fails closed
        MongrelKvRequest bad_sys = req;
        bad_sys.expected_system_prompt_sha256 = std::string(64, '0');
        CHECK(!mongrelkv_load_and_stage(cfg, bad_sys, staged, err), "wrong system_prompt_sha256 must fail closed");

        // Wrong runtime_oscar_rv_folded fails closed
        MongrelKvRequest bad_fold = req;
        bad_fold.expected_is_oscar_rv_folded = !bb.get("expected_is_oscar_rv_folded")->b;
        CHECK(!mongrelkv_load_and_stage(cfg, bad_fold, staged, err), "mismatched is_oscar_rv_folded must fail closed");

        std::error_code ec;
        fs::remove(tmp_key, ec);
    }
}

void test_security_adversarial(const fs::path& conf_dir) {
    const fs::path tmp = fs::temp_directory_path() / "basalt_mongrelkv_sec_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    const fs::path allowed = tmp / "allowed";
    const fs::path outside = tmp / "outside";
    fs::create_directories(allowed / "sub");
    fs::create_directories(outside);

    std::vector<uint8_t> valid_mkkv;
    CHECK(read_all_bytes(conf_dir / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv", valid_mkkv),
          "read mkkv_v2_mixed_l23q8_restq4.mkkv");
    const fs::path good_page = allowed / "good.mkkv";
    write_all_bytes(good_page, valid_mkkv.data(), valid_mkkv.size());
    const fs::path out_page = outside / "secret.mkkv";
    write_all_bytes(out_page, valid_mkkv.data(), valid_mkkv.size());

    // 1. Disabled by default (empty allowlist)
    {
        MongrelKvConfig cfg;
        MongrelKvRequest req;
        req.page_path = "good.mkkv";
        StagedMongrelKv staged;
        std::string err;
        CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "empty allowlist must fail closed");
    }

    // 2. Inline disabled by default; opt-in bounded works
    {
        MongrelKvConfig cfg;
        MongrelKvRequest req;
        req.inline_b64 = b64_encode(valid_mkkv);
        StagedMongrelKv staged;
        std::string err;
        CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "inline must fail closed when disabled");

        cfg.allow_inline = true;
        CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "opt-in inline failed: " + err);
        CHECK(staged.mkkv.n_tokens > 0, "inline staged tokens");
    }

    // 3. Traversal, absolute path, NUL byte, directory
    {
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        StagedMongrelKv staged;
        std::string err;
        for (const std::string& bad : {std::string("../outside/secret.mkkv"), out_page.string(),
                                       std::string("good.mkkv\0extra", 15), std::string("sub")}) {
            MongrelKvRequest req;
            req.page_path = bad;
            CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "adversarial path must fail closed");
        }
    }

    // 4. Leaf symlink and intermediate directory symlink
    {
        const fs::path leaf_sym = allowed / "leaf_sym.mkkv";
        const fs::path dir_sym = allowed / "dir_sym";
        fs::create_symlink(out_page, leaf_sym);
        fs::create_symlink(outside, dir_sym);
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        StagedMongrelKv staged;
        std::string err;
        MongrelKvRequest r1;
        r1.page_path = "leaf_sym.mkkv";
        CHECK(!mongrelkv_load_and_stage(cfg, r1, staged, err), "leaf symlink must fail closed");
        MongrelKvRequest r2;
        r2.page_path = "dir_sym/secret.mkkv";
        CHECK(!mongrelkv_load_and_stage(cfg, r2, staged, err), "intermediate dir symlink must fail closed");
    }

    // 5. Optional POSIX FIFO non-blocking test (when supplied via MONGRELKV_TEST_FIFO)
    if (const char* fifo_env = std::getenv("MONGRELKV_TEST_FIFO"); fifo_env != nullptr && fifo_env[0] != '\0') {
        fs::path fp(fifo_env);
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(fp.parent_path().string());
        MongrelKvRequest req;
        req.page_path = fp.filename().string();
        StagedMongrelKv staged;
        std::string err;
        CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "POSIX FIFO must fail closed non-blocking");
    }

    // 6. Manifest-less provenance bypass & strict boolean is_oscar_rv_folded & enable_thinking
    {
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        MongrelKvRequest req;
        req.page_path = "good.mkkv";
        req.expected_system_prompt_sha256 = std::string(64, 'a');
        StagedMongrelKv staged;
        std::string err;
        CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "manifest-less system_prompt_sha256 must fail closed");

        MongrelKvBaseFingerprint parsed_bfp;
        CHECK(!mongrelkv_parse_base_fingerprint_json(
                  "{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"" +
                      std::string(64, 'b') + "\",\"is_oscar_rv_folded\":\"false\"}",
                  parsed_bfp, err),
              "string is_oscar_rv_folded must fail closed");

        auto make_canon_mf = [](const std::string& extra_fields, const std::string& chash = "",
                                const std::string& csum = "") {
            std::string s =
                "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
                "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,"
                "\"valid_to_ts\":1900000000,\"content_hash\":\"" + chash + "\",\"source_byte_ranges\":[[0,1]],"
                "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
                "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
                "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5],"
                "\"shape\":[1,1,1],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
                "\"position_contract\":\"rope_delta\",\"payload_reference\":\"bigraw.mkkv\","
                "\"checksum\":\"" + csum + "\"";
            if (!extra_fields.empty()) s += "," + extra_fields;
            s += "}";
            return s;
        };

        MongrelKvManifest parsed_m;
        CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":true"), parsed_m, err),
              "enable_thinking=true must fail closed");
        CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":1"), parsed_m, err),
              "enable_thinking=1 must fail closed");
        CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":\"false\""), parsed_m, err),
              "enable_thinking=\"false\" must fail closed");
        CHECK(!mongrelkv_parse_manifest_json(
                  make_canon_mf("\"enable_thinking\":false,\"enable_thinking\":false"), parsed_m, err),
              "duplicate JSON keys must fail closed");
        CHECK(!mongrelkv_parse_manifest_json(
                  make_canon_mf("\"vo_basis_sha256\":\"" + std::string(64, 'c') + "\""), parsed_m, err),
              "unsigned top-level vo_basis_sha256 alias must fail closed");
        CHECK(mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":false"), parsed_m, err),
              "canonical enable_thinking=false should pass: " + err);
    }

    // 7. TOCTOU SHA-256 / CRC32 mismatch
    {
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        MongrelKvRequest req;
        req.page_path = "good.mkkv";
        req.expected_sha256_hex = std::string(64, '0');
        StagedMongrelKv staged;
        std::string err;
        CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "wrong expected_sha256 must fail closed");
        req.expected_sha256_hex.clear();
        req.expected_crc32 = 0xdeadbeefu;
        CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "wrong expected_crc32 must fail closed");
    }

    // 8. Prefix-cache salt formula & escaping (spec/SECURITY.md §5)
    {
        CHECK(mongrelkv_escape_standard_cache_salt("tenant-a") == "tenant-a", "ordinary salt unchanged");
        CHECK(mongrelkv_escape_standard_cache_salt("mongrelkv:deadbeef") == "standard:mongrelkv:deadbeef",
              "caller mongrelkv: prefix must be escaped");
        const std::string s1 = mongrelkv_compute_cache_salt("t1", 0, std::string(64, '1'), std::string(64, '2'),
                                                            {std::string(64, '3')});
        const std::string s2 = mongrelkv_compute_cache_salt("t2", 0, std::string(64, '1'), std::string(64, '2'),
                                                            {std::string(64, '3')});
        const std::string s3 = mongrelkv_compute_cache_salt("t1", 16, std::string(64, '1'), std::string(64, '2'),
                                                            {std::string(64, '3')});
        CHECK(s1.rfind("mongrelkv:", 0) == 0 && s1.size() == 74, "salt format");
        CHECK(s1 != s2 && s1 != s3, "salt domain separation across tenant and pos_offset");
    }

    // 9. > 4 MiB .raw sidecar must succeed under 256 MiB ceiling (not erroneously capped at 4 MiB manifest limit)
    {
        const fs::path big_page = allowed / "bigraw.mkkv";
        const fs::path big_raw = allowed / "bigraw.raw";
        const fs::path big_mf = allowed / "bigraw.manifest.json";
        write_all_bytes(big_page, valid_mkkv.data(), valid_mkkv.size());
        std::vector<uint8_t> raw5m(5u * 1024u * 1024u, 0x5Au);
        write_all_bytes(big_raw, raw5m.data(), raw5m.size());
        const std::string raw_sha = sha256_hex(raw5m.data(), raw5m.size());
        uint8_t comb_dig[32] = {};
        CHECK(mk_combined_page_checksum(raw5m.data(), raw5m.size(), valid_mkkv.data(), valid_mkkv.size(), comb_dig) ==
                  MK_OK,
              "combined checksum for 5 MiB .raw");
        const std::string comb_hex = to_hex_lower(comb_dig, 32);
        write_text(big_mf,
                   "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
                   "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,"
                   "\"valid_to_ts\":1900000000,\"content_hash\":\"" + raw_sha + "\",\"source_byte_ranges\":[[0,1]],"
                   "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
                   "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
                   "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5],"
                   "\"shape\":[1,1,1],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
                   "\"position_contract\":\"rope_delta\",\"payload_reference\":\"bigraw.mkkv\","
                   "\"checksum\":\"" + comb_hex + "\",\"enable_thinking\":false}");
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        MongrelKvRequest req;
        req.page_path = "bigraw.mkkv";
        req.manifest_path = "bigraw.manifest.json";
        StagedMongrelKv staged;
        std::string err;
        CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "5 MiB .raw sidecar must load: " + err);
    }

    // 10. Hybrid MHSP envelope <-> manifest cross-check via bpol.is_hybrid_page = 1
    {
        std::vector<uint8_t> mhsp_raw;
        CHECK(read_all_bytes(conf_dir / "positive/mhsp_v1.mhsp", mhsp_raw), "read mhsp_v1.mhsp");
        const fs::path h_page = allowed / "hyb.mhsp";
        const fs::path h_raw = allowed / "hyb.raw";
        const fs::path h_mf = allowed / "hyb.manifest.json";
        write_all_bytes(h_page, mhsp_raw.data(), mhsp_raw.size());
        const std::string raw_txt = "hybrid-test-raw";
        write_text(h_raw, raw_txt);
        const std::string raw_sha = sha256_hex(reinterpret_cast<const uint8_t*>(raw_txt.data()), raw_txt.size());
        uint8_t comb_dig[32] = {};
        CHECK(mk_combined_page_checksum(reinterpret_cast<const uint8_t*>(raw_txt.data()), raw_txt.size(),
                                        mhsp_raw.data(), mhsp_raw.size(), comb_dig) == MK_OK,
              "hybrid combined checksum");
        const std::string comb_hex = to_hex_lower(comb_dig, 32);
        const std::string mfp = "1112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f30";
        const std::string tfp = "22232425262728292a2b2c2d2e2f303132333435363738393a3b3c3d3e3f4041";
        const std::string afp = "333435363738393a3b3c3d3e3f404142434445464748494a4b4c4d4e4f505152";
        const std::string psha = "a63d1c7c4e13a50a775009d430fbd9b87ac07fc27f933dac9395da814ce64a5a";
        auto make_hyb_mf = [&](int n_pos, const std::string& fam, const std::string& model_fp, int origin) {
            return "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
                   "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,"
                   "\"valid_to_ts\":1900000000,\"content_hash\":\"" + raw_sha + "\",\"source_byte_ranges\":[[0,1]],"
                   "\"tokenizer_fingerprint\":\"" + tfp + "\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
                   "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"qwen4_hybrid_state\","
                   "\"model_fingerprint\":\"" + model_fp + "\",\"adapter_fingerprint\":\"" + afp + "\","
                   "\"layer_set\":[0,1],\"shape\":[1,1,1],\"dtype\":\"f16\",\"quantization\":\"fp32\","
                   "\"position_contract\":\"hybrid_prefix_v1\",\"payload_reference\":\"hyb.mhsp\","
                   "\"checksum\":\"" + comb_hex + "\",\"manifest_schema\":2,\"ordered_revisions\":[],"
                   "\"prefix_token_sha256\":\"" + psha + "\",\"n_pos\":" + std::to_string(n_pos) +
                   ",\"tmax\":64,\"enable_thinking\":false,\"separator\":\"\\n\",\"family\":\"" + fam +
                   "\",\"question_sha256\":null,\"rank0_chunk_id\":\"c0\",\"constituent_memory_ids\":[1],"
                   "\"captured_token_origin\":" + std::to_string(origin) + "}";
        };

        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(allowed.string());
        MongrelKvRequest req;
        req.page_path = "hyb.mhsp";
        req.manifest_path = "hyb.manifest.json";

        // Valid matching canonical hybrid manifest succeeds.
        write_text(h_mf, make_hyb_mf(4, "qwen4", mfp, 0));
        {
            StagedMongrelKv staged;
            std::string err;
            CHECK(mongrelkv_load_and_stage(cfg, req, staged, err),
                  "valid canonical hybrid MHSP manifest must load: " + err);
            CHECK(staged.format == MK_FORMAT_MHSP, "expected MHSP format");
        }
        // Mismatched n_pos fails closed.
        write_text(h_mf, make_hyb_mf(99, "qwen4", mfp, 0));
        {
            StagedMongrelKv staged;
            std::string err;
            CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err),
                  "hybrid manifest n_pos mismatch MUST fail closed");
        }
        // Mismatched family fails closed.
        write_text(h_mf, make_hyb_mf(4, "cascade", mfp, 0));
        {
            StagedMongrelKv staged;
            std::string err;
            CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err),
                  "hybrid manifest family mismatch MUST fail closed");
        }
        // Mismatched model_fingerprint fails closed.
        write_text(h_mf, make_hyb_mf(4, "qwen4", std::string(64, 'f'), 0));
        {
            StagedMongrelKv staged;
            std::string err;
            CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err),
                  "hybrid manifest model_fingerprint mismatch MUST fail closed");
        }
        // Non-zero captured_token_origin fails closed on hybrid page.
        write_text(h_mf, make_hyb_mf(4, "qwen4", mfp, 8));
        {
            StagedMongrelKv staged;
            std::string err;
            CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err),
                  "hybrid manifest non-zero captured_token_origin MUST fail closed");
        }
        // Prefix-token direct comparison (no redundant tok_hist re-hash): valid, short, and mismatched token fail closed.
        write_text(h_mf, make_hyb_mf(4, "qwen4", mfp, 0));
        {
            StagedMongrelKv staged;
            std::string err;
            CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "reload valid hybrid MHSP: " + err);
            const std::vector<int32_t> good_toks = staged.mhsp.tok_hist;
            CHECK(good_toks.size() == 4u, "expected 4 tok_hist tokens");

            MongrelKvRequest r_ok = req;
            r_ok.prefix_tokens = good_toks;
            r_ok.prefix_tokens.push_back(999);  // trailing continuation tokens allowed
            CHECK(mongrelkv_load_and_stage(cfg, r_ok, staged, err), "matching MHSP prefix_tokens must succeed: " + err);

            MongrelKvRequest r_short = req;
            r_short.prefix_tokens.assign(good_toks.begin(), good_toks.begin() + 2);
            CHECK(!mongrelkv_load_and_stage(cfg, r_short, staged, err), "short MHSP prefix_tokens must fail closed");

            MongrelKvRequest r_bad = req;
            r_bad.prefix_tokens = good_toks;
            r_bad.prefix_tokens[2] ^= 1;
            CHECK(!mongrelkv_load_and_stage(cfg, r_bad, staged, err), "mismatched MHSP prefix_tokens must fail closed");
        }
    }

    fs::remove_all(tmp, ec);
}

void test_hw_sha256_crc32_parallel_and_wire_staging(const fs::path& conf_dir) {
    // 1. Hardware-accelerated SHA-256 vs scalar SHA-256 vs mk_sha256 + NIST FIPS 180-4 golden vectors.
    {
        auto hex_of = [](const uint8_t d[32]) { return to_hex_lower(d, 32); };
        struct Golden {
            const char* msg;
            const char* hex;
        };
        const Golden vectors[] = {
            {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
            {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
            {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
             "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
            {"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
             "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"},
        };
        for (const Golden& v : vectors) {
            const size_t n = std::strlen(v.msg);
            uint8_t d_hw[32]{}, d_sc[32]{}, d_mk[32]{};
            mongrelkv_sha256(reinterpret_cast<const uint8_t*>(v.msg), n, d_hw);
            mongrelkv_sha256_scalar(reinterpret_cast<const uint8_t*>(v.msg), n, d_sc);
            mk_sha256(reinterpret_cast<const uint8_t*>(v.msg), n, d_mk);
            CHECK(hex_of(d_hw) == v.hex, std::string("HW SHA-256 NIST mismatch for len=") + std::to_string(n));
            CHECK(hex_of(d_sc) == v.hex, std::string("scalar SHA-256 NIST mismatch for len=") + std::to_string(n));
            CHECK(std::memcmp(d_hw, d_mk, 32) == 0, "HW SHA-256 vs mk_sha256 mismatch");
        }
        // 1,000,000 'a' NIST vector
        {
            std::vector<uint8_t> million(1000000u, static_cast<uint8_t>('a'));
            uint8_t d_hw[32]{}, d_sc[32]{};
            mongrelkv_sha256(million.data(), million.size(), d_hw);
            mongrelkv_sha256_scalar(million.data(), million.size(), d_sc);
            const std::string exp = "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0";
            CHECK(hex_of(d_hw) == exp, "HW SHA-256 1M 'a' NIST mismatch");
            CHECK(hex_of(d_sc) == exp, "scalar SHA-256 1M 'a' NIST mismatch");
        }
        // Boundary lengths (0..262144) + irregular streaming updates
        const size_t lens[] = {0u, 1u, 2u, 3u, 7u, 15u, 31u, 55u, 56u, 57u, 63u, 64u, 65u, 127u, 128u, 129u,
                               255u, 513u, 4097u, 65537u, 262144u};
        for (size_t n : lens) {
            std::vector<uint8_t> buf(n);
            for (size_t i = 0u; i < n; ++i) buf[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
            uint8_t d_hw[32]{}, d_sc[32]{}, d_mk[32]{}, d_stream[32]{};
            mongrelkv_sha256(buf.data(), n, d_hw);
            mongrelkv_sha256_scalar(buf.data(), n, d_sc);
            mk_sha256(buf.data(), n, d_mk);
            CHECK(std::memcmp(d_hw, d_sc, 32) == 0, "SHA-256 HW vs scalar len=" + std::to_string(n));
            CHECK(std::memcmp(d_hw, d_mk, 32) == 0, "SHA-256 HW vs mk len=" + std::to_string(n));

            MongrelKvSha256Ctx ctx;
            mongrelkv_sha256_init(ctx);
            const size_t steps[] = {1u, 3u, 7u, 19u, 64u, 137u, 509u};
            size_t off = 0u, si = 0u;
            while (off < n) {
                const size_t take = std::min(steps[si % 7u], n - off);
                mongrelkv_sha256_update(ctx, buf.data() + off, take);
                off += take;
                ++si;
            }
            mongrelkv_sha256_final(ctx, d_stream);
            CHECK(std::memcmp(d_stream, d_hw, 32) == 0, "streaming SHA-256 mismatch len=" + std::to_string(n));
        }
    }

    // 2. Slicing-by-8 CRC32 vs mk_crc32 parity across all alignments, tails, and streaming updates
    {
        const uint8_t check_vec[] = "123456789";
        CHECK(mongrelkv_crc32(check_vec, 9u) == 0xCBF43926u, "CRC32 IEEE standard check vector");
        CHECK(mongrelkv_crc32(nullptr, 0u) == 0u, "CRC32 empty vector");
        for (size_t n = 0u; n <= 257u; ++n) {
            std::vector<uint8_t> buf(n);
            for (size_t i = 0u; i < n; ++i) buf[i] = static_cast<uint8_t>((i * 73u + 11u) & 0xFFu);
            const uint32_t fast_c = mongrelkv_crc32(buf.data(), n);
            const uint32_t ref_c = mk_crc32(buf.data(), n);
            CHECK(fast_c == ref_c, "CRC32 mismatch at len=" + std::to_string(n));
            // Also test unaligned start pointer (+1..+7)
            if (n >= 16u) {
                const size_t off = (n % 7u) + 1u;
                CHECK(mongrelkv_crc32(buf.data() + off, n - off) == mk_crc32(buf.data() + off, n - off),
                      "unaligned CRC32 mismatch");
            }
        }
        std::vector<uint8_t> big(262147u);
        for (size_t i = 0u; i < big.size(); ++i) big[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
        uint32_t stream_c = 0u;
        for (size_t off = 0u; off < big.size(); ) {
            const size_t take = std::min<size_t>(4099u, big.size() - off);
            stream_c = mongrelkv_crc32_update(stream_c, big.data() + off, take);
            off += take;
        }
        CHECK(stream_c == mongrelkv_crc32(big.data(), big.size()), "streaming CRC32 mismatch");
        CHECK(stream_c == mk_crc32(big.data(), big.size()), "streaming CRC32 vs mk_crc32 mismatch");
    }

    // 3. Exception-safe JoinAll mongrelkv_parallel_for tests (inline, multi-thread, error capture, exception capture, nested)
    {
        std::string perr;
        CHECK(mongrelkv_parallel_for(0u, 0u, [](size_t, std::string&) { return false; }, perr),
              "parallel_for count=0 must succeed");
        int single_val = 0;
        CHECK(mongrelkv_parallel_for(1u, 8u, [&](size_t idx, std::string&) { single_val = (int) idx + 42; return true; }, perr),
              "parallel_for count=1 inline fast path");
        CHECK(single_val == 42, "parallel_for count=1 ran inline");

        std::vector<int> slots(128u, 0);
        CHECK(mongrelkv_parallel_for(
                  slots.size(), 8u,
                  [&](size_t idx, std::string& lerr) {
                      // Nested parallel_for inside a worker must execute inline without deadlocking or oversubscribing.
                      return mongrelkv_parallel_for(
                          4u, 4u,
                          [&](size_t j, std::string&) {
                              slots[idx] += static_cast<int>(j + 1u);
                              return true;
                          },
                          lerr);
                  },
                  perr),
              "nested parallel_for failed: " + perr);
        for (int v : slots) CHECK(v == 10, "parallel_for nested sum mismatch");

        perr.clear();
        CHECK(!mongrelkv_parallel_for(
                  64u, 8u,
                  [](size_t idx, std::string& lerr) {
                      if (idx == 17u || idx == 33u) {
                          lerr = "boom_worker_error";
                          return false;
                      }
                      return true;
                  },
                  perr),
              "parallel_for error must fail");
        CHECK(perr == "boom_worker_error", "parallel_for must capture error message");

        perr.clear();
        CHECK(!mongrelkv_parallel_for(
                  64u, 8u,
                  [](size_t idx, std::string&) -> bool {
                      if (idx == 11u) throw std::runtime_error("thrown_from_worker");
                      return true;
                  },
                  perr),
              "parallel_for worker exception must be caught cleanly (never std::terminate)");
        CHECK(perr.find("thrown_from_worker") != std::string::npos, "parallel_for must capture exception text");
    }

    // 4. Wire-backed StagedMkkvPage zero eager FP32 decode + lazy materialization parity
    if (!conf_dir.empty()) {
        MongrelKvConfig cfg;
        cfg.allowed_dirs.push_back(conf_dir.string());
        MongrelKvRequest req;
        req.page_path = "positive/mkkv_v2_mixed_l23q8_restq4.mkkv";
        StagedMongrelKv staged;
        std::string err;
        CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "stage wire-backed MKKV v2: " + err);
        CHECK(!staged.mkkv.raw_wire.empty(), "wire-backed MKKV should preserve raw_wire");
        for (const StagedMkkvLayer& lv : staged.mkkv.layers) {
            CHECK(lv.has_wire(), "layer must carry wire byte spans");
            CHECK(lv.k_f32.empty() && lv.v_f32.empty(), "mongrelkv_load_and_stage must not eagerly allocate FP32 MKKV");
        }
        // Verify lazy materialization matches canonical mk_mkkv_dequantize_layer bit-exact
        StagedMkkvPage mat = staged.mkkv;
        CHECK(mongrelkv_materialize_mkkv_f32(mat, err), "materialize MKKV FP32: " + err);
        mk_mkkv_page_t cpage{};
        CHECK(mk_mkkv_parse(staged.mkkv.raw_wire.data(), staged.mkkv.raw_wire.size(), 0, &cpage) == MK_OK,
              "parse wire copy");
        for (size_t i = 0u; i < cpage.n_layers; ++i) {
            const size_t n = (size_t) cpage.n_tokens * cpage.n_kv_heads * cpage.layers[i].head_dim;
            std::vector<float> rk(n), rv(n);
            CHECK(mk_mkkv_dequantize_layer(&cpage, i, rk.data(), rv.data(), n) == MK_OK, "ref dequant");
            CHECK(mat.layers[i].k_f32 == rk && mat.layers[i].v_f32 == rv, "materialized FP32 must be bit-exact");
        }
        mk_mkkv_page_free(&cpage);
    }
}

void test_scope_8_generic_global_30l_60l_e2b() {
    auto test_variant = [](const char* label, uint16_t n_kv_heads, const std::vector<uint16_t>& lids, bool v2) {
        StagedMkkvPage src;
        src.version = v2 ? 2u : 1u;
        src.scope = static_cast<mk_mkkv_scope_t>(8);
        src.n_kv_heads = n_kv_heads;
        src.n_tokens = 2u;
        for (size_t i = 0; i < lids.size(); ++i) {
            StagedMkkvLayer lv;
            lv.layer_id = lids[i];
            lv.head_dim = 512u;
            lv.is_global = true;
            lv.quant = (i + 1u == lids.size()) ? MK_MKKV_QUANT_INT8_G32 : MK_MKKV_QUANT_INT4_G32;
            const size_t n = static_cast<size_t>(src.n_tokens) * n_kv_heads * 512u;
            lv.k_f32.assign(n, 0.25f);
            lv.v_f32.assign(n, -0.5f);
            src.layers.push_back(std::move(lv));
        }
        std::vector<uint8_t> wire;
        std::string err;
        // strict_bolt_geometry=true MUST fail closed on scope_id=8
        CHECK(!mongrelkv_encode_mkkv_page(src, v2, MK_MKKV_QUANT_BF16, /*strict_bolt_geometry=*/true, wire, err),
              std::string(label) + ": strict_bolt_geometry must reject scope_id=8");
        CHECK(mongrelkv_encode_mkkv_page(src, v2, MK_MKKV_QUANT_BF16, /*strict_bolt_geometry=*/false, wire, err),
              std::string(label) + ": encode scope_id=8 failed: " + err);

        MongrelKvConfig cfg;
        cfg.allow_inline = true;
        MongrelKvRequest req;
        req.tenant_id = "t-g4";
        req.pos_offset = 16;  // generic_global has no local layers; non-zero pos_offset allowed
        req.inline_b64 = b64_encode(wire);
        StagedMongrelKv staged;
        CHECK(mongrelkv_load_and_stage(cfg, req, staged, err),
              std::string(label) + ": stage scope_id=8 failed: " + err);
        CHECK(staged.format == MK_FORMAT_MKKV && staged.mkkv.layers.size() == lids.size() &&
              staged.mkkv.n_kv_heads == n_kv_heads && !staged.mkkv.has_local_swa_layers &&
              staged.mkkv.is_sparse_global_only,
              std::string(label) + ": staged scope_id=8 metadata mismatch");
        CHECK(mongrelkv_materialize_mkkv_f32(staged.mkkv, err),
              std::string(label) + ": materialize failed: " + err);
        CHECK(mongrelkv_rebase_mkkv_rope(staged.mkkv, 16, MK_ROPE_PROPORTIONAL, 128u, 1000000.0, 1.0, false, 0.0, err),
              std::string(label) + ": RoPE rebase failed: " + err);

        // Negative: non-ascending layer_ids MUST fail closed
        if (lids.size() >= 2u) {
            std::vector<uint8_t> bad = wire;
            bad[20u] = static_cast<uint8_t>(lids[1] & 0xFFu);
            bad[21u] = static_cast<uint8_t>((lids[1] >> 8u) & 0xFFu);
            req.inline_b64 = b64_encode(bad);
            StagedMongrelKv bad_staged;
            CHECK(!mongrelkv_load_and_stage(cfg, req, bad_staged, err),
                  std::string(label) + ": non-ascending scope_id=8 must fail");
        }
        // Negative: v1 with is_global=0 MUST fail closed
        if (!v2) {
            std::vector<uint8_t> bad = wire;
            bad[20u + 4u] = 0u;
            req.inline_b64 = b64_encode(bad);
            StagedMongrelKv bad_staged;
            CHECK(!mongrelkv_load_and_stage(cfg, req, bad_staged, err),
                  std::string(label) + ": v1 is_global=0 in scope_id=8 must fail");
        }
    };

    test_variant("gemma4-30L-v2", 2u, {5, 11, 17, 23, 29}, true);
    test_variant("gemma4-60L-v1", 4u, {5, 11, 17, 23, 29, 35, 41, 47, 53, 59}, false);
    test_variant("gemma4-E2B-v2", 1u, {4, 9, 14}, true);
}

}  // namespace

int run_mongrelkv_layouts_and_cache_isolation_tests();

int main() {
    g_failures += run_mongrelkv_layouts_and_cache_isolation_tests();
    test_scope_8_generic_global_30l_60l_e2b();
    const fs::path conf = find_conformance_dir();
    test_hw_sha256_crc32_parallel_and_wire_staging(conf);
    if (!conf.empty()) {
        std::printf("mongrelkv_test: running conformance + security suite against %s\n", conf.string().c_str());
        test_official_conformance(conf);
        test_security_adversarial(conf);
    } else {
        std::printf("mongrelkv_test: MONGRELKV_CONFORMANCE_DIR not found; skipping fixture tests\n");
    }
    if (g_failures > 0) {
        std::fprintf(stderr, "mongrelkv_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("mongrelkv_test: ALL PASSED\n");
    return 0;
}
