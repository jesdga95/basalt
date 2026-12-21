// src/models/mistral5/engram_graft_test.cpp - host-only tests for Mistral 5 sidecar Engram graft: Q8_0 quant/dequant,
// 24-head 4-gram rolling hash, SplitMix64 shuffled control, manifest parsing, and GGUF/JSON donor tokenizer loading.
#include "models/mistral5/engram_graft.hpp"

#include "basalt/kernels/f16_bits.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace basalt::models::mistral5;

namespace {

int g_fail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fail;
    }
}

void write_u32(std::vector<uint8_t>& b, uint32_t v) {
    const size_t o = b.size();
    b.resize(o + 4);
    std::memcpy(b.data() + o, &v, 4);
}
void write_u64(std::vector<uint8_t>& b, uint64_t v) {
    const size_t o = b.size();
    b.resize(o + 8);
    std::memcpy(b.data() + o, &v, 8);
}
void write_str(std::vector<uint8_t>& b, const std::string& s) {
    write_u64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

// Writes a minimal valid GGUF v3 file with tokenizer.ggml.{tokens,merges,token_type} covering all 256 byte tokens + a merge.
bool write_synthetic_vocab_gguf(const fs::path& path) {
    // Standard GPT-2 byte alphabet encoding for 256 single-byte tokens + "ab" merged token + "<|eos|>" control token.
    std::vector<std::string> tokens;
    std::vector<int32_t> types;
    auto cp_utf8 = [](uint32_t cp) -> std::string {
        std::string s;
        if (cp < 0x80) s.push_back((char) cp);
        else if (cp < 0x800) {
            s.push_back((char) (0xC0 | (cp >> 6)));
            s.push_back((char) (0x80 | (cp & 0x3F)));
        }
        return s;
    };
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        tokens.push_back(cp_utf8((uint32_t) (direct ? b : extra++)));
        types.push_back(1);
    }
    tokens.push_back("ab");
    types.push_back(1);
    tokens.push_back("<|eos|>");
    types.push_back(3);

    std::vector<std::string> merges = {"a b"};

    std::vector<uint8_t> buf;
    write_u32(buf, 0x46554747u);   // "GGUF"
    write_u32(buf, 3u);            // version 3
    write_u64(buf, 0ull);          // n_tensors
    write_u64(buf, 4ull);          // n_kv (1 dummy + 3 tokenizer arrays)

    // Dummy string key before tokenizer keys to test skipping.
    write_str(buf, "general.architecture");
    write_u32(buf, 8u);
    write_str(buf, "donor");

    // tokenizer.ggml.tokens
    write_str(buf, "tokenizer.ggml.tokens");
    write_u32(buf, 9u);
    write_u32(buf, 8u);
    write_u64(buf, tokens.size());
    for (const std::string& t : tokens) write_str(buf, t);

    // tokenizer.ggml.merges
    write_str(buf, "tokenizer.ggml.merges");
    write_u32(buf, 9u);
    write_u32(buf, 8u);
    write_u64(buf, merges.size());
    for (const std::string& m : merges) write_str(buf, m);

    // tokenizer.ggml.token_type
    write_str(buf, "tokenizer.ggml.token_type");
    write_u32(buf, 9u);
    write_u32(buf, 5u);
    write_u64(buf, types.size());
    for (int32_t ty : types) write_u32(buf, (uint32_t) ty);

    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize) buf.size());
    return (bool) f;
}

void test_q8_roundtrip() {
    std::vector<uint16_t> f16(256);
    for (int i = 0; i < 256; ++i) {
        const float v = (i < 32) ? 0.f : std::sin((float) i * 0.17f) * 1.5f;
        f16[(size_t) i] = basalt::kernels::f16_from_f32(v);
    }
    std::vector<uint8_t> q8((256 / 32) * 34);
    quantize_f16_to_q8_0(f16.data(), q8.data(), 256);
    std::vector<float> out(256, -99.f);
    check(dequant_engram_row(8, 256, q8.data(), out.data()), "dequant_engram_row Q8_0");
    float max_err = 0.f;
    for (int i = 0; i < 256; ++i) {
        const float ref = basalt::kernels::f32_from_f16(f16[(size_t) i]);
        if (i < 32) check(out[(size_t) i] == 0.f, "zero Q8_0 block exact zero");
        max_err = std::max(max_err, std::fabs(out[(size_t) i] - ref));
    }
    check(max_err < 0.02f, "Q8_0 quant/dequant max_err < 0.02");
}

void test_hash_and_shuffle() {
    EngramGraftMeta m;
    m.n_slots = 2;
    m.ple_layers[0] = 1;
    m.ple_layers[1] = 14;
    m.n_gram = 4;
    m.heads_per_ngram = 8;
    m.head_dim = 256;
    m.pad_mapped_id = 2;
    m.mult = {76632096046245ull, 4839876093313ull, 35959672319349ull, 73987337458391ull,
              67716810739261ull, 51510806800915ull, 30921347202721ull, 82619226485591ull};
    const int nc = m.n_cols();
    m.offsets.resize((size_t) (2 * nc));
    m.primes.resize((size_t) (2 * nc));
    uint32_t off = 0;
    for (int i = 0; i < 2 * nc; ++i) {
        m.offsets[(size_t) i] = off;
        m.primes[(size_t) i] = 10007u + (uint32_t) (i * 2);
        off += m.primes[(size_t) i];
    }
    m.token_map.resize(128);
    for (int i = 0; i < 128; ++i) m.token_map[(size_t) i] = i;
    m.token_map[5] = -1;   // dead token

    const int32_t seq1[4] = {10, 20, 30, 40};
    int32_t r_true[24], r_shuf[24], r_shuf2[24];
    engram_hash_donor_ids(m, 0, seq1, 4, EngramGraftMode::TrueHash, 20260405ull, r_true);
    engram_hash_donor_ids(m, 0, seq1, 4, EngramGraftMode::ShuffledHash, 20260405ull, r_shuf);
    engram_hash_donor_ids(m, 0, seq1, 4, EngramGraftMode::ShuffledHash, 20260405ull, r_shuf2);

    int diff_cnt = 0;
    for (int c = 0; c < nc; ++c) {
        const uint32_t lo = m.offsets[(size_t) c], hi = lo + m.primes[(size_t) c];
        check((uint32_t) r_true[c] >= lo && (uint32_t) r_true[c] < hi, "true hash in bucket");
        check((uint32_t) r_shuf[c] >= lo && (uint32_t) r_shuf[c] < hi, "shuffled hash in bucket");
        check(r_shuf[c] == r_shuf2[c], "shuffled hash deterministic");
        if (r_shuf[c] != r_true[c]) ++diff_cnt;
    }
    check(diff_cnt >= 22, "shuffled hash differs from true hash");

    // Verify manual rolling XOR matches first 2-gram head (o=1, h=0).
    const uint64_t expected_roll = (uint64_t) 40 * m.mult[0] ^ (uint64_t) 30 * m.mult[1];
    check(r_true[0] == (int32_t) (expected_roll % m.primes[0] + m.offsets[0]), "manual 2-gram rolling hash match");

    // Verify dead token at shift 2 blocks shift 3 too (both become pad=2).
    const int32_t seq_dead_a[4] = {99, 5, 30, 40};
    const int32_t seq_dead_b[4] = {12, 5, 30, 40};
    int32_t ra[24], rb[24];
    engram_hash_donor_ids(m, 0, seq_dead_a, 4, EngramGraftMode::TrueHash, 0, ra);
    engram_hash_donor_ids(m, 0, seq_dead_b, 4, EngramGraftMode::TrueHash, 0, rb);
    check(std::memcmp(ra, rb, sizeof(ra)) == 0, "dead token blocks all longer shifts");
}

void test_gguf_donor_vocab_and_manifest() {
    const fs::path tmp = fs::temp_directory_path() / "basalt_engram_graft_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    const fs::path gguf = tmp / "donor.gguf";
    check(write_synthetic_vocab_gguf(gguf), "write synthetic donor GGUF");

    basalt::program::Tokenizer tok;
    std::string err;
    check(load_donor_tokenizer(gguf.string(), tok, err), "load_donor_tokenizer from GGUF");
    if (!err.empty()) std::printf("  err: %s\n", err.c_str());
    check(tok.vocab_size() == 258, "donor vocab size == 258");
    std::vector<int32_t> ids;
    check(tok.encode("abc", false, {}, {}, ids, err), "donor tokenizer encode('abc')");
    check(ids.size() == 2 && ids[0] == 256 && ids[1] == (int32_t) 'c', "BPE merge 'a'+'b' -> 256, then 'c'");

    // Write minimal manifest + meta + token_map and verify parsing + VRAM estimate.
    const fs::path meta_p = tmp / "ds41_engram_meta.json";
    {
        std::ofstream f(meta_p);
        f << R"({"engram_ne0":256,"engram_ne1":1024,"engram_ggml_type":8,"engram_row_bytes":272,"engram_data_offset":0,)"
          << R"("ple_layers":[1,14],"ngram_size":4,"heads_per_ngram":8,"engram_pad_mapped_id":2,)"
          << R"("layer_multipliers_u64":[3,5,7,11,13,17,19,23],)"
          << R"("head_offsets":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,)"
          << R"(24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47],)"
          << R"("head_vocab_sizes":[17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,)"
          << R"(17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17,17]})";
    }
    const fs::path tmap_p = tmp / "ds41_token_map.bin";
    {
        std::vector<int32_t> tm(258);
        for (int i = 0; i < 258; ++i) tm[(size_t) i] = i;
        std::ofstream f(tmap_p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(tm.data()), (std::streamsize) (tm.size() * 4));
    }
    {
        std::ofstream f(tmp / "engram.bin", std::ios::binary);
        std::vector<uint8_t> zeros(1024 * 272, 0);
        f.write(reinterpret_cast<const char*>(zeros.data()), (std::streamsize) zeros.size());
    }
    {
        std::ofstream f(tmp / "slot0_kv.bin", std::ios::binary);
        f.put(0);
    }
    {
        std::ofstream f(tmp / "slot0_gate.bin", std::ios::binary);
        f.put(0);
    }
    const fs::path man_p = tmp / "engram_graft.json";
    {
        std::ofstream f(man_p);
        f << R"({"engram_file":"engram.bin","donor_vocab":"donor.gguf","meta_json":"ds41_engram_meta.json",)"
          << R"("token_map":"ds41_token_map.bin","kv_bin":"slot0_kv.bin","gate_bin":"slot0_gate.bin",)"
          << R"("alpha":[0.80,0.0],"tau":[0.05,0.0],"stream_mask":[0.0,0.0,1.0],"mode":"shuffled","io":"ram"})";
    }

    EngramGraftSpec spec;
    check(parse_engram_graft_spec(man_p.string(), spec, err), "parse manifest JSON");
    check(spec.mode == EngramGraftMode::ShuffledHash, "manifest mode=shuffled");
    check(spec.ram_table, "manifest io=ram");
    check(std::fabs(spec.alpha[0] - 0.80f) < 1e-6f && spec.alpha[1] == 0.f, "manifest alpha");
    check(std::fabs(spec.tau[0] - 0.05f) < 1e-6f, "manifest tau");
    check(spec.stream_mask[0] == 0.f && spec.stream_mask[1] == 0.f && spec.stream_mask[2] == 1.f, "manifest smask");

    uint64_t dev_b = 0, host_b = 0;
    check(estimate_engram_graft_vram(man_p.string(), 3072, dev_b, host_b, err), "estimate_engram_graft_vram");
    check(dev_b > (150ull << 20) && dev_b < (220ull << 20), "estimated VRAM in expected ~175 MiB range");

    // Verify int64 token_map loading when token_map_size is declared in meta_json
    const fs::path meta64_p = tmp / "meta64.json";
    {
        std::ofstream f(meta64_p);
        f << R"({"engram_ne0":256,"engram_ne1":1024,"engram_ggml_type":8,"engram_row_bytes":272,"engram_data_offset":0,)"
          << R"("engram_pad_mapped_id":2,"ple_layers":[1],"ngram_size":4,"heads_per_ngram":8,"token_map_size":258,)"
          << R"("layer_multipliers_u64":[11,13,17,19],"head_offsets":[0,40,80,120,160,200,240,280,320,360,400,440,480,520,560,600,640,680,720,760,800,840,880,920],)"
          << R"("head_vocab_sizes":[37,37,37,37,37,37,37,37,37,37,37,37,37,37,37,37,37,37,37,37,37,37,37,37]})";
    }
    const fs::path tmap64_p = tmp / "tmap64.bin";
    {
        std::vector<int64_t> tm64(258);
        for (int i = 0; i < 258; ++i) tm64[(size_t) i] = i * 3 + 1;
        std::ofstream f(tmap64_p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(tm64.data()), (std::streamsize) (tm64.size() * 8));
    }
    EngramGraftMeta meta64;
    check(load_engram_graft_meta(meta64_p.string(), tmap64_p.string(), meta64, err), "load int64 token_map");
    check(meta64.token_map.size() == 258 && meta64.token_map[0] == 1 && meta64.token_map[257] == 772,
          "int64 token_map values");

    fs::remove_all(tmp, ec);
}

}  // namespace

int main() {
    test_q8_roundtrip();
    test_hash_and_shuffle();
    test_gguf_donor_vocab_and_manifest();
    if (g_fail == 0) {
        std::printf("mistral5_engram_graft_test: ALL PASS\n");
        return 0;
    }
    std::printf("mistral5_engram_graft_test: %d FAILED\n", g_fail);
    return 1;
}
