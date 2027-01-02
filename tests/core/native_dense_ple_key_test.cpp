// tests/core/native_dense_ple_key_test.cpp - a dense index whose PLE key row is BF16 loads with that row in the arena,
// and NativeDense does not upload the source tensor's key over it.
//
//   1. BF16 key row + IQ3_XXS source key: served_names lists the key, keep_unquantized_ple_key takes it out of the
//      skip set, the arena holds the BF16 bytes, and NativeDense::load attaches no native key.  The other matrix
//      still gets its native upload.
//   2. A quantized key row (a shape-only row) + a Q8_0 source key: the key stays skipped and is served natively.
//   3. index_code_bits on a missing row and a missing index.
//   4. An F16 (type 1) attn_k projection: unquantized in the canonical table, served natively from the GGUF blocks.
// Synthetic files at small dimensions; needs a CUDA device for the arena (exits 77 without one).
#include "basalt/models/builtin.hpp"
#include "gguf_fixture.hpp"

#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/platform/clock.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using basalt::core::NativeDense;
using basalt::core::WeightTable;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-84s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("basalt-ple-key-test-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

const char* KEY = "blk.1.ple_key.weight";
const char* QKV = "blk.0.attn_qkv.weight";
const char* ATTN_K = "blk.11.attn_k.weight";   // an F16 (type 1) attention projection
constexpr uint64_t NE0 = 256, NE1 = 4;

std::vector<fixture::Kv> arch_keys() {
    return {fixture::str("general.architecture", "qwen4exp"), fixture::u32("qwen4exp.block_count", 48),
            fixture::u32("qwen4exp.embedding_length", 2560), fixture::u32("qwen4exp.expert_count", 512),
            fixture::u32("qwen4exp.expert_used_count", 10), fixture::u32("qwen4exp.attention.head_count", 24),
            fixture::u32("qwen4exp.attention.head_count_kv", 2)};
}

// A shape-only quantized row (what the converter writes for a tensor the source tensors serve) and, with `bf16_key`,
// the key as a raw BF16 row (index kind 4) in dense.bin.
void write_pack(const fs::path& dir, bool raw16_row, const char* row_name = KEY, int row_kind = 4) {
    fs::create_directories(dir);
    const uint64_t key_bytes = NE0 * NE1 * 2;
    std::string idx = "# align 256 pool " + std::to_string(raw16_row ? 2048 + 256 : 256) + " tensors 2\n";
    idx += std::string(QKV) + " 0 0 0 0 0 0 256 4 8 0 32 0 0 0 0 0 0 0\n";
    if (raw16_row)
        idx += std::string(row_name) + " 0 " + std::to_string(row_kind) + " 0 " + std::to_string(key_bytes) +
               " 256 " + std::to_string(key_bytes) + " 256 4 0 0 1 0 0 0 0 0 0 0\n";
    else
        idx += std::string(row_name) + " 0 0 0 0 256 0 256 4 8 0 32 0 0 0 0 0 0 0\n";
    std::ofstream(dir / "index.txt", std::ios::binary) << idx;
    std::vector<char> bytes(raw16_row ? key_bytes : 16);
    for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = (char) fixture::pattern(9, i);
    std::ofstream(dir / "dense.bin", std::ios::binary).write(bytes.data(), (std::streamsize) bytes.size());
}

struct Loaded {
    bool ok = false;
    std::string err;
    std::set<std::string> skip;
    WeightTable wt;
    NativeDense dense;
    void* arena = nullptr;
    ~Loaded() { if (arena) cudaFree(arena); }
};

basalt::core::PackFiles pack_of(const fs::path& dir) {
    basalt::core::PackFiles p;
    p.index = basalt::core::FileRange((dir / "index.txt").string());
    p.files[0] = basalt::core::FileRange((dir / "dense.bin").string());
    return p;
}

// the generate driver's order (src/program/generate): served_names, keep_unquantized_ple_key, pool_bytes, load, NativeDense::load.
void load(const fs::path& pack, const std::string& shard, Loaded& l,
          NativeDense::LoadRole role = NativeDense::LoadRole::Required) {
    const std::vector<std::string> shards{shard};
    if (!NativeDense::served_names(shards, true, l.skip, l.err)) return;
    if (!NativeDense::keep_unquantized_ple_key(pack_of(pack), l.skip, l.err)) return;
    uint64_t pool = 0;
    if (!WeightTable::pool_bytes(pack_of(pack), pool, l.err, &l.skip)) return;
    if (cudaMalloc(&l.arena, pool ? pool : 256) != cudaSuccess) { l.err = "cudaMalloc"; return; }
    if (!l.wt.load(pack_of(pack), l.arena, pool ? pool : 256, l.err, &l.skip)) return;
    l.ok = l.dense.load(shards, l.wt, l.err, true, 0, -1, nullptr, 0, nullptr, role);
}
}  // namespace

int main() {
    basalt::models::register_builtin_models();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("native_dense_ple_key_test: no CUDA device, skipped\n");
        return 77;
    }
    TempDir tmp;

    std::printf("1. BF16 key row , IQ3_XXS source key\n");
    {
        const fs::path pack = tmp.path / "orca";
        write_pack(pack, true);
        const std::string shard = (tmp.path / "orca.gguf").string();
        fixture::write(shard, arch_keys(), {{QKV, {NE0, NE1}, 8, 1}, {KEY, {NE0, NE1}, 18, 2}});
        int bits = 99;
        std::string err;
        check(WeightTable::index_code_bits(pack_of(pack), KEY, bits, err) && bits == 0, "index_code_bits: key row is 0");
        check(WeightTable::index_code_bits(pack_of(pack), QKV, bits, err) && bits == 8, "index_code_bits: qkv row is 8");
        Loaded l;
        load(pack, shard, l);
        check(l.ok, "the dense index loads " + l.err);
        check(!l.skip.count(KEY) && l.skip.count(QKV), "the key is not skipped, qkv is");
        const auto* k = l.wt.find(KEY);
        check(k && k->resident && k->data && !k->quantized(), "the key is resident and BF16");
        check(k && !k->native_data, "no native key attached");
        if (k && k->data) {
            std::vector<unsigned char> back(NE0 * NE1 * 2);
            cudaMemcpy(back.data(), k->data, back.size(), cudaMemcpyDeviceToHost);
            bool same = true;
            for (size_t i = 0; i < back.size(); ++i) same = same && back[i] == fixture::pattern(9, i);
            check(same, "the arena holds the BF16 bytes");
        }
        const auto* q = l.wt.find(QKV);
        check(q && q->native_data && q->native_type == 8, "qkv still served natively (Q8_0)");
        check(l.dense.tensor_count() == 1, "one native matrix");
    }

    std::printf("2. quantized key row, Q8_0 source key: unchanged\n");
    {
        const fs::path pack = tmp.path / "q8";
        write_pack(pack, false);
        const std::string shard = (tmp.path / "q8.gguf").string();
        fixture::write(shard, arch_keys(), {{QKV, {NE0, NE1}, 8, 1}, {KEY, {NE0, NE1}, 8, 2}});
        Loaded l;
        load(pack, shard, l);
        check(l.ok, "the dense index loads " + l.err);
        check(l.skip.count(KEY) == 1, "the key stays skipped");
        const auto* k = l.wt.find(KEY);
        check(k && !k->resident && k->native_data && k->native_type == 8, "the key is served natively");
        check(l.dense.tensor_count() == 2, "two native matrices");
    }

    std::printf("2b. BF16 attention projection (type 30) served natively alongside Q8_0\n");
    {
        const char* ATTN_K = "blk.11.attn_k.weight";
        const fs::path pack = tmp.path / "bf16_attn";
        fs::create_directories(pack);
        const uint64_t bf16_bytes = NE0 * NE1 * 2;
        std::string idx = "# align 256 pool " + std::to_string(bf16_bytes + 256) + " tensors 2\n";
        idx += std::string(QKV) + " 0 0 0 0 0 0 256 4 8 0 32 0 0 0 0 0 0 0\n";
        idx += std::string(ATTN_K) + " 0 4 0 " + std::to_string(bf16_bytes) + " 256 " + std::to_string(bf16_bytes) +
               " 256 4 0 0 1 0 0 0 0 0 0 0\n";
        std::ofstream(pack / "index.txt", std::ios::binary) << idx;
        std::vector<char> dummy(bf16_bytes, 0);
        std::ofstream(pack / "dense.bin", std::ios::binary).write(dummy.data(), (std::streamsize) dummy.size());

        const std::string shard = (tmp.path / "bf16_attn.gguf").string();
        fixture::write(shard, arch_keys(), {{QKV, {NE0, NE1}, 8, 1}, {ATTN_K, {NE0, NE1}, 30, 5}});
        Loaded l;
        load(pack, shard, l);
        check(l.ok, "BF16 attention projection loads natively " + l.err);
        check(l.skip.count(ATTN_K) == 1, "BF16 attention projection is skipped from arena");
        const auto* ak = l.wt.find(ATTN_K);
        check(ak && !ak->resident && ak->native_data && ak->native_type == 30,
              "BF16 attention projection attached with native_type 30");
        check(l.dense.tensor_count() == 2, "two native matrices loaded (Q8_0 + BF16)");
        if (ak && ak->native_data) {
            std::vector<unsigned char> back(bf16_bytes);
            cudaMemcpy(back.data(), ak->native_data, back.size(), cudaMemcpyDeviceToHost);
            bool same = true;
            for (size_t i = 0; i < back.size(); ++i) same = same && back[i] == fixture::pattern(5, i);
            check(same, "native BF16 bytes match GGUF payload");
        }
        // A quantized GGUF tensor against an unquantized BF16 index row must still fail.
        const std::string bad_shard = (tmp.path / "bf16_attn_bad.gguf").string();
        fixture::write(bad_shard, arch_keys(), {{QKV, {NE0, NE1}, 8, 1}, {ATTN_K, {NE0, NE1}, 8, 5}});
        Loaded bad;
        load(pack, bad_shard, bad, NativeDense::LoadRole::Optional);
        check(!bad.ok && bad.err == std::string("native dense: incompatible matrix ") + ATTN_K,
              "quantized GGUF tensor against BF16 index row is still refused");
    }

    // Check the optional path first because a settings refusal lasts until process exit.
    {
        check(basalt::core::start_exit_code(1) == 1, "ordinary failures remain retryable");
        const std::string shard = (tmp.path / "mismatch.gguf").string();
        fixture::write(shard, arch_keys(), {{QKV, {NE0, NE1 + 1}, 8, 1}, {KEY, {NE0, NE1}, 8, 2}});
        Loaded optional;
        load(tmp.path / "q8", shard, optional, NativeDense::LoadRole::Optional);
        check(!optional.ok && basalt::core::start_exit_code(1) == 1,
              "an optional prompt split can fall back without marking the process refused");
        Loaded l;
        load(tmp.path / "q8", shard, l);
        check(!l.ok && l.err == std::string("native dense: incompatible matrix ") + QKV,
              "a matrix with an extra row reports the incompatible tensor");
        check(basalt::core::start_exit_code(1) == basalt::core::kExitSettingsRefused,
              "the server will not retry the same incompatible pack");
    }

    std::printf("3. index_code_bits edge cases\n");
    {
        int bits = 0;
        std::string err;
        check(WeightTable::index_code_bits(pack_of(tmp.path / "orca"), "blk.9.nothing.weight", bits, err) &&
                  bits == -1, "a missing row is -1");
        check(!WeightTable::index_code_bits(pack_of(tmp.path / "none"), KEY, bits, err) && !err.empty(),
              "a missing index is an error");
        std::set<std::string> skip{QKV};
        check(NativeDense::keep_unquantized_ple_key(pack_of(tmp.path / "none"), skip, err) && skip.size() == 1,
              "no key in the skip set: the index is not read");
    }

    std::printf("4. F16 attn_k projection: native, not refused\n");
    {
        const fs::path pack = tmp.path / "f16k";
        write_pack(pack, true, ATTN_K, 5);   // an F16 (index kind 5) row for the attention projection
        const std::string shard = (tmp.path / "f16k.gguf").string();
        fixture::write(shard, arch_keys(), {{QKV, {NE0, NE1}, 8, 1}, {ATTN_K, {NE0, NE1}, 1, 2}});
        Loaded l;
        load(pack, shard, l);
        check(l.ok, "the pack with an F16 attn_k loads " + l.err);
        check(l.skip.count(ATTN_K) == 1, "attn_k stays skipped for the arena");
        const auto* k = l.wt.find(ATTN_K);
        check(k && !k->quantized() && k->native_data && k->native_type == 1, "attn_k is served natively as F16");
        const auto* q = l.wt.find(QKV);
        check(q && q->native_data && q->native_type == 8, "qkv still served natively (Q8_0)");
        check(l.dense.tensor_count() == 2, "two native matrices");

        // An F16 (type 1) GGUF tensor against a BF16 (index kind 4) unquantized row must be refused.
        const fs::path bad_pack = tmp.path / "f16k_bf16_idx";
        write_pack(bad_pack, true, ATTN_K, 4);
        Loaded bad;
        load(bad_pack, shard, bad, NativeDense::LoadRole::Optional);
        check(!bad.ok && bad.err == std::string("native dense: incompatible matrix ") + ATTN_K,
              "F16 GGUF tensor against BF16 index row is refused");
    }

    std::printf(g_fail ? "native_dense_ple_key_test: %d FAILED\n" : "native_dense_ple_key_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
