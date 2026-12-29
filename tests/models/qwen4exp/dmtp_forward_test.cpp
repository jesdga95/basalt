// tests/models/qwen4exp/dmtp_forward_test.cpp - the DMTP block drafter's forward against tools/dmtp_reference.py.
//
//     qwen4exp_dmtp_forward_test MINI_PACK.basalt CASE.bin OUT.bin
//
// The pack holds two sections: `meta` (with meta.dmtp as dmtp_attach.py writes it) and `dmtp` (the drafter's safetensors,
// stored whole).  The case is the reference's (tools/dmtp_reference.py --make-case) in a plain binary form, the same arrays
// tests/models/qwen4exp/dmtp_parity_test.py hands the reference: int32 magic 0x50544d44, int32 version 1, int32 T_ctx,
// int32 n_embd, int64 block_pos; tokens [8] int32; emb [8][n_embd], h_mtp [n_embd], taps [T_ctx][5 n_embd] float32;
// ctx_pos [T_ctx] int64.  The drafter commits the context rows, runs one block forward from the case's embedding rows
// (draft_core: no embedding table, no head), and OUT.bin takes int32 rows, int32 n_embd, then the scored hidden rows
// [rows][n_embd] and the conditioner's delta [n_embd], float32.  The Python test diffs them against the reference.

#include "basalt/core/loader.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/qwen4exp/decode/dmtp.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {

constexpr uint32_t kMagic = 0x50544d44u;
constexpr int kVersion = 1, kBlock = 8;

int fail(const std::string& what) {
    std::printf("dmtp_forward_test: %s\n", what.c_str());
    return 1;
}

bool read_all(const std::string& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    out.resize((size_t) f.tellg());
    f.seekg(0);
    f.read((char*) out.data(), (std::streamsize) out.size());
    return (bool) f;
}

struct Case {
    int32_t t_ctx = 0, n_embd = 0;
    int64_t block_pos = 0;
    int32_t tokens[kBlock]{};
    std::vector<float> emb, h_mtp, taps;
    std::vector<int64_t> ctx_pos;
};

bool read_case(const std::string& path, Case& c) {
    std::vector<uint8_t> raw;
    if (!read_all(path, raw)) return false;
    size_t at = 0;
    const auto take = [&](void* dst, size_t n) {
        if (at + n > raw.size()) return false;
        std::memcpy(dst, raw.data() + at, n);
        at += n;
        return true;
    };
    int32_t magic = 0, version = 0;
    if (!take(&magic, 4) || !take(&version, 4) || !take(&c.t_ctx, 4) || !take(&c.n_embd, 4) || !take(&c.block_pos, 8)) return false;
    if ((uint32_t) magic != kMagic || version != kVersion || c.t_ctx < 0 || c.n_embd <= 0) return false;
    const size_t N = (size_t) c.n_embd, T = (size_t) c.t_ctx;
    if (!take(c.tokens, sizeof c.tokens)) return false;
    c.emb.resize(kBlock * N);
    c.h_mtp.resize(N);
    c.taps.resize(T * 5 * N);
    c.ctx_pos.resize(T);
    return take(c.emb.data(), c.emb.size() * 4) && take(c.h_mtp.data(), N * 4) && take(c.ctx_pos.data(), T * 8) &&
           take(c.taps.data(), c.taps.size() * 4) && at == raw.size();
}

}  // namespace

int main(int argc, char** argv) {
    std::string weights = "nvfp4";   // the engine's default (--dmtp-weights)
    std::vector<char*> pos;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--weights") == 0 && i + 1 < argc) weights = argv[++i];
        else pos.push_back(argv[i]);
    }
    if (pos.size() != 3 || (weights != "bf16" && weights != "nvfp4"))
        return fail("usage: dmtp_forward_test MINI_PACK.basalt CASE.bin OUT.bin [--weights bf16|nvfp4]");
    const std::string pack = pos[0], case_path = pos[1], out_path = pos[2];
    Case c;
    if (!read_case(case_path, c)) return fail("the case file is not a DMTP case (tools/dmtp_reference.py's arrays)");

    ModelFile mf;
    std::string err;
    if (!mf.open(pack, err) || !mf.load_meta(err)) return fail("the pack does not open: " + err);
    const Json& meta = mf.meta();
    const Json* kv = meta.get("gguf_kv");
    const Json* e = kv ? kv->get("qwen4exp.embedding_length") : nullptr;
    const Json* b = kv ? kv->get("qwen4exp.block_count") : nullptr;
    const Json* dm = meta.get("dmtp");
    const Json* hc = dm ? dm->get("hc") : nullptr;
    if (e == nullptr || b == nullptr || hc == nullptr) return fail("the pack's meta lacks the target's widths or meta.dmtp");
    ModelGeometry g;
    g.n_embd = e->i64();
    g.n_layers = b->i64();
    g.hc = hc->i64();
    if (g.n_embd != c.n_embd) return fail("the case is " + std::to_string(c.n_embd) + " wide, the pack " + std::to_string(g.n_embd));
    const ModelFile::Section* sec = mf.find("dmtp");
    if (sec == nullptr) return fail("the pack has no dmtp section");

    DmtpDrafter d;
    DmtpConfig cfg0;
    if (!DmtpConfig::from_meta(meta, g, sec->bytes, cfg0, err)) return fail("load: " + err);
    int64_t ctx_cells = std::max<int64_t>(c.t_ctx + 64, cfg0.window + 64);   // the rings hold the window whatever the case's context
    for (size_t i = 0; i + 1 < pos.size(); ++i)   // diagnostic: mirror a run's ring size (the full layer's window is its capacity)
        if (std::strcmp(pos[i], "--ctx-cells") == 0) ctx_cells = std::atoll(pos[i + 1]);
    if (!d.load(mf.range("dmtp"), mf.range("mtp/draft_vocab"), meta, g, 1, ctx_cells, dmtp_weights_of(weights), err)) return fail("load: " + err);
    const DmtpConfig& cfg = d.config();
    const int64_t N = g.n_embd, rows = cfg.scored_last - cfg.scored_first + 1;
    if ((int64_t) c.taps.size() != (int64_t) c.t_ctx * (int64_t) cfg.targets.size() * N)
        return fail("the case's taps are not [T_ctx][targets][n_embd] for this drafter");

    void *emb = nullptr, *h_mtp = nullptr, *taps = nullptr;
    if (cudaMalloc(&emb, c.emb.size() * 4) != cudaSuccess || cudaMalloc(&h_mtp, c.h_mtp.size() * 4) != cudaSuccess ||
        cudaMalloc(&taps, c.taps.size() * 2) != cudaSuccess)
        return fail("out of device memory for the case");
    std::vector<uint16_t> taps_bf(c.taps.size());   // the case holds fp32, the drafter's staging bf16
    std::transform(c.taps.begin(), c.taps.end(), taps_bf.begin(), basalt::kernels::bf16_from_f32);
    if (cudaMemcpy(emb, c.emb.data(), c.emb.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(h_mtp, c.h_mtp.data(), c.h_mtp.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(taps, taps_bf.data(), taps_bf.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess)
        return fail("the case does not upload");
    // The context: its rows through the tap staging (kTapRows rows at a time, the same staging reused), committed from
    // position ctx_pos[0] on (a contiguous run); every layer's ring keeps them all.
    if (c.ctx_pos.empty() || c.block_pos <= c.ctx_pos.back() || c.ctx_pos.back() - c.ctx_pos.front() + 1 != (int64_t) c.ctx_pos.size())
        return fail("the context rows must be a contiguous run before block_pos");
    for (int64_t at = 0; at < c.t_ctx;) {
        cudaStream_t s = nullptr;
        const int64_t n = std::min<int64_t>(c.t_ctx - at, DmtpDrafter::kTapRows), ld = d.tap_ld();
        if (cudaMemcpy(d.taps(0), (const char*) taps + (size_t) (at * ld) * 2, (size_t) (n * ld) * 2, cudaMemcpyDeviceToDevice) !=
            cudaSuccess)
            return fail("the taps do not upload");
        if (!d.commit(0, 0, 0, (int) n, c.ctx_pos[(size_t) at], s, err)) return fail("commit: " + err);
        if (cudaStreamSynchronize(s) != cudaSuccess) return fail("a context commit failed on the device");
        at += n;
    }
    if (!d.draft_core(0, (const float*) emb, (const float*) h_mtp, c.block_pos, nullptr, err)) return fail("draft: " + err);
    cudaStreamSynchronize(nullptr);
    if (cudaGetLastError() != cudaSuccess) return fail("the block forward failed on the device");

    std::vector<float> hidden((size_t) rows * N), delta(N);
    if (cudaMemcpy(hidden.data(), d.debug_hidden(), hidden.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(delta.data(), d.debug_delta(), N * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return fail("the rows do not download");
    double ma = 0;
    for (float v : hidden) ma = std::max(ma, (double) std::abs(v));
    std::printf("dmtp_forward_test: %s: layers %d, block %d, ctx rows %d at block_pos %lld -> hidden[%lld][%lld], max abs %.6e; "
                "draft core %.3f ms\n",
                pack.c_str(), cfg.layers, cfg.block, c.t_ctx, (long long) c.block_pos, (long long) rows, (long long) N, ma, d.ms_draft);
    std::ofstream f(out_path, std::ios::binary);
    const int32_t n_rows = (int32_t) rows, n_embd = (int32_t) N;
    f.write((const char*) &n_rows, 4);
    f.write((const char*) &n_embd, 4);
    f.write((const char*) hidden.data(), (std::streamsize) hidden.size() * 4);
    f.write((const char*) delta.data(), (std::streamsize) delta.size() * 4);
    if (!f) return fail("the output does not write");
    cudaFree(taps);
    cudaFree(h_mtp);
    cudaFree(emb);
    return 0;
}
