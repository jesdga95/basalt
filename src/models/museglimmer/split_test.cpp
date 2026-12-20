// src/models/museglimmer/split_test.cpp - the split's sizing on the CPU: each layer's bytes from the pack's blk.N tensors and
// its cells (a global layer's at the context, a window layer's ring), the main card's fixed part, the rooms past the
// reserve and margin, the cut model::split_cut takes from them, KV pool budget/position caps, and which card runs a layer.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/museglimmer/prompt.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace basalt::models::museglimmer;

namespace {
int fail = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok" : "FAIL", what);
    fail += !ok;
}
}  // namespace

int main() {
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kGiB = 1ull << 30;
    constexpr uint64_t kCardSlack = 256 * kMiB;

    Pack p;
    p.geo.n_layers = 4;
    p.geo.n_kv = 2;
    p.geo.hd = 64;
    p.geo.window = 128;
    p.geo.swa = {true, true, true, false};
    for (int l = 0; l < 4; ++l) {
        TensorRef t;
        t.name = "blk." + std::to_string(l) + ".ffn_up";
        t.bytes = 1000;
        p.tensors[t.name] = t;
        t.name = "blk." + std::to_string(l) + ".attn_qgkv";
        t.bytes = 500;
        p.tensors[t.name] = t;
    }
    TensorRef head;
    head.name = "output";
    head.bytes = 7777;
    p.tensors[head.name] = head;

    const uint64_t reserve = 1024 * kMiB;
    basalt::model::GpuCards c;
    c.mode = basalt::program::GpuMode::Split;
    c.cards.resize(2);
    c.cards[0].label = "GPU 0";
    c.cards[1].label = "GPU 1";
    c.cards[0].free = reserve + 100000;
    c.cards[1].free = kSplitMargin + 50000;
    const uint64_t cell = (uint64_t) kv_cell_bytes(KvType::F16, 2, 64);
    const basalt::model::SplitSpec s = split_spec_of(p, 4096, KvType::F16, c, 3000, 200, reserve);
    check(s.layer.size() == 4 && s.layer[0] == 1500 + 2 * cell * 2208, "a window layer: its tensors and its ring (128 + 2048, whole 96s)");
    check(s.layer[3] == 1500 + 2 * cell * 4096, "a global layer: its tensors and its cells at the context");
    check(s.fixed.size() == 2 && s.fixed[0] == 3200 && s.fixed[1] == 200, "the main card's fixed part and each card's own");
    check(s.room[0] == 100000 && s.room[1] == 50000, "card 0 keeps reserve only (no extra kSplitMargin) and card 1 keeps kSplitMargin");

    // Zero reserve still leaves card 1's kSplitMargin intact and gives card 0 its full free bytes.
    basalt::model::GpuCards c0 = c;
    c0.cards[0].free = 100000;
    const basalt::model::SplitSpec s0 = split_spec_of(p, 4096, KvType::F16, c0, 3000, 200, 0);
    check(s0.room[0] == 100000 && s0.room[1] == 50000, "zero reserve keeps card 0 room exact while card 1 keeps kSplitMargin");

    // 2x 16 GiB cards: verify split_spec_of matches split_fit across growing context and zero reserve,
    // and fits more layers on card 0 than double-reserving kSplitMargin + reserve.
    Pack big;
    big.geo.n_layers = 48;
    big.geo.n_embd = 4096;
    big.geo.n_vocab = 65536;
    big.geo.n_kv = 4;
    big.geo.hd = 128;
    big.geo.window = 1024;
    big.geo.swa.assign(48, true);
    for (int l = 7; l < 48; l += 8) big.geo.swa[(size_t) l] = false;
    constexpr uint64_t kLayerW = 400 * kMiB;
    for (int l = 0; l < 48; ++l) {
        TensorRef t;
        t.name = "blk." + std::to_string(l) + ".weights";
        t.bytes = kLayerW;
        big.tensors[t.name] = t;
    }
    const uint64_t embd_head_w = 512 * kMiB;
    const uint64_t rope_w = 16 * kMiB;
    const uint64_t later_scratch = 256 * kMiB;
    const uint64_t attach_scratch = 384 * kMiB;   // includes per-session lay_own
    const uint64_t pool_fixed = pool_fixed_bytes(big.geo, false);
    const uint64_t card_fixed = later_scratch + rope_w + kCardSlack + kSessionGraphs;
    const uint64_t main_fixed = embd_head_w + (attach_scratch - later_scratch) + pool_fixed;

    basalt::model::GpuCards dual;
    dual.mode = basalt::program::GpuMode::Split;
    dual.main_first = true;
    dual.cards.resize(2);
    dual.cards[0].label = "GPU 0";
    dual.cards[1].label = "GPU 1";
    dual.cards[0].free = 15 * kGiB + 512 * kMiB;
    dual.cards[1].free = 15 * kGiB + 512 * kMiB;

    auto check_fit = [&](int64_t ctx, uint64_t res, const char* label) {
        const basalt::model::SplitSpec sp = split_spec_of(big, ctx, KvType::F8, dual, main_fixed, card_fixed, res);
        const basalt::model::SplitCut cut = basalt::model::split_cut(dual, sp);
        bool ok = cut.error.empty() && cut.first.size() == 2 && cut.first[1] > 0 && cut.first[1] < 48;
        if (ok) {
            const uint64_t w0 = embd_head_w + rope_w + (uint64_t) cut.first[1] * kLayerW;
            const uint64_t w1 = rope_w + (uint64_t) (48 - cut.first[1]) * kLayerW;
            const uint64_t free0 = dual.cards[0].free - w0;
            const uint64_t free1 = dual.cards[1].free - w1;
            const auto sh0 = kv_floor_shape(big, KvType::F8, ctx, 1, false, 0, 0, cut.first[1], true);
            const auto sh1 = kv_floor_shape(big, KvType::F8, ctx, 1, false, 0, cut.first[1], 48, false);
            const uint64_t fit_need0 = (attach_scratch + kCardSlack) + res + sh0.plan.conv(ctx);
            const uint64_t fit_need1 = (later_scratch + kCardSlack) + kSplitMargin + sh1.plan.conv(ctx);
            const uint64_t attach_need0 = fit_need0 + kSessionGraphs;
            const uint64_t attach_need1 = fit_need1 + kSessionGraphs;
            ok = fit_need0 <= free0 && fit_need1 <= free1 && attach_need0 <= free0 && attach_need1 <= free1;
        }
        check(ok, label);
        return cut;
    };

    const auto cut_8k = check_fit(8192, reserve, "2x 16 GiB split_spec_of matches split_fit and attach at 8k context");
    const auto cut_128k = check_fit(131072, reserve, "2x 16 GiB split_spec_of matches split_fit and attach at 128k context");
    const auto cut_256k = check_fit(262144, reserve, "2x 16 GiB split_spec_of matches split_fit and attach at 256k context");
    const auto cut_zero_res = check_fit(262144, 0, "2x 16 GiB split_spec_of matches split_fit and attach at reserve 0");
    // Without the extra 512 MiB double margin on card 0, card 0 fits strictly more layers than with reserve + kSplitMargin.
    const auto sp_old = split_spec_of(big, 8192, KvType::F8, dual, main_fixed, card_fixed, reserve + kSplitMargin);
    const auto cut_old = basalt::model::split_cut(dual, sp_old);
    check(cut_old.error.empty() && cut_8k.first[1] > cut_old.first[1], "removing card 0 double margin fits more layers on card 0");
    check(cut_zero_res.first[1] > cut_256k.first[1] && cut_8k.first[1] >= cut_128k.first[1] && cut_128k.first[1] >= cut_256k.first[1],
          "card 0 layer count responds monotonically to reserve and context");

    // KV pool budget and logged position caps.
    check(cap_kv_pool_budget(10 * kGiB, 4 * kGiB) == 4 * kGiB, "cap_kv_pool_budget caps room above max_need");
    check(cap_kv_pool_budget(2 * kGiB, 4 * kGiB) == 2 * kGiB, "cap_kv_pool_budget leaves room below max_need untouched");
    check(cap_kv_pool_budget(4 * kGiB, 4 * kGiB) == 4 * kGiB, "cap_kv_pool_budget keeps equal room");
    check(cap_kv_pool_budget(0, 4 * kGiB) == 0, "cap_kv_pool_budget keeps zero room");

    check(cap_kv_pool_positions(752147, 1, 462144) == 462144, "cap_kv_pool_positions caps single-slot positions to max-context");
    check(cap_kv_pool_positions(300000, 1, 462144) == 300000, "cap_kv_pool_positions leaves positions below cap untouched");
    check(cap_kv_pool_positions(1000000, 2, 462144) == 924288, "cap_kv_pool_positions scales cap by active slots");
    check(cap_kv_pool_positions(500000, 0, 462144) == 462144, "cap_kv_pool_positions clamps non-positive sessions to one slot");
    check(cap_kv_pool_positions(0, 1, 462144) == 0 && cap_kv_pool_positions(-1, 1, 462144) == 0 &&
              cap_kv_pool_positions(100, 1, 0) == 0,
          "cap_kv_pool_positions handles zero and negative inputs");
    const int64_t big_pos = std::numeric_limits<int64_t>::max() - 1;
    check(cap_kv_pool_positions(big_pos, 10000000000LL, 10000000000LL) == big_pos, "cap_kv_pool_positions avoids signed overflow");

    CardCut cut;
    cut.first = {0, 3};
    cut.devices = {0, 1};
    cut.n_layers = 4;
    check(cut.split() && cut.card_of(2) == 0 && cut.card_of(3) == 1 && cut.end(0) == 3 && cut.end(1) == 4, "card_of and the ranges");
    CardCut one;
    one.n_layers = 4;
    check(!one.split() && one.card_of(3) == 0 && one.end(0) == 4, "one card runs every layer");

    // STQ dense split & scratch sizing checks (CPU only).
    {
        Pack ps;
        ps.has_stq = true;
        ps.geo.n_layers = 4;
        ps.geo.n_embd = 6656;
        ps.geo.n_ff = 19968;
        ps.geo.n_head = 32;
        ps.geo.n_kv = 2;
        ps.geo.hd = 128;
        ps.geo.window = 2048;
        ps.geo.n_vocab = 202048;
        ps.geo.swa = {true, true, true, false};
        for (int l = 0; l < 4; ++l) {
            auto add = [&](const char* proj, int64_t rows, int64_t K, int n) {
                TensorRef t;
                t.name = "blk." + std::to_string(l) + "." + proj + ".weight";
                t.section = "stq";
                t.type = 192 + (n - 24) / 2;
                t.rate_n = n;
                t.bytes = stq_pair_blob_bytes(rows, K, n);
                ps.tensors[t.name] = t;
            };
            add("attn_qgkv", 8704, 6656, 56);
            add("attn_output", 6656, 4096, 56);
            add("ffn_gate", 19968, 6656, 48);
            add("ffn_up", 19968, 6656, 48);
            add("ffn_down", 6656, 19968, 48);
        }
        const uint64_t expected_layer = stq_pair_blob_bytes(8704, 6656, 56) + stq_pair_blob_bytes(6656, 4096, 56) +
                                        2 * stq_pair_blob_bytes(19968, 6656, 48) + stq_pair_blob_bytes(6656, 19968, 48);
        const basalt::model::SplitSpec ss = split_spec_of(ps, 8192, KvType::I8, c, 0, 0, kSplitMargin);
        const uint64_t gcell = (uint64_t) kv_cell_bytes(KvType::I8, 2, 128);
        check(ss.layer[3] == expected_layer + 2 * gcell * 8192, "STQ global layer bytes include all 5 STQ blobs + KV");
        const uint64_t pp_nv = PromptPath::bytes(ps.geo, false, false), pp_stq = PromptPath::bytes(ps.geo, false, true);
        check(pp_stq > pp_nv && (pp_stq - pp_nv) < 40 * (1ull << 20),
              "PromptPath::bytes aliases STQ activation scratch (< 40 MiB delta vs NVFP4)");
        check(PromptPath::bytes(ps.geo, false, true, 106496) == pp_stq,
              "the existing projection buffers cover 106496 INT8 cells");
        check(PromptPath::bytes(ps.geo, false, true, 262144) == pp_stq + (152ull << 20),
              "only the excess of both FP16 planes is reserved at 256K");
        // Split inference never expands prompt KV, even when the global layers have a long context.
        // plan_split_memory queries window-GEMM residency, so run this check only when a CUDA device is present.
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
            basalt::model::MemoryAsk ask;
            ask.req.gpus = c;
            ask.req.draft = false;
            ask.req.sessions = 1;
            ask.cards.resize(2);
            for (auto& card : ask.cards) card.free = card.total = 16ull << 30;
            ps.geo.context_length = 262144;
            for (const auto kv : {KvType::I8, KvType::N4, KvType::F8}) {
                basalt::model::MemoryPlan plan;
                plan_split_memory(ask, ps, 262144, kv, plan);
                const uint64_t expected = shared_bytes(ps.geo, 0, kv, 1, false, ps.has_stq);
                check(plan.cards.size() == 2 && plan.cards[0].workspace == expected,
                      "split workspace excludes the single-device prompt planes at 256K");
            }
        } else {
            cudaGetLastError();
        }
        check(stq_decode_scratch_bytes(64, 19968, 19968) > stq_decode_scratch_bytes(16, 19968, 19968),
              "stq_decode_scratch_bytes scales with batch window rows");
    }

    // Wide-K (> kExl3MaxN = 8192) CPU PAIR1 reference parity: K = 19968 (ffn_down width), rows = 128, n = 48.
    {
        namespace cpu = basalt::kernels::cpu;
        constexpr int K = 19968, rows = 128, n = 48;
        const int tid = cpu::kStqPairTypeBase + (n - 24) / 2;
        std::mt19937 rng(42);
        std::vector<uint8_t> trellis((size_t) rows * K * n / 128u);
        for (size_t i = 0; i < trellis.size(); i += 4) {
            const uint32_t v = rng();
            std::memcpy(trellis.data() + i, &v, 4);
        }
        std::uniform_real_distribution<float> sd(0.5f, 1.25f);
        std::vector<uint16_t> suh(K), svh(rows);
        for (int i = 0; i < K; ++i) suh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        for (int i = 0; i < rows; ++i) svh[(size_t) i] = basalt::kernels::f16_from_f32((rng() & 1 ? 1.f : -1.f) * sd(rng));
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x(2 * K);
        for (float& v : x) v = nd(rng);
        std::vector<float> y_f64(2 * rows), y_cpu(2 * rows);
        cpu::stq_dense_ref_f64(tid, trellis.data(), suh.data(), svh.data(), K, rows, x.data(), K, 2, y_f64.data(), rows);
        cpu::stq_dense_rows_cpu(cpu::exl3_isa(), tid, trellis.data(), suh.data(), svh.data(), K, rows, x.data(), K, 2,
                                y_cpu.data(), rows);
        double e2 = 0.0, r2 = 0.0;
        for (size_t i = 0; i < y_f64.size(); ++i) {
            const double d = (double) y_cpu[i] - (double) y_f64[i];
            e2 += d * d;
            r2 += (double) y_f64[i] * (double) y_f64[i];
        }
        const double rel = r2 > 0.0 ? std::sqrt(e2 / r2) : 0.0;
        const std::string msg = "wide-K (19968) CPU PAIR1 chunked SIMD matches f64 reference (rel=" + std::to_string(rel) + ")";
        check(rel < 5e-4, msg.c_str());
    }
    return fail ? 1 : 0;
}
