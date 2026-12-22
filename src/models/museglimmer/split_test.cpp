// src/models/museglimmer/split_test.cpp - the split's sizing on the CPU: each layer's bytes from the pack's blk.N tensors and
// its cells (a global layer's at the context, a window layer's ring), the main card's fixed part, the rooms past the
// reserve and margin, the cut model::split_cut takes from them, and which card runs a layer.
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/split_run.hpp"

#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/prompt.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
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
    // Fail each hand-off in turn. No consumer may run after a failed launch or wait.
    for (int n = 2; n <= kSplitCards; ++n) {
        bool ordered = true;
        for (int stop = 0; stop <= 2 * n + 1; ++stop) {
            int step = 0;
            auto launch = [&](int c) {
                ordered &= step == 2 * c;
                return step++ != stop;
            };
            auto wait = [&](int from, int to) {
                ordered &= step == 2 * from + 1 && to == (from + 1) % n;
                return step++ != stop;
            };
            const bool ok = launch_split(n, launch, wait);
            ordered &= ok == (stop == 2 * n + 1) && step == stop + !ok;
        }
        check(ordered, "only wait on submitted producers, including the return to the main card");
    }
    split_check(cudaSuccess, "copy");
    try {
        split_check(cudaErrorInvalidValue, "peer copy");
        check(false, "peer copy error was lost");
    } catch (const std::runtime_error& e) {
        check(std::strstr(e.what(), "peer copy") != nullptr, "peer copy error identifies the operation");
    }
    {
        Pack weights;
        CardCut pair;
        pair.first = {0, 30};
        pair.devices = {0, 1};
        pair.n_layers = 52;
        check(stage_first_int8(weights, pair, 0, KvType::I8) && !stage_first_int8(weights, pair, 30, KvType::I8),
              "only the first card can stage in the spare NVFP4 buffers");
        for (KvType kv : {KvType::F16, KvType::F8, KvType::N4})
            check(!stage_first_int8(weights, pair, 0, kv), "split staging is limited to INT8 cells");
        weights.has_stq = true;
        check(!stage_first_int8(weights, pair, 0, KvType::I8), "STQ keeps its prompt workspace");
        weights.has_stq = false;
        weights.mx8 = true;
        check(!stage_first_int8(weights, pair, 0, KvType::I8), "MXFP8 has no packed NVFP4 down input");
        weights.mx8 = false;
        pair.devices[1] = 0;
        check(!stage_first_int8(weights, pair, 0, KvType::I8), "a repeated device is excluded");
        pair.first.push_back(44);
        pair.devices = {0, 1, 2};
        check(!stage_first_int8(weights, pair, 0, KvType::I8), "other split widths keep their existing attention");
    }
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
    basalt::model::GpuCards c;
    c.mode = basalt::program::GpuMode::Split;
    c.cards.resize(2);
    c.cards[0].free = 2 * kSplitMargin + 100000;
    c.cards[1].free = kSplitMargin + 50000;
    const uint64_t cell = (uint64_t) kv_cell_bytes(KvType::F16, 2, 64);
    const basalt::model::SplitSpec s = split_spec_of(p, 4096, KvType::F16, c, 3000, 200, kSplitMargin);
    check(s.layer.size() == 4 && s.layer[0] == 1500 + 2 * cell * 2208, "a window layer: its tensors and its ring (128 + 2048, whole 96s)");
    check(s.layer[3] == 1500 + 2 * cell * 4096, "a global layer: its tensors and its cells at the context");
    check(s.fixed.size() == 2 && s.fixed[0] == 3200 && s.fixed[1] == 200, "the main card's fixed part and each card's own");
    check(s.room[0] == 100000 && s.room[1] == 50000, "rooms past the reserve and the margin");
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

    // An 8-bit (MXFP8) pack's split sizing (CPU only): a layer's bytes are its four matrices and its cells, and the
    // prompt path counts the 8-bit buffers.
    {
        Pack p8;
        p8.mx8 = true;
        p8.geo.n_layers = 4;
        p8.geo.n_embd = 6656;
        p8.geo.n_ff = 19968;
        p8.geo.n_head = 32;
        p8.geo.n_kv = 2;
        p8.geo.hd = 128;
        p8.geo.window = 2048;
        p8.geo.n_vocab = 202048;
        p8.geo.swa = {true, true, true, false};
        for (int l = 0; l < 4; ++l) {
            auto add = [&](const char* proj, int64_t rows, int64_t K) {
                TensorRef t;
                t.name = "blk." + std::to_string(l) + "." + proj + ".weight";
                t.type = kTypeMxfp8;
                t.bytes = mx8_bytes(rows, K);
                p8.tensors[t.name] = t;
            };
            add("attn_qgkv", 8704, 6656);
            add("attn_output", 6656, 4096);
            add("ffn_gate_up", 2 * 19968, 6656);
            add("ffn_down", 6656, 19968);
        }
        const uint64_t expected_layer = mx8_bytes(8704, 6656) + mx8_bytes(6656, 4096) + mx8_bytes(2 * 19968, 6656) + mx8_bytes(6656, 19968);
        const basalt::model::SplitSpec s8 = split_spec_of(p8, 8192, KvType::I8, c, 0, 0, kSplitMargin);
        const uint64_t gcell = (uint64_t) kv_cell_bytes(KvType::I8, 2, 128);
        check(s8.layer[3] == expected_layer + 2 * gcell * 8192, "an 8-bit global layer: its four MXFP8 matrices and its cells");
        const uint64_t pp_nv = PromptPath::bytes(p8.geo, false, false), pp_mx = PromptPath::bytes(p8.geo, false, false, 0, true);
        check(pp_mx >= pp_nv + (uint64_t) kChunk * 19968 * 2, "PromptPath::bytes counts an 8-bit pack's fp16 SwiGLU rows");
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
