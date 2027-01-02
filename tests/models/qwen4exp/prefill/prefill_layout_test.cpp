// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it.  Swept over
// chunk sizes around every threshold (the FP4 minimum, the streamed walk, the largest chunk), with and without an
// expert source, a resident and a streamed KV, the ring depths, and BF16 or 8-bit hyper-connection matrices;
// `layout_fits` also fails when the hc read that sums the MoE combine writes over the combine's inputs.  The expert
// layout is process-wide, so the layout is the argument: nvfp4 (every layer NVFP4 with a tail: the FP4 path), mixed
// (NVFP4 and K-quant layers), kquant (Q4_K / Q5_1), fused (Q4_K / IQ4_NL: every layer on the fused kernels) and q2 (no native layout, as in the IQ and Q2_0 packs).  Needs a
// CUDA device for the MMQ plan (exit 77 without).
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "models/qwen4exp/prefill/layout.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::core {
struct WeightTableFixture {
    static void put(WeightTable& t, const std::string& name, int64_t ne0, int64_t ne1) {
        WeightRef r;
        r.ne0 = ne0;
        r.ne1 = ne1;
        r.elements = ne0 * ne1;
        t.table_[name] = r;
    }
};
}  // namespace basalt::core

namespace {
namespace cpu = basalt::kernels::cpu;
using basalt::prefill::Prefill;

constexpr int kNvfp4 = 40, kQ4K = 12, kQ51 = 7, kIq4Nl = 20;

bool load_layout(const std::string& mode, int64_t layers, std::string& err) {
    if (mode == "q2") return true;   // no layout: the IQ and Q2_0 packs'
    std::ostringstream t;
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < layers; ++l) {
        int gt = kNvfp4, dt = kNvfp4;
        if (mode == "kquant") { gt = kQ4K; dt = kQ51; }
        if (mode == "fused") { gt = kQ4K; dt = kIq4Nl; }
        if (mode == "mixed" && l % 2 == 1) { gt = kQ4K; dt = kQ51; }
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, 2560, 640, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * 512;
    }
    return cpu::expert_layout_load_text(t.str(), layers, 512, err, 2560, 640);
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const std::string mode = argc > 1 ? argv[1] : "nvfp4";
    basalt::core::ModelGeometry g;
    std::string err;
    if (!load_layout(mode, g.n_layers, err)) {
        std::printf("layout %s: %s\n", mode.c_str(), err.c_str());
        return 1;
    }
    int fails = 0, cases = 0;
    {
        using namespace basalt::prefill::detail;
        sync_dims(g);
        const MmqPlan& mp = mmq_plan();
        const bool fp4 = mode == "nvfp4" && !mp.fallback;
        const uint64_t bytes = DQ * (al256(2 * FF * N * sizeof(uint16_t)) + al256(N * FF * sizeof(uint16_t)) + 512);
        std::unique_ptr<uint8_t[]> storage(new uint8_t[bytes]);
        // Count and carve the same ring used by bytes_needed and init, including an explicit fallback plan.
        for (bool tp : {false, true}) for (bool fallback : {false, true}) {
            MmqPlan plan = mp;
            plan.fallback |= fallback;
            const bool expect = plan.fallback || (!tp && !fp4);
            bool ok = true;
            Alloc count, carve;
            count.count_only = true;
            take_dequant_ring(count, plan, tp, ok);
            carve.base = storage.get();
            carve.cap = expect ? bytes : 0;
            uint16_t* gu[DQ]{};
            uint16_t* down[DQ]{};
            take_dequant_ring(carve, plan, tp, ok, gu, down);
            for (int i = 0; i < DQ; ++i)
                if ((gu[i] != nullptr) != expect || (down[i] != nullptr) != expect) ok = false;
            ++cases;
            if (!ok || count.used != carve.cap || carve.used != carve.cap) {
                ++fails;
                std::printf("  FAIL dequant ring layout=%s tp=%d fallback=%d: counted %llu, carved %llu, expected %llu\n",
                            mode.c_str(), (int) tp, (int) plan.fallback, (unsigned long long) count.used,
                            (unsigned long long) carve.used, (unsigned long long) carve.cap);
            }
        }
    }
    uint64_t worst_headroom = ~0ull;
    for (int pass = 0; pass < 8; ++pass) {
        const int kv_mode = pass % 2;
        g.adapter_rank = pass >= 4 ? 64 : 0;   // room for an adapter's steps
        g.hc_bf16 = pass % 4 >= 2;   // BF16 hyper-connection matrices (a pack without int8 or FP8 hc rows)
        basalt::core::SessionState ss;
        basalt::core::QsaState qs;
        qs.max_cells = 300000;
        qs.kv_mode = kv_mode;
        qs.kv_int8 = true;
        qs.n_pages = 1024;
        ss.qsa_states = &qs;
        for (int64_t stream_min : {int64_t{1024}, int64_t{6144}}) {
            Prefill::set_stream_all_min(stream_min);
            for (int ring : {9, 40, 256, 384}) {
                Prefill::set_ring_depth(ring);
                uint64_t prev_need = 0;
                for (int64_t T : {1, 63, 256, 1023, 1024, 1025, 2048, 4096, 6143, 6144, 8192, 16384, 16385, 32768}) {
                    const uint64_t need = Prefill::bytes_needed(g, ss, T);
                    if (need < prev_need) {
                        ++fails;
                        std::printf("  FAIL non-monotone bytes_needed layout=%s kv_mode=%d stream_min=%lld ring=%d T=%lld: %llu < %llu\n",
                                    mode.c_str(), kv_mode, (long long) stream_min, ring, (long long) T,
                                    (unsigned long long) need, (unsigned long long) prev_need);
                    }
                    prev_need = need;
                    for (bool tp : {false, true}) for (bool src : {true, false}) {
                        if (mode == "fused" && !src) continue;   // the fused buffers are a streamed pack's
                        uint64_t used = 0, cap = 0;
                        const bool ok = Prefill::layout_fits(g, ss, T, src, &used, &cap, tp);
                        ++cases;
                        if (cap >= used) worst_headroom = std::min<uint64_t>(worst_headroom, cap - used);
                        if (!ok) {
                            ++fails;
                            std::printf("  FAIL layout=%s kv_mode=%d hc_bf16=%d stream_min=%lld ring=%d T=%lld src=%d tp=%d: used %llu of %llu\n",
                                        mode.c_str(), kv_mode, (int) g.hc_bf16, (long long) stream_min, ring, (long long) T, (int) src, (int) tp,
                                        (unsigned long long) used, (unsigned long long) cap);
                        }
                    }
                }
            }
        }
        if (mode == "nvfp4") {
            Prefill::set_ring_depth(384);
            Prefill::set_stream_all_min(1024);
            const uint64_t b1024 = Prefill::bytes_needed(g, ss, 18688);
            Prefill::set_stream_all_min(6144);
            const uint64_t b6144 = Prefill::bytes_needed(g, ss, 18688);
            ++cases;
            if (b6144 != b1024) {
                ++fails;
                std::printf("  FAIL nvfp4 fp4_fused bytes_needed depends on stream_min: %llu (6144) vs %llu (1024)\n",
                            (unsigned long long) b6144, (unsigned long long) b1024);
            }
        }
        ss.qsa_states = nullptr;
    }
    {   // with an adapter on routed experts every chunk may run them unfused: FP32 gate, up, hidden and down rows
        basalt::core::SessionState ss;
        basalt::core::QsaState qs;
        qs.max_cells = 300000;
        qs.kv_int8 = true;
        ss.qsa_states = &qs;
        g.adapter_rank = 64;
        Prefill::set_ring_depth(256);
        Prefill::set_stream_all_min(2048);
        Prefill::set_adapted_experts(true);
        for (int64_t T : {2048, 16384}) {
            (void) Prefill::bytes_needed(g, ss, T);   // (takes the model's sizes)
            using namespace basalt::prefill::detail;
            const uint64_t need = moe_set_bytes((size_t) T, g.n_expert, fused_layout((size_t) T, true), fp4_fused_layout((size_t) T, true));
            const uint64_t rows = (uint64_t) T * 10 * (3 * 640 + 2560) * 4;
            uint64_t used = 0, cap = 0;
            ++cases;
            if ((mode == "fused" || mode == "kquant") && (need < rows || !Prefill::layout_fits(g, ss, T, true, &used, &cap, false))) {
                ++fails;
                std::printf("  FAIL layout=%s T=%lld with adapted experts: the MoE half holds %llu bytes, the rows alone take %llu\n", mode.c_str(), (long long) T,
                            (unsigned long long) need, (unsigned long long) rows);
            }
        }
        Prefill::set_adapted_experts(false);
        ss.qsa_states = nullptr;
    }
    {   // dense STQ-Trellis (meta.dense_stq) with native_dense == false and no adapter: yn, stq_out, stq_x, and
        // stq_scr must be counted in bytes_needed and fit inside layout_fits, with per-card WeightTable isolation.
        basalt::core::ModelGeometry gd;
        gd.native_dense = false;
        gd.adapter_rank = 0;
        gd.dense_stq = true;
        gd.dense_stq_max_in = 6144;
        gd.dense_stq_max_out = 10240;
        gd.dense_stq_max_ff = 640;
        basalt::core::ModelGeometry gplain;
        gplain.native_dense = false;
        gplain.adapter_rank = 0;
        basalt::core::SessionState ss;
        basalt::core::QsaState qs;
        qs.max_cells = 300000;
        qs.kv_int8 = true;
        ss.qsa_states = &qs;
        basalt::core::WeightTable wt;
        basalt::core::WeightTableFixture::put(wt, "blk.0.ssm_out.weight", 6144, 2560);
        basalt::core::WeightTableFixture::put(wt, "blk.0.attn_qkv.weight", 2560, 10240);
        basalt::core::WeightTableFixture::put(wt, "blk.0.ffn_gate_shexp.weight", 2560, 640);
        wt.set_stq("blk.0.ssm_out.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 32, 16, nullptr);
        wt.set_stq("blk.0.attn_qkv.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 32, 16, nullptr);
        wt.set_stq("blk.0.ffn_gate_shexp.weight", (const uint8_t*) 1, (const uint16_t*) 1, (const uint16_t*) 1, 32, 16, nullptr);
        Prefill::set_ring_depth(256);
        Prefill::set_stream_all_min(2048);
        uint64_t prev_stq = 0;
        for (int64_t T : {256, 1024, 4096, 16384, 65536}) {
            const uint64_t b_plain = Prefill::bytes_needed(gplain, ss, T);
            const uint64_t b_geo = Prefill::bytes_needed(gd, ss, T);
            const uint64_t b_card0 = Prefill::bytes_needed(gd, ss, T, false, &wt, 0, 24);
            const uint64_t b_card1 = Prefill::bytes_needed(gd, ss, T, false, &wt, 24, 48);
            uint64_t used = 0, cap = 0;
            const bool fit_geo = Prefill::layout_fits(gd, ss, T, true, &used, &cap, false);
            const bool fit_c0 = Prefill::layout_fits(gd, ss, T, true, &used, &cap, false, &wt, 0, 24);
            const bool fit_c1 = Prefill::layout_fits(gd, ss, T, true, &used, &cap, false, &wt, 24, 48);
            ++cases;
            if (b_geo < prev_stq || b_geo <= b_plain || b_card0 != b_geo || b_card1 != b_plain ||
                !fit_geo || !fit_c0 || !fit_c1) {
                ++fails;
                std::printf("  FAIL dense_stq layout=%s T=%lld plain=%llu geo=%llu c0=%llu c1=%llu fit=%d/%d/%d\n",
                            mode.c_str(), (long long) T, (unsigned long long) b_plain, (unsigned long long) b_geo,
                            (unsigned long long) b_card0, (unsigned long long) b_card1, (int) fit_geo, (int) fit_c0,
                            (int) fit_c1);
            }
            prev_stq = b_geo;
        }
        ss.qsa_states = nullptr;
    }
    std::printf("layout %s: %d cases, %d failed, least headroom %llu B\n", mode.c_str(), cases, fails,
                (unsigned long long) (worst_headroom == ~0ull ? 0 : worst_headroom));
    return fails ? 1 : 0;
}
