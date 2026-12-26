// prefill_layout_test - the prompt path's buffer layout against its sizing, without allocating device memory.
// `Prefill::bytes_needed` counts every buffer `init` carves, and the attention half's, the MoE half's and the
// hyper-connection rows' scratch share one region sized as the largest of them; `Prefill::layout_fits` carves the
// same sequence over a region of exactly that count and fails when a buffer or an aliased set overruns it.  Swept over
// chunk sizes around every threshold (the FP4 minimum, the streamed walk, the largest chunk), with and without an
// expert source, a resident and a streamed KV, the ring depths, and BF16 or 8-bit hyper-connection matrices;
// `layout_fits` also fails when the hc read that sums the MoE combine writes over the combine's inputs.  The expert
// layout is process-wide, so the layout is the argument: nvfp4 (every layer NVFP4 with a tail: the FP4 path), mixed
// (NVFP4 and K-quant layers), kquant (Q4_K / Q5_1), fused (Q4_K / IQ4_NL: every layer on the fused kernels), q2 (no
// native layout, as in the IQ and Q2_0 packs) and stq (v8 mixed PAIR1 rates n = 24, 32, 48, 56 at 2048 x 512, 256
// experts).  Needs a CUDA device for the MMQ plan (exit 77 without).
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "models/qwen4exp/prefill/layout.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace cpu = basalt::kernels::cpu;
using basalt::prefill::Prefill;

constexpr int kNvfp4 = 40, kQ4K = 12, kQ51 = 7, kIq4Nl = 20;

bool load_layout(const std::string& mode, const basalt::core::ModelGeometry& g, std::string& err) {
    if (mode == "q2") return true;   // no layout: the IQ and Q2_0 packs'
    std::ostringstream t;
    if (mode == "stq") {
        t << "# experts v8: test\n";
        const int rates[4] = {24, 32, 48, 56};
        uint64_t off = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const int gt0 = cpu::stq_pair_type_from_n(rates[0]);
            const int dt0 = cpu::stq_pair_type_from_n(rates[0]);
            cpu::NativeFmt f0;
            if (!cpu::native_fmt(gt0, dt0, g.n_embd, g.n_ff, f0, err)) return false;
            uint64_t maxb = 0;
            for (int r : rates) {
                const int gt = cpu::stq_pair_type_from_n(r), dt = cpu::stq_pair_type_from_n(r);
                cpu::NativeFmt f;
                if (!cpu::native_fmt(gt, dt, g.n_embd, g.n_ff, f, err)) return false;
                maxb = std::max<uint64_t>(maxb, f.bytes);
            }
            t << l << ' ' << gt0 << ' ' << dt0 << ' ' << off << ' ' << maxb << ' ' << gt0 << '\n';
            uint64_t layer_sum = 0;
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const int r = rates[(size_t) (e % 4)];
                const int gt = cpu::stq_pair_type_from_n(r), dt = cpu::stq_pair_type_from_n(r);
                cpu::NativeFmt f;
                if (!cpu::native_fmt(gt, dt, g.n_embd, g.n_ff, f, err)) return false;
                t << "e " << l << ' ' << e << ' ' << gt << ' ' << dt << ' ' << gt << ' ' << f.bytes << '\n';
                layer_sum += f.bytes;
            }
            off += layer_sum;
        }
        return cpu::expert_layout_load_text(t.str(), g.n_layers, g.n_expert, err, g.n_embd, g.n_ff);
    }
    t << "# experts v6: test\n";
    uint64_t off = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        int gt = kNvfp4, dt = kNvfp4;
        if (mode == "kquant") { gt = kQ4K; dt = kQ51; }
        if (mode == "fused") { gt = kQ4K; dt = kIq4Nl; }
        if (mode == "mixed" && l % 2 == 1) { gt = kQ4K; dt = kQ51; }
        cpu::NativeFmt f;
        if (!cpu::native_fmt(gt, dt, g.n_embd, g.n_ff, f, err)) return false;
        t << l << ' ' << gt << ' ' << dt << ' ' << off << ' ' << f.bytes << '\n';
        off += f.bytes * (uint64_t) g.n_expert;
    }
    return cpu::expert_layout_load_text(t.str(), g.n_layers, g.n_expert, err, g.n_embd, g.n_ff);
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
    if (mode == "stq") {
        basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kMoeShape;
        g.n_embd = 2048;
        g.n_ff = 512;
        g.n_expert = 256;
    }
    std::string err;
    if (!load_layout(mode, g, err)) {
        std::printf("layout %s: %s\n", mode.c_str(), err.c_str());
        return 1;
    }
    int fails = 0, cases = 0;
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
            const uint64_t rows = (uint64_t) T * 10 * (3 * (uint64_t) g.n_ff + (uint64_t) g.n_embd) * 4;
            uint64_t used = 0, cap = 0;
            ++cases;
            if ((mode == "fused" || mode == "kquant" || mode == "stq") &&
                (need < rows || !Prefill::layout_fits(g, ss, T, true, &used, &cap, false))) {
                ++fails;
                std::printf("  FAIL layout=%s T=%lld with adapted experts: the MoE half holds %llu bytes, the rows alone take %llu\n", mode.c_str(), (long long) T,
                            (unsigned long long) need, (unsigned long long) rows);
            }
        }
        Prefill::set_adapted_experts(false);
        ss.qsa_states = nullptr;
    }
    std::printf("layout %s: %d cases, %d failed, least headroom %llu B\n", mode.c_str(), cases, fails,
                (unsigned long long) (worst_headroom == ~0ull ? 0 : worst_headroom));
    return fails ? 1 : 0;
}
