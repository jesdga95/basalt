// src/models/deepseek41/dspark_parity_batch.cpp - the DSpark parity program's batched-kernel checks.
#include "dspark_parity_util.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/cpu/fitq_cpu.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/fitq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/deepseek41/kernels.hpp"
#include "models/deepseek41/dspark.hpp"
#include "models/deepseek41/dspark_kernels.hpp"
#include "models/deepseek41/kernels/test_util.hpp"
#include "models/deepseek41/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <vector>

using namespace basalt::models::deepseek41;
using dstest::check;
using dstest::Dev;

namespace dspark_parity_detail {

void dspark_parity_batch(std::mt19937& rng, std::normal_distribution<float>& nd, cudaEvent_t e0, cudaEvent_t e1, const dstest::Dev<uint8_t>& dg, const dstest::Dev<uint8_t>& du, const dstest::Dev<uint8_t>& dd, cudaStream_t qs, int kV, const dstest::Dev<uint16_t>& dw2, const dstest::Dev<float>& dcw) {
    constexpr int kS = kDsparkMaxBatchSlots;
    constexpr int kMetaStride = 4 * kT + kT * kT + 2;

    // 1. dspark_block_inputs_batch vs kS x dspark_block_inputs
    {
        std::vector<int32_t> hmeta((size_t) kS * kMetaStride);
        std::vector<float> hemb((size_t) kS * kIn), hmask((size_t) 4 * (kT - 1) * kIn);
        for (float& v : hemb) v = nd(rng);
        for (float& v : hmask) v = nd(rng);
        for (int s = 0; s < kS; ++s) {
            int32_t* m = hmeta.data() + (size_t) s * kMetaStride;
            const int pos0 = 100 + s * 37;
            for (int t = 0; t < kT; ++t) {
                m[t] = pos0 + t;
                m[kT + t] = pos0 - (s * 7);
                m[2 * kT + t] = s * 7;
                m[3 * kT + t] = kT;
                for (int j = 0; j < kT; ++j) m[4 * kT + t * kT + j] = j;
            }
            m[4 * kT + kT * kT] = 1 + (s % kT);
            m[4 * kT + kT * kT + 1] = (s + 1) * 13;
        }
        Dev<int32_t> dmeta_in(hmeta), dmeta_b((size_t) kS * kMetaStride), dpos_b((size_t) kS * kT),
            dsel_b((size_t) kS * kT * kT), dlive_b(kS), dtok_b((size_t) kS * (kT + 1));
        Dev<float> demb(hemb), dmask(hmask), dx_b((size_t) kS * kT * 4 * kIn), dcur_b((size_t) kS * kT * kIn);
        dspark_block_inputs_batch(dmeta_in.p, kMetaStride, kS, demb.p, dmask.p, kIn, kT, dmeta_b.p, dpos_b.p,
                                  dsel_b.p, dlive_b.p, dtok_b.p, dx_b.p, dcur_b.p, qs);
        Dev<int32_t> dmeta_ref((size_t) kS * kMetaStride);
        Dev<float> dx_ref((size_t) kS * kT * 4 * kIn), dcur_ref((size_t) kS * kT * kIn);
        for (int s = 0; s < kS; ++s) {
            dspark_block_inputs(dmeta_in.p + (size_t) s * kMetaStride, kMetaStride, demb.p + (size_t) s * kIn,
                                dmask.p, kIn, kT, dmeta_ref.p + (size_t) s * kMetaStride,
                                dx_ref.p + (size_t) s * kT * 4 * kIn, dcur_ref.p + (size_t) s * kT * kIn, qs);
        }
        check(cudaStreamSynchronize(qs), "batch block inputs");
        const auto got_meta = dmeta_b.down(), ref_meta = dmeta_ref.down();
        const auto got_pos = dpos_b.down(), got_sel = dsel_b.down(), got_live = dlive_b.down(),
                   got_tok = dtok_b.down();
        const auto got_x = dx_b.down(), ref_x = dx_ref.down(), got_cur = dcur_b.down(), ref_cur = dcur_ref.down();
        bool ok = got_meta == ref_meta && got_x == ref_x && got_cur == ref_cur;
        for (int s = 0; s < kS && ok; ++s) {
            const int32_t* m = hmeta.data() + (size_t) s * kMetaStride;
            for (int t = 0; t < kT; ++t) ok = ok && got_pos[(size_t) s * kT + t] == m[t];
            for (int j = 0; j < kT * kT; ++j) ok = ok && got_sel[(size_t) s * kT * kT + j] == m[4 * kT + j];
            ok = ok && got_live[(size_t) s] == m[4 * kT + kT * kT];
            ok = ok && got_tok[(size_t) s * (kT + 1)] == m[4 * kT + kT * kT + 1];
        }
        std::printf("%-22s %s\n", "batch block inputs", ok ? "bitwise" : "FAIL");
        if (!ok) ++failures;

        // 2. dspark_compact_rows (S=8, 5 -> 3 rows/slot)
        constexpr int kDstRows = 3;
        Dev<float> dcomp((size_t) kS * kDstRows * kIn);
        dspark_compact_rows(dcur_b.p, kS, kT, kDstRows, kIn, dcomp.p, qs);
        check(cudaStreamSynchronize(qs), "compact rows");
        const auto comp = dcomp.down();
        bool cok = true;
        for (int s = 0; s < kS && cok; ++s)
            for (int t = 0; t < kDstRows && cok; ++t)
                cok = std::memcmp(comp.data() + ((size_t) s * kDstRows + t) * kIn,
                                  got_cur.data() + ((size_t) s * kT + t) * kIn, (size_t) kIn * sizeof(float)) == 0;
        std::printf("%-22s %s\n", "batch compact rows", cok ? "bitwise" : "FAIL");
        if (!cok) ++failures;
    }

    // 3. dspark_moe_gate_up & dspark_moe_down with per-slot live_stride
    {
        constexpr int kMS = 4;
        const std::vector<int32_t> live_per_slot = {1, 3, 5, 2};
        std::vector<float> bx((size_t) kMS * kT * kIn);
        for (float& v : bx) v = nd(rng);
        std::vector<int32_t> bids((size_t) kMS * kT * kK);
        for (int32_t& id : bids) id = (int32_t) (rng() % kE);
        Dev<float> dbx(bx), bdout((size_t) kMS * kT * kK * kOut), sdout((size_t) kMS * kT * kK * kOut);
        Dev<int32_t> dbid(bids), dlive_s(live_per_slot);
        Dev<uint8_t> dbxq(basalt::kernels::native_q8_1_bytes(kIn, kMS * kT)),
            bdhq(basalt::kernels::native_q8_1_bytes(kMS * kT * kK * kFF, 1)),
            sdhq(basalt::kernels::native_q8_1_bytes(kMS * kT * kK * kFF, 1));
        basalt::kernels::native_quantize_q8_1(dbx.p, dbxq.p, kIn, kMS * kT, qs);
        dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dbxq.p, dbid.p, kMS * kT, kK, 10.f, dlive_s.p, bdhq.p, qs, kT);
        dspark_moe_down(dd.p, kFF, kOut, bdhq.p, dbid.p, kMS * kT, kK, dlive_s.p, bdout.p, qs, kT);
        const size_t xq_slot = basalt::kernels::native_q8_1_bytes(kIn, kT);
        const size_t hq_slot = basalt::kernels::native_q8_1_bytes(kT * kK * kFF, 1);
        for (int s = 0; s < kMS; ++s) {
            dspark_moe_gate_up(dg.p, du.p, kIn, kFF, dbxq.p + (size_t) s * xq_slot, dbid.p + (size_t) s * kT * kK,
                               kT, kK, 10.f, dlive_s.p + s, sdhq.p + (size_t) s * hq_slot, qs);
            dspark_moe_down(dd.p, kFF, kOut, sdhq.p + (size_t) s * hq_slot, dbid.p + (size_t) s * kT * kK, kT, kK,
                            dlive_s.p + s, sdout.p + (size_t) s * kT * kK * kOut, qs);
        }
        check(cudaStreamSynchronize(qs), "batch moe live");
        const auto bo = bdout.down(), so = sdout.down();
        bool mok = bo == so;
        // Also verify grouped cp.async MoE with per-slot live_stride (S=4, pairs=60 -> block grouping path)
        Dev<uint8_t> bgws(dspark_moe_group_workspace_bytes()), gdhq(bdhq.n);
        Dev<float> gdout(bdout.n);
        check(cudaMemset(gdout.p, 0x55, gdout.n * sizeof(float)), "gdout poison");
        dspark_moe_group(dbid.p, kMS * kT, kK, dlive_s.p, kT, bgws.p, qs);
        dspark_moe_gate_up_grouped(dg.p, du.p, kIn, kFF, dbxq.p, bgws.p, kMS * kT * kK, 10.f, gdhq.p, qs);
        dspark_moe_down_grouped(dd.p, kFF, kOut, gdhq.p, bgws.p, kMS * kT * kK, true, gdout.p, qs);
        check(cudaStreamSynchronize(qs), "batch grouped moe live");
        mok = mok && gdout.down() == so;
        std::printf("%-22s %s\n", "batch moe live_stride", mok ? "bitwise" : "FAIL");
        if (!mok) ++failures;
    }

    // 4. Batched Markov gather + bias + conf + argmax vs solo, plus CUDA graph capture & microbench
    {
        constexpr int kSteps = 3;
        std::vector<float> blogits((size_t) kS * kSteps * kV);
        for (float& v : blogits) v = nd(rng);
        // Plant exact ties across blocks on slot 3, step 1
        for (int idx : {17, 256 + 17, 4096 + 5, 65536 + 9, kV - 1})
            blogits[((size_t) 3 * kSteps + 1) * kV + idx] = 100.0f;
        std::vector<float> bhcout((size_t) kS * kT * kIn);
        for (float& v : bhcout) v = nd(rng);
        std::vector<int32_t> btok((size_t) kS * (kT + 1), 0);
        for (int s = 0; s < kS; ++s) btok[(size_t) s * (kT + 1)] = s % 8;

        Dev<float> dblog(blogits), dbhc(bhcout), dbw1p((size_t) kSteps * kS * 256), dbcol((size_t) kS * kV),
            dbconf((size_t) kS * kT);
        Dev<int32_t> dbtok(btok);
        Dev<uint8_t> dam_ws_b(dspark_argmax_batch_workspace_bytes(kS));
        check(cudaMemset(dam_ws_b.p, 0, dam_ws_b.n), "am_ws_b zero");

        // Capture batched Markov head steps into a ThreadLocal CUDA graph and run it (dw2 has kV rows of bf16[256])
        cudaGraph_t mg = nullptr;
        cudaGraphExec_t mge = nullptr;
        check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "markov batch capture begin");
        for (int i = 0; i < kSteps; ++i) {
            float* wi = dbw1p.p + (size_t) i * kS * 256;
            dspark_markov_gather_batch(dw2.p, dbtok.p, kT + 1, i, kS, wi, qs);
            dspark_conf_batch(dcw.p, dbhc.p, kT, i, wi, kIn, kS, kT, dbconf.p, qs);
            dspark_markov_bias_batch(dw2.p, wi, dblog.p, kV, kS, kSteps, i, dbcol.p, qs);
            dspark_argmax_batch(dbcol.p, kV, kS, dbtok.p, kT + 1, i + 1, dam_ws_b.p, qs);
        }
        check(cudaStreamEndCapture(qs, &mg), "markov batch capture end");
        check(cudaGraphInstantiateWithFlags(&mge, mg, 0), "markov batch instantiate");
        cudaGraphDestroy(mg);
        check(cudaGraphLaunch(mge, qs), "markov batch launch");
        check(cudaStreamSynchronize(qs), "markov batch sync");
        cudaGraphExecDestroy(mge);

        // Solo reference over each slot and step
        Dev<float> sw1p(256), scol(kV), sconf(1);
        Dev<int32_t> stok(kT + 1);
        Dev<uint8_t> sam_ws(argmax_workspace_bytes());
        check(cudaMemset(sam_ws.p, 0, sam_ws.n), "sam_ws zero");
        const auto got_tok = dbtok.down();
        const auto got_w1p_all = dbw1p.down();
        const auto got_conf = dbconf.down(), got_col_last = dbcol.down();
        bool ok = true;
        for (int s = 0; s < kS && ok; ++s) {
            std::vector<int32_t> init_tok(kT + 1, 0);
            init_tok[0] = btok[(size_t) s * (kT + 1)];
            check(basalt::core::device_copy(stok.p, init_tok.data(), (kT + 1) * sizeof(int32_t),
                                            cudaMemcpyHostToDevice),
                  "solo tok h2d");
            for (int i = 0; i < kSteps; ++i) {
                dspark_markov_gather(dw2.p, stok.p + i, sw1p.p, qs);
                dspark_conf(dcw.p, dbhc.p + ((size_t) s * kT + i) * kIn, sw1p.p, kIn, sconf.p, qs);
                dspark_markov_bias(dw2.p, sw1p.p, dblog.p + ((size_t) s * kSteps + i) * kV, kV, scol.p, qs);
                argmax_index(scol.p, kV, stok.p + i + 1, sam_ws.p, qs);
                check(cudaStreamSynchronize(qs), "solo markov step");
                const auto ref_w1p = sw1p.down();
                ok = ok && std::memcmp(ref_w1p.data(), got_w1p_all.data() + ((size_t) i * kS + s) * 256,
                                       256 * sizeof(float)) == 0;
                const float ref_c = sconf.down()[0];
                ok = ok && std::memcmp(&ref_c, &got_conf[(size_t) s * kT + i], sizeof(float)) == 0;
                if (i == kSteps - 1) {
                    const auto ref_col = scol.down();
                    ok = ok && std::memcmp(ref_col.data(), got_col_last.data() + (size_t) s * kV,
                                           (size_t) kV * sizeof(float)) == 0;
                }
            }
            const auto ref_tok = stok.down();
            for (int i = 0; i <= kSteps; ++i)
                ok = ok && ref_tok[(size_t) i] == got_tok[(size_t) s * (kT + 1) + i];
        }
        std::printf("%-22s %s\n", "batch markov+argmax", ok ? "bitwise" : "FAIL");
        if (!ok) ++failures;

        // 4b. Fused batched Markov + conf + argmax and bias_conf across S = 1..8 (device and host-mapped w1)
        struct MappedU16 {
            uint16_t* host = nullptr;
            uint16_t* dev = nullptr;
            explicit MappedU16(size_t elems, const uint16_t* dev_src) {
                check(cudaHostAlloc((void**) &host, elems * sizeof(uint16_t),
                                    cudaHostAllocMapped | cudaHostAllocPortable),
                      "batch w1 mapped alloc");
                check(cudaHostGetDevicePointer((void**) &dev, host, 0), "batch w1 mapped devptr");
                check(cudaMemcpy(host, dev_src, elems * sizeof(uint16_t), cudaMemcpyDeviceToHost), "batch w1 copy");
            }
            ~MappedU16() {
                if (host) cudaFreeHost(host);
            }
        } mw1((size_t) kV * 256, dw2.p);
        {
            Dev<float> dchp_b((size_t) kS * kT * 256), dfconf((size_t) kS * kT), dfcol((size_t) kS * kV);
            Dev<uint8_t> dfws(dspark_markov_workspace_bytes());
            check(cudaMemset(dfws.p, 0, dfws.n), "fws zero");
            bool fok = true;
            uint64_t fnv_dev = 0, fnv_mapped = 0;
            for (int mapped = 0; mapped < 2; ++mapped) {
                const uint16_t* w1_ptr = mapped ? mw1.dev : dw2.p;
                uint64_t h = 1469598103934665603ull;
                const auto feed = [&](const void* ptr, size_t bytes) {
                    const auto* p = static_cast<const uint8_t*>(ptr);
                    for (size_t i = 0; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
                };
                for (int ns : {1, 2, 3, 4, 5, 6, 7, 8}) {
                    Dev<int32_t> dftok(btok);
                    check(cudaMemset(dfconf.p, 0, dfconf.n * sizeof(float)), "fconf zero");
                    cudaGraph_t fg = nullptr;
                    cudaGraphExec_t fge = nullptr;
                    check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "fused batch capture begin");
                    dspark_conf_h(dcw.p, dbhc.p, kT, kSteps, kIn, ns, kT, dchp_b.p, qs);
                    dspark_markov_stage_w1(w1_ptr, dftok.p, kT + 1, 0, ns, dfws.p, qs);
                    for (int i = 0; i < kSteps; ++i) {
                        dspark_markov_step_greedy_batch(i + 1 < kSteps ? w1_ptr : nullptr, dw2.p, dblog.p,
                                                        dcw.p + kIn, dchp_b.p, dftok.p, kT + 1, i, kV, ns, kSteps, kT,
                                                        dfconf.p, dfws.p, qs);
                    }
                    check(cudaStreamEndCapture(qs, &fg), "fused batch capture end");
                    check(cudaGraphInstantiateWithFlags(&fge, fg, 0), "fused batch instantiate");
                    cudaGraphDestroy(fg);
                    check(cudaGraphLaunch(fge, qs), "fused batch launch");
                    check(cudaStreamSynchronize(qs), "fused batch sync");
                    cudaGraphExecDestroy(fge);

                    const auto ft = dftok.down();
                    const auto fc = dfconf.down();
                    for (int s = 0; s < ns && fok; ++s) {
                        for (int i = 0; i <= kSteps && fok; ++i) {
                            fok = ft[(size_t) s * (kT + 1) + i] == got_tok[(size_t) s * (kT + 1) + i];
                            feed(&ft[(size_t) s * (kT + 1) + i], sizeof(int32_t));
                        }
                        for (int i = 0; i < kSteps && fok; ++i) {
                            fok = std::memcmp(&fc[(size_t) s * kT + i], &got_conf[(size_t) s * kT + i],
                                              sizeof(float)) == 0;
                            feed(&fc[(size_t) s * kT + i], sizeof(float));
                        }
                    }
                    // Also verify staged dspark_markov_bias_conf_batch on the last step against got_col_last
                    dspark_markov_stage_w1(w1_ptr, dftok.p, kT + 1, kSteps - 1, ns, dfws.p, qs);
                    dspark_markov_bias_conf_batch(dw2.p, dblog.p, dcw.p + kIn, dchp_b.p, kSteps - 1, kV, ns, kSteps,
                                                  kT, dfcol.p, dfconf.p, dfws.p, qs);
                    check(cudaStreamSynchronize(qs), "fused batch bias_conf");
                    const auto fcol = dfcol.down(), fc2 = dfconf.down();
                    for (int s = 0; s < ns && fok; ++s) {
                        fok = std::memcmp(fcol.data() + (size_t) s * kV, got_col_last.data() + (size_t) s * kV,
                                          (size_t) kV * sizeof(float)) == 0;
                        fok = fok && std::memcmp(&fc2[(size_t) s * kT + (kSteps - 1)],
                                                 &got_conf[(size_t) s * kT + (kSteps - 1)], sizeof(float)) == 0;
                    }
                }
                (mapped ? fnv_mapped : fnv_dev) = h;
            }
            fok = fok && fnv_dev == fnv_mapped;
            std::printf("%-22s %s (fnv=%016llx mapped=%016llx)\n", "batch markov fused", fok ? "bitwise" : "FAIL",
                        (unsigned long long) fnv_dev, (unsigned long long) fnv_mapped);
            if (!fok) ++failures;

            // 4c. Microbench: 3-step graph-captured fused Markov greedy (VRAM vs mapped host w1, solo & S=8)
            {
                constexpr int kFReps = 50;
                auto bench_fused = [&](const char* label, const uint16_t* w1_ptr, int ns) {
                    Dev<int32_t> bt(btok);
                    cudaGraph_t bg = nullptr;
                    cudaGraphExec_t bge = nullptr;
                    check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "mb cap begin");
                    dspark_markov_stage_w1(w1_ptr, bt.p, kT + 1, 0, ns, dfws.p, qs);
                    for (int i = 0; i < kSteps; ++i) {
                        if (ns == 1) {
                            dspark_markov_step_greedy(i + 1 < kSteps ? w1_ptr : nullptr, dw2.p,
                                                      dblog.p + (size_t) i * kV, dcw.p + kIn,
                                                      dchp_b.p + (size_t) i * 256, kV, bt.p + i + 1, dfconf.p + i,
                                                      dfws.p, qs);
                        } else {
                            dspark_markov_step_greedy_batch(i + 1 < kSteps ? w1_ptr : nullptr, dw2.p, dblog.p,
                                                            dcw.p + kIn, dchp_b.p, bt.p, kT + 1, i, kV, ns, kSteps, kT,
                                                            dfconf.p, dfws.p, qs);
                        }
                    }
                    check(cudaStreamEndCapture(qs, &bg), "mb cap end");
                    check(cudaGraphInstantiateWithFlags(&bge, bg, 0), "mb inst");
                    cudaGraphDestroy(bg);
                    for (int r = 0; r < 5; ++r) check(cudaGraphLaunch(bge, qs), "mb warm");
                    check(cudaStreamSynchronize(qs), "mb warm sync");
                    check(cudaEventRecord(e0, qs), "mb e0");
                    for (int r = 0; r < kFReps; ++r) check(cudaGraphLaunch(bge, qs), "mb launch");
                    check(cudaEventRecord(e1, qs), "mb e1");
                    check(cudaEventSynchronize(e1), "mb sync");
                    float ms = 0.0f;
                    check(cudaEventElapsedTime(&ms, e0, e1), "mb elapsed");
                    cudaGraphExecDestroy(bge);
                    const double us_step = (double) ms * 1000.0 / (kFReps * kSteps);
                    const double bytes_step = (double) kV * (256.0 * 2.0 + (double) ns * 4.0);
                    std::printf("bench: %-26s %6.2f us/step (%6.0f GB/s, L2-warm)\n", label, us_step,
                                bytes_step / (us_step * 1e-6) / 1e9);
                };
                bench_fused("fused solo VRAM w1", dw2.p, 1);
                bench_fused("fused solo mapped w1", mw1.dev, 1);
                bench_fused("fused S=8  VRAM w1", dw2.p, kS);
                bench_fused("fused S=8  mapped w1", mw1.dev, kS);
            }
        }

        // 5. dspark_sample_batch (mixed greedy + stochastic slots, graph-captured) vs solo dspark_sample_row
        {
            constexpr int kSS = 4;
            std::vector<DsparkDrawMeta> smeta(kSS);
            smeta[0] = {100, 42ull, 64, 1, 0.7f, 0.95f, 0.05f};
            smeta[1] = {200, 0ull, 1, 1, 0.0f, 1.0f, 0.0f};   // greedy slot in mixed batch
            smeta[2] = {300, 999ull, 32, 2, 1.1f, 0.85f, 0.02f};
            smeta[3] = {400, 777ull, 16, 1, 0.8f, 1.0f, 0.0f};
            Dev<DsparkDrawMeta> dsmeta_b(smeta);
            Dev<int32_t> dbtok_s((size_t) kSS * (kT + 1)), dbqids((size_t) kSS * kSteps * kDsparkQMax);
            Dev<float> dbqp((size_t) kSS * kSteps * kDsparkQMax);
            Dev<uint8_t> dsws_b((size_t) kSS * dspark_sample_workspace_bytes());
            cudaGraph_t bsg = nullptr;
            cudaGraphExec_t bsge = nullptr;
            check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeThreadLocal), "sample batch capture begin");
            dspark_sample_batch(dbcol.p, kV, dsmeta_b.p, 1, kSS, dbtok_s.p, kT + 1, kSteps, dbqids.p, dbqp.p,
                                dsws_b.p, qs);
            check(cudaStreamEndCapture(qs, &bsg), "sample batch capture end");
            check(cudaGraphInstantiateWithFlags(&bsge, bsg, 0), "sample batch instantiate");
            cudaGraphDestroy(bsg);
            check(cudaGraphLaunch(bsge, qs), "sample batch launch");
            check(cudaStreamSynchronize(qs), "sample batch sync");
            cudaGraphExecDestroy(bsge);
            const auto btok_s = dbtok_s.down(), bqids = dbqids.down();
            const auto bqp = dbqp.down();

            Dev<int32_t> spick(1), sqids(kDsparkQMax);
            Dev<float> sqp(kDsparkQMax);
            Dev<DsparkDrawMeta> sm1(1);
            bool sok = true;
            for (int s = 0; s < kSS && sok; ++s) {
                check(basalt::core::device_copy(sm1.p, &smeta[(size_t) s], sizeof(DsparkDrawMeta),
                                                cudaMemcpyHostToDevice),
                      "sm1 h2d");
                dspark_sample_row(dbcol.p + (size_t) s * kV, kV, sm1.p, 1, spick.p, sqids.p, sqp.p, dsws_b.p, qs);
                check(cudaStreamSynchronize(qs), "solo sample");
                const size_t qoff = ((size_t) s * kSteps + 1) * kDsparkQMax;
                sok = sok && spick.down()[0] == btok_s[(size_t) s * (kT + 1) + 2];
                const auto rids = sqids.down();
                const auto rp = sqp.down();
                sok = sok && std::memcmp(rids.data(), bqids.data() + qoff, kDsparkQMax * sizeof(int32_t)) == 0;
                sok = sok && std::memcmp(rp.data(), bqp.data() + qoff, kDsparkQMax * sizeof(float)) == 0;
            }
            std::printf("%-22s %s\n", "batch sample mixed", sok ? "bitwise" : "FAIL");
            if (!sok) ++failures;
        }

        // 6. Microbench: serial 8 x markov_bias vs 1 x markov_bias_batch (S=8)
        {
            constexpr int kMReps = 20;
            for (int r = 0; r < 3; ++r)
                dspark_markov_bias_batch(dw2.p, dbw1p.p, dblog.p, kV, kS, kSteps, 0, dbcol.p, qs);
            cudaEventRecord(e0, qs);
            for (int r = 0; r < kMReps; ++r)
                for (int s = 0; s < kS; ++s)
                    dspark_markov_bias(dw2.p, dbw1p.p + (size_t) s * 256, dblog.p + (size_t) s * kSteps * kV, kV,
                                       dbcol.p + (size_t) s * kV, qs);
            cudaEventRecord(e1, qs);
            cudaEventSynchronize(e1);
            float ms_serial = 0.0f;
            cudaEventElapsedTime(&ms_serial, e0, e1);
            cudaEventRecord(e0, qs);
            for (int r = 0; r < kMReps; ++r)
                dspark_markov_bias_batch(dw2.p, dbw1p.p, dblog.p, kV, kS, kSteps, 0, dbcol.p, qs);
            cudaEventRecord(e1, qs);
            cudaEventSynchronize(e1);
            float ms_batch = 0.0f;
            cudaEventElapsedTime(&ms_batch, e0, e1);
            std::printf("bench: markov_bias x%d serial %.1f us vs batch %.1f us (%.2fx)\n", kS,
                        1000.0 * ms_serial / kMReps, 1000.0 * ms_batch / kMReps,
                        ms_batch > 0.0f ? ms_serial / ms_batch : 0.0f);
        }
    }

    // 7. FITQ 2.0 (fq4) grouped MoE: accuracy vs CPU ref, live=2, live=0, heavy sharing, PDL + CUDA graph capture
    {
        namespace cpu = basalt::kernels::cpu;
        constexpr int kFq4 = cpu::kFitqTypeBase + 10;   // fq4 (type 250)
        const auto L = basalt::kernels::fitq_expert_layout(kFq4, kFq4, kIn, kFF);
        const size_t tail_b = cpu::fitq_expert_tail_bytes(kIn, kFF);
        const size_t gu_mat_b = L.up_off;
        const size_t dn_mat_b = cpu::fitq_matrix_bytes(kFq4, kFF, kIn);
        const uint32_t unit_u32 = cpu::kFitqCodes[10].default_unit_u32;
        float unit_f = 0.0f;
        std::memcpy(&unit_f, &unit_u32, 4);

        auto fill_u32 = [&](void* p, size_t bytes, uint64_t& st) {
            auto* u = static_cast<uint32_t*>(p);
            const size_t n = bytes / 4;
            for (size_t i = 0; i < n; ++i) {
                st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                u[i] = (uint32_t) (st >> 32);
            }
        };
        auto fill_srow = [&](float* p, size_t n, uint64_t& st) {
            for (size_t i = 0; i < n; ++i) {
                st = st * 6364136223846793005ULL + 1442695040888963407ULL;
                const float r = (float) ((int32_t) (st >> 40)) * (1.0f / 8388608.0f);
                p[i] = 0.01f + 0.02f * std::fabs(r);
            }
        };

        std::vector<uint8_t> exps((size_t) kE * L.bytes, 0);
        uint64_t st = 0xD541F17C2026ULL;
        for (int e = 0; e < kE; ++e) {
            uint8_t* blob = exps.data() + (size_t) e * L.bytes;
            fill_u32(blob, 2 * gu_mat_b + dn_mat_b, st);
            uint8_t* tail = blob + L.bytes - tail_b;
            size_t off = 0;
            fill_srow(reinterpret_cast<float*>(tail + off), (size_t) 2 * kFF, st);
            off += cpu::fitq_align16((size_t) 2 * kFF * 4u);
            fill_srow(reinterpret_cast<float*>(tail + off), (size_t) kIn, st);
            off += cpu::fitq_align16((size_t) kIn * 4u);
            fill_u32(tail + off, cpu::fitq_sign_bytes(kIn), st);
            off += cpu::fitq_sign_bytes(kIn);
            fill_u32(tail + off, cpu::fitq_sign_bytes(2 * kFF), st);
            off += cpu::fitq_sign_bytes(2 * kFF);
            fill_u32(tail + off, cpu::fitq_sign_bytes(kFF), st);
            off += cpu::fitq_sign_bytes(kFF);
            fill_u32(tail + off, cpu::fitq_sign_bytes(kIn), st);
            off += cpu::fitq_sign_bytes(kIn);
            float* units = reinterpret_cast<float*>(tail + off);
            units[0] = unit_f;
            units[1] = unit_f;
            units[2] = 0.0f;
            units[3] = 0.0f;
        }

        std::vector<float> hx((size_t) kT * kIn);
        for (float& v : hx) v = 0.3f * nd(rng);
        std::vector<int32_t> hids(kT * kK);
        for (int p = 0; p < kT * kK; ++p) hids[p] = (int32_t) (rng() % kE);

        cpu::NativeFmt fmt{};
        fmt.gu_type = kFq4;
        fmt.up_type = kFq4;
        fmt.d_type = kFq4;
        fmt.n_embd = kIn;
        fmt.n_ff = kFF;
        fmt.gu_row = L.gu_row;
        fmt.up_row = L.up_row;
        fmt.d_row = L.d_row;
        fmt.up_off = L.up_off;
        fmt.down_off = L.down_off;
        fmt.bytes = L.bytes;
        fmt.tail = tail_b;
        const auto isa = cpu::Exl3Isa::scalar;
        auto cpu_ref_run = [&](const std::vector<int32_t>& ids_v) {
            std::vector<float> ref((size_t) kT * kK * kOut, 0.0f);
            std::vector<float> gbuf(kFF), ubuf(kFF), hbuf(kFF);
            for (int p = 0; p < kT * kK; ++p) {
                const int t = p / kK, e = ids_v[(size_t) p];
                const uint8_t* blob = exps.data() + (size_t) e * L.bytes;
                const auto tl = cpu::fitq_expert_tail(blob + L.bytes - tail_b, kIn, kFF);
                const float* xp = hx.data() + (size_t) t * kIn;
                float *gp = gbuf.data(), *up = ubuf.data(), *op = ref.data() + (size_t) p * kOut;
                cpu::fitq_gu_rows_raw(isa, fmt, blob, &xp, 1, &gp, &up, 0, kFF);
                cpu::fitq_finish(isa, gbuf.data(), tl.gu_sign_out, 0, kFF);
                cpu::fitq_finish(isa, ubuf.data(), tl.gu_sign_out + (kFF / 32), 0, kFF);
                for (int i = 0; i < kFF; ++i) {
                    const float gv = std::fmin(gbuf[(size_t) i], 10.0f);
                    const float uv = std::fmax(std::fmin(ubuf[(size_t) i], 10.0f), -10.0f);
                    hbuf[(size_t) i] = (gv / (1.0f + std::exp(-gv))) * uv;
                }
                const float* hp = hbuf.data();
                cpu::fitq_down_rows(isa, fmt, blob, &hp, 1, &op, 0, kOut);
            }
            return ref;
        };

        auto rel_err = [](const std::vector<float>& a, const std::vector<float>& b) {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double d = (double) a[i] - (double) b[i];
                num += d * d;
                den += (double) b[i] * (double) b[i];
            }
            return std::sqrt(num / std::max(den, 1e-30));
        };

        Dev<uint8_t> dexps(exps), dgws(dspark_moe_group_workspace_bytes()),
            dscr(basalt::kernels::fitq_expert_scratch_bytes(kT * kK, kIn, kFF));
        Dev<float> dfx(hx), dfout((size_t) kT * kK * kOut);
        Dev<int32_t> dfids(hids);

        const auto ref_full = cpu_ref_run(hids);
        dspark_moe_group(dfids.p, kT, kK, nullptr, 0, dgws.p, qs);
        dspark_moe_fitq_grouped(L, dexps.p, dgws.p, kT * kK, false, 10.f, dfx.p, dscr.p, dfout.p, qs);
        check(cudaStreamSynchronize(qs), "fitq moe full");
        const auto got_full = dfout.down();
        const double err_full = rel_err(got_full, ref_full);
        bool fok = err_full < 2e-4;

        // live = 2 (live pairs match full bitwise, dead pairs exact 0.0f)
        Dev<int32_t> dl2(std::vector<int32_t>{2});
        check(cudaMemset(dfout.p, 0x55, dfout.n * sizeof(float)), "fitq poison2");
        dspark_moe_group(dfids.p, kT, kK, dl2.p, 0, dgws.p, qs);
        dspark_moe_fitq_grouped(L, dexps.p, dgws.p, kT * kK, true, 10.f, dfx.p, dscr.p, dfout.p, qs);
        check(cudaStreamSynchronize(qs), "fitq moe live=2");
        const auto got_l2 = dfout.down();
        const size_t live_o = (size_t) 2 * kK * kOut;
        fok = fok && std::memcmp(got_full.data(), got_l2.data(), live_o * sizeof(float)) == 0;
        for (size_t i = live_o; i < got_l2.size(); ++i) fok = fok && got_l2[i] == 0.f;

        // live = 0 (all exact zero)
        Dev<int32_t> dl0(std::vector<int32_t>{0});
        check(cudaMemset(dfout.p, 0x55, dfout.n * sizeof(float)), "fitq poison0");
        dspark_moe_group(dfids.p, kT, kK, dl0.p, 0, dgws.p, qs);
        dspark_moe_fitq_grouped(L, dexps.p, dgws.p, kT * kK, true, 10.f, dfx.p, dscr.p, dfout.p, qs);
        check(cudaStreamSynchronize(qs), "fitq moe live=0");
        for (float v : dfout.down()) fok = fok && v == 0.f;

        // heavy expert sharing (>5 pairs on same expert)
        std::vector<int32_t> dup_ids(kT * kK);
        for (int p = 0; p < kT * kK; ++p) dup_ids[(size_t) p] = (p % 2 == 0) ? 3 : 11;
        Dev<int32_t> ddup(dup_ids);
        dspark_moe_group(ddup.p, kT, kK, nullptr, 0, dgws.p, qs);
        dspark_moe_fitq_grouped(L, dexps.p, dgws.p, kT * kK, false, 10.f, dfx.p, dscr.p, dfout.p, qs);
        check(cudaStreamSynchronize(qs), "fitq moe dup");
        const auto ref_dup = cpu_ref_run(dup_ids);
        const double err_dup = rel_err(dfout.down(), ref_dup);
        fok = fok && err_dup < 2e-4;

        // PDL + CUDA graph capture replay (must match got_full bitwise)
        check(cudaMemset(dfout.p, 0, dfout.n * sizeof(float)), "fitq graph zero");
        cudaGraph_t fg = nullptr;
        cudaGraphExec_t fge = nullptr;
        check(cudaStreamBeginCapture(qs, cudaStreamCaptureModeRelaxed), "fitq graph begin");
        {
            const basalt::kernels::PdlScope pdl(true, true);
            dspark_moe_group(dfids.p, kT, kK, nullptr, 0, dgws.p, qs);
            dspark_moe_fitq_grouped(L, dexps.p, dgws.p, kT * kK, false, 10.f, dfx.p, dscr.p, dfout.p, qs);
        }
        check(cudaStreamEndCapture(qs, &fg), "fitq graph end");
        check(cudaGraphInstantiateWithFlags(&fge, fg, 0), "fitq graph inst");
        cudaGraphDestroy(fg);
        check(cudaGraphLaunch(fge, qs), "fitq graph launch");
        check(cudaStreamSynchronize(qs), "fitq graph sync");
        fok = fok && dfout.down() == got_full;
        cudaGraphExecDestroy(fge);

        std::printf("%-22s %s (rel %.2e, dup %.2e)\n", "moe fitq4 grouped+g", fok ? "ok" : "FAIL", err_full, err_dup);
        if (!fok) ++failures;

        constexpr int kFReps = 20;
        cudaEventRecord(e0, qs);
        for (int i = 0; i < kFReps; ++i) {
            const basalt::kernels::PdlScope pdl(true, true);
            dspark_moe_group(dfids.p, kT, kK, nullptr, 0, dgws.p, qs);
            dspark_moe_fitq_grouped(L, dexps.p, dgws.p, kT * kK, false, 10.f, dfx.p, dscr.p, dfout.p, qs);
        }
        cudaEventRecord(e1, qs);
        cudaEventSynchronize(e1);
        float ms_f = 0.0f;
        cudaEventElapsedTime(&ms_f, e0, e1);
        const double fbytes = (double) kT * kK * (double) L.bytes;
        std::printf("bench: 5 rows x top-3 FITQ2 fq4 grouped+PDL %.1f us (%.0f GB/s of pair-reads)\n",
                    1000.0 * ms_f / kFReps, fbytes / (ms_f / kFReps * 1e-3) / 1e9);
    }
}

}  // namespace dspark_parity_detail
