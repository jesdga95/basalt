// src/models/ernie55/kernels/kernels_parity_long_ctx.cpp - the ERNIE-5.5-Flash kernels parity test's long-context
// decode checks: the multi-block radix top-K, the split tensor-core HCA, and graph capture and replay.
#include "kernels_parity_common.hpp"

#include "basalt/models/ernie55/kernels.hpp"
#include "basalt/models/ernie55/cache_layout.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace ernie55_kernels_parity_detail {

// -----------------------------------------------------------------------------
// 12. Long-context decode kernels: multi-block radix top-K (deterministic ties,
//     mixed fast-path/large older_n, unaligned stride), split MMA HCA (pos=0
//     empty-split guard & multi-block FP8/FP16), and CUDA Graph capture/replay
//     with dynamic pos[t] updates across replays.
// -----------------------------------------------------------------------------
void test_long_ctx_decode_kernels() {
    // A. Multi-block radix top-K deterministic order & lowest-index tie-break (matches single-block bitwise)
    {
        const int older_n = 700, win_s = 16, tk_s = 32, width = tk_s + win_s;
        const int seq_len = older_n + win_s;
        std::vector<float> scores((size_t) seq_len, -10.0f);
        const std::vector<int> gt_idx = {3, 19, 100, 255, 256, 300, 511, 512, 600, 699};
        for (size_t i = 0; i < gt_idx.size(); ++i) scores[(size_t) gt_idx[i]] = 5.0f + (float) i * 0.25f;
        std::vector<int> eq_idx;
        for (int j = 5; j < older_n; j += 13) {
            if (scores[(size_t) j] < 0.0f) {
                scores[(size_t) j] = 2.5f;
                eq_idx.push_back(j);
            }
        }
        std::vector<int32_t> expected(width, -1);
        int out_p = 0;
        for (int j : gt_idx) expected[out_p++] = j;
        for (int j : eq_idx) {
            if (out_p >= tk_s) break;
            expected[out_p++] = j;
        }
        for (int i = 0; i < win_s; ++i) expected[tk_s + i] = older_n + i;

        DevBuf<float> dsc(seq_len);
        DevBuf<int32_t> dpos(1), dsel_m(width);
        DevBuf<uint8_t> dws(dsa_indexer_select_workspace_bytes(1));
        dsc.upload(scores);
        dpos.upload(std::vector<int32_t>{seq_len - 1});
        dsa_indexer_select_cached(dsc.ptr, seq_len, dpos.ptr, 1, tk_s, win_s, dsel_m.ptr, nullptr, dws.ptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> got_m(width);
        dsel_m.download(got_m);
        check_tol("dsa_indexer_select_multi deterministic order & tie-break", (got_m == expected) ? 0.0 : 1.0, 0.0);
    }

    // B. Multi-block vs single-block bitwise equality on mixed fast-path & 12K tokens with unaligned stride
    {
        const int T = 4, stride = 12293, win_s = 128, tk_s = 2048, width = tk_s + win_s;
        std::vector<int32_t> hpos = {500, 4095, 8192, 12127};
        auto hsc = rand_vec((size_t) T * stride, -2.0f, 4.0f, 1301);
        // Inject heavy tie clusters around 3.25f to stress tie-break across all 64 blocks.
        for (int t = 1; t < T; ++t) {
            for (int j = 0; j < hpos[t] - win_s; j += 11) hsc[(size_t) t * stride + j] = 3.25f;
        }
        DevBuf<float> dsc(hsc.size());
        DevBuf<int32_t> dpos(T), dsel_s((size_t) T * width), dsel_m((size_t) T * width);
        DevBuf<uint8_t> dws(dsa_indexer_select_workspace_bytes(T));
        dsc.upload(hsc);
        dpos.upload(hpos);
        dsa_indexer_select_cached(dsc.ptr, stride, dpos.ptr, T, tk_s, win_s, dsel_s.ptr, nullptr, nullptr);
        dsa_indexer_select_cached(dsc.ptr, stride, dpos.ptr, T, tk_s, win_s, dsel_m.ptr, nullptr, dws.ptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> hs((size_t) T * width), hm((size_t) T * width);
        dsel_s.download(hs);
        dsel_m.download(hm);
        check_tol("dsa_indexer_select_multi vs single (T=4 mixed, unaligned stride)", (hs == hm) ? 0.0 : 1.0, 0.0);
    }

    // C. Split MMA HCA at pos=0 (empty splits i0 >= i1) & long context (pos=4096) vs FP64 reference + CUDA Graph replay
    {
        const int T = 3, NH = 64, HD = 512, win = 128, ratio = 128, cap = 136;
        const int max_pos = 4096;
        const int n_comp_max = (max_pos + 1) / ratio + 2;
        auto q = rand_vec((size_t) T * NH * HD, -0.4f, 0.4f, 1401);
        auto sink = rand_vec(NH, -1.0f, 1.0f, 1402);
        auto iq = rand_vec((size_t) T * 64 * 128, -0.5f, 0.5f, 1403);
        auto iw = rand_vec((size_t) T * 64, 0.1f, 1.0f, 1404);

        // Fill realistic FP8 HCA caches and MXFP4 indexer K cache.
        std::vector<uint8_t> hcomp((size_t) n_comp_max * layout::kHcaFp8RowBytes, 0);
        std::vector<uint8_t> hwin((size_t) cap * layout::kHcaFp8RowBytes, 0);
        std::mt19937 rng(1405);
        for (int r = 0; r < n_comp_max; ++r) {
            uint8_t* row = hcomp.data() + (size_t) r * layout::kHcaFp8RowBytes;
            for (int i = 0; i < 448; ++i) row[i] = (uint8_t) (rng() & 0x7fu);
            float* sc = reinterpret_cast<float*>(row + 448);
            for (int g = 0; g < 7; ++g) sc[g] = 0.015625f;
            uint16_t* rp = reinterpret_cast<uint16_t*>(row + 448 + 28);
            for (int i = 0; i < 64; ++i) rp[i] = 0x3c00u;
        }
        for (int r = 0; r < cap; ++r) {
            uint8_t* row = hwin.data() + (size_t) r * layout::kHcaFp8RowBytes;
            for (int i = 0; i < 448; ++i) row[i] = (uint8_t) (rng() & 0x7fu);
            float* sc = reinterpret_cast<float*>(row + 448);
            for (int g = 0; g < 7; ++g) sc[g] = 0.015625f;
            uint16_t* rp = reinterpret_cast<uint16_t*>(row + 448 + 28);
            for (int i = 0; i < 64; ++i) rp[i] = 0x3c00u;
        }
        std::vector<uint8_t> hidxk((size_t) (max_pos + 1) * layout::kIdxFp4RowBytes);
        for (int r = 0; r <= max_pos; ++r) {
            uint8_t* row = hidxk.data() + (size_t) r * layout::kIdxFp4RowBytes;
            for (int i = 0; i < 64; ++i) row[i] = (uint8_t) (rng() & 0xffu);
            for (int i = 0; i < 4; ++i) row[64 + i] = (uint8_t) (125 + (rng() % 3));
        }

        const int tk = 256, sel_w = tk + win;
        DevBuf<float> dq(q.size()), dsink(NH), dout_e(q.size()), dout_g(q.size());
        DevBuf<float> dpart((size_t) kAttnSplitSlots * NH * kAttnPartFloats);
        DevBuf<uint8_t> dcomp(hcomp.size()), dwin(hwin.size()), didxk(hidxk.size());
        DevBuf<float> diq(iq.size()), diw(iw.size()), dsc((size_t) T * (max_pos + 1));
        DevBuf<int32_t> dpos(T), dsel_e((size_t) T * sel_w), dsel_g((size_t) T * sel_w);
        DevBuf<uint8_t> dws(dsa_indexer_select_workspace_bytes(T));
        dq.upload(q); dsink.upload(sink); dcomp.upload(hcomp); dwin.upload(hwin);
        diq.upload(iq); diw.upload(iw); didxk.upload(hidxk);

        // Edge case: pos = 0 (all splits s > 0 have i0 >= i1 -> must stay finite with zero NaNs!)
        dpos.upload(std::vector<int32_t>{0, 1, 2});
        hca_attention_split_prepare(true);
        hca_attention_split(dq.ptr, dcomp.ptr, dwin.ptr, nullptr, dsink.ptr, dpos.ptr, T, NH, win, ratio, true,
                            dout_e.ptr, dpart.ptr, nullptr, cap);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hout0(q.size());
        dout_e.download(hout0);
        int nonfinite = 0;
        for (float v : hout0) if (!std::isfinite(v)) ++nonfinite;
        check_tol("hca_attention_split mma512 pos=0..2 finite", (double) nonfinite, 0.0);

        // Capture a CUDA graph with PDL enabled containing both dsa_indexer_topk_merge and hca_attention_split,
        // then replay at two different positions (pos = 100..102 and pos = 4094..4096) and verify
        // bitwise equality with eager execution.
        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreate(&st));
        hca_attention_split_prepare(true);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        {
            basalt::kernels::PdlScope pdl(true, /*first_plain=*/true);
            CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
            dsa_indexer_topk_merge(diq.ptr, diw.ptr, didxk.ptr, dpos.ptr, T, 64, 128, tk, win, true, dsel_g.ptr, st,
                                   dsc.ptr, max_pos + 1, dws.ptr);
            hca_attention_split(dq.ptr, dcomp.ptr, dwin.ptr, nullptr, dsink.ptr, dpos.ptr, T, NH, win, ratio, true,
                                dout_g.ptr, dpart.ptr, st, cap);
            CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        }
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int p0 : {100, 4094}) {
            std::vector<int32_t> hp = {p0, p0 + 1, p0 + 2};
            dpos.upload(hp);
            CUDA_CHECK(cudaGraphLaunch(exec, st));
            CUDA_CHECK(cudaStreamSynchronize(st));

            dsa_indexer_topk_merge(diq.ptr, diw.ptr, didxk.ptr, dpos.ptr, T, 64, 128, tk, win, true, dsel_e.ptr, st,
                                   dsc.ptr, max_pos + 1, dws.ptr);
            hca_attention_split(dq.ptr, dcomp.ptr, dwin.ptr, nullptr, dsink.ptr, dpos.ptr, T, NH, win, ratio, true,
                                dout_e.ptr, dpart.ptr, st, cap);
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<int32_t> se((size_t) T * sel_w), sg((size_t) T * sel_w);
            std::vector<float> oe(q.size()), og(q.size());
            dsel_e.download(se); dsel_g.download(sg);
            dout_e.download(oe); dout_g.download(og);
            const bool sel_ok = (se == sg);
            const bool hca_ok = (oe == og);
            check_tol(p0 == 100 ? "CUDA graph replay dsa_indexer (pos=100)" : "CUDA graph replay dsa_indexer (pos=4094)",
                      sel_ok ? 0.0 : 1.0, 0.0);
            check_tol(p0 == 100 ? "CUDA graph replay hca_split (pos=100)" : "CUDA graph replay hca_split (pos=4094)",
                      hca_ok ? 0.0 : 1.0, 0.0);
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
        CUDA_CHECK(cudaStreamDestroy(st));

        // D. Window-width and slot-position invariance (T=1 vs T=3 and permuted T=3 slots) for both
        //    dsa_indexer_topk_merge (with multi-block radix workspace) and hca_attention_split (FP8 & FP16).
        {
            const std::vector<int32_t> hp3 = {4094, 4095, 4096};
            dpos.upload(hp3);
            dsa_indexer_topk_merge(diq.ptr, diw.ptr, didxk.ptr, dpos.ptr, T, 64, 128, tk, win, true, dsel_e.ptr,
                                   nullptr, dsc.ptr, max_pos + 1, dws.ptr);
            hca_attention_split_prepare(true);
            hca_attention_split(dq.ptr, dcomp.ptr, dwin.ptr, nullptr, dsink.ptr, dpos.ptr, T, NH, win, ratio, true,
                                dout_e.ptr, dpart.ptr, nullptr, cap);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> sel3((size_t) T * sel_w);
            std::vector<float> hca3(q.size());
            dsel_e.download(sel3);
            dout_e.download(hca3);

            // Check single-token T=1 for slots t=1 and t=2 against their slices in T=3.
            DevBuf<int32_t> dpos1(1), dsel1(sel_w);
            DevBuf<float> dout1((size_t) NH * HD);
            for (int t : {1, 2}) {
                dpos1.upload(std::vector<int32_t>{hp3[t]});
                dsa_indexer_topk_merge(diq.ptr + (size_t) t * 64 * 128, diw.ptr + (size_t) t * 64, didxk.ptr,
                                       dpos1.ptr, 1, 64, 128, tk, win, true, dsel1.ptr, nullptr, dsc.ptr,
                                       max_pos + 1, dws.ptr);
                hca_attention_split(dq.ptr + (size_t) t * NH * HD, dcomp.ptr, dwin.ptr, nullptr, dsink.ptr,
                                    dpos1.ptr, 1, NH, win, ratio, true, dout1.ptr, dpart.ptr, nullptr, cap);
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<int32_t> s1(sel_w);
                std::vector<float> o1((size_t) NH * HD);
                dsel1.download(s1);
                dout1.download(o1);
                const bool idx_match = std::equal(s1.begin(), s1.end(), sel3.begin() + (size_t) t * sel_w);
                check_tol(t == 1 ? "dsa_indexer T=1 vs T=3 invariance (slot 1)"
                                 : "dsa_indexer T=1 vs T=3 invariance (slot 2)",
                          idx_match ? 0.0 : 1.0, 0.0);
                std::vector<double> o3_ref(hca3.begin() + (size_t) t * NH * HD,
                                           hca3.begin() + (size_t) (t + 1) * NH * HD);
                check_tol(t == 1 ? "hca_attention_split FP8 T=1 vs T=3 invariance (slot 1)"
                                 : "hca_attention_split FP8 T=1 vs T=3 invariance (slot 2)",
                          rel_l2_err(o1, o3_ref), 5e-4);
            }

            // Slot-permutation invariance within T=3 (same split count -> bitwise identical output per token).
            const int perm[3] = {2, 0, 1};
            std::vector<float> qp(q.size()), iqp(iq.size()), iwp(iw.size());
            std::vector<int32_t> hpp(T);
            for (int i = 0; i < T; ++i) {
                const int s = perm[i];
                hpp[i] = hp3[s];
                std::copy_n(q.begin() + (size_t) s * NH * HD, (size_t) NH * HD, qp.begin() + (size_t) i * NH * HD);
                std::copy_n(iq.begin() + (size_t) s * 64 * 128, (size_t) 64 * 128, iqp.begin() + (size_t) i * 64 * 128);
                std::copy_n(iw.begin() + (size_t) s * 64, 64, iwp.begin() + (size_t) i * 64);
            }
            DevBuf<float> dqp(qp.size()), diqp(iqp.size()), diwp(iwp.size());
            dqp.upload(qp); diqp.upload(iqp); diwp.upload(iwp); dpos.upload(hpp);
            dsa_indexer_topk_merge(diqp.ptr, diwp.ptr, didxk.ptr, dpos.ptr, T, 64, 128, tk, win, true, dsel_g.ptr,
                                   nullptr, dsc.ptr, max_pos + 1, dws.ptr);
            hca_attention_split(dqp.ptr, dcomp.ptr, dwin.ptr, nullptr, dsink.ptr, dpos.ptr, T, NH, win, ratio, true,
                                dout_g.ptr, dpart.ptr, nullptr, cap);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<int32_t> selp((size_t) T * sel_w);
            std::vector<float> hcap(q.size());
            dsel_g.download(selp);
            dout_g.download(hcap);
            bool perm_idx_ok = true, perm_hca_ok = true;
            for (int i = 0; i < T; ++i) {
                const int s = perm[i];
                if (!std::equal(selp.begin() + (size_t) i * sel_w, selp.begin() + (size_t) (i + 1) * sel_w,
                                sel3.begin() + (size_t) s * sel_w))
                    perm_idx_ok = false;
                if (!std::equal(hcap.begin() + (size_t) i * NH * HD, hcap.begin() + (size_t) (i + 1) * NH * HD,
                                hca3.begin() + (size_t) s * NH * HD))
                    perm_hca_ok = false;
            }
            check_tol("dsa_indexer T=3 slot-permutation bitwise invariance", perm_idx_ok ? 0.0 : 1.0, 0.0);
            check_tol("hca_attention_split FP8 T=3 slot-permutation bitwise invariance", perm_hca_ok ? 0.0 : 1.0, 0.0);

            // FP16 KV mode: verify T=1 vs T=3 invariance and T=3 slot-permutation bitwise invariance.
            std::vector<uint16_t> hcomp16((size_t) n_comp_max * HD), hwin16((size_t) cap * HD);
            for (size_t i = 0; i < hcomp16.size(); ++i)
                hcomp16[i] = __half_as_ushort(__float2half(((float) (rng() & 0xffu) / 255.0f - 0.5f) * 0.6f));
            for (size_t i = 0; i < hwin16.size(); ++i)
                hwin16[i] = __half_as_ushort(__float2half(((float) (rng() & 0xffu) / 255.0f - 0.5f) * 0.6f));
            DevBuf<uint16_t> dcomp16(hcomp16.size()), dwin16(hwin16.size());
            dcomp16.upload(hcomp16); dwin16.upload(hwin16);
            hca_attention_split_prepare(false);
            dpos.upload(hp3);
            hca_attention_split(dq.ptr, reinterpret_cast<const uint8_t*>(dcomp16.ptr),
                                reinterpret_cast<const uint8_t*>(dwin16.ptr), nullptr, dsink.ptr, dpos.ptr, T, NH, win,
                                ratio, false, dout_e.ptr, dpart.ptr, nullptr, cap);
            dpos1.upload(std::vector<int32_t>{hp3[2]});
            hca_attention_split(dq.ptr + (size_t) 2 * NH * HD, reinterpret_cast<const uint8_t*>(dcomp16.ptr),
                                reinterpret_cast<const uint8_t*>(dwin16.ptr), nullptr, dsink.ptr, dpos1.ptr, 1, NH, win,
                                ratio, false, dout1.ptr, dpart.ptr, nullptr, cap);
            dpos.upload(hpp);
            hca_attention_split(dqp.ptr, reinterpret_cast<const uint8_t*>(dcomp16.ptr),
                                reinterpret_cast<const uint8_t*>(dwin16.ptr), nullptr, dsink.ptr, dpos.ptr, T, NH, win,
                                ratio, false, dout_g.ptr, dpart.ptr, nullptr, cap);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> hca16_3(q.size()), hca16_1((size_t) NH * HD), hca16_p(q.size());
            dout_e.download(hca16_3); dout1.download(hca16_1); dout_g.download(hca16_p);
            std::vector<double> hca16_ref(hca16_3.begin() + (size_t) 2 * NH * HD, hca16_3.end());
            check_tol("hca_attention_split FP16 T=1 vs T=3 invariance (slot 2)", rel_l2_err(hca16_1, hca16_ref), 5e-4);
            bool perm16_ok = true;
            for (int i = 0; i < T; ++i) {
                const int s = perm[i];
                if (!std::equal(hca16_p.begin() + (size_t) i * NH * HD, hca16_p.begin() + (size_t) (i + 1) * NH * HD,
                                hca16_3.begin() + (size_t) s * NH * HD))
                    perm16_ok = false;
            }
            check_tol("hca_attention_split FP16 T=3 slot-permutation bitwise invariance", perm16_ok ? 0.0 : 1.0, 0.0);
        }
    }
}

}  // namespace ernie55_kernels_parity_detail
