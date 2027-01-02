// src/models/ernie55/kernels/kernels_parity_prefill.cpp - the ERNIE-5.5-Flash kernels parity test's prompt-path
// checks: the dequantized and packed operands, the preabsorbed attention and the prompt router against the decode one.
#include "kernels_parity_common.hpp"

#include "basalt/models/ernie55/kernels.hpp"
#include "basalt/models/ernie55/cache_layout.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ernie55_kernels_parity_detail {

void test_prefill_fast_kernels() {
    // 1. dequant_q8_0_to_f16 + dsa_pack_q_nope_f16 + dsa_mla_attention_preabsorbed (512/64/192)
    const int N = 12, NH = 16, qk_nope = 192, qk_rope = 64, kv_lora = 512, v_dim = 256, sel_w = N;
    auto qf = rand_vec((size_t) N * NH * (qk_nope + qk_rope), -0.4f, 0.4f, 501);
    auto kv_f = rand_vec((size_t) N * (kv_lora + qk_rope), -0.4f, 0.4f, 502);
    auto kvn = rand_vec(kv_lora, 0.9f, 1.1f, 503);
    auto sink = rand_vec(NH, -1.0f, 1.0f, 504);
    auto kvb_f = rand_vec((size_t) NH * (qk_nope + v_dim) * kv_lora, -0.25f, 0.25f, 505);
    std::vector<uint8_t> kvb_q8;
    quantize_q8_0(kvb_f, NH * (qk_nope + v_dim), kv_lora, kvb_q8);
    std::vector<double> kvb_deq = dequantize_q8_0(kvb_q8, NH * (qk_nope + v_dim), kv_lora);

    std::vector<int32_t> pos(N), sel((size_t) N * sel_w, -1);
    for (int t = 0; t < N; ++t) {
        pos[t] = t;
        for (int j = 0; j <= t; ++j) sel[(size_t) t * sel_w + j] = j;
    }

    DevBuf<float> dq(qf.size()), dkv(kv_f.size()), dkvn(kv_lora), dsink(NH);
    DevBuf<int32_t> dpos(N), dsel(sel.size());
    DevBuf<uint8_t> dkv_c((size_t) N * (kv_lora + qk_rope) * 2), dkvb(kvb_q8.size());
    DevBuf<uint16_t> dkvb_f16(kvb_f.size()), dqn_f16((size_t) NH * N * qk_nope), dolat_f16((size_t) NH * N * kv_lora);
    DevBuf<float> dqlat((size_t) NH * N * kv_lora), dout_ref((size_t) N * NH * v_dim);
    dq.upload(qf); dkv.upload(kv_f); dkvn.upload(kvn); dsink.upload(sink); dpos.upload(pos); dsel.upload(sel); dkvb.upload(kvb_q8);

    const RopeTable rt = rope_table_plain(100000.0f);
    dsa_qkv_rope_and_store(dq.ptr, dkv.ptr, dkvn.ptr, dpos.ptr, N, NH, qk_nope, qk_rope, kv_lora, 1e-6f, rt, dkv_c.ptr,
                           false, nullptr);
    dsa_mla_attention(dq.ptr, dkv_c.ptr, dkvb.ptr, dsink.ptr, dsel.ptr, N, NH, qk_nope, qk_rope, kv_lora, v_dim, sel_w,
                      false, dout_ref.ptr, nullptr);
    dequant_q8_0_to_f16(dkvb.ptr, dkvb_f16.ptr, (int64_t) kvb_f.size() / 32, nullptr);
    dsa_pack_q_nope_f16(dq.ptr, dqn_f16.ptr, N, NH, qk_nope, qk_rope, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> hkvb16(kvb_f.size()), hqn16((size_t) NH * N * qk_nope);
    dkvb_f16.download(hkvb16);
    dqn_f16.download(hqn16);
    std::vector<float> hkvb_got(kvb_f.size());
    for (size_t i = 0; i < kvb_f.size(); ++i) hkvb_got[i] = __half2float(__ushort_as_half(hkvb16[i]));
    check_tol("dequant_q8_0_to_f16", rel_l2_err(hkvb_got, kvb_deq), 1e-3);

    std::vector<float> hqlat((size_t) NH * N * kv_lora, 0.0f);
    for (int h = 0; h < NH; ++h) {
        const float* w_uk = hkvb_got.data() + (size_t) h * (qk_nope + v_dim) * kv_lora;
        for (int t = 0; t < N; ++t) {
            float* ql = hqlat.data() + ((size_t) h * N + t) * kv_lora;
            for (int r = 0; r < qk_nope; ++r) {
                const float qv = __half2float(__ushort_as_half(hqn16[((size_t) h * N + t) * qk_nope + r]));
                for (int c = 0; c < kv_lora; ++c) ql[c] += qv * w_uk[(size_t) r * kv_lora + c];
            }
        }
    }
    dqlat.upload(hqlat);
    dsa_mla_attention_preabsorbed(dqlat.ptr, dq.ptr, dkv_c.ptr, dsink.ptr, dsel.ptr, N, NH, qk_nope, qk_rope, kv_lora,
                                  sel_w, false, dolat_f16.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> holat16((size_t) NH * N * kv_lora);
    std::vector<float> href_out((size_t) N * NH * v_dim);
    dolat_f16.download(holat16);
    dout_ref.download(href_out);
    std::vector<float> hgot_out((size_t) N * NH * v_dim, 0.0f);
    std::vector<double> href_d(href_out.begin(), href_out.end());
    for (int h = 0; h < NH; ++h) {
        const float* w_uv = hkvb_got.data() + ((size_t) h * (qk_nope + v_dim) + qk_nope) * kv_lora;
        for (int t = 0; t < N; ++t) {
            for (int r = 0; r < v_dim; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < kv_lora; ++c) {
                    const float ov = __half2float(__ushort_as_half(holat16[((size_t) h * N + t) * kv_lora + c]));
                    acc += w_uv[(size_t) r * kv_lora + c] * ov;
                }
                hgot_out[((size_t) t * NH + h) * v_dim + r] = acc;
            }
        }
    }
    check_tol("dsa_mla_attention_preabsorbed (512/64/192)", rel_l2_err(hgot_out, href_d), 2e-3);

    // 1b. Same prefill-vs-decode MLA drift check with FP8 KV cache (the default runtime cache format)
    {
        DevBuf<uint8_t> dkv_fp8((size_t) N * layout::kDsaFp8RowBytes);
        DevBuf<float> dq_fp8(qf.size()), dout_fp8_ref((size_t) N * NH * v_dim);
        DevBuf<uint16_t> dqn_fp8((size_t) NH * N * qk_nope), dolat_fp8((size_t) NH * N * kv_lora);
        dq_fp8.upload(qf);
        dsa_qkv_rope_and_store(dq_fp8.ptr, dkv.ptr, dkvn.ptr, dpos.ptr, N, NH, qk_nope, qk_rope, kv_lora, 1e-6f, rt,
                               dkv_fp8.ptr, true, nullptr);
        dsa_mla_attention(dq_fp8.ptr, dkv_fp8.ptr, dkvb.ptr, dsink.ptr, dsel.ptr, N, NH, qk_nope, qk_rope, kv_lora,
                          v_dim, sel_w, true, dout_fp8_ref.ptr, nullptr);
        dsa_mla_attention_preabsorbed(dqlat.ptr, dq_fp8.ptr, dkv_fp8.ptr, dsink.ptr, dsel.ptr, N, NH, qk_nope, qk_rope,
                                      kv_lora, sel_w, true, dolat_fp8.ptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> holat_fp8((size_t) NH * N * kv_lora);
        std::vector<float> href_fp8((size_t) N * NH * v_dim), hgot_fp8((size_t) N * NH * v_dim, 0.0f);
        dolat_fp8.download(holat_fp8);
        dout_fp8_ref.download(href_fp8);
        std::vector<double> href_fp8_d(href_fp8.begin(), href_fp8.end());
        for (int h = 0; h < NH; ++h) {
            const float* w_uv = hkvb_got.data() + ((size_t) h * (qk_nope + v_dim) + qk_nope) * kv_lora;
            for (int t = 0; t < N; ++t) {
                for (int r = 0; r < v_dim; ++r) {
                    float acc = 0.0f;
                    for (int c = 0; c < kv_lora; ++c) {
                        const float ov = __half2float(__ushort_as_half(holat_fp8[((size_t) h * N + t) * kv_lora + c]));
                        acc += w_uv[(size_t) r * kv_lora + c] * ov;
                    }
                    hgot_fp8[((size_t) t * NH + h) * v_dim + r] = acc;
                }
            }
        }
        check_tol("dsa_mla_attention_preabsorbed (FP8 KV)", rel_l2_err(hgot_fp8, href_fp8_d), 2e-3);
    }

    // 1c. Prompt SGEMM router (bf16_widen_f32 + F32 matmul) vs decode BF16 GEMV router (bf16_gemv_fp32_mmvf_cols)
    {
        const int RT = 4, RH = 512, RN = 2 * layout::kNumExperts;
        auto rx = rand_vec((size_t) RT * RH, -1.0f, 1.0f, 521);
        auto rw_f = rand_vec((size_t) RN * RH, -0.2f, 0.2f, 522);
        std::vector<uint16_t> rw_bf16(rw_f.size());
        for (size_t i = 0; i < rw_f.size(); ++i) rw_bf16[i] = __bfloat16_as_ushort(__float2bfloat16(rw_f[i]));
        DevBuf<float> drx(rx.size()), drw_wide(rw_f.size()), dry_dec((size_t) RT * RN);
        DevBuf<uint16_t> drw(rw_bf16.size());
        drx.upload(rx);
        drw.upload(rw_bf16);
        bf16_widen_f32(drw.ptr, drw_wide.ptr, (int64_t) rw_f.size(), nullptr);
        basalt::kernels::bf16_gemv_fp32_mmvf_cols(drx.ptr, drw.ptr, dry_dec.ptr, RH, RN, RT, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hw_wide(rw_f.size()), hy_dec((size_t) RT * RN);
        drw_wide.download(hw_wide);
        dry_dec.download(hy_dec);
        std::vector<double> hy_sgemm((size_t) RT * RN, 0.0);
        for (int t = 0; t < RT; ++t) {
            for (int o = 0; o < RN; ++o) {
                double acc = 0.0;
                for (int k = 0; k < RH; ++k) acc += (double) rx[(size_t) t * RH + k] * (double) hw_wide[(size_t) o * RH + k];
                hy_sgemm[(size_t) t * RN + o] = acc;
            }
        }
        check_tol("router prompt SGEMM vs decode BF16 GEMV", rel_l2_err(hy_dec, hy_sgemm), 1e-5);
    }

    // 2. vha_postmix_f32 head_major=true vs head_major=false
    auto vha_mix = rand_vec((size_t) NH * NH, -0.3f, 0.3f, 506);
    std::vector<float> hgot_hm((size_t) NH * N * v_dim);
    for (int t = 0; t < N; ++t)
        for (int h = 0; h < NH; ++h)
            for (int d = 0; d < v_dim; ++d)
                hgot_hm[((size_t) h * N + t) * v_dim + d] = hgot_out[((size_t) t * NH + h) * v_dim + d];
    DevBuf<float> dvin(hgot_out.size()), dvhm(hgot_hm.size()), dvmix(vha_mix.size()), dv1(hgot_out.size()), dv2(hgot_out.size());
    dvin.upload(hgot_out); dvhm.upload(hgot_hm); dvmix.upload(vha_mix);
    vha_postmix_f32(dvin.ptr, dvmix.ptr, N, NH, v_dim, dv1.ptr, nullptr, false);
    vha_postmix_f32(dvhm.ptr, dvmix.ptr, N, NH, v_dim, dv2.ptr, nullptr, true);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hv1(hgot_out.size()), hv2(hgot_out.size());
    dv1.download(hv1); dv2.download(hv2);
    std::vector<double> hv1d(hv1.begin(), hv1.end());
    check_tol("vha_postmix_f32 (head_major=true)", rel_l2_err(hv2, hv1d), 1e-6);

    // 3. parallel hca_compress (pos0_hint >= 0) vs sequential (pos0_hint = -1), including unaligned start
    const int ratio = 128, hd = 512, T = 300, p0 = 37;
    auto ckv = rand_vec((size_t) T * hd, -0.5f, 0.5f, 507);
    auto csc = rand_vec((size_t) T * hd, -0.5f, 0.5f, 508);
    auto ape = rand_vec((size_t) ratio * hd, -0.2f, 0.2f, 509);
    auto cnw = rand_vec(hd, 0.8f, 1.2f, 510);
    std::vector<int32_t> hpos(T);
    for (int i = 0; i < T; ++i) hpos[i] = p0 + i;
    DevBuf<float> dckv(ckv.size()), dcsc(csc.size()), dape(ape.size()), dcnw(hd);
    DevBuf<float> skv1((size_t) ratio * hd), ssc1((size_t) ratio * hd), skv2((size_t) ratio * hd), ssc2((size_t) ratio * hd);
    DevBuf<int32_t> dp2(T);
    const size_t comp_bytes = 4 * (size_t) hd * 2;
    DevBuf<uint8_t> cc1(comp_bytes), cc2(comp_bytes);
    dckv.upload(ckv); dcsc.upload(csc); dape.upload(ape); dcnw.upload(cnw); dp2.upload(hpos);
    CUDA_CHECK(cudaMemset(skv1.ptr, 0, (size_t) ratio * hd * sizeof(float)));
    CUDA_CHECK(cudaMemset(ssc1.ptr, 0, (size_t) ratio * hd * sizeof(float)));
    CUDA_CHECK(cudaMemset(skv2.ptr, 0, (size_t) ratio * hd * sizeof(float)));
    CUDA_CHECK(cudaMemset(ssc2.ptr, 0, (size_t) ratio * hd * sizeof(float)));
    CUDA_CHECK(cudaMemset(cc1.ptr, 0, comp_bytes));
    CUDA_CHECK(cudaMemset(cc2.ptr, 0, comp_bytes));
    const RopeTable hrt = rope_table_yarn(160000.0f, 16.0f, 32.0f, 1.0f, 65536);
    hca_compress(dckv.ptr, dcsc.ptr, dape.ptr, dcnw.ptr, dp2.ptr, T, ratio, hd, 1e-6f, hrt, skv1.ptr, ssc1.ptr,
                 cc1.ptr, false, nullptr, -1);
    hca_compress(dckv.ptr, dcsc.ptr, dape.ptr, dcnw.ptr, dp2.ptr, T, ratio, hd, 1e-6f, hrt, skv2.ptr, ssc2.ptr,
                 cc2.ptr, false, nullptr, p0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint8_t> hcc1(comp_bytes), hcc2(comp_bytes);
    cc1.download(hcc1); cc2.download(hcc2);
    check_tol("hca_compress parallel vs sequential", std::memcmp(hcc1.data(), hcc2.data(), comp_bytes) == 0 ? 0.0 : 1.0,
              0.0);

    // 4. BF16 tiled Lightning Indexer (dsa_dequant_idx_k_bf16 + dot + dsa_indexer_reduce_tile + select_cached) vs fast128
    {
        const int TN = 48, IH = 64, ID = 128, win_i = 8, tk_i = 12, sw_i = tk_i + win_i, tile_k = 16;
        auto iq_v = rand_vec((size_t) TN * IH * ID, -0.5f, 0.5f, 601);
        auto ik_v = rand_vec((size_t) TN * ID, -0.5f, 0.5f, 602);
        auto iw_v = rand_vec((size_t) TN * IH, 0.1f, 1.0f, 603);
        auto knw = rand_vec(ID, 0.9f, 1.1f, 604), knb = rand_vec(ID, -0.1f, 0.1f, 605);
        std::vector<int32_t> pos_i(TN);
        for (int i = 0; i < TN; ++i) pos_i[i] = i;
        DevBuf<float> diq(iq_v.size()), dik(ik_v.size()), diw(iw_v.size()), dknw(ID), dknb(ID);
        DevBuf<float> dsc_ref((size_t) TN * TN), dsc_tc((size_t) TN * TN);
        DevBuf<int32_t> dpos_i(TN), dsel_ref((size_t) TN * sw_i), dsel_tc((size_t) TN * sw_i);
        DevBuf<uint8_t> dkcache((size_t) TN * 68);
        diq.upload(iq_v); dik.upload(ik_v); diw.upload(iw_v); dknw.upload(knw); dknb.upload(knb); dpos_i.upload(pos_i);
        dsa_indexer_prepare(diq.ptr, dik.ptr, dknw.ptr, dknb.ptr, dpos_i.ptr, TN, IH, ID, 64, 1e-6f, rt, dkcache.ptr,
                            true, nullptr);
        dsa_indexer_topk_merge(diq.ptr, diw.ptr, dkcache.ptr, dpos_i.ptr, TN, IH, ID, tk_i, win_i, true, dsel_ref.ptr,
                               nullptr, dsc_ref.ptr, TN);

        // Compute BF16 tiled scores (using dsa_dequant_idx_k_bf16 + host BF16 dot + dsa_indexer_reduce_tile)
        std::vector<float> hiq_prep(iq_v.size());
        diq.download(hiq_prep);
        DevBuf<uint16_t> dk_bf16((size_t) tile_k * ID);
        DevBuf<float> ddots((size_t) TN * IH * tile_k);
        CUDA_CHECK(cudaMemset(dsc_tc.ptr, 0, (size_t) TN * TN * sizeof(float)));
        const int max_old = TN - win_i;
        for (int k0 = 0; k0 < max_old; k0 += tile_k) {
            const int kn = std::min(tile_k, max_old - k0);
            dsa_dequant_idx_k_bf16(dkcache.ptr, k0, kn, ID, true, dk_bf16.ptr, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<uint16_t> hk16((size_t) tile_k * ID);
            dk_bf16.download(hk16);
            std::vector<float> hdots((size_t) TN * IH * kn, 0.0f);
            for (int t = 0; t < TN; ++t) {
                for (int h = 0; h < IH; ++h) {
                    const float* qrow = hiq_prep.data() + ((size_t) t * IH + h) * ID;
                    for (int j = 0; j < kn; ++j) {
                        float acc = 0.0f;
                        for (int d = 0; d < ID; ++d) {
                            const float qv = __bfloat162float(__float2bfloat16(qrow[d]));
                            const float kv = __bfloat162float(__ushort_as_bfloat16(hk16[(size_t) j * ID + d]));
                            acc += qv * kv;
                        }
                        hdots[((size_t) t * IH + h) * kn + j] = acc;
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(ddots.ptr, hdots.data(), hdots.size() * sizeof(float), cudaMemcpyHostToDevice));
            dsa_indexer_reduce_tile(ddots.ptr, diw.ptr, dpos_i.ptr, TN, IH, ID, tk_i, win_i, k0, kn, dsc_tc.ptr, TN,
                                    nullptr);
        }
        dsa_indexer_select_cached(dsc_tc.ptr, TN, dpos_i.ptr, TN, tk_i, win_i, dsel_tc.ptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> hsc_ref((size_t) TN * TN), hsc_tc((size_t) TN * TN);
        dsc_ref.download(hsc_ref); dsc_tc.download(hsc_tc);
        std::vector<double> ref_valid;
        std::vector<float> got_valid;
        for (int t = win_i + tk_i; t < TN; ++t) {
            for (int j = 0; j < t + 1 - win_i; ++j) {
                ref_valid.push_back(hsc_ref[(size_t) t * TN + j]);
                got_valid.push_back(hsc_tc[(size_t) t * TN + j]);
            }
        }
        check_tol("dsa_indexer BF16 tiled vs fast128 (64 heads, MXFP4)", rel_l2_err(got_valid, ref_valid), 5e-3);
    }

    // 7. Deterministic index-order compaction & lowest-index tie breaking in dsa_indexer_select_cached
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
        DevBuf<int32_t> dpos(1), dsel1(width), dsel2(width);
        dsc.upload(scores);
        dpos.upload(std::vector<int32_t>{seq_len - 1});
        dsa_indexer_select_cached(dsc.ptr, seq_len, dpos.ptr, 1, tk_s, win_s, dsel1.ptr, nullptr);
        dsa_indexer_select_cached(dsc.ptr, seq_len, dpos.ptr, 1, tk_s, win_s, dsel2.ptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> got1(width), got2(width);
        dsel1.download(got1);
        dsel2.download(got2);
        const bool ok = (got1 == expected) && (got2 == expected);
        check_tol("dsa_indexer_select_cached deterministic order & tie-break", ok ? 0.0 : 1.0, 0.0);
    }
}

void test_stq_prompt_helpers() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> ud(-8.0f, 8.0f);
    // 1. gather_f32_to_f16, cast_f32_to_f16, and gather_f16 (bit-exact vs __float2half_rn)
    {
        const int T = 17, R = 29, N = 256;
        std::vector<float> hx((size_t) T * N);
        for (float& v : hx) v = ud(rng);
        std::vector<int32_t> htok((size_t) R);
        for (int i = 0; i < R; ++i) htok[(size_t) i] = (int32_t) (rng() % (unsigned) T);
        DevBuf<float> dx(hx.size());
        DevBuf<int32_t> dtok(htok.size());
        DevBuf<uint16_t> ddst((size_t) R * N), dxf16((size_t) T * N), ddst16((size_t) R * N);
        dx.upload(hx);
        dtok.upload(htok);
        gather_f32_to_f16(dx.ptr, dtok.ptr, ddst.ptr, R, N, nullptr);
        cast_f32_to_f16(dx.ptr, dxf16.ptr, (int64_t) T * N, nullptr);
        gather_f16(dxf16.ptr, dtok.ptr, ddst16.ptr, R, N, nullptr);
        DevBuf<float> dxback((size_t) T * N);
        cast_f16_to_f32(dxf16.ptr, dxback.ptr, (int64_t) T * N, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hgot((size_t) R * N), hgot16((size_t) R * N), hxf16((size_t) T * N);
        std::vector<float> hxback((size_t) T * N);
        ddst.download(hgot);
        ddst16.download(hgot16);
        dxf16.download(hxf16);
        dxback.download(hxback);
        int bad_back = 0;
        for (size_t i = 0; i < hxback.size(); ++i)
            if (hxback[i] != __half2float(__ushort_as_half(hxf16[i]))) ++bad_back;
        check_tol("cast_f16_to_f32 bit-exact", (double) bad_back, 0.5);
        int bad = 0, bad16 = 0;
        for (int r = 0; r < R; ++r) {
            const int src = htok[(size_t) r];
            for (int c = 0; c < N; ++c) {
                const uint16_t want = __half_as_ushort(__float2half_rn(hx[(size_t) src * N + c]));
                if (hgot[(size_t) r * N + c] != want) ++bad;
                if (hgot16[(size_t) r * N + c] != want) ++bad16;
            }
        }
        check_tol("gather_f32_to_f16 bit-exact vs __float2half_rn", bad == 0 ? 0.0 : 1.0, 0.0);
        check_tol("cast_f32_to_f16 + gather_f16 bit-exact", bad16 == 0 ? 0.0 : 1.0, 0.0);
    }
    // 2. situ_glu_interleaved_f16 (beta=4.0, linear_beta=25.0)
    {
        const int R = 19, F = 256;
        const float beta = 4.0f, lbeta = 25.0f;
        std::vector<float> hgu((size_t) R * 2 * F);
        for (float& v : hgu) v = ud(rng) * 3.0f;
        DevBuf<float> dgu(hgu.size());
        DevBuf<uint16_t> dh((size_t) R * F);
        dgu.upload(hgu);
        situ_glu_interleaved_f16(dgu.ptr, dh.ptr, R, F, beta, lbeta, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hgot((size_t) R * F);
        dh.download(hgot);
        std::vector<float> got_f((size_t) R * F);
        std::vector<double> ref_d((size_t) R * F);
        for (size_t i = 0; i < got_f.size(); ++i) {
            got_f[i] = __half2float(__ushort_as_half(hgot[i]));
            const double g = hgu[2 * i], u = hgu[2 * i + 1];
            const double sg = (double) beta * std::tanh(g / (double) beta) / (1.0 + std::exp(-g));
            const double su = (double) lbeta * std::tanh(u / (double) lbeta);
            ref_d[i] = sg * su;
        }
        check_tol("situ_glu_interleaved_f16 vs fp64", rel_l2_err(got_f, ref_d), 1e-3);
    }
}

}  // namespace ernie55_kernels_parity_detail
