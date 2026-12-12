// src/models/ernie55/kernels/kernels_parity_dsa.cpp - the ERNIE-5.5-Flash kernels parity test's MLA-DSA checks: the
// attention with the Lightning Indexer, the split attention, the preabsorbed tensor-core attention and the batched
// tensor-core indexer.
#include "kernels_parity_common.hpp"

#include "basalt/models/ernie55/kernels.hpp"
#include "basalt/models/ernie55/cache_layout.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace ernie55_kernels_parity_detail {

// -----------------------------------------------------------------------------
// 4. MLA-DSA + Lightning Indexer Pipeline
// -----------------------------------------------------------------------------
void test_mla_dsa() {
    const int N = 40;
    const int win = 8, top_k = 6, width = top_k + win;
    const int idx_h = 64, idx_d = 128, rope_d = 64;
    const int NH = 4, qk_nope = 64, qk_rope = 64, kv_lora = 128, v_dim = 64;
    const float eps = 1e-6f;
    const RopeTable rt = rope_table_plain(100000.0f);

    // Indexer prepare + topk_merge (FP16 cache)
    auto iq = rand_vec((size_t) N * idx_h * idx_d, -0.5f, 0.5f, 401);
    auto ik = rand_vec((size_t) N * idx_d, -0.5f, 0.5f, 402);
    auto knw = rand_vec(idx_d, 0.8f, 1.2f, 403);
    auto knb = rand_vec(idx_d, -0.2f, 0.2f, 404);
    auto iw = rand_vec((size_t) N * idx_h, 0.1f, 1.0f, 405);
    std::vector<int32_t> pos(N);
    for (int i = 0; i < N; ++i) pos[i] = i;

    DevBuf<float> diq(iq.size()), dik(ik.size()), dknw(idx_d), dknb(idx_d), diw(iw.size());
    DevBuf<int32_t> dpos(N), dsel((size_t) N * width);
    DevBuf<uint8_t> didx_k((size_t) N * idx_d * 2);
    DevBuf<float> dscores((size_t) N * N);
    diq.upload(iq); dik.upload(ik); dknw.upload(knw); dknb.upload(knb); diw.upload(iw); dpos.upload(pos);
    dsa_indexer_prepare(diq.ptr, dik.ptr, dknw.ptr, dknb.ptr, dpos.ptr, N, idx_h, idx_d, rope_d, eps, rt,
                        didx_k.ptr, false, nullptr);
    dsa_indexer_topk_merge(diq.ptr, diw.ptr, didx_k.ptr, dpos.ptr, N, idx_h, idx_d, top_k, win, false,
                           dsel.ptr, nullptr, dscores.ptr, N);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Download transformed iq, ik and verify top-K for last token t = N - 1 against CPU scoring
    std::vector<float> hiq(iq.size()), hik(ik.size());
    std::vector<int32_t> hsel(N * width);
    diq.download(hiq); dik.download(hik); dsel.download(hsel);

    const int t = N - 1;
    const int older_n = N - win;
    const double wscale = 1.0 / std::sqrt((double) (idx_d * idx_h));
    std::vector<std::pair<double, int>> scored;
    for (int j = 0; j < older_n; ++j) {
        double tot = 0.0;
        for (int h = 0; h < idx_h; ++h) {
            double dot = 0.0;
            for (int d = 0; d < idx_d; ++d) dot += (double) hiq[(t * idx_h + h) * idx_d + d] * hik[j * idx_d + d];
            if (dot > 0.0) tot += dot * iw[t * idx_h + h] * wscale;
        }
        scored.push_back({tot, j});
    }
    std::sort(scored.begin(), scored.end(), [](auto& a, auto& b) { return a.first > b.first; });
    std::vector<int> gpu_older(hsel.begin() + t * width, hsel.begin() + t * width + top_k);
    std::vector<int> ref_older;
    for (int k = 0; k < top_k; ++k) ref_older.push_back(scored[k].second);
    std::sort(gpu_older.begin(), gpu_older.end());
    std::sort(ref_older.begin(), ref_older.end());
    double topk_err = 0.0;
    for (int k = 0; k < top_k; ++k) topk_err += (gpu_older[k] != ref_older[k]) ? 1.0 : 0.0;
    // Also verify trailing sliding window [N - win .. N - 1]
    for (int k = 0; k < win; ++k) topk_err += (hsel[t * width + top_k + k] != (N - win + k)) ? 1.0 : 0.0;
    check_tol("dsa_indexer_prepare + topk_merge", topk_err, 0.0);

    // Absorbed sparse MLA attention parity (FP16 KV cache + Q8_0 kv_b)
    auto q_mla = rand_vec((size_t) N * NH * (qk_nope + qk_rope), -0.5f, 0.5f, 406);
    auto kv_a = rand_vec((size_t) N * (kv_lora + qk_rope), -0.5f, 0.5f, 407);
    auto kv_nw = rand_vec(kv_lora, 0.8f, 1.2f, 408);
    auto kv_b_f = rand_vec((size_t) NH * (qk_nope + v_dim) * kv_lora, -0.3f, 0.3f, 409);
    auto sink = rand_vec(NH, -1.0f, 1.0f, 410);
    std::vector<uint8_t> kv_b_q8;
    quantize_q8_0(kv_b_f, NH * (qk_nope + v_dim), kv_lora, kv_b_q8);
    auto kv_b_deq = dequantize_q8_0(kv_b_q8, NH * (qk_nope + v_dim), kv_lora);

    DevBuf<float> dqm(q_mla.size()), dkva(kv_a.size()), dkvnw(kv_lora), dsink(NH), dmo((size_t) NH * v_dim);
    DevBuf<uint8_t> dkv_cache((size_t) N * (kv_lora + qk_rope) * 2), dkvb(kv_b_q8.size());
    dqm.upload(q_mla); dkva.upload(kv_a); dkvnw.upload(kv_nw); dsink.upload(sink); dkvb.upload(kv_b_q8);

    dsa_qkv_rope_and_store(dqm.ptr, dkva.ptr, dkvnw.ptr, dpos.ptr, N, NH, qk_nope, qk_rope, kv_lora, eps, rt,
                           dkv_cache.ptr, false, nullptr);
    dsa_mla_attention(dqm.ptr + (size_t) t * NH * (qk_nope + qk_rope), dkv_cache.ptr, dkvb.ptr, dsink.ptr,
                      dsel.ptr + (size_t) t * width, 1, NH, qk_nope, qk_rope, kv_lora, v_dim, width, false,
                      dmo.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Download post-RoPE q and FP16 kv_cache to compare attention math directly
    std::vector<float> hqm(q_mla.size()), hmo((size_t) NH * v_dim);
    std::vector<uint8_t> hkvc(dkv_cache.count);
    dqm.download(hqm); dmo.download(hmo); dkv_cache.download(hkvc);
    const __half* hkv_h = reinterpret_cast<const __half*>(hkvc.data());

    std::vector<double> ref_mla((size_t) NH * v_dim, 0.0);
    const int qd = qk_nope + qk_rope;
    const double scale = 1.0 / std::sqrt((double) qd);
    for (int h = 0; h < NH; ++h) {
        const float* qr = hqm.data() + (t * NH + h) * qd;
        const double* w_uk = kv_b_deq.data() + (size_t) h * (qk_nope + v_dim) * kv_lora;
        const double* w_uv = w_uk + (size_t) qk_nope * kv_lora;
        std::vector<double> q_lat(kv_lora, 0.0);
        for (int c = 0; c < kv_lora; ++c)
            for (int r = 0; r < qk_nope; ++r) q_lat[c] += (double) qr[r] * w_uk[r * kv_lora + c];
        std::vector<double> scs;
        std::vector<int> cells;
        for (int s_i = 0; s_i < width; ++s_i) {
            int cell = hsel[t * width + s_i];
            if (cell < 0) break;
            const __half* row = hkv_h + (size_t) cell * (kv_lora + qk_rope);
            double dot = 0.0;
            for (int c = 0; c < kv_lora; ++c) dot += q_lat[c] * __half2float(row[c]);
            for (int c = 0; c < qk_rope; ++c) dot += (double) qr[qk_nope + c] * __half2float(row[kv_lora + c]);
            scs.push_back(dot * scale);
            cells.push_back(cell);
        }
        double mx = sink[h];
        for (double s : scs) mx = std::max(mx, s);
        double l = std::exp((double) sink[h] - mx);
        std::vector<double> o_lat(kv_lora, 0.0);
        for (size_t i = 0; i < scs.size(); ++i) {
            double w = std::exp(scs[i] - mx);
            l += w;
            const __half* row = hkv_h + (size_t) cells[i] * (kv_lora + qk_rope);
            for (int c = 0; c < kv_lora; ++c) o_lat[c] += w * __half2float(row[c]);
        }
        for (int c = 0; c < kv_lora; ++c) o_lat[c] /= l;
        for (int r = 0; r < v_dim; ++r) {
            double acc = 0.0;
            for (int c = 0; c < kv_lora; ++c) acc += w_uv[r * kv_lora + c] * o_lat[c];
            ref_mla[h * v_dim + r] = acc;
        }
    }
    check_tol("dsa_mla_attention (absorbed Q8_0 + sink)", rel_l2_err(hmo, ref_mla), 5e-4);
}

// The decode windows' split DSA attention against the one-block-a-head-group kernel, at the model's geometry
// (64 heads, nope 192, rope 64, lora 512, v 256), FP8 cache, for 1 and 3 rows with trailing -1 selections.
void test_dsa_split() {
    const int NH = 64, nope = 192, rope = 64, lora = 512, vd = 256, N = 700, width = 2176, RW = 8;
    const int row_bytes = 656;
    auto q = rand_vec((size_t) RW * NH * (nope + rope), -0.5f, 0.5f, 501);
    auto kv_b_f = rand_vec((size_t) NH * (nope + vd) * lora, -0.05f, 0.05f, 502);
    auto sink = rand_vec(NH, -1.0f, 1.0f, 503);
    std::vector<uint8_t> kv_b_q8;
    quantize_q8_0(kv_b_f, NH * (nope + vd), lora, kv_b_q8);
    // an FP8 cache row: 512 E4M3 codes, 4 float scales, 64 BF16 rope values
    std::vector<uint8_t> cache((size_t) N * row_bytes);
    uint32_t st = 7;
    for (int c = 0; c < N; ++c) {
        uint8_t* r = cache.data() + (size_t) c * row_bytes;
        for (int i = 0; i < lora; ++i) {
            st = st * 1664525u + 1013904223u;
            uint8_t b = (uint8_t) (st >> 24);
            if ((b & 0x7f) >= 0x7e) b &= 0xf0;   // no NaN codes
            r[i] = b;
        }
        float sc[4] = {0.01f, 0.02f, 0.015f, 0.012f};
        std::memcpy(r + lora, sc, sizeof(sc));
        for (int i = 0; i < rope; ++i) {
            st = st * 1664525u + 1013904223u;
            const float v = ((float) (st >> 8) / 16777216.0f - 0.5f);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            const uint16_t bf = (uint16_t) (u >> 16);
            std::memcpy(r + lora + 16 + 2 * i, &bf, 2);
        }
    }
    std::vector<int32_t> sel((size_t) RW * width, -1);
    for (int t = 0; t < RW; ++t)
        for (int i = 0; i < N - 50 * t; ++i) sel[(size_t) t * width + i] = (i * 7 + t) % N;
    DevBuf<float> dq(q.size()), dsink(NH), da((size_t) RW * NH * vd), db((size_t) RW * NH * vd);
    DevBuf<float> dpart((size_t) kAttnSplitSlots * NH * kAttnPartFloats), dql((size_t) 8 * NH * lora);
    DevBuf<uint8_t> dkvb(kv_b_q8.size()), dcache(cache.size());
    DevBuf<int32_t> dsel(sel.size());
    std::vector<int32_t> pos(RW);   // a row's selection holds its first pos + 1 positions
    for (int t = 0; t < RW; ++t) pos[(size_t) t] = N - 50 * t - 1;
    DevBuf<int32_t> dpos(pos.size());
    dq.upload(q); dsink.upload(sink); dkvb.upload(kv_b_q8); dcache.upload(cache); dsel.upload(sel); dpos.upload(pos);
    for (int rows : {1, 3, 8}) {
        dsa_mla_attention(dq.ptr, dcache.ptr, dkvb.ptr, dsink.ptr, dsel.ptr, rows, NH, nope, rope, lora, vd, width, true,
                          da.ptr, nullptr);
        const bool ok = dsa_mla_attention_split(dq.ptr, dcache.ptr, dkvb.ptr, dsink.ptr, dsel.ptr, dpos.ptr, rows, NH, nope,
                                                rope, lora, vd, width, true, db.ptr, dpart.ptr, dql.ptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ha((size_t) RW * NH * vd), hb((size_t) RW * NH * vd);
        da.download(ha);
        db.download(hb);
        ha.resize((size_t) rows * NH * vd);
        hb.resize((size_t) rows * NH * vd);
        std::vector<double> ref(ha.begin(), ha.end());
        char name[64];
        std::snprintf(name, sizeof(name), "dsa_mla_attention_split (%d rows)", rows);
        check_tol(name, ok ? rel_l2_err(hb, ref) : 1.0, 1e-5);
    }
}

void test_dsa_preabsorbed_mma512() {
    const int T = 32, NH = 64, kLora = 512, kNope = 192, kRope = 64, kQd = kNope + kRope;
    const int n_cells = 140, sel_w = 100;
    auto q_lat = rand_vec((size_t) NH * T * kLora, -0.35f, 0.35f, 1101);
    auto q_full = rand_vec((size_t) T * NH * kQd, -0.35f, 0.35f, 1102);
    auto sink = rand_vec(NH, -1.0f, 1.0f, 1103);

    // Varying valid prefix lengths across tokens (including partial 32-key tiles, full tiles, and sentinel -1)
    std::vector<int32_t> sel_idx((size_t) T * sel_w, -1);
    uint32_t rng = 4242u;
    for (int t = 0; t < T; ++t) {
        const int n_valid = (t == 0) ? 0 : (t == 1 ? 17 : (t % 3 == 0 ? sel_w : 32 + (t * 7) % (sel_w - 32)));
        for (int s = 0; s < n_valid; ++s) {
            rng = rng * 1664525u + 1013904223u;
            sel_idx[(size_t) t * sel_w + s] = (int32_t) ((rng >> 8) % (uint32_t) n_cells);
        }
    }

    DevBuf<float> dql(q_lat.size()), dqf(q_full.size()), dsink(NH);
    DevBuf<int32_t> dsel(sel_idx.size());
    dql.upload(q_lat); dqf.upload(q_full); dsink.upload(sink); dsel.upload(sel_idx);

    for (int prof : {0, 1, 2, 3}) {   // bit 0 = FP8 cache; bit 1 = wide amplitude: values up to +-16, BF16 rope far
        const bool fp8 = (prof & 1) != 0;    // beyond FP16's range (70000..120000), FP8 group scale 2^-18
        const bool wide = (prof & 2) != 0;
        const size_t row_bytes = fp8 ? (size_t) layout::kDsaFp8RowBytes : (size_t) (kLora + kRope) * 2;
        std::vector<uint8_t> cache((size_t) n_cells * row_bytes, 0);
        std::vector<std::vector<double>> deq(n_cells, std::vector<double>(kLora + kRope, 0.0));
        uint32_t st = fp8 ? 31u : 32u;
        auto rnd = [&st](float lo, float hi) {
            st = st * 1664525u + 1013904223u;
            return lo + (float) (st >> 8) / 16777216.0f * (hi - lo);
        };
        for (int s = 0; s < n_cells; ++s) {
            uint8_t* r = cache.data() + (size_t) s * row_bytes;
            if (!fp8) {
                __half* h = reinterpret_cast<__half*>(r);
                for (int c = 0; c < kLora + kRope; ++c) {
                    h[c] = __float2half_rn(rnd(wide ? -16.0f : -0.5f, wide ? 16.0f : 0.5f));
                    deq[s][c] = __half2float(h[c]);
                }
            } else {
                float scales[4];
                for (int g = 0; g < 4; ++g) {
                    scales[g] = (float) std::ldexp(1.0, wide ? -18 : -6 - ((s + g) % 5));
                    std::memcpy(r + kLora + 4 * g, &scales[g], 4);
                }
                for (int c = 0; c < kLora; ++c) {
                    st = st * 1664525u + 1013904223u;
                    uint8_t b = (uint8_t) (st >> 24);
                    if ((b & 0x7f) >= 0x7e) b &= 0x70;
                    r[c] = b;
                    deq[s][c] = e4m3_code_f64(b) * (double) scales[c >> 7];
                }
                for (int c = 0; c < kRope; ++c) {
                    // the wide profile pushes the BF16 rope past FP16's range (the MMA path and the reference
                    // saturate it to +-65504); one pattern for every cell, so the softmax weights do not hinge on an
                    // FP32-vs-FP64 argmax flip while the saturation still runs
                    const float rv = wide ? (float) ((c & 1) ? -70000 : 70000) : rnd(-0.5f, 0.5f);
                    const uint16_t bf = __bfloat16_as_ushort(__float2bfloat16(rv));
                    std::memcpy(r + 528 + 2 * c, &bf, 2);
                    const double raw = __bfloat162float(__ushort_as_bfloat16(bf));
                    deq[s][kLora + c] = std::max(-65504.0, std::min(65504.0, raw));
                }
            }
        }

        DevBuf<uint8_t> dkv(cache.size());
        dkv.upload(cache);

        std::vector<double> ref((size_t) NH * T * kLora, 0.0);
        const double scale = 1.0 / std::sqrt((double) kQd);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < NH; ++h) {
                const float* ql = q_lat.data() + ((size_t) h * T + t) * kLora;
                const float* qp = q_full.data() + ((size_t) t * NH + h) * kQd + kNope;
                double m = sink[h], l = 1.0;
                std::vector<double> acc(kLora, 0.0);
                for (int s = 0; s < sel_w; ++s) {
                    const int32_t cell = sel_idx[(size_t) t * sel_w + s];
                    if (cell < 0) break;
                    double dot = 0.0;
                    for (int c = 0; c < kLora; ++c) dot += (double) ql[c] * deq[cell][c];
                    for (int c = 0; c < kRope; ++c) dot += (double) qp[c] * deq[cell][kLora + c];
                    const double sc = dot * scale;
                    const double mn = std::max(m, sc);
                    const double alpha = std::exp(m - mn), beta = std::exp(sc - mn);
                    l = l * alpha + beta;
                    m = mn;
                    for (int c = 0; c < kLora; ++c) acc[c] = acc[c] * alpha + beta * deq[cell][c];
                }
                for (int c = 0; c < kLora; ++c) ref[((size_t) h * T + t) * kLora + c] = acc[c] / l;
            }
        }

        DevBuf<uint16_t> dmma((size_t) NH * T * kLora);
        dsa_mla_attention_preabsorbed(dql.ptr, dqf.ptr, dkv.ptr, dsink.ptr, dsel.ptr, T, NH, kNope, kRope, kLora,
                                      sel_w, fp8, dmma.ptr, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint16_t> hmm16((size_t) NH * T * kLora);
        dmma.download(hmm16);
        std::vector<float> hmm(hmm16.size());
        for (size_t i = 0; i < hmm16.size(); ++i) hmm[i] = __half2float(__ushort_as_half(hmm16[i]));

        char name[112];
        std::snprintf(name, sizeof name, "dsa_mla preabsorbed mma512 (32 tok, 64 heads, %s%s) vs fp64",
                      fp8 ? "fp8" : "f16", wide ? ", wide" : "");
        // the wide profile's saturated rope values are one pattern for every cell, so the scores differ only through
        // the tiny FP8 values and the check does not hinge on an FP32-vs-FP64 argmax flip; a broken saturation (an
        // +-Inf operand, hence NaN, or operands off by the 65504 clamp) still fails it outright
        check_tol(name, rel_l2_err(hmm, ref), 3e-3);
        if (wide && fp8) {
            int non_finite = 0;
            for (float v : hmm) non_finite += std::isfinite(v) ? 0 : 1;
            check_tol("dsa_mla preabsorbed mma512 (32 tok, 64 heads, fp8, wide) finite", (double) non_finite, 0.0);
        }
    }
}

// -----------------------------------------------------------------------------
// 11. The batched Tensor-Core Lightning Indexer of session_forward.cpp's `use_tc_indexer` path at its widest batch: tw = 128
//     query tokens per pass, one dequantized BF16 key tile of tile_k = 64 keys per cuBLAS GEMM, tiles over
//     k0 = 0, 64, 128.  pos[t] = 70..197 with win_size = 32 puts the `older_n == top_k` boundary inside the batch (at
//     pos = 95): the first 26 tokens take the select kernel's `older_n <= top_k` shortcut (whose scores the reduce
//     kernel never writes) while the rest run the radix top-K over an `older_n` of up to 166.  scores_buf starts
//     filled with quiet NaN over its whole extent, so one index outside [0, older_n) or outside the trailing window
//     means a NaN (or a stale byte) got into a selection.  Checked against a CPU FP64 reference of the exact BF16
//     operands the GEMM read, against a CPU exact top-K of the scores the GPU itself produced, and against
//     dsa_indexer_topk_merge's own selection on the same BF16-rounded queries.
// -----------------------------------------------------------------------------
void test_dsa_indexer_batched128() {
    const int tw = 128, idx_h = 64, idx_d = 128, top_k = 64, win = 32, tile_k = 64, pos0 = 70;
    const int scores_stride = pos0 + tw;   // the session strides a batch's scores by the chunk's last position + 1
    const int sel_w = top_k + win;
    std::vector<int32_t> pos(tw);
    for (int t = 0; t < tw; ++t) pos[t] = pos0 + t;                       // older_n = 39..166
    const int tw_older = pos[tw - 1] + 1 - win, n_keys = pos0 + tw;       // 166 scored keys, 198 cache rows

    // The keys and queries through dsa_indexer_prepare itself: rows 0..197 in the cache (so every key a token below
    // scores exists), and the batch's queries are the rows of the tokens the batch asks about
    const RopeTable rt = rope_table_plain(100000.0f);
    auto iq_all = rand_vec((size_t) n_keys * idx_h * idx_d, -0.5f, 0.5f, 1301);
    auto ik_all = rand_vec((size_t) n_keys * idx_d, -0.5f, 0.5f, 1302);
    auto knw = rand_vec(idx_d, 0.8f, 1.2f, 1303);
    auto knb = rand_vec(idx_d, -0.2f, 0.2f, 1304);
    auto iw = rand_vec((size_t) tw * idx_h, 0.05f, 1.0f, 1305);
    std::vector<int32_t> pos_keys(n_keys);
    for (int j = 0; j < n_keys; ++j) pos_keys[j] = j;

    DevBuf<float> diq(iq_all.size()), dik(ik_all.size()), dknw(idx_d), dknb(idx_d), diw(iw.size());
    DevBuf<int32_t> dpos_keys(n_keys), dpos(tw);
    diq.upload(iq_all); dik.upload(ik_all); dknw.upload(knw); dknb.upload(knb); diw.upload(iw);
    dpos_keys.upload(pos_keys); dpos.upload(pos);
    DevBuf<uint8_t> dk_idx((size_t) n_keys * layout::kIdxFp4RowBytes);
    dsa_indexer_prepare(diq.ptr, dik.ptr, dknw.ptr, dknb.ptr, dpos_keys.ptr, n_keys, idx_h, idx_d, 64, 1e-6f, rt,
                        dk_idx.ptr, true, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    // The Tensor-Core path scores BF16 queries against BF16 keys; round the queries to BF16 and hand the very same
    // values to the FP32 dsa_indexer_topk_merge reference, so the two paths differ only by their accumulation order
    std::vector<float> hiq(iq_all.size());
    diq.download(hiq);
    std::vector<uint16_t> hiq_bf16(iq_all.size());
    for (size_t i = 0; i < hiq.size(); ++i) {
        hiq_bf16[i] = __bfloat16_as_ushort(__float2bfloat16(hiq[i]));
        hiq[i] = __bfloat162float(__ushort_as_bfloat16(hiq_bf16[i]));
    }
    diq.upload(hiq);   // the FP32 reference scores the BF16 values, too
    DevBuf<uint16_t> d_qb(iq_all.size());
    d_qb.upload(hiq_bf16);

    DevBuf<uint16_t> d_kb((size_t) tile_k * idx_d);
    DevBuf<float> d_dots((size_t) tw * idx_h * tile_k);
    DevBuf<int32_t> d_sel((size_t) tw * sel_w), d_ref_sel((size_t) tw * sel_w);
    DevBuf<float> d_scores((size_t) tw * scores_stride), d_ref_scores((size_t) tw * scores_stride);
    const std::vector<float> all_nan((size_t) tw * scores_stride, std::numeric_limits<float>::quiet_NaN());
    d_scores.upload(all_nan);   // nothing outside a row's [0, older_n) is ever written: what is left must stay NaN
    d_ref_scores.upload(all_nan);

    cublasHandle_t hb = nullptr;
    if (cublasCreate(&hb) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublasCreate failed\n"); std::exit(2); }
    const float alpha = 1.0f, beta = 0.0f;
    for (int k0 = 0; k0 < tw_older; k0 += tile_k) {
        const int kn = std::min(tile_k, tw_older - k0);
        dsa_dequant_idx_k_bf16(dk_idx.ptr, k0, kn, idx_d, true, d_kb.ptr, nullptr);
        if (cublasGemmEx(hb, CUBLAS_OP_T, CUBLAS_OP_N, kn, tw * idx_h, idx_d, &alpha, d_kb.ptr, CUDA_R_16BF, idx_d,
                         d_qb.ptr + (size_t) pos0 * idx_h * idx_d, CUDA_R_16BF, idx_d, &beta, d_dots.ptr, CUDA_R_32F,
                         kn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "cublasGemmEx failed\n");
            std::exit(2);
        }
        dsa_indexer_reduce_tile(d_dots.ptr, diw.ptr, dpos.ptr, tw, idx_h, idx_d, top_k, win, k0, kn, d_scores.ptr,
                                scores_stride, nullptr);
    }
    dsa_indexer_select_cached(d_scores.ptr, scores_stride, dpos.ptr, tw, top_k, win, d_sel.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    cublasDestroy(hb);

    std::vector<float> h_scores(all_nan.size());
    h_scores.assign(h_scores.size(), 0.0f);
    CUDA_CHECK(cudaMemcpy(h_scores.data(), d_scores.ptr, h_scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<int32_t> h_sel((size_t) tw * sel_w), h_ref_sel((size_t) tw * sel_w);
    d_sel.download(h_sel);

    // The FP32 reference path on the same cache and the same (BF16-rounded) queries, one batch of 128 tokens
    dsa_indexer_topk_merge(diq.ptr + (size_t) pos0 * idx_h * idx_d, diw.ptr, dk_idx.ptr, dpos.ptr, tw, idx_h, idx_d,
                           top_k, win, true, d_ref_sel.ptr, nullptr, d_ref_scores.ptr, scores_stride);
    CUDA_CHECK(cudaDeviceSynchronize());
    d_ref_sel.download(h_ref_sel);

    // The keys exactly as the GEMM saw them (MXFP4 dequantized to BF16 is exact), for the CPU score reference
    DevBuf<uint16_t> d_kb_all((size_t) tw_older * idx_d);
    dsa_dequant_idx_k_bf16(dk_idx.ptr, 0, tw_older, idx_d, true, d_kb_all.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> h_kb_all((size_t) tw_older * idx_d);
    d_kb_all.download(h_kb_all);

    int bounds_err = 0, topk_err = 0, merge_err = 0, nan_read = 0;
    std::vector<float> gpu_scores;
    std::vector<double> cpu_scores;
    const double wscale = 1.0 / std::sqrt((double) (idx_d * idx_h));
    for (int t = 0; t < tw; ++t) {
        const int seq_len = pos[t] + 1, older_n = std::max(0, seq_len - win);
        const int swa_n = std::min(seq_len, win), keep_k = std::min(older_n, top_k);
        std::vector<float> row(scores_stride, 0.0f);
        if (older_n > top_k) {   // a token at or below the boundary writes (and needs) no scores at all
            for (int j = 0; j < older_n; ++j) {
                double tot = 0.0;
                for (int h = 0; h < idx_h; ++h) {
                    double dot = 0.0;
                    const uint16_t* qr = hiq_bf16.data() + ((size_t) (pos0 + t) * idx_h + h) * idx_d;
                    const uint16_t* kr = h_kb_all.data() + (size_t) j * idx_d;
                    for (int d = 0; d < idx_d; ++d)
                        dot += (double) __bfloat162float(__ushort_as_bfloat16(qr[d])) *
                               __bfloat162float(__ushort_as_bfloat16(kr[d]));
                    if (dot > 0.0) tot += dot * (double) iw[(size_t) t * idx_h + h] * wscale;
                }
                row[j] = h_scores[(size_t) t * scores_stride + j];
                if (!std::isfinite(row[j])) ++nan_read;   // a scored key must never read the NaN fill
                gpu_scores.push_back(row[j]);
                cpu_scores.push_back(tot);
            }
        }
        // The exact top-K of the scores the GPU produced, ties by lowest index like the radix kernel
        std::vector<std::pair<float, int>> scored;
        for (int j = 0; j < older_n; ++j) scored.push_back({row[j], j});
        std::sort(scored.begin(), scored.end(), [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        const int part_n = older_n <= top_k ? seq_len : keep_k;   // the shortcut keeps the whole selection in order
        std::vector<int> want_top;
        for (int k = 0; k < part_n; ++k)
            want_top.push_back(older_n <= top_k ? k : scored[(size_t) k].second);
        std::sort(want_top.begin(), want_top.end());
        std::vector<int> got_top(h_sel.begin() + (size_t) t * sel_w,
                                 h_sel.begin() + (size_t) t * sel_w + part_n);
        std::sort(got_top.begin(), got_top.end());
        topk_err += (got_top != want_top) ? 1 : 0;
        // Every entry in range, the trailing window exact, and the padding -1
        for (int i = 0; i < keep_k; ++i) {
            const int32_t v = h_sel[(size_t) t * sel_w + i];
            if (v < 0 || v >= older_n) ++bounds_err;
        }
        for (int i = keep_k; i < keep_k + swa_n; ++i)
            if (h_sel[(size_t) t * sel_w + i] != seq_len - swa_n + (i - keep_k)) ++bounds_err;
        for (int i = keep_k + swa_n; i < sel_w; ++i)
            if (h_sel[(size_t) t * sel_w + i] != -1) ++bounds_err;
        // The FP32 reference path picked the same keys and padded the same way
        std::vector<int> got_top2(h_sel.begin() + (size_t) t * sel_w,
                                  h_sel.begin() + (size_t) t * sel_w + part_n);
        std::vector<int> ref_top(h_ref_sel.begin() + (size_t) t * sel_w,
                                 h_ref_sel.begin() + (size_t) t * sel_w + part_n);
        std::sort(got_top2.begin(), got_top2.end());
        std::sort(ref_top.begin(), ref_top.end());
        merge_err += (ref_top != got_top2) ? 1 : 0;
        for (int i = part_n; i < sel_w; ++i)
            if (h_ref_sel[(size_t) t * sel_w + i] != h_sel[(size_t) t * sel_w + i]) ++merge_err;
    }
    check_tol("dsa_indexer batched128 (tc) scores vs fp64", rel_l2_err(gpu_scores, cpu_scores), 5e-3);
    check_tol("dsa_indexer batched128 (tc) exact top-K", (double) topk_err, 0.0);
    check_tol("dsa_indexer batched128 (tc) window and bounds", (double) bounds_err, 0.0);
    check_tol("dsa_indexer batched128 (tc) no NaN read", (double) nan_read, 0.0);
    check_tol("dsa_indexer batched128 (tc) vs fp32 topk_merge", (double) merge_err, 0.0);
}

}  // namespace ernie55_kernels_parity_detail
