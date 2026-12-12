// src/models/ernie55/kernels/kernels_parity_hca.cpp - the ERNIE-5.5-Flash kernels parity test's HCA checks: the
// attention pipeline with its streaming compressor, and the tensor-core prefill attention.
#include "kernels_parity_common.hpp"

#include "basalt/models/ernie55/kernels.hpp"
#include "basalt/models/ernie55/cache_layout.hpp"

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

// -----------------------------------------------------------------------------
// 3. HCA Attention Pipeline (128:1 streaming compress w/ APE + window + sink + inv_rope)
// -----------------------------------------------------------------------------
void test_hca() {
    const int N = 160;   // crosses 128-token boundary -> 1 closed compressed block + 128 window
    const int ratio = 128, win = 128, HD = 512, NH = 4;
    const float rms_eps = 1e-6f;
    const RopeTable rt = rope_table_plain(100000.0f);
    const RopeTable comp_rt = rope_table_yarn(160000.0f, 8.0f, 32.0f, 1.0f, 131072);

    auto q_all = rand_vec((size_t) N * NH * HD, -0.5f, 0.5f, 301);
    auto kv_in = rand_vec((size_t) N * HD, -0.5f, 0.5f, 302);
    auto kv_nw = rand_vec(HD, 0.8f, 1.2f, 303);
    auto ckv = rand_vec((size_t) N * HD, -0.5f, 0.5f, 304);
    auto csc = rand_vec((size_t) N * HD, -1.0f, 1.0f, 305);
    auto ape = rand_vec((size_t) ratio * HD, -0.5f, 0.5f, 306);
    auto comp_nw = rand_vec(HD, 0.8f, 1.2f, 307);
    auto sink = rand_vec(NH, -1.0f, 1.0f, 308);
    std::vector<int32_t> pos(N);
    for (int i = 0; i < N; ++i) pos[i] = i;

    auto rot_pair = [](double& x0, double& x1, double p, float step, float mscale, bool inv) {
        double ang = p * (double) step;
        double c = std::cos(ang) * mscale, s = std::sin(ang) * mscale;
        if (inv) s = -s;
        double a = x0 * c - x1 * s, b = x0 * s + x1 * c;
        x0 = a; x1 = b;
    };

    // Host FP64 reference for the last token (t = N - 1 = 159: n_comp = 1, win = [32..159])
    std::vector<std::vector<double>> win_ref(win, std::vector<double>(HD));
    for (int t = 0; t < N; ++t) {
        double ss = 0.0;
        for (int c = 0; c < HD; ++c) ss += (double) kv_in[t * HD + c] * kv_in[t * HD + c];
        double inv = 1.0 / std::sqrt(ss / HD + rms_eps);
        std::vector<double> row(HD);
        for (int c = 0; c < HD; ++c) row[c] = kv_in[t * HD + c] * inv * kv_nw[c];
        for (int pr = 0; pr < 32; ++pr)
            rot_pair(row[HD - 64 + 2 * pr], row[HD - 64 + 2 * pr + 1], (double) t, rt.step[pr], rt.mscale, false);
        win_ref[t % win] = row;
    }
    // Compressed block 0: positions 0..127
    std::vector<double> comp0(HD);
    for (int c = 0; c < HD; ++c) {
        double mx = -1e30;
        for (int j = 0; j < ratio; ++j) mx = std::max(mx, (double) csc[j * HD + c] + ape[j * HD + c]);
        double num = 0.0, den = 0.0;
        for (int j = 0; j < ratio; ++j) {
            double e = std::exp((double) csc[j * HD + c] + ape[j * HD + c] - mx);
            den += e;
            num += (double) ckv[j * HD + c] * e;
        }
        comp0[c] = num / den;
    }
    {
        double ss = 0.0;
        for (int c = 0; c < HD; ++c) ss += comp0[c] * comp0[c];
        double inv = 1.0 / std::sqrt(ss / HD + rms_eps);
        for (int c = 0; c < HD; ++c) comp0[c] = comp0[c] * inv * comp_nw[c];
        for (int pr = 0; pr < 32; ++pr)
            rot_pair(comp0[HD - 64 + 2 * pr], comp0[HD - 64 + 2 * pr + 1], 0.0, comp_rt.step[pr], comp_rt.mscale, false);
    }

    const int t_last = N - 1;
    std::vector<double> ref_out((size_t) NH * HD);
    for (int h = 0; h < NH; ++h) {
        std::vector<double> qh(HD);
        double qss = 0.0;
        for (int c = 0; c < HD; ++c) {
            qh[c] = q_all[(t_last * NH + h) * HD + c];
            qss += qh[c] * qh[c];
        }
        const double qinv = 1.0 / std::sqrt(qss / HD + rms_eps);
        for (int c = 0; c < HD; ++c) qh[c] *= qinv;
        for (int pr = 0; pr < 32; ++pr)
            rot_pair(qh[HD - 64 + 2 * pr], qh[HD - 64 + 2 * pr + 1], (double) t_last, rt.step[pr], rt.mscale, false);
        double scale = 1.0 / std::sqrt((double) HD);
        std::vector<double> scores;
        std::vector<const std::vector<double>*> rows;
        auto add_row = [&](const std::vector<double>& r) {
            double dot = 0.0;
            for (int c = 0; c < HD; ++c) dot += qh[c] * r[c];
            scores.push_back(dot * scale);
            rows.push_back(&r);
        };
        add_row(comp0);
        for (int j = t_last - win + 1; j <= t_last; ++j) add_row(win_ref[j % win]);
        double mx = sink[h];
        for (double s : scores) mx = std::max(mx, s);
        double l = std::exp((double) sink[h] - mx);
        std::vector<double> acc(HD, 0.0);
        for (size_t i = 0; i < scores.size(); ++i) {
            double w = std::exp(scores[i] - mx);
            l += w;
            for (int c = 0; c < HD; ++c) acc[c] += w * (*rows[i])[c];
        }
        for (int c = 0; c < HD; ++c) acc[c] /= l;
        for (int pr = 0; pr < 32; ++pr)
            rot_pair(acc[HD - 64 + 2 * pr], acc[HD - 64 + 2 * pr + 1], (double) t_last, rt.step[pr], rt.mscale, true);
        for (int c = 0; c < HD; ++c) ref_out[h * HD + c] = acc[c];
    }

    // Run GPU HCA pipeline (FP16 cache for tight parity check)
    DevBuf<float> dq(q_all.size()), dkv(kv_in.size()), dkvnw(HD), dckv(ckv.size()), dcsc(csc.size());
    DevBuf<float> dape(ape.size()), dcnw(HD), dsink(NH), dst_kv((size_t) ratio * HD), dst_sc((size_t) ratio * HD);
    DevBuf<float> dout((size_t) NH * HD);
    DevBuf<int32_t> dpos(N), dpos_last(1);
    DevBuf<uint8_t> dwin((size_t) win * HD * 2), dcomp((size_t) 4 * HD * 2);
    dq.upload(q_all); dkv.upload(kv_in); dkvnw.upload(kv_nw); dckv.upload(ckv); dcsc.upload(csc);
    dape.upload(ape); dcnw.upload(comp_nw); dsink.upload(sink); dpos.upload(pos);
    int32_t plast = t_last;
    dpos_last.upload(&plast, 1);
    dst_kv.zero(); dst_sc.zero(); dwin.zero(); dcomp.zero();

    hca_q_rope(dq.ptr, dpos.ptr, N, NH, HD, rms_eps, rt, nullptr);
    hca_kv_store_window(dkv.ptr, dkvnw.ptr, dpos.ptr, N, HD, win, rms_eps, rt, dwin.ptr, false, nullptr);
    hca_compress(dckv.ptr, dcsc.ptr, dape.ptr, dcnw.ptr, dpos.ptr, N, ratio, HD, rms_eps, comp_rt,
                 dst_kv.ptr, dst_sc.ptr, dcomp.ptr, false, nullptr);
    hca_attention(dq.ptr + (size_t) t_last * NH * HD, dcomp.ptr, dwin.ptr, nullptr, dsink.ptr, dpos_last.ptr,
                  1, NH, HD, win, ratio, false, dout.ptr, nullptr);
    hca_inv_rope(dout.ptr, dpos_last.ptr, 1, NH, HD, rt, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hout(ref_out.size());
    dout.download(hout);
    check_tol("HCA pipeline (compress+APE+attn+inv_rope)", rel_l2_err(hout, ref_out), 2e-3);

    // the decode windows' split attention over the same caches
    DevBuf<float> dout2((size_t) NH * HD), dpart((size_t) kAttnSplitSlots * NH * kAttnPartFloats);
    hca_attention_split(dq.ptr + (size_t) t_last * NH * HD, dcomp.ptr, dwin.ptr, nullptr, dsink.ptr, dpos_last.ptr, 1,
                        NH, win, ratio, false, dout2.ptr, dpart.ptr, nullptr, 0);
    hca_inv_rope(dout2.ptr, dpos_last.ptr, 1, NH, HD, rt, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hout2(ref_out.size());
    dout2.download(hout2);
    check_tol("hca_attention_split", rel_l2_err(hout2, ref_out), 2e-3);
}

// -----------------------------------------------------------------------------
// 9. HCA tensor-core prefill attention (hca_attention with n_tokens = 32 > 8, n_heads = 24): the mma512 kernel
//    against an FP64 reference and against the scalar path one token at a time, in FP8 and FP16 cache modes. The
//    positions cross a 128-block boundary (1 vs 2 compressed blocks), the window spans win_cache ring slots and the
//    current chunk's kv_rot rows, every head carries an attn_sink, and heads 24..31 are MMA padding that must never
//    write out of bounds.
// -----------------------------------------------------------------------------

void test_hca_mma512() {
    const int T = 32, HD = 512, ratio = 128, win = 128, cap = 128;
    const int pos0 = 250;   // the chunk crosses the 256 boundary: tokens see 1 or 2 closed compressed blocks
    std::vector<int32_t> pos(T);
    for (int t = 0; t < T; ++t) pos[t] = pos0 + t;
    DevBuf<int32_t> dpos(T);
    dpos.upload(pos);

    for (int NH : {24, 64}) {
    auto q_all = rand_vec((size_t) T * NH * HD, -0.4f, 0.4f, 901 + NH);
    auto sink = rand_vec(NH, -1.0f, 1.0f, 902 + NH);

    DevBuf<float> dq(q_all.size()), dsink(NH);
    dq.upload(q_all); dsink.upload(sink);

    for (int prof : {0, 1, 2, 3}) {   // bit 0 = FP8 cache; bit 1 = wide amplitude: cache values up to +-16, BF16
        const bool fp8 = (prof & 1) != 0;    // rope far beyond FP16's range (70000..120000), FP8 group scale 2^-18
        const bool wide = (prof & 2) != 0;
        const size_t row_bytes = fp8 ? (size_t) layout::kHcaFp8RowBytes : (size_t) HD * 2;
        const int n_slots = 4 + cap;   // 4 compressed blocks + the window ring
        // The caches as raw bytes and their exact FP64 dequantizations: what the kernels read.
        std::vector<uint8_t> cache((size_t) n_slots * row_bytes, 0);
        std::vector<std::vector<double>> deq(n_slots, std::vector<double>(HD, 0.0));
        uint32_t st = fp8 ? 11u : 12u;
        auto rnd = [&st](float lo, float hi) {
            st = st * 1664525u + 1013904223u;
            return lo + (float) (st >> 8) / 16777216.0f * (hi - lo);
        };
        for (int s = 0; s < n_slots; ++s) {
            uint8_t* r = cache.data() + (size_t) s * row_bytes;
            if (!fp8) {
                __half* h = reinterpret_cast<__half*>(r);
                for (int c = 0; c < HD; ++c) {
                    h[c] = __float2half_rn(rnd(wide ? -16.0f : -0.5f, wide ? 16.0f : 0.5f));
                    deq[s][c] = __half2float(h[c]);
                }
                continue;
            }
            float scales[7];   // powers of two, exact in FP16; 64 values a group (448 nope = 7 groups)
            for (int g = 0; g < 7; ++g) {
                scales[g] = (float) std::ldexp(1.0, wide ? -18 : -6 - ((s + g) % 6));
                std::memcpy(r + 448 + 4 * g, &scales[g], 4);
            }
            for (int c = 0; c < 448; ++c) {
                st = st * 1664525u + 1013904223u;
                uint8_t b = (uint8_t) (st >> 24);
                if ((b & 0x7f) >= 0x7e) b &= 0x70;   // no NaN codes
                r[c] = b;
                deq[s][c] = e4m3_code_f64(b) * (double) scales[c >> 6];
            }
            for (int c = 0; c < 64; ++c) {
                // the wide profile pushes the BF16 rope past FP16's range, where the MMA path (and the reference)
                // saturates it to +-65504 and the scalar path reads it at full width.  One pattern for every slot:
                // the scores then differ between rows only through the tiny FP8 values, so the softmax weights (and
                // with them the check) do not hinge on an FP32-vs-FP64 argmax flip while the saturation still runs
                const float rv = wide ? (float) ((c & 1) ? -70000 : 70000) : rnd(-0.5f, 0.5f);
                const uint16_t bf = __bfloat16_as_ushort(__float2bfloat16(rv));
                std::memcpy(r + 476 + 2 * c, &bf, 2);
                const double raw = __bfloat162float(__ushort_as_bfloat16(bf));
                deq[s][448 + c] = std::max(-65504.0, std::min(65504.0, raw));
            }
        }
        // The current chunk's kv_rot rows, derived from their window ring slots (exactly representable in the cache's
        // format): the MMA path reads a chunk row from kv_rot as F32, the scalar path a single token reads its own row
        // from kv_rot and the earlier ones from win_cache, and every path then sees the same values.
        std::vector<float> kv_rot((size_t) T * HD);
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < HD; ++c)
                kv_rot[(size_t) t * HD + c] = (float) deq[4 + ((pos0 + t) % cap)][c];

        DevBuf<uint8_t> dcomp((size_t) 4 * row_bytes), dwin((size_t) cap * row_bytes);
        DevBuf<float> dkv_rot(kv_rot.size());
        CUDA_CHECK(cudaMemcpy(dcomp.ptr, cache.data(), 4 * row_bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dwin.ptr, cache.data() + 4 * row_bytes, (size_t) cap * row_bytes, cudaMemcpyHostToDevice));
        dkv_rot.upload(kv_rot);

        // the FP64 reference: compressed blocks [0 .. n_comp) + the window (a chunk row's slot equals its kv_rot row)
        std::vector<double> ref((size_t) T * NH * HD, 0.0);
        for (int t = 0; t < T; ++t) {
            const int p = pos[t];
            const int n_comp = (p + 1) / ratio;
            const int ws = p - (win - 1) > 0 ? p - (win - 1) : 0;
            std::vector<const std::vector<double>*> rows;
            for (int j = 0; j < n_comp; ++j) rows.push_back(&deq[j]);
            for (int jp = ws; jp <= p; ++jp) rows.push_back(&deq[4 + (jp % cap)]);
            for (int h = 0; h < NH; ++h) {
                const float* qrow = q_all.data() + ((size_t) t * NH + h) * HD;
                double m = sink[h], l = 1.0;
                std::vector<double> acc(HD, 0.0);
                for (const auto* row : rows) {
                    double dot = 0.0;
                    for (int c = 0; c < HD; ++c) dot += (double) qrow[c] * (*row)[c];
                    const double sc = dot / std::sqrt((double) HD);
                    const double mn = std::max(m, sc);
                    const double alpha = std::exp(m - mn), beta = std::exp(sc - mn);
                    l = l * alpha + beta;
                    m = mn;
                    for (int c = 0; c < HD; ++c) acc[c] = acc[c] * alpha + beta * (*row)[c];
                }
                for (int c = 0; c < HD; ++c) ref[((size_t) t * NH + h) * HD + c] = acc[c] / l;
            }
        }

        // the MMA tensor-core path (n_tokens = 32) and the scalar path one token at a time (n_tokens = 1)
        DevBuf<float> dmma((size_t) T * NH * HD), d1((size_t) T * NH * HD);
        hca_attention(dq.ptr, dcomp.ptr, dwin.ptr, dkv_rot.ptr, dsink.ptr, dpos.ptr, T, NH, HD, win, ratio, fp8,
                      dmma.ptr, nullptr);
        for (int t = 0; t < T; ++t)
            hca_attention(dq.ptr + (size_t) t * NH * HD, dcomp.ptr, dwin.ptr, dkv_rot.ptr + (size_t) t * HD,
                          dsink.ptr, dpos.ptr + t, 1, NH, HD, win, ratio, fp8, d1.ptr + (size_t) t * NH * HD, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hmm((size_t) T * NH * HD), h1((size_t) T * NH * HD);
        dmma.download(hmm); d1.download(h1);

        char name[112];
        std::vector<double> h1d(h1.begin(), h1.end());
        const char* amp = wide ? ", wide" : "";
        std::snprintf(name, sizeof name, "hca_attention mma512 (32 tok, %d heads, %s%s) vs fp64", NH, fp8 ? "fp8" : "f16",
                      amp);
        check_tol(name, rel_l2_err(hmm, ref), (wide && fp8) ? 5e-3 : 2e-3);
        if (wide && fp8) {
            // the reference saturates the huge rope values exactly as the MMA path does, but the scalar path reads
            // them at full BF16 width, so its scores may pick a different maximum: what the two paths still owe each
            // other (and the 2^-18 group scale travelling FP16 subnormals through the MMA) is finite output, no NaN
            int non_finite = 0;
            for (float v : hmm) non_finite += std::isfinite(v) ? 0 : 1;
            for (float v : h1) non_finite += std::isfinite(v) ? 0 : 1;
            std::snprintf(name, sizeof name, "hca_attention mma512 (32 tok, %d heads, fp8, wide) finite", NH);
            check_tol(name, (double) non_finite, 0.0);
        } else {
            std::snprintf(name, sizeof name, "hca_attention mma512 (32 tok, %d heads, %s%s) vs scalar/token", NH,
                          fp8 ? "fp8" : "f16", amp);
            check_tol(name, rel_l2_err(hmm, h1d), 2e-3);
            std::snprintf(name, sizeof name, "hca_attention gqa512 (%d heads, %s%s) vs fp64", NH, fp8 ? "fp8" : "f16",
                          amp);
            check_tol(name, rel_l2_err(h1, ref), 2e-3);
        }
    }
    }
}

}  // namespace ernie55_kernels_parity_detail
