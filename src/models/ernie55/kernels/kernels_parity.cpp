// src/models/ernie55/kernels/kernels_parity.cpp - GPU parity tests for all ERNIE-5.5-Flash CUDA kernels
// against FP64 CPU references:
//   1. mHC mixes (1 / (sqrt(mean) + rms_eps)), pre, post (destination-first comb[d,s]), contract
//   2. FP32 LM-head multimax
//   3. SiTU-GLU (beta=4.0, linear_beta=25.0)
//   4. Split-feature sigmoid MoE router (512 experts, top-10, bias, renorm, per-expert scale)
//   5. VHA PostMix, sigmoid output gate, LayerNorm, orthonormal Walsh-Hadamard-128
//   6. HCA attention pipeline: q_rope, kv_store_window, 128:1 streaming compressor w/ additive APE,
//      multi-query attention w/ attn_sink, inv_rope
//   7. MLA-DSA + Lightning Indexer pipeline: dsa_qkv_rope_and_store, dsa_indexer_prepare,
//      dsa_indexer_topk_merge, dsa_mla_attention w/ Q8_0 kv_b and attn_sink
#include "kernels_parity_common.hpp"

#include "basalt/models/ernie55/kernels.hpp"
#include "basalt/models/ernie55/cache_layout.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

// -----------------------------------------------------------------------------
// 1. mHC mixes, pre, post, contract
// -----------------------------------------------------------------------------
void test_mhc() {
    const int T = 3, H = 256, flat = kHcMult * H;
    // Large rms_eps intentionally distinguishes ERNIE 1/(sqrt(mean)+eps) from rsqrt(mean+eps)
    const float rms_eps = 1e-2f, hc_eps = 1e-4f;
    const int sink_iters = 20;

    auto x = rand_vec((size_t) T * flat, -1.5f, 1.5f, 101);
    auto fn = rand_vec((size_t) kHcCoef * flat, -0.1f, 0.1f, 102);
    auto sc = std::vector<float>{0.15f, 0.25f, 0.35f};
    auto bs = rand_vec(kHcCoef, -0.5f, 0.5f, 103);
    auto f_in = rand_vec((size_t) T * H, -1.0f, 1.0f, 104);

    // Host FP64 reference
    std::vector<double> ref_coef((size_t) T * kHcCoef, 0.0);
    std::vector<double> ref_pre((size_t) T * H, 0.0);
    std::vector<double> ref_post((size_t) T * flat, 0.0);
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < flat; ++i) ss += (double) x[t * flat + i] * x[t * flat + i];
        const double inv_rms = 1.0 / (std::sqrt(ss / flat) + rms_eps);
        double mix[kHcCoef];
        for (int m = 0; m < kHcCoef; ++m) {
            double dot = 0.0;
            for (int i = 0; i < flat; ++i) dot += (double) x[t * flat + i] * fn[m * flat + i];
            mix[m] = dot * inv_rms;
        }
        auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
        for (int k = 0; k < 4; ++k) ref_coef[t * kHcCoef + k] = sig(mix[k] * sc[0] + bs[k]) + hc_eps;
        for (int k = 0; k < 4; ++k) ref_coef[t * kHcCoef + 4 + k] = sig(mix[4 + k] * sc[1] + bs[4 + k]) * 2.0;

        double cm[4][4];
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) cm[r][c] = mix[8 + r * 4 + c] * sc[2] + bs[8 + r * 4 + c];
        for (int r = 0; r < 4; ++r) {
            double mx = std::max({cm[r][0], cm[r][1], cm[r][2], cm[r][3]});
            double sum = 0.0;
            for (int c = 0; c < 4; ++c) { cm[r][c] = std::exp(cm[r][c] - mx); sum += cm[r][c]; }
            for (int c = 0; c < 4; ++c) cm[r][c] = cm[r][c] / sum + hc_eps;
        }
        for (int c = 0; c < 4; ++c) {
            double cs = cm[0][c] + cm[1][c] + cm[2][c] + cm[3][c] + hc_eps;
            for (int r = 0; r < 4; ++r) cm[r][c] /= cs;
        }
        for (int it = 1; it < sink_iters; ++it) {
            for (int r = 0; r < 4; ++r) {
                double rs = cm[r][0] + cm[r][1] + cm[r][2] + cm[r][3] + hc_eps;
                for (int c = 0; c < 4; ++c) cm[r][c] /= rs;
            }
            for (int c = 0; c < 4; ++c) {
                double cs = cm[0][c] + cm[1][c] + cm[2][c] + cm[3][c] + hc_eps;
                for (int r = 0; r < 4; ++r) cm[r][c] /= cs;
            }
        }
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) ref_coef[t * kHcCoef + 8 + r * 4 + c] = cm[r][c];

        for (int i = 0; i < H; ++i) {
            double acc = 0.0;
            for (int s = 0; s < 4; ++s) acc += ref_coef[t * kHcCoef + s] * x[(t * 4 + s) * H + i];
            ref_pre[t * H + i] = acc;
        }
        for (int d = 0; d < 4; ++d) {
            for (int i = 0; i < H; ++i) {
                double acc = ref_coef[t * kHcCoef + 4 + d] * f_in[t * H + i];
                for (int s = 0; s < 4; ++s) acc += cm[s][d] * x[(t * 4 + s) * H + i];
                ref_post[(t * 4 + d) * H + i] = acc;
            }
        }
    }

    DevBuf<float> dx(x.size()), dfn(fn.size()), dsc(sc.size()), dbs(bs.size()), df(f_in.size());
    DevBuf<float> dws(mhc_workspace_bytes(T) / sizeof(float));
    DevBuf<float> dcoef((size_t) T * kHcCoef), dpre((size_t) T * H), dpost((size_t) T * flat);
    dx.upload(x); dfn.upload(fn); dsc.upload(sc); dbs.upload(bs); df.upload(f_in);

    mhc_mixes(dx.ptr, dfn.ptr, dsc.ptr, dbs.ptr, T, H, rms_eps, hc_eps, sink_iters, dws.ptr, dcoef.ptr, nullptr);
    mhc_pre(dx.ptr, dcoef.ptr, kHcCoef, T, H, dpre.ptr, nullptr);
    mhc_post(df.ptr, dx.ptr, dcoef.ptr, kHcCoef, T, H, dpost.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> hcoef(ref_coef.size()), hpre(ref_pre.size()), hpost(ref_post.size());
    dcoef.download(hcoef); dpre.download(hpre); dpost.download(hpost);
    check_tol("mhc_mixes (ERNIE rms_eps outside)", max_abs_err(hcoef, ref_coef), 1e-5);
    check_tol("mhc_pre", max_abs_err(hpre, ref_pre), 1e-5);
    check_tol("mhc_post (comb[d,s])", max_abs_err(hpost, ref_post), 1e-5);

    // Final mhc_contract
    auto hfn = rand_vec((size_t) 4 * flat, -0.1f, 0.1f, 105);
    auto hsc = std::vector<float>{0.2f};
    auto hbs = rand_vec(4, -0.4f, 0.4f, 106);
    std::vector<double> ref_con((size_t) T * H, 0.0);
    for (int t = 0; t < T; ++t) {
        double ss = 0.0;
        for (int i = 0; i < flat; ++i) ss += (double) x[t * flat + i] * x[t * flat + i];
        const double inv_rms = 1.0 / (std::sqrt(ss / flat) + rms_eps);
        double w4[4];
        for (int k = 0; k < 4; ++k) {
            double dot = 0.0;
            for (int i = 0; i < flat; ++i) dot += (double) x[t * flat + i] * hfn[k * flat + i];
            w4[k] = 1.0 / (1.0 + std::exp(-((dot * inv_rms) * hsc[0] + hbs[k]))) + hc_eps;
        }
        for (int i = 0; i < H; ++i) {
            double acc = 0.0;
            for (int s = 0; s < 4; ++s) acc += w4[s] * x[(t * 4 + s) * H + i];
            ref_con[t * H + i] = acc;
        }
    }
    DevBuf<float> dhfn(hfn.size()), dhsc(1), dhbs(4), dcoef4((size_t) T * 4), dcon((size_t) T * H);
    dhfn.upload(hfn); dhsc.upload(hsc); dhbs.upload(hbs);
    mhc_contract(dx.ptr, dhfn.ptr, dhsc.ptr, dhbs.ptr, T, H, rms_eps, hc_eps, dws.ptr, dcoef4.ptr, dcon.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hcon(ref_con.size());
    dcon.download(hcon);
    check_tol("mhc_contract", max_abs_err(hcon, ref_con), 1e-5);
}

// -----------------------------------------------------------------------------
// 2. Multimax & SiTU-GLU & Split-Sigmoid Router & VHA / Gate / LN / Hadamard
// -----------------------------------------------------------------------------
void test_elementwise_and_router() {
    // Multimax
    const int T = 2, V = 4096;
    auto logits = rand_vec((size_t) T * V, -25.0f, 25.0f, 201);
    std::vector<float> ranges = {-10.0f, 12.0f, -15.0f, 18.0f};
    std::vector<float> ts = {0.25f, -0.3f, 0.05f, -0.02f};
    std::vector<double> ref_mm(logits.size());
    for (size_t i = 0; i < logits.size(); ++i) {
        double x = logits[i];
        double a = std::max(0.0, (double) ranges[0] - x);
        double b = std::max(0.0, x - (double) ranges[1]);
        double c = std::max(0.0, (double) ranges[2] - x);
        double d = std::max(0.0, x - (double) ranges[3]);
        ref_mm[i] = x + ts[0] * a + ts[1] * b + ts[2] * c * c + ts[3] * d * d;
    }
    DevBuf<float> dlog(logits.size()), dr(4), dts(4);
    dlog.upload(logits); dr.upload(ranges); dts.upload(ts);
    multimax_f32(dlog.ptr, dr.ptr, dts.ptr, T, V, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hlog(logits.size());
    dlog.download(hlog);
    check_tol("multimax_f32", max_abs_err(hlog, ref_mm), 1e-4);

    // SiTU-GLU (beta=4.0, linear_beta=25.0)
    const int FF = 2048;
    auto gate = rand_vec((size_t) T * FF, -10.0f, 10.0f, 202);
    auto up = rand_vec((size_t) T * FF, -40.0f, 40.0f, 203);
    std::vector<double> ref_situ(gate.size());
    for (size_t i = 0; i < gate.size(); ++i) {
        double g = gate[i], u = up[i];
        double sg = 4.0 * std::tanh(g / 4.0) * (1.0 / (1.0 + std::exp(-g)));
        double su = 25.0 * std::tanh(u / 25.0);
        ref_situ[i] = sg * su;
    }
    DevBuf<float> dg(gate.size()), du(up.size()), do_situ(gate.size());
    dg.upload(gate); du.upload(up);
    situ_glu_f32(dg.ptr, du.ptr, T, FF, 4.0f, 25.0f, do_situ.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hsitu(gate.size());
    do_situ.download(hsitu);
    check_tol("situ_glu_f32 (4.0 / 25.0)", max_abs_err(hsitu, ref_situ), 1e-4);

    // Split-sigmoid MoE router (512 experts, top-10)
    const int E = 512, K = 10;
    auto rlog = rand_vec((size_t) T * 2 * E, -3.0f, 3.0f, 204);
    auto rbias = rand_vec(E, -0.5f, 0.5f, 205);
    auto rscale = rand_vec(E, 0.5f, 2.5f, 206);
    std::vector<int32_t> ref_ids((size_t) T * K);
    std::vector<double> ref_w((size_t) T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<double> sc(E), sel(E);
        for (int e = 0; e < E; ++e) {
            double l0 = rlog[t * 2 * E + e], l1 = rlog[t * 2 * E + E + e];
            sc[e] = 1.0 / (1.0 + std::exp(-l0)) + 1.0 / (1.0 + std::exp(-l1));
            sel[e] = sc[e] + rbias[e];
        }
        std::vector<int> idx(E);
        for (int e = 0; e < E; ++e) idx[e] = e;
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return sel[a] > sel[b]; });
        double tot = 0.0;
        for (int k = 0; k < K; ++k) { ref_ids[t * K + k] = idx[k]; tot += sc[idx[k]]; }
        for (int k = 0; k < K; ++k) ref_w[t * K + k] = (sc[idx[k]] / tot) * rscale[idx[k]];
    }
    DevBuf<float> drl(rlog.size()), drb(E), drs(E), drw((size_t) T * K);
    DevBuf<int32_t> dri((size_t) T * K);
    drl.upload(rlog); drb.upload(rbias); drs.upload(rscale);
    split_sigmoid_route(drl.ptr, drb.ptr, drs.ptr, T, E, K, true, dri.ptr, drw.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<int32_t> hri(ref_ids.size());
    std::vector<float> hrw(ref_w.size());
    dri.download(hri); drw.download(hrw);
    double id_mismatch = 0.0;
    for (size_t i = 0; i < ref_ids.size(); ++i) id_mismatch += (hri[i] != ref_ids[i]) ? 1.0 : 0.0;
    check_tol("split_sigmoid_route (ids)", id_mismatch, 0.0);
    check_tol("split_sigmoid_route (weights)", max_abs_err(hrw, ref_w), 1e-5);

    // VHA PostMix + Sigmoid gate + LayerNorm + Hadamard-128
    const int NH = 16, HD = 64;
    auto vin = rand_vec((size_t) T * NH * HD, -1.0f, 1.0f, 207);
    auto vmix = rand_vec((size_t) NH * NH, -0.5f, 0.5f, 208);
    auto gvec = rand_vec((size_t) T * NH * HD, -2.0f, 2.0f, 209);
    std::vector<double> ref_vha(vin.size(), 0.0);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < NH; ++h)
            for (int d = 0; d < HD; ++d) {
                double acc = 0.0;
                for (int g = 0; g < NH; ++g) acc += (double) vmix[h * NH + g] * vin[(t * NH + g) * HD + d];
                ref_vha[(t * NH + h) * HD + d] = acc * (1.0 / (1.0 + std::exp(-(double) gvec[(t * NH + h) * HD + d])));
            }
    DevBuf<float> dvin(vin.size()), dvmix(vmix.size()), dvout(vin.size()), dgvec(gvec.size());
    dvin.upload(vin); dvmix.upload(vmix); dgvec.upload(gvec);
    vha_postmix_f32(dvin.ptr, dvmix.ptr, T, NH, HD, dvout.ptr, nullptr);
    sigmoid_gate_mul_f32(dvout.ptr, dgvec.ptr, (int64_t) vin.size(), nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hvout(vin.size());
    dvout.download(hvout);
    check_tol("vha_postmix + sigmoid_gate_mul", max_abs_err(hvout, ref_vha), 1e-5);

    // LayerNorm + Hadamard-128 (orthonormal involution: H(H(x)) == x)
    const int D = 128;
    auto lnx = rand_vec((size_t) T * D, -2.0f, 3.0f, 210);
    auto lnw = rand_vec(D, 0.5f, 1.5f, 211);
    auto lnb = rand_vec(D, -0.5f, 0.5f, 212);
    std::vector<double> ref_ln(lnx.size());
    for (int t = 0; t < T; ++t) {
        double mean = 0.0;
        for (int i = 0; i < D; ++i) mean += lnx[t * D + i];
        mean /= D;
        double var = 0.0;
        for (int i = 0; i < D; ++i) { double d = lnx[t * D + i] - mean; var += d * d; }
        double inv = 1.0 / std::sqrt(var / D + 1e-6);
        for (int i = 0; i < D; ++i) ref_ln[t * D + i] = (lnx[t * D + i] - mean) * inv * lnw[i] + lnb[i];
    }
    DevBuf<float> dlnx(lnx.size()), dlnw(D), dlnb(D), dlno(lnx.size());
    dlnx.upload(lnx); dlnw.upload(lnw); dlnb.upload(lnb);
    layernorm_f32(dlnx.ptr, dlnw.ptr, dlnb.ptr, T, D, 1e-6f, dlno.ptr, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hlno(lnx.size());
    dlno.download(hlno);
    check_tol("layernorm_f32", max_abs_err(hlno, ref_ln), 1e-5);

    // Hadamard-128 exact Sylvester check + H(H(x)) == x
    std::vector<double> ref_had(lnx.size());
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    for (int t = 0; t < T; ++t) {
        std::vector<double> v(D);
        for (int i = 0; i < D; ++i) v[i] = lnx[t * D + i];
        for (int len = 1; len < D; len <<= 1) {
            for (int i = 0; i < D; i += 2 * len) {
                for (int j = 0; j < len; ++j) {
                    double a = v[i + j], b = v[i + j + len];
                    v[i + j] = a + b;
                    v[i + j + len] = a - b;
                }
            }
        }
        for (int i = 0; i < D; ++i) ref_had[t * D + i] = v[i] * inv_sqrt128;
    }
    hadamard_128_f32(dlnx.ptr, T, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hhad(lnx.size());
    dlnx.download(hhad);
    check_tol("hadamard_128_f32 (Sylvester)", max_abs_err(hhad, ref_had), 1e-5);
    hadamard_128_f32(dlnx.ptr, T, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    dlnx.download(hhad);
    std::vector<double> lnx_d(lnx.begin(), lnx.end());
    check_tol("hadamard_128_f32 (involution H^2=I)", max_abs_err(hhad, lnx_d), 1e-5);
}

}  // namespace

// -----------------------------------------------------------------------------
// 8. a decode window's fused launches against the sequences they replace: bit for bit
// -----------------------------------------------------------------------------
template <typename T>
bool same_bits(const DevBuf<T>& a, const DevBuf<T>& b, size_t n) {
    std::vector<T> ha(n), hb(n);
    CUDA_CHECK(cudaMemcpy(ha.data(), a.ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hb.data(), b.ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
    return std::memcmp(ha.data(), hb.data(), n * sizeof(T)) == 0;
}

void check_bits(const char* name, bool ok) {
    std::printf("[%s] %-48s %s\n", ok ? "PASS" : "FAIL", name, ok ? "bitwise" : "differs");
    if (!ok) ++g_failures;
}

void test_fused() {
    namespace bk = basalt::kernels;
    {   // many values: the quantization's division is native_mmvq.cu's fast-math one
        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreate(&st));
        const int T = 8, cols = 8192;
        bool ok = true;
        for (uint32_t seed = 0; seed < 40 && ok; ++seed) {
            auto v = rand_vec((size_t) T * cols, -3.f, 3.f, 900 + seed), lw = rand_vec(cols, 0.5f, 1.5f, 950 + seed);
            DevBuf<float> dv(v.size()), dl(cols), nrm(v.size());
            dv.upload(v); dl.upload(lw);
            const size_t qn = bk::native_q8_1_bytes(cols, T);
            DevBuf<uint8_t> qa(qn), qb(qn);
            bk::rms_norm_rows(dv.ptr, dl.ptr, T, cols, 1e-6f, nrm.ptr, st);
            bk::native_quantize_q8_1(nrm.ptr, qa.ptr, cols, T, st);
            rms_norm_q8(dv.ptr, dl.ptr, T, cols, 1e-6f, nullptr, qb.ptr, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            ok = same_bits(qa, qb, qn);
        }
        check_bits("rms_norm_q8 (40 x 8 rows of 8192)", ok);
        {   // the router's picks with many ties (the lower id first among equals), against a serial pass
            const int E = 512, K = 10, R = 8;
            bool ok3 = true;
            for (uint32_t seed = 0; seed < 8 && ok3; ++seed) {
                std::mt19937 rng(seed);
                std::vector<float> lg((size_t) R * 2 * E), bias(E), sc(E);
                for (auto& v : lg) v = (float) ((int) (rng() % 7) - 3) * 0.5f;
                for (auto& v : bias) v = (float) ((int) (rng() % 3)) * 0.25f;
                for (auto& v : sc) v = 0.5f + (float) (rng() % 100) / 100.0f;
                DevBuf<float> dl(lg.size()), db(E), ds(E), dw((size_t) R * K);
                DevBuf<int32_t> di((size_t) R * K);
                dl.upload(lg); db.upload(bias); ds.upload(sc);
                split_sigmoid_route(dl.ptr, db.ptr, ds.ptr, R, E, K, true, di.ptr, dw.ptr, st);
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<int32_t> hi((size_t) R * K);
                di.download(hi);
                for (int r = 0; r < R && ok3; ++r) {
                    std::vector<float> score(E), sel(E);
                    for (int e = 0; e < E; ++e) {
                        const float a1 = 1.0f / (1.0f + std::exp(-lg[(size_t) r * 2 * E + e]));
                        const float a2 = 1.0f / (1.0f + std::exp(-lg[(size_t) r * 2 * E + E + e]));
                        score[e] = a1 + a2;
                        sel[e] = score[e] + bias[e];
                    }
                    for (int k = 0; k < K; ++k) {
                        int best = -1;
                        for (int e = 0; e < E; ++e) if (best < 0 || sel[e] > sel[best]) best = e;
                        if (hi[(size_t) r * K + k] != best) ok3 = false;
                        sel[best] = -INFINITY;
                    }
                }
            }
            check_bits("split_sigmoid_route ties (8 x 8 rows)", ok3);
        }
        {   // hca_post_rope_q8 over many rows and positions
            const int NH = 64, HD = 512, G = 8, hpg = NH / G, gin = hpg * HD;
            const RopeTable rt = rope_table_yarn(160000.0f, 16.0f, 32.0f, 1.0f, 65536);
            bool ok2 = true;
            for (uint32_t seed = 0; seed < 24 && ok2; ++seed) {
                std::vector<int32_t> pos(T);
                for (int t = 0; t < T; ++t) pos[t] = (int32_t) (seed * 4099 + 37 * t);
                DevBuf<int32_t> dpos(T);
                dpos.upload(pos);
                auto in = rand_vec((size_t) T * NH * HD, -4.f, 4.f, 700 + seed), mix = rand_vec((size_t) NH * NH, -0.5f, 0.5f, 800 + seed);
                DevBuf<float> din(in.size()), dmix(mix.size()), o2(in.size()), o3(in.size());
                din.upload(in); dmix.upload(mix);
                const size_t qn = bk::native_q8_1_bytes(gin, 1) * G * T;
                DevBuf<uint8_t> qa(qn), qb(qn);
                vha_postmix_f32(din.ptr, dmix.ptr, T, NH, HD, o2.ptr, st);
                hca_inv_rope(o2.ptr, dpos.ptr, T, NH, HD, rt, st);
                hca_groups_split_f32(o2.ptr, T, G, gin, o3.ptr, st);
                for (int c0 = 0; c0 < G * T; c0 += 8)
                    bk::native_quantize_q8_1(o3.ptr + (size_t) c0 * gin, qa.ptr + (size_t) c0 * bk::native_q8_1_bytes(gin, 1), gin,
                                             std::min(8, G * T - c0), st);
                hca_post_rope_q8(din.ptr, dmix.ptr, dpos.ptr, T, NH, HD, hpg, rt, qb.ptr, st);
                CUDA_CHECK(cudaStreamSynchronize(st));
                ok2 = same_bits(qa, qb, qn);
            }
            check_bits("hca_post_rope_q8 (24 x 8 rows)", ok2);
        }
        CUDA_CHECK(cudaStreamDestroy(st));
    }
    const int H = 4096, flat = kHcMult * H;
    const float rms_eps = 1e-6f, hc_eps = 1e-6f;
    for (int T : {1, 3, 8}) {
        char name[96];
        // mhc_pre_norm
        auto x = rand_vec((size_t) T * flat, -2.f, 2.f, 11 + T);
        auto fn = rand_vec((size_t) kHcCoef * flat, -0.02f, 0.02f, 12);
        auto sc = rand_vec(3, 0.5f, 1.5f, 13), bs = rand_vec(kHcCoef, -0.5f, 0.5f, 14);
        auto nw = rand_vec(H, 0.5f, 1.5f, 15);
        DevBuf<float> dx(x.size()), dfn(fn.size()), dsc(3), dbs(kHcCoef), dnw(H);
        dx.upload(x); dfn.upload(fn); dsc.upload(sc); dbs.upload(bs); dnw.upload(nw);
        DevBuf<float> ws(mhc_workspace_bytes(T) / sizeof(float)), coef_a((size_t) T * kHcCoef), coef_b((size_t) T * kHcCoef);
        DevBuf<float> xin((size_t) T * H), xn_a((size_t) T * H), xn_b((size_t) T * H);
        const size_t qb = bk::native_q8_1_bytes(H, T);
        DevBuf<uint8_t> q_a(qb), q_b(qb);
        DevBuf<unsigned> cnt(8);
        cnt.zero();
        cudaStream_t st = nullptr;
        CUDA_CHECK(cudaStreamCreate(&st));
        mhc_mixes(dx.ptr, dfn.ptr, dsc.ptr, dbs.ptr, T, H, rms_eps, hc_eps, 20, ws.ptr, coef_a.ptr, st);
        mhc_pre(dx.ptr, coef_a.ptr, kHcCoef, T, H, xin.ptr, st);
        bk::rms_norm_rows(xin.ptr, dnw.ptr, T, H, rms_eps, xn_a.ptr, st);
        bk::native_quantize_q8_1(xn_a.ptr, q_a.ptr, H, T, st);
        for (int rep = 0; rep < 2; ++rep)   // twice: the counters are left zeroed
            mhc_pre_norm(dx.ptr, dfn.ptr, dsc.ptr, dbs.ptr, T, H, rms_eps, hc_eps, 20, dnw.ptr, rms_eps, ws.ptr, cnt.ptr,
                         coef_b.ptr, xn_b.ptr, q_b.ptr, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<unsigned> arrivals(cnt.count);
        cnt.download(arrivals);
        check_bits("mhc_pre_norm resets arrivals", arrivals == std::vector<unsigned>(cnt.count, 0));
        std::snprintf(name, sizeof name, "mhc_pre_norm coef+x_norm+q8 (T=%d)", T);
        check_bits(name, same_bits(coef_a, coef_b, coef_a.count) && same_bits(xn_a, xn_b, xn_a.count) &&
                             same_bits(q_a, q_b, qb));

        // mhc_post with the routed output added
        auto f = rand_vec((size_t) T * H, -1.f, 1.f, 21), f2 = rand_vec((size_t) T * H, -1.f, 1.f, 22);
        DevBuf<float> df(f.size()), df2(f2.size()), out_a((size_t) T * flat), out_b((size_t) T * flat);
        df.upload(f); df2.upload(f2);
        mhc_post(df.ptr, dx.ptr, coef_a.ptr, kHcCoef, T, H, out_b.ptr, st, df2.ptr);
        add_f32(df.ptr, df2.ptr, (int64_t) T * H, st);
        mhc_post(df.ptr, dx.ptr, coef_a.ptr, kHcCoef, T, H, out_a.ptr, st);
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::snprintf(name, sizeof name, "mhc_post with f2 (T=%d)", T);
        check_bits(name, same_bits(out_a, out_b, out_a.count));

        // rms_norm_q8, plain and over the weighted sum
        for (int cols : {1024, 2048}) {
            const int K = 10;
            auto v = rand_vec((size_t) T * K * cols, -3.f, 3.f, 31 + cols), wv = rand_vec((size_t) T * K, -1.f, 1.f, 32);
            for (size_t i = 0; i < wv.size(); i += 4) wv[i] = 0.0f;
            auto lw = rand_vec(cols, 0.5f, 1.5f, 33);
            DevBuf<float> dv(v.size()), dw(wv.size()), dl(cols), sum((size_t) T * cols), nrm((size_t) T * cols);
            dv.upload(v); dw.upload(wv); dl.upload(lw);
            const size_t qn = bk::native_q8_1_bytes(cols, T);
            DevBuf<uint8_t> qa(qn), qb2(qn), qc(qn), qd(qn);
            bk::rms_norm_rows(dv.ptr, dl.ptr, T, cols, rms_eps, nrm.ptr, st);
            bk::native_quantize_q8_1(nrm.ptr, qa.ptr, cols, T, st);
            rms_norm_q8(dv.ptr, dl.ptr, T, cols, rms_eps, nullptr, qb2.ptr, st);
            weighted_sum_f32(dv.ptr, dw.ptr, T, K, cols, sum.ptr, st);
            bk::rms_norm_rows(sum.ptr, dl.ptr, T, cols, rms_eps, nrm.ptr, st);
            bk::native_quantize_q8_1(nrm.ptr, qc.ptr, cols, T, st);
            rms_norm_q8(dv.ptr, dl.ptr, T, cols, rms_eps, nullptr, qd.ptr, st, dw.ptr, K);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::snprintf(name, sizeof name, "rms_norm_q8 (T=%d, %d cols)", T, cols);
            check_bits(name, same_bits(qa, qb2, qn));
            std::snprintf(name, sizeof name, "rms_norm_q8 weighted sum (T=%d, %d cols)", T, cols);
            check_bits(name, same_bits(qc, qd, qn));

            // rms_norm_q8_ptrs: the same weighted sum with the pair rows read through a device array of pointers
            std::vector<const float*> rp((size_t) T * K);
            for (size_t p = 0; p < rp.size(); ++p) rp[p] = dv.ptr + p * (size_t) cols;
            DevBuf<const float*> drp(rp.size());
            drp.upload(rp.data(), rp.size());
            DevBuf<uint8_t> qe(qn);
            rms_norm_q8_ptrs(drp.ptr, dl.ptr, T, cols, rms_eps, nullptr, qe.ptr, st, dw.ptr, K);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::snprintf(name, sizeof name, "rms_norm_q8_ptrs weighted sum (T=%d, %d cols)", T, cols);
            check_bits(name, same_bits(qd, qe, qn));
        }
        {   // rms_norm_q8_ptrs with top_k 8 over 2048 columns (the decode window's fused sum's shape)
            const int cols = 2048, K = 8;
            auto v = rand_vec((size_t) T * K * cols, -3.f, 3.f, 37 + T), wv = rand_vec((size_t) T * K, -1.f, 1.f, 38);
            for (size_t i = 0; i < wv.size(); i += 5) wv[i] = 0.0f;
            auto lw = rand_vec(cols, 0.5f, 1.5f, 39);
            DevBuf<float> dv(v.size()), dw(wv.size()), dl(cols), sum((size_t) T * cols), nrm((size_t) T * cols);
            dv.upload(v); dw.upload(wv); dl.upload(lw);
            const size_t qn = bk::native_q8_1_bytes(cols, T);
            DevBuf<uint8_t> qc(qn), qd(qn);
            weighted_sum_f32(dv.ptr, dw.ptr, T, K, cols, sum.ptr, st);
            bk::rms_norm_rows(sum.ptr, dl.ptr, T, cols, rms_eps, nrm.ptr, st);
            bk::native_quantize_q8_1(nrm.ptr, qc.ptr, cols, T, st);
            rms_norm_q8(dv.ptr, dl.ptr, T, cols, rms_eps, nullptr, qd.ptr, st, dw.ptr, K);
            std::vector<const float*> rp((size_t) T * K);
            for (size_t p = 0; p < rp.size(); ++p) rp[p] = dv.ptr + p * (size_t) cols;
            DevBuf<const float*> drp(rp.size());
            drp.upload(rp.data(), rp.size());
            DevBuf<uint8_t> qe(qn);
            rms_norm_q8_ptrs(drp.ptr, dl.ptr, T, cols, rms_eps, nullptr, qe.ptr, st, dw.ptr, K);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::snprintf(name, sizeof name, "rms_norm_q8_ptrs (T=%d, %d cols, top_k=%d)", T, cols, K);
            check_bits(name, same_bits(qd, qe, qn) && same_bits(qc, qe, qn));
        }

        // situ_glu_q8
        {
            const int F = 2048;
            auto g = rand_vec((size_t) T * F, -8.f, 8.f, 41), u = rand_vec((size_t) T * F, -30.f, 30.f, 42);
            DevBuf<float> dg(g.size()), du(u.size()), hh(g.size());
            dg.upload(g); du.upload(u);
            const size_t qn = bk::native_q8_1_bytes(F, T);
            DevBuf<uint8_t> qa(qn), qb2(qn);
            situ_glu_f32(dg.ptr, du.ptr, T, F, 4.0f, 25.0f, hh.ptr, st);
            bk::native_quantize_q8_1(hh.ptr, qa.ptr, F, T, st);
            situ_glu_q8(dg.ptr, du.ptr, T, F, 4.0f, 25.0f, qb2.ptr, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::snprintf(name, sizeof name, "situ_glu_q8 (T=%d)", T);
            check_bits(name, same_bits(qa, qb2, qn));
        }

        // merge_gate_q8 (8 groups of 1024; one group of 16384)
        for (int G : {8, 1}) {
            const int gout = G == 8 ? 1024 : 16384;
            auto src = rand_vec((size_t) T * G * gout, -2.f, 2.f, 51 + G), gate = rand_vec((size_t) T * G * gout, -4.f, 4.f, 52);
            DevBuf<float> ds(src.size()), dg(gate.size()), z(src.size());
            ds.upload(src); dg.upload(gate);
            const size_t qn = bk::native_q8_1_bytes(G * gout, T);
            DevBuf<uint8_t> qa(qn), qb2(qn);
            if (G > 1) hca_groups_merge_f32(ds.ptr, T, G, gout, z.ptr, st);
            else CUDA_CHECK(cudaMemcpyAsync(z.ptr, ds.ptr, src.size() * sizeof(float), cudaMemcpyDeviceToDevice, st));
            sigmoid_gate_mul_f32(z.ptr, dg.ptr, (int64_t) T * G * gout, st);
            bk::native_quantize_q8_1(z.ptr, qa.ptr, G * gout, T, st);
            merge_gate_q8(ds.ptr, dg.ptr, T, G, gout, qb2.ptr, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::snprintf(name, sizeof name, "merge_gate_q8 (T=%d, %d groups)", T, G);
            check_bits(name, same_bits(qa, qb2, qn));
        }

        // hca_post_rope_q8 and hca_qkv_rope_commit
        {
            const int NH = 64, HD = 512, G = 8, hpg = NH / G, gin = hpg * HD;
            const RopeTable rt = rope_table_yarn(160000.0f, 16.0f, 32.0f, 1.0f, 65536);
            std::vector<int32_t> pos(T);
            for (int t = 0; t < T; ++t) pos[t] = 1000 + t;
            DevBuf<int32_t> dpos(T);
            dpos.upload(pos);
            auto in = rand_vec((size_t) T * NH * HD, -1.f, 1.f, 61), mix = rand_vec((size_t) NH * NH, -0.2f, 0.2f, 62);
            DevBuf<float> din(in.size()), dmix(mix.size()), o2(in.size()), o3(in.size());
            din.upload(in); dmix.upload(mix);
            const size_t qn = bk::native_q8_1_bytes(gin, 1) * G * T;
            DevBuf<uint8_t> qa(qn), qb2(qn);
            vha_postmix_f32(din.ptr, dmix.ptr, T, NH, HD, o2.ptr, st);
            hca_inv_rope(o2.ptr, dpos.ptr, T, NH, HD, rt, st);
            hca_groups_split_f32(o2.ptr, T, G, gin, o3.ptr, st);
            for (int c0 = 0; c0 < G * T; c0 += 8)
                bk::native_quantize_q8_1(o3.ptr + (size_t) c0 * gin, qa.ptr + (size_t) c0 * bk::native_q8_1_bytes(gin, 1), gin,
                                         std::min(8, G * T - c0), st);
            hca_post_rope_q8(din.ptr, dmix.ptr, dpos.ptr, T, NH, HD, hpg, rt, qb2.ptr, st);
            CUDA_CHECK(cudaStreamSynchronize(st));
            std::snprintf(name, sizeof name, "hca_post_rope_q8 (T=%d)", T);
            check_bits(name, same_bits(qa, qb2, qn));

            const int win = 128, cap = 256;
            auto q = rand_vec((size_t) T * NH * HD, -1.f, 1.f, 71), kv = rand_vec((size_t) T * HD, -1.f, 1.f, 72);
            auto kvw = rand_vec(HD, 0.5f, 1.5f, 73);
            for (bool fp8 : {true, false}) {
                const size_t row = fp8 ? 608 : HD * 2;
                DevBuf<float> qa1(q.size()), qb1(q.size()), kva(kv.size()), kvb(kv.size()), dkvw(HD);
                DevBuf<uint8_t> wa(cap * row), wb(cap * row);
                qa1.upload(q); qb1.upload(q); kva.upload(kv); kvb.upload(kv); dkvw.upload(kvw);
                wa.zero(); wb.zero();
                hca_q_rope(qa1.ptr, dpos.ptr, T, NH, HD, rms_eps, rt, st);
                hca_kv_norm_rope(kva.ptr, dkvw.ptr, dpos.ptr, T, HD, rms_eps, rt, kva.ptr, st);
                hca_win_commit(kva.ptr, dpos.ptr, T, HD, win, wa.ptr, fp8, st, cap);
                hca_qkv_rope_commit(qb1.ptr, kvb.ptr, dkvw.ptr, dpos.ptr, T, NH, HD, rms_eps, rt, kvb.ptr, cap, wb.ptr, fp8, st);
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::snprintf(name, sizeof name, "hca_qkv_rope_commit (T=%d, %s)", T, fp8 ? "fp8" : "f16");
                const bool sq = same_bits(qa1, qb1, q.size()), sk = same_bits(kva, kvb, kv.size()), sw = same_bits(wa, wb, cap * row);
                if (!sq || !sk || !sw) std::printf("  q %d kv %d window %d\n", (int) sq, (int) sk, (int) sw);
                if (!sq) {
                    std::vector<float> ha(q.size()), hb(q.size());
                    qa1.download(ha); qb1.download(hb);
                    int nd = 0, first = -1;
                    for (size_t i = 0; i < ha.size(); ++i) if (std::memcmp(&ha[i], &hb[i], 4)) { if (first < 0) first = (int) i; ++nd; }
                    std::printf("  %d differ, first %d: %.9g %.9g orig %.9g\n", nd, first, ha[first], hb[first], q[first]);
                }
                check_bits(name, sq && sk && sw);
            }
        }
        CUDA_CHECK(cudaStreamDestroy(st));
    }
}

void test_mhc_prefill() {
    const int T = 29, H = 4096, flat = kHcMult * H;   // non-multiple of 8 tokens to exercise tail guard
    auto x = rand_vec((size_t) T * flat, -1.0f, 1.0f, 1201);
    auto fn = rand_vec((size_t) kHcCoef * flat, -0.05f, 0.05f, 1202);
    auto sc = rand_vec(3, 0.5f, 1.5f, 1203);
    auto bs = rand_vec(kHcCoef, -0.5f, 0.5f, 1204);

    DevBuf<float> dx(x.size()), dfn(fn.size()), dsc(3), dbs(kHcCoef);
    DevBuf<float> dws(mhc_workspace_bytes(T) / sizeof(float));
    DevBuf<float> dcoef_prefill((size_t) T * kHcCoef), dcoef_single((size_t) T * kHcCoef);
    dx.upload(x); dfn.upload(fn); dsc.upload(sc); dbs.upload(bs);

    mhc_mixes(dx.ptr, dfn.ptr, dsc.ptr, dbs.ptr, T, H, 1e-6f, 1e-4f, 20, dws.ptr, dcoef_prefill.ptr, nullptr);
    for (int t = 0; t < T; ++t) {
        mhc_mixes(dx.ptr + (size_t) t * flat, dfn.ptr, dsc.ptr, dbs.ptr, 1, H, 1e-6f, 1e-4f, 20, dws.ptr,
                  dcoef_single.ptr + (size_t) t * kHcCoef, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hp((size_t) T * kHcCoef), hs((size_t) T * kHcCoef);
    dcoef_prefill.download(hp); dcoef_single.download(hs);
    std::vector<double> hsd(hs.begin(), hs.end());
    check_tol("mhc_mixes prefill (29 tok, H=4096) vs single-token", rel_l2_err(hp, hsd), 1e-5);
}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::fprintf(stderr, "No CUDA device available\n");
        return 77;
    }
    test_mhc();
    test_mhc_prefill();
    test_elementwise_and_router();
    test_hca();
    test_mla_dsa();
    test_dsa_split();
    test_fused();
    test_prefill_fast_kernels();
    test_hca_mma512();
    test_dsa_preabsorbed_mma512();
    test_dsa_indexer_batched128();
    test_long_ctx_decode_kernels();
    test_stq_prompt_helpers();
    std::printf("ernie55_kernels_parity: %d failure(s)\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
