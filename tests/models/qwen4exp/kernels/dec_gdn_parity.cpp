// tests/models/qwen4exp/kernels/dec_gdn_parity.cpp - the verify window's GDN block around dec_gdn_rec against the per-stage verify
// kernels, bitwise.
//
//     build/dec_gdn_parity [--bench | --bench-only]
//
// Without thread-block clusters only the split recurrence is checked (parity_split).
//
// The reference is the verify window's GDN sequence: native_quantize_q8_1 + native_mmvq (qkv, z),
// gdn_conv_l2_multi, gdn_ab_multi, gdn_step_norm_multi, native_quantize_q8_1 + native_mmvq (out).  The path under
// test is the native in/out projections around dec_gdn_rec (mode 1) or dec_gdn_rec_split + dec_gdn_rec_norm with z on
// a side stream forked after qkv (mode 2) or after the q8_1 (mode 3).  Every output both paths write (qkv, z, h,
// gate, beta, the q8_1 of y, the out projection) must match bit for bit at the model's geometry, for T = 1..8 and
// every projection type the model uses in every position, and each column must equal the same column of an
// eight-token window; the state must be left untouched.  Weights are random bytes with normal fp16 scales
// (mmvq_multi_parity's rule), activations and state random normal.
//
// Segmented windows (part of the default run): conv_l2, the verify recurrence, dec_gdn_rec and the commit over a
// device table of segments (1, 2, 5 or 8 segments, mixed tokens per segment, windows past kVerifyMaxT rows) against the
// current kernels called once per segment (bitwise) and a CPU reference (tolerance).
//
// --bench: the reference and the three modes timed as CUDA graphs over enough layers' distinct weights that the L2
// holds none of them, per stage and whole, in microseconds per layer and GB/s over the bytes each must move.
#include "dec_gdn_parity.hpp"

using namespace dec_gdn_parity_test;

namespace dec_gdn_parity_test {

bool parity_gdnf(cudaStream_t s) {
  bool ok = true;
  for (g_gdnf = 1; g_gdnf <= 3; ++g_gdnf) {
    std::mt19937 rng(43);
    const int combos[5][3] = {{14, 23, 14}, {23, 21, 13}, {12, 14, 21}, {13, 12, 23}, {14, 13, 12}};
    Bufs r = make_bufs(), n = make_bufs(), w8 = make_bufs();
    for (const auto& cb : combos) {
        Layer L = make_layer(cb[0], cb[1], cb[2], rng);
        const std::vector<float> st0 = down(L.state, (size_t) S * HV * S + (size_t) C * 3);
        float* x = upload(randn((size_t) kVerifyMaxT * N, 1.f, rng));
        const int max_t = g_gdnf == 1 ? kVerifySegMaxT : basalt::kernels::kSegMaxT;   // the split kernels hold kSegMaxT rows
        clear(w8, s);
        run_gdnf(L, x, w8, max_t, s);
        for (int T = 1; T <= max_t; ++T) {
            clear(r, s); clear(n, s);
            run_ref(L, x, r, T, s);
            run_gdnf(L, x, n, T, s);
            CK(cudaStreamSynchronize(s));
            double ma = 0;
            long long d = 0, inv = 0;
            d += cmp_f("qkv", r.qkv, n.qkv, (size_t) T * C, ma);
            d += cmp_f("z", r.z, n.z, (size_t) T * ZV, ma);
            d += cmp_f("gate", r.gate, n.gate, (size_t) T * HV, ma);
            d += cmp_f("beta", r.beta, n.beta, (size_t) T * HV, ma);
            d += cmp_f("h", r.h, n.h, (size_t) T * C, ma);
            d += cmp_b("yq", r.yq, n.yq, native_q8_1_bytes(ZV, T));
            d += cmp_f("out", r.bo, n.bo, (size_t) T * N, ma);
            inv += cmp_f("h@8", w8.h, n.h, (size_t) T * C, ma);
            inv += cmp_b("yq@8", w8.yq, n.yq, native_q8_1_bytes(ZV, T));
            inv += cmp_f("out@8", w8.bo, n.bo, (size_t) T * N, ma);
            const std::vector<float> st1 = down(L.state, st0.size());
            const bool st_ok = std::memcmp(st0.data(), st1.data(), st0.size() * 4) == 0;
            std::printf("gdnf=%d qkv %-6s z %-6s out %-6s T=%d: vs ref %s (max abs %.3g), columns vs T=%d %s%s\n",
                        g_gdnf, fmt(cb[0]).name, fmt(cb[1]).name, fmt(cb[2]).name, T, d == 0 ? "bitwise" : "DIFF", ma,
                        max_t, inv == 0 ? "bitwise" : "DIFF", st_ok ? "" : " STATE WRITTEN");
            ok = ok && d == 0 && inv == 0 && st_ok;
        }
        CK(cudaFree(x));
    }
  }
    return ok;
}

bool parity_seg(cudaStream_t s) {
    std::mt19937 rng(97);
    bool ok = true;
    const size_t SF = (size_t) S * HV * S + (size_t) C * 3;
    Layer L = make_layer(14, 23, 14, rng);
    const std::vector<float> cw = down(L.conv_w, (size_t) C * 4), gam = down(L.gamma, S);
    constexpr int NL = 2;   // layers per state: the table points at layer 0, the kernels at layer 1
    const int layer = 1;
    const int counts[4] = {1, 2, 5, 8};
    for (int trial = 0; trial < 3; ++trial)
        for (int nseg : counts) {
            std::vector<int> T(nseg), keep(nseg), row0(nseg);
            int R = 0, tmax = 1;
            for (int k = 0; k < nseg; ++k) {
                T[k] = trial == 0 ? 1 : 1 + (int) (rng() % basalt::kernels::kSegMaxT);   // a segment holds kSegMaxT rows
                if (trial == 2 && k % 2) T[k] = basalt::kernels::kSegMaxT;
                keep[k] = trial == 0 ? 1 : (int) (rng() % (T[k] + 1));
                row0[k] = R;
                R += T[k];
                tmax = std::max(tmax, T[k]);
            }
            // per-segment states (NL layers each), random
            std::vector<float*> sbase(nseg);
            std::vector<std::vector<float>> st0(nseg);
            for (int k = 0; k < nseg; ++k) {
                st0[k] = randn(NL * SF, 0.1f, rng);
                sbase[k] = upload(st0[k]);
            }
            const std::vector<float> qkv = randn((size_t) R * C, 1.f, rng), z = randn((size_t) R * ZV, 1.f, rng),
                                     x = randn((size_t) R * N, 1.f, rng);
            float *d_qkv = upload(qkv), *d_z = upload(z), *d_x = upload(x);
            std::vector<SegRow> rows(R);
            for (int k = 0; k < nseg; ++k)
                for (int j = 0; j < T[k]; ++j)
                    rows[row0[k] + j] = SegRow{sbase[k], row0[k], j, T[k], keep[k], k, 100 + j, nullptr};
            SegRow* d_rows = upload(rows);
            auto fbuf = [&](size_t n) { float* p; CK(cudaMalloc(&p, n * 4 + 64)); CK(cudaMemset(p, 0xff, n * 4)); return p; };
            // the current kernels, one call per segment
            float *h_r = fbuf((size_t) R * C), *g_r = fbuf((size_t) R * HV), *b_r = fbuf((size_t) R * HV),
                  *y_r = fbuf((size_t) R * ZV);
            float *h_f1 = fbuf((size_t) R * C), *g_f1 = fbuf((size_t) R * HV), *b_f1 = fbuf((size_t) R * HV),
                  *y_f1 = fbuf((size_t) R * ZV);
            void *yq_r, *yq_f;
            CK(cudaMalloc(&yq_r, (size_t) R * (ZV / 32) * 36 + 64)); CK(cudaMemset(yq_r, 0xff, (size_t) R * (ZV / 32) * 36));
            CK(cudaMalloc(&yq_f, (size_t) R * (ZV / 32) * 36 + 64)); CK(cudaMemset(yq_f, 0xff, (size_t) R * (ZV / 32) * 36));
            // the poison fills run on the legacy stream, which the non-blocking test stream does not wait for: finish them
            // before any kernel can write these buffers
            CK(cudaDeviceSynchronize());
            for (int k = 0; k < nseg; ++k) {
                const size_t r0 = row0[k];
                float* st = sbase[k] + layer * SF;
                gdn_conv_l2_multi(st + (size_t) S * HV * S, d_qkv + r0 * C, L.conv_w, h_r + r0 * C, C, 2 * HK, EPS, T[k], s, 0);
                gdn_ab_multi(d_x + r0 * N, L.wa, L.wb, L.dt, L.ssm_a, g_r + r0 * HV, b_r + r0 * HV, N, HV, T[k], s);
                gdn_step_norm_multi(st, h_r + r0 * C, C, g_r + r0 * HV, b_r + r0 * HV, d_z + r0 * ZV, L.gamma, EPS,
                                    y_r + r0 * ZV, HK, HV, T[k], nullptr, s, 0);
                DecRecArgs a;
                a.state = st; a.qkv = d_qkv + r0 * C; a.conv_w = L.conv_w; a.x = d_x + r0 * N; a.w_alpha = L.wa;
                a.w_beta = L.wb; a.dt = L.dt; a.ssm_a = L.ssm_a; a.z = d_z + r0 * ZV; a.gamma = L.gamma;
                a.h = h_f1 + r0 * C; a.gate = g_f1 + r0 * HV; a.beta = b_f1 + r0 * HV; a.y = y_f1 + r0 * ZV;
                a.yq = (char*) yq_r + r0 * (ZV / 32) * 36; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS;
                dec_gdn_rec(a, T[k], s);
            }
            // the segment kernels
            float *h_s = fbuf((size_t) R * C), *y_s = fbuf((size_t) R * ZV);
            float *h_f = fbuf((size_t) R * C), *g_f = fbuf((size_t) R * HV), *b_f = fbuf((size_t) R * HV),
                  *y_f = fbuf((size_t) R * ZV);
            CK(cudaDeviceSynchronize());   // the fills above, before the segment kernels write these
            gdn_conv_l2_seg(d_rows, layer * SF + (size_t) S * HV * S, d_qkv, L.conv_w, h_s, C, 2 * HK, EPS, R, s);
            gdn_step_norm_seg(d_rows, layer * SF, h_r, C, g_r, b_r, d_z, L.gamma, EPS, y_s, HK, HV, R, s);
            {
                DecRecArgs a;
                a.qkv = d_qkv; a.conv_w = L.conv_w; a.x = d_x; a.w_alpha = L.wa; a.w_beta = L.wb; a.dt = L.dt;
                a.ssm_a = L.ssm_a; a.z = d_z; a.gamma = L.gamma; a.h = h_f; a.gate = g_f; a.beta = b_f; a.y = y_f;
                a.yq = yq_f; a.C = C; a.n_embd = N; a.h_k = HK; a.h_v = HV; a.eps = EPS;
                dec_gdn_rec_seg(a, d_rows, layer * SF, R, std::min(tmax, basalt::kernels::kSegMaxT), s);   // a segment holds kSegMaxT rows
            }
            CK(cudaStreamSynchronize(s));
            long long d = 0;
            double ma = 0;
            d += cmp_f("conv seg", h_r, h_s, (size_t) R * C, ma);
            d += cmp_f("step_norm seg", y_r, y_s, (size_t) R * ZV, ma);
            d += cmp_f("rec seg h", h_f1, h_f, (size_t) R * C, ma);
            d += cmp_f("rec seg gate", g_f1, g_f, (size_t) R * HV, ma);
            d += cmp_f("rec seg beta", b_f1, b_f, (size_t) R * HV, ma);
            d += cmp_f("rec seg y", y_f1, y_f, (size_t) R * ZV, ma);
            d += cmp_b("rec seg yq", yq_r, yq_f, (size_t) R * (ZV / 32) * 36);
            // the CPU reference, per segment
            double ec = 0, ey = 0;
            for (int k = 0; k < nseg; ++k) {
                const size_t r0 = row0[k];
                const std::vector<float> sl(st0[k].begin() + layer * SF, st0[k].begin() + (layer + 1) * SF);
                const CpuSeg c = cpu_seg(sl, std::vector<float>(qkv.begin() + r0 * C, qkv.begin() + (r0 + T[k]) * C),
                                         std::vector<float>(z.begin() + r0 * ZV, z.begin() + (r0 + T[k]) * ZV), cw, gam,
                                         down(g_r + r0 * HV, (size_t) T[k] * HV), down(b_r + r0 * HV, (size_t) T[k] * HV),
                                         T[k]);
                const std::vector<float> hs = down(h_s + r0 * C, (size_t) T[k] * C), ys = down(y_s + r0 * ZV, (size_t) T[k] * ZV);
                ec = std::max(ec, max_err(hs.data(), c.h.data(), c.h.size()));
                ey = std::max(ey, max_err(ys.data(), c.y.data(), c.y.size()));
            }
            // the commit: the current kernel per segment on a copy of the states against the segment kernel
            const int CNL = 2;
            const std::vector<float> hL = randn((size_t) CNL * R * C, 0.1f, rng), qL = randn((size_t) CNL * R * C, 1.f, rng),
                                     gL = randn((size_t) CNL * R * HV, 0.3f, rng), bL = randn((size_t) CNL * R * HV, 0.3f, rng);
            float *d_hL = upload(hL), *d_qL = upload(qL), *d_gL = upload(gL), *d_bL = upload(bL);
            std::vector<float*> sref(nseg);
            for (int k = 0; k < nseg; ++k) sref[k] = upload(st0[k]);
            // fresh states for the new kernel
            for (int k = 0; k < nseg; ++k) CK(cudaMemcpy(sbase[k], st0[k].data(), NL * SF * 4, cudaMemcpyHostToDevice));
            for (int k = 0; k < nseg; ++k) {
                int32_t* nk;
                CK(cudaMalloc(&nk, 4));
                CK(cudaMemcpy(nk, &keep[k], 4, cudaMemcpyHostToDevice));
                CK(cudaDeviceSynchronize());   // the stream is non-blocking: a small pageable copy can return before it lands
                GdnCommitLayers a;
                a.state = sref[k]; a.h = d_hL + (size_t) row0[k] * C; a.qkv = d_qL + (size_t) row0[k] * C;
                a.gate = d_gL + (size_t) row0[k] * HV; a.beta = d_bL + (size_t) row0[k] * HV;
                a.state_stride = SF; a.h_stride = (size_t) R * C; a.gb_stride = (size_t) R * HV;
                a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = CNL; a.n_keep = nk;
                gdn_commit_layers(a, s, 32, basalt::kernels::kSegMaxT);   // the kept rows can be kSegMaxT
            }
            {
                GdnCommitSeg a;
                a.rows = d_rows; a.state_off = 0; a.state_stride = SF; a.h_stride = (size_t) R * C;
                a.gb_stride = (size_t) R * HV; a.h = d_hL; a.qkv = d_qL; a.gate = d_gL; a.beta = d_bL;
                a.C = C; a.h_k = HK; a.h_v = HV; a.n_layers = CNL; a.n_rows = R;
                gdn_commit_layers_seg(a, s, 32);
            }
            CK(cudaStreamSynchronize(s));
            double es = 0;
            for (int k = 0; k < nseg; ++k) {
                d += cmp_f("commit seg", sref[k], sbase[k], NL * SF, ma);
                for (int l = 0; l < CNL; ++l) {
                    const std::vector<float> sl(st0[k].begin() + l * SF, st0[k].begin() + (l + 1) * SF);
                    const size_t r0 = row0[k], lr = (size_t) l * R;   // layer l's rows of the recorded inputs
                    const std::vector<float> c = cpu_commit(sl, hL.data() + (lr + r0) * C, qL.data() + (lr + r0) * C,
                                                            gL.data() + (lr + r0) * HV, bL.data() + (lr + r0) * HV, keep[k]);
                    const std::vector<float> got = down(sbase[k] + l * SF, SF);
                    es = std::max(es, max_err(got.data(), c.data(), SF));
                }
            }
            std::printf("seg S=%d R=%2d T={", nseg, R);
            for (int k = 0; k < nseg; ++k) std::printf("%d%s", T[k], k + 1 < nseg ? "," : "");
            std::printf("} keep={");
            for (int k = 0; k < nseg; ++k) std::printf("%d%s", keep[k], k + 1 < nseg ? "," : "");
            std::printf("}: vs current kernels %s; CPU max rel err conv %.2g recurrence %.2g commit %.2g\n",
                        d == 0 ? "bitwise" : "DIFF", ec, ey, es);
            ok = ok && d == 0 && ec < 1e-4 && ey < 1e-3 && es < 1e-3;
            for (int k = 0; k < nseg; ++k) { CK(cudaFree(sbase[k])); CK(cudaFree(sref[k])); }
            for (void* p : {(void*) d_qkv, (void*) d_z, (void*) d_x, (void*) d_rows, (void*) h_r, (void*) g_r, (void*) b_r,
                            (void*) y_r, (void*) h_f1, (void*) g_f1, (void*) b_f1, (void*) y_f1, yq_r, yq_f, (void*) h_s,
                            (void*) y_s, (void*) h_f, (void*) g_f, (void*) b_f, (void*) y_f, (void*) d_hL, (void*) d_qL,
                            (void*) d_gL, (void*) d_bL})
                CK(cudaFree(p));
        }
    return ok;
}

// ple_hist_gather / ple_hist_scatter: shuffled slots, per-segment keep counts (0 leaves the slot's history).
bool parity_ple_hist(cudaStream_t s) {
    const int64_t n = 4 * 1000 + 37;
    std::mt19937 rng(7);
    bool ok = true;
    for (int trial = 0; trial < 6; ++trial) {
        const int S = 1 + (int) (rng() % 8);
        std::vector<int> perm(8);
        for (int i = 0; i < 8; ++i) perm[(size_t) i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<float> hs((size_t) 8 * n), hw((size_t) S * n);
        for (auto& v : hs) v = (float) (rng() % 100000) / 7.0f;
        for (auto& v : hw) v = (float) (rng() % 100000) / 11.0f;
        float *d_hist, *d_work;
        float** d_tab;
        SegRow* d_rows;
        CK(cudaMalloc(&d_hist, hs.size() * 4)); CK(cudaMalloc(&d_work, hw.size() * 4));
        CK(cudaMalloc(&d_tab, 8 * sizeof(float*))); CK(cudaMalloc(&d_rows, 8 * sizeof(SegRow)));
        CK(cudaMemcpy(d_hist, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_work, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float*> tab(8);
        for (int i = 0; i < 8; ++i) tab[(size_t) i] = d_hist + (size_t) i * n;
        CK(cudaMemcpy(d_tab, tab.data(), 8 * sizeof(float*), cudaMemcpyHostToDevice));
        std::vector<SegRow> rows((size_t) S);
        for (int t = 0; t < S; ++t) {
            SegRow e{};
            e.row0 = t; e.j = 0; e.n = 1; e.n_keep = (int) (rng() % 2); e.slot = perm[(size_t) t];
            rows[(size_t) t] = e;
        }
        CK(cudaMemcpy(d_rows, rows.data(), (size_t) S * sizeof(SegRow), cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());   // the stream is non-blocking: pageable copies are not ordered before its kernels
        ple_hist_gather(d_work, d_tab, d_rows, n, S, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> got(hw.size());
        CK(cudaMemcpy(got.data(), d_work, got.size() * 4, cudaMemcpyDeviceToHost));
        for (int t = 0; t < S; ++t)
            for (int64_t i = 0; i < n; ++i)
                if (got[(size_t) t * n + i] != hs[(size_t) rows[(size_t) t].slot * n + i]) ok = false;
        CK(cudaMemcpy(d_work, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        ple_hist_scatter(d_tab, d_work, d_rows, n, S, s);
        CK(cudaStreamSynchronize(s));
        std::vector<float> after(hs.size());
        CK(cudaMemcpy(after.data(), d_hist, after.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<float> want = hs;
        for (int t = 0; t < S; ++t)
            if (rows[(size_t) t].n_keep > 0)
                for (int64_t i = 0; i < n; ++i) want[(size_t) rows[(size_t) t].slot * n + i] = hw[(size_t) t * n + i];
        if (after != want) ok = false;
        cudaFree(d_hist); cudaFree(d_work); cudaFree(d_tab); cudaFree(d_rows);
    }
    std::printf("ple_hist gather/scatter: %s\n", ok ? "ok" : "MISMATCH");
    return ok;
}

}  // namespace dec_gdn_parity_test

int main(int argc, char** argv) {
    int dev = 0;
    cudaDeviceProp p{};
    CK(cudaGetDeviceProperties(&p, dev));
    std::printf("%s: %d SMs, L2 %d MB, smem/block opt-in %zu KB\n", p.name, p.multiProcessorCount, p.l2CacheSize >> 20,
                p.sharedMemPerBlockOptin >> 10);
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const std::string mode = argc > 1 ? argv[1] : "";
    if (p.major < 9 || BASALT_CUDA_CC < 90) {   // the other checks run dec_gdn_rec, which needs thread-block clusters
        const bool split_ok = parity_split(s, !mode.empty());
        std::printf("dec_gdn_parity: %s (the split recurrence only, compute capability %d.%d)\n", split_ok ? "PASS" : "FAIL", p.major, p.minor);
        return split_ok ? 0 : 1;
    }
    CK(cudaStreamCreateWithFlags(&g_side, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&g_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&g_join, cudaEventDisableTiming));
    const bool ok = mode == "--bench-only" || (parity_gdnf(s) && parity_seg(s) && parity_wide(s, mode == "--bench") && parity_split(s, mode == "--bench") && parity_ple_hist(s));
    if (mode != "--bench-only") std::printf("dec_gdn_parity: %s\n", ok ? "PASS (bitwise, columns independent of T)" : "FAIL");
    if (ok && (mode == "--bench" || mode == "--bench-only")) { bench_seg(s); bench(s); }
    return ok ? 0 : 1;
}
