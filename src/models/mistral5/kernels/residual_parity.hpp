// src/models/mistral5/kernels/residual_parity.hpp - the residual streams, their activation formats and the draft inputs.
#pragma once

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "kernel_test.hpp"

#include <algorithm>
#include <cstring>

namespace basalt::models::mistral5::kernel_test {

inline void test_residual(void (*expect)(bool, const char*)) {
    const int R = 5, W = 3072;
    const float eps = 1e-5f, mf = 0.1f;
    auto st = seeded_uniform((size_t) R * kStreams * W, -2, 2, 1), lg = seeded_uniform(kStreams, -2, 2, 2), w = seeded_uniform(W, 0.5f, 1.5f, 3);
    auto up = seeded_uniform((size_t) R * W, -1, 1, 4), wl = seeded_uniform(kStreams, -1, 1, 5), rl = seeded_uniform(kStreams, -1, 1, 6);
    float *d_st = dev(st), *d_lg = dev(lg), *d_w = dev(w), *d_up = dev(up), *d_wl = dev(wl), *d_rl = dev(rl);
    auto up2 = seeded_uniform((size_t) R * W, -1, 1, 11), lg2 = seeded_uniform(kStreams, -2, 2, 12), w2 = seeded_uniform(W, 0.5f, 1.5f, 13);
    float *d_up2 = dev(up2), *d_lg2 = dev(lg2), *d_w2 = dev(w2);
    float *d_out = zeros<float>((size_t) R * W), *d_out2 = zeros<float>((size_t) R * W);
    const size_t qb = (size_t) R * W / 32 * 36;
    uint8_t *d_q = zeros<uint8_t>(qb), *d_qref = zeros<uint8_t>(qb);
    // the write of update + update2, then two reads (the second with its q8_1 codes)
    cudaStream_t qs;
    cudaStreamCreate(&qs);
    StreamRead rd[2];
    rd[0].logit = d_lg, rd[0].norm = d_w, rd[0].out = d_out;
    rd[1].logit = d_lg2, rd[1].norm = d_w2, rd[1].out = d_out2, rd[1].out_q = d_q;
    stream_step(d_st, d_up, d_up2, d_wl, d_rl, mf, rd, 2, eps, R, W, nullptr);
    std::vector<double> rs(st.size());
    for (int r = 0; r < R; ++r)
        for (int s = 0; s < kStreams; ++s)
            for (int i = 0; i < W; ++i) {
                const size_t at = ((size_t) r * kStreams + s) * W + i;
                rs[at] = st[at] * (1 - mf * sig(-rl[s])) + 2 * sig(wl[s]) * ((double) up[(size_t) r * W + i] + up2[(size_t) r * W + i]);
            }
    const auto st_got = host(d_st, rs.size());
    report_error("step write", st_got, rs);
    expect(rel_err(st_got, rs, 1e-2) < 3e-5, "stream_step write");   // update + update2 rounds once more
    const auto read_ref = [&](const std::vector<float>& lgv, const std::vector<float>& wv) {
        std::vector<double> ref((size_t) R * W);
        for (int r = 0; r < R; ++r) {
            double ss = 0;
            for (int i = 0; i < W; ++i) {
                double v = 0;
                for (int s = 0; s < kStreams; ++s) v += sig(lgv[s]) * rs[((size_t) r * kStreams + s) * W + i];
                ref[(size_t) r * W + i] = v;
                ss += v * v;
            }
            const double inv = 1.0 / std::sqrt(ss / W + eps);
            for (int i = 0; i < W; ++i) ref[(size_t) r * W + i] *= inv * wv[i];
        }
        return ref;
    };
    const auto a0 = host(d_out, (size_t) R * W), a1 = host(d_out2, (size_t) R * W);
    const auto ref0 = read_ref(lg, w), ref1 = read_ref(lg2, w2);
    report_error("step read 0", a0, ref0);
    report_error("step read 1", a1, ref1);
    expect(rel_err(a0, ref0, 1e-2) < 1e-4 && rel_err(a1, ref1, 1e-2) < 1e-4, "stream_step reads");
    basalt::kernels::native_quantize_q8_1(d_out2, d_qref, W, R, qs);
    cudaStreamSynchronize(qs);
    const auto codes = host(d_q, qb);
    expect(codes == host(d_qref, qb), "stream_step q8_1 codes are native_quantize_q8_1's bits");
    // Frozen on the general cluster kernel at 3072 columns.
    expect(fnv1a64(st_got.data(), st_got.size() * sizeof(float)) == 0x58ff585fd217c5fdull &&
               fnv1a64(a0.data(), a0.size() * sizeof(float)) == 0x12e4cf128c3f5b52ull &&
               fnv1a64(a1.data(), a1.size() * sizeof(float)) == 0xb9a129744a1fabd6ull &&
               fnv1a64(codes.data(), qb) == 0xb8cc57ba337cdfdeull, "stream_step: frozen streams, reads and codes");
    // a read alone (no write) of one row from the written streams: the same bits as in the call
    float* d_o1 = zeros<float>(W);
    StreamRead one = rd[0];
    one.out = d_o1;
    stream_step(d_st + (size_t) 3 * kStreams * W, nullptr, nullptr, nullptr, nullptr, mf, &one, 1, eps, 1, W, nullptr);
    const auto o_one = host(d_o1, W);
    expect(std::equal(o_one.begin(), o_one.end(), a0.begin() + (size_t) 3 * W), "stream_step: a row alone is bitwise the call");
    // Every contiguous window of the five-row reference must match the general kernel, including Q8_1.
    // Compare whole buffers so writes to neighbouring rows or an unused output also fail.
    const std::vector<float> empty(R * W);
    const std::vector<uint8_t> empty_q(qb);
    for (const float* second : {d_up2, static_cast<float*>(nullptr)}) {
        cudaMemcpy(d_st, st.data(), st.size() * sizeof(float), cudaMemcpyHostToDevice);
        stream_step(d_st, d_up, second, d_wl, d_rl, mf, rd, 2, eps, R, W, nullptr);
        const auto state = host(d_st, st.size()), left = host(d_out, R * W), right = host(d_out2, R * W);
        const auto q = host(d_q, qb);
        for (int nr : {1, 2}) {
            for (int rows = 1; rows <= 4; ++rows) {
                for (int off = 0; off + rows <= R; ++off) {
                    const size_t first = (size_t) off * W;
                    cudaMemcpy(d_st, st.data(), st.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemset(d_out, 0, R * W * sizeof(float));
                    cudaMemset(d_out2, 0, R * W * sizeof(float));
                    cudaMemset(d_q, 0, qb);
                    StreamRead pair[2] = {rd[0], rd[1]};
                    pair[0].out = d_out + first;
                    pair[1].out = d_out2 + first;
                    pair[1].out_q = d_q + first / 32 * 36;
                    stream_step(d_st + first * kStreams, d_up + first, second ? second + first : nullptr,
                                d_wl, d_rl, mf, pair + (2 - nr), nr, eps, rows, W, nullptr);
                    const auto matches = [&](const auto* buf, const auto& ref, auto expected) {
                        const size_t stride = ref.size() / R;
                        std::copy_n(ref.data() + off * stride, rows * stride, expected.data() + off * stride);
                        const auto got = host(buf, expected.size());
                        return !std::memcmp(got.data(), expected.data(), expected.size() * sizeof(*buf));
                    };
                    expect(matches(d_st, state, st) && matches(d_out, nr == 2 ? left : empty, empty) &&
                               matches(d_out2, right, empty) && matches(d_q, q, empty_q),
                           "stream_step: short-window state, reads, Q8_1 and guards match the general kernel");
                    ck("short stream_step");
                }
            }
        }
    }
    cudaMemcpy(d_st, st_got.data(), st_got.size() * sizeof(float), cudaMemcpyHostToDevice);
    const double us = time_us([&] { stream_step(d_st, d_up, d_up2, d_wl, d_rl, mf, rd, 2, eps, 4, W, nullptr); }, 200);
    const size_t bytes = (4 * W * (2 * kStreams + 4) + 2 * W + 4 * kStreams) * sizeof(float) + (4 * W / 32) * 36;
    std::printf("bench stream_step write + 2 reads + q8_1, 4 rows: %.2f us %.1f GB/s\n", us, bytes / (us * 1000));

    for (int WB : {3072, 4096}) {   // prompt rows must match windows at both widths
        const int RB = 512;
        auto sb = rnd((size_t) RB * kStreams * WB, -2, 2, 41), ub = rnd((size_t) RB * WB, -1, 1, 42), u2 = rnd((size_t) RB * WB, -1, 1, 43);
        auto nb = rnd(WB, 0.5f, 1.5f, 44), nb2 = rnd(WB, 0.5f, 1.5f, 45);
        float *sa = dev(sb), *sc = dev(sb), *dub = dev(ub), *du2 = dev(u2), *dnb = dev(nb), *dnb2 = dev(nb2);
        float *oa = zeros<float>((size_t) RB * WB), *oa2 = zeros<float>((size_t) RB * WB), *ob = zeros<float>((size_t) RB * WB),
              *ob2 = zeros<float>((size_t) RB * WB);
        const size_t qn = (size_t) RB * WB / 32 * 36;
        uint8_t *qa = zeros<uint8_t>(qn), *qb2 = zeros<uint8_t>(qn);
        StreamRead ra[2], rb[2];
        ra[0].logit = d_lg, ra[0].norm = dnb, ra[0].out = oa;
        ra[1].logit = d_lg2, ra[1].norm = dnb2, ra[1].out = oa2, ra[1].out_q = qa;
        rb[0] = ra[0], rb[0].out = ob;
        rb[1] = ra[1], rb[1].out = ob2, rb[1].out_q = qb2;
        stream_step(sa, dub, du2, d_wl, d_rl, mf, ra, 2, eps, RB, WB, nullptr);
        for (int r = 0; r < RB; r += 128) {   // fewer rows than the block path takes
            StreamRead rr[2] = {rb[0], rb[1]};
            rr[0].out = ob + (size_t) r * WB, rr[1].out = ob2 + (size_t) r * WB;
            rr[1].out_q = qb2 + (size_t) r * WB / 32 * 36;
            stream_step(sc + (size_t) r * kStreams * WB, dub + (size_t) r * WB, du2 + (size_t) r * WB, d_wl, d_rl, mf, rr, 2, eps, 128, WB, nullptr);
        }
        expect(host(sa, sb.size()) == host(sc, sb.size()) && host(oa, (size_t) RB * WB) == host(ob, (size_t) RB * WB) &&
                   host(oa2, (size_t) RB * WB) == host(ob2, (size_t) RB * WB) && host(qa, qn) == host(qb2, qn),
               "stream_step: a chunk's rows (a block a row) are bitwise the cluster kernel's");
        namespace mx = basalt::prefill::mxfp8;
        const size_t mb = mx::act_bytes(RB, WB);
        expect(mb <= qn, "room for MXFP8 planes");
        mx::quantize_tokens(oa, RB, WB, WB, qa, nullptr);
        StreamRead rm{d_lg, dnb, nullptr, nullptr, qb2};
        cudaMemcpy(sc, sb.data(), sb.size() * sizeof(float), cudaMemcpyHostToDevice);
        stream_step(sc, dub, du2, d_wl, d_rl, mf, &rm, 1, eps, RB, WB, nullptr);
        expect(host(qa, mb) == host(qb2, mb) && host(sa, sb.size()) == host(sc, sb.size()),
               "stream_step: a direct MXFP8 read matches the materialised row and quantize_tokens");
        // The dense and routed GDP reads pack both formats into the space of one float row.
        uint16_t* bf = zeros<uint16_t>((size_t) RB * WB);
        for (int nr : {1, 2}) {
            for (int rows : {17, RB}) {
                const size_t cells = (size_t) rows * WB, bytes = mx::act_bytes(rows, WB);
                StreamRead pr[2] = {rb[0], rb[1]};
                auto& gdp = pr[nr - 1];
                gdp.out = nullptr;
                gdp.out_q = nullptr;
                gdp.out_bf16 = reinterpret_cast<uint16_t*>(ob2);
                auto* planes = reinterpret_cast<uint8_t*>(gdp.out_bf16 + cells);
                gdp.out_mx = planes;
                const float* ref = ra[nr - 1].out;
                mx::quantize_tokens(ref, rows, WB, WB, qa, nullptr);
                basalt::kernels::f32_to_bf16_bulk(ref, bf, cells, nullptr);
                cudaMemcpy(sc, sb.data(), cells * kStreams * sizeof(float), cudaMemcpyHostToDevice);
                stream_step(sc, dub, du2, d_wl, d_rl, mf, pr, nr, eps, rows, WB, nullptr);
                expect(host(qa, bytes) == host(planes, bytes) && host(bf, cells) == host(gdp.out_bf16, cells) &&
                           (nr == 1 || host(oa, cells) == host(ob, cells)),
                       "stream_step: both GDP formats match separate conversions of the normed row");
            }
        }
        // Fused router BF16 hi + lo read alongside a GDP read (two BF16 planes in one FP32 buffer).
        {
            uint16_t* bf_lo_ref = zeros<uint16_t>((size_t) RB * WB);
            for (int rows : {17, RB}) {
                const size_t cells = (size_t) rows * WB, bytes = mx::act_bytes(rows, WB);
                StreamRead pr[2] = {rb[0], rb[1]};
                pr[0].out = nullptr;
                pr[0].out_q = nullptr;
                pr[0].out_bf16 = reinterpret_cast<uint16_t*>(ob);
                pr[0].out_bf16_lo = pr[0].out_bf16 + cells;
                pr[1].out = nullptr;
                pr[1].out_q = nullptr;
                pr[1].out_bf16 = reinterpret_cast<uint16_t*>(ob2);
                auto* planes = reinterpret_cast<uint8_t*>(pr[1].out_bf16 + cells);
                pr[1].out_mx = planes;
                basalt::kernels::f32_to_bf16_bulk(oa, bf, cells, nullptr);
                cudaMemcpy(bf_lo_ref, bf, cells * sizeof(uint16_t), cudaMemcpyDeviceToDevice);
                bf16_lo(oa, bf_lo_ref, (int64_t) cells, nullptr);
                mx::quantize_tokens(oa2, rows, WB, WB, qa, nullptr);
                cudaMemcpy(sc, sb.data(), cells * kStreams * sizeof(float), cudaMemcpyHostToDevice);
                stream_step(sc, dub, du2, d_wl, d_rl, mf, pr, 2, eps, rows, WB, nullptr);
                expect(host(bf, cells) == host(pr[0].out_bf16, cells) &&
                           host(bf_lo_ref, cells) == host(pr[0].out_bf16_lo, cells) &&
                           host(qa, bytes) == host(planes, bytes),
                       "stream_step: fused BF16 hi+lo router read matches f32_to_bf16_bulk + bf16_lo bit for bit");
            }
            cudaFree(bf_lo_ref);
        }
        cudaFree(bf);
        for (void* p : {(void*) sa, (void*) sc, (void*) dub, (void*) du2, (void*) dnb, (void*) dnb2, (void*) oa, (void*) oa2, (void*) ob,
                        (void*) ob2, (void*) qa, (void*) qb2})
            cudaFree(p);
    }

    // Draft residuals use two or three inputs. Preserve the additions and the norm of the materialised sum.
    const auto z = seeded_uniform(R * W, -1, 1, 54);
    float* dz = dev(z);
    for (bool third : {false, true}) {
        auto sum = up;
        for (size_t i = 0; i < sum.size(); ++i) {
            sum[i] += up2[i];
            if (third) sum[i] += z[i];
        }
        float* ds = dev(sum);
        basalt::kernels::rms_norm_rows(ds, d_w, R, W, eps, d_st, nullptr);
        basalt::kernels::add_rms_norm(d_up, d_up2, third ? dz : nullptr, d_w, R, W, eps, third ? nullptr : d_out, d_out2, nullptr);
        if (!third) expect(host(d_out, sum.size()) == sum, "draft residual: saved sum");
        expect(host(d_out2, sum.size()) == host(d_st, sum.size()), "draft residual: normalised sum");
        cudaFree(ds);
    }
    cudaFree(dz);

    // Both router terms, including exact halfway inputs and a partial block.
    for (int n : {1, 6143, 5 * 6144}) {
        auto vals = seeded_uniform(n, -30.f, 30.f, 7);
        vals[0] = 1.f + 1.f / 256.f;
        if (n > 1) vals[1] = 1.f + 3.f / 256.f;
        auto* in = dev(vals);
        auto* split = zeros<uint16_t>(2 * n);
        bf16_split(in, split, n, nullptr);
        const auto got = host(split, 2 * n);
        bool exact = true;
        for (int i = 0; i < n; ++i) {
            const uint16_t hi = basalt::kernels::bf16_from_f32(vals[i]);
            const uint16_t lo = basalt::kernels::bf16_from_f32(vals[i] - basalt::kernels::f32_from_bf16(hi));
            exact &= got[i] == hi && got[n + i] == lo;
        }
        expect(exact, "router BF16 split matches both rounded terms");
        cudaFree(split);
        cudaFree(in);
    }

    // relu2
    auto x = rnd(4096, -30, 30, 7);
    float *d_x = dev(x), *d_y = zeros<float>(x.size());
    relu2(d_x, d_y, (int64_t) x.size(), 16.f, nullptr);
    std::vector<double> r2(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const double v = std::max(16.0 * std::tanh(x[i] / 16.0), 0.0);
        r2[i] = v * v;
    }
    expect(rel_err(host(d_y, r2.size()), r2, 1e-3) < 1e-5, "relu2");
    float* d_y2 = zeros<float>(x.size());
    uint8_t *d_rq = zeros<uint8_t>(x.size() / 32 * 36), *d_rqr = zeros<uint8_t>(x.size() / 32 * 36);
    relu2_q8_1(d_x, d_y2, d_rq, (int64_t) x.size(), 16.f, nullptr);
    basalt::kernels::native_quantize_q8_1(d_y, d_rqr, (int) x.size(), 1, qs);
    cudaStreamSynchronize(qs);
    cudaStreamDestroy(qs);
    expect(host(d_y2, x.size()) == host(d_y, x.size()), "relu2_q8_1: relu2's bits");
    expect(host(d_rq, x.size() / 32 * 36) == host(d_rqr, x.size() / 32 * 36), "relu2_q8_1: native_quantize_q8_1's codes");
    {
        float* b_h = dev(rnd(4096, -30, 30, 14));
        uint8_t* b_q = zeros<uint8_t>(4096 / 32 * 36);
        std::printf("bench relu2_q8_1 4096 values (the shared expert's window row): %.1f us\n",
                    time_us([&] { relu2_q8_1(b_h, b_h, b_q, 4096, 16.f, nullptr); }));
        cudaFree(b_h);
        cudaFree(b_q);
    }

    // mmq::relu2_quantize: the bits of relu2 then mmq::quantize in each scale layout (D4, DS4, D2S6), and of a row alone
    for (int F : {768, 4096}) {   // padded to 1024 (two blocks of zeros); the experts' hidden width
        namespace mmq = basalt::prefill::mmq;
        const int n = 256;
        auto u = rnd((size_t) n * F, -30, 30, 15);
        std::fill_n(u.begin(), 64, -1.f);   // all-zero scale groups in each layout
        const size_t bytes = mmq::q8_bytes(n, F), blk = 144;   // a block_q8_1_mmq's bytes
        float *d_u = dev(u), *d_h = zeros<float>(u.size());
        relu2(d_u, d_h, (int64_t) u.size(), 16.f, nullptr);
        for (ggml_type t : {GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_K, GGML_TYPE_Q2_K}) {
            uint8_t *d_a = zeros<uint8_t>(bytes), *d_b = zeros<uint8_t>(bytes), *d_1 = zeros<uint8_t>(mmq::q8_bytes(1, F));
            mmq::relu2_quantize(d_u, d_a, t, n, F, 16.f, nullptr);
            mmq::quantize(d_h, nullptr, d_b, t, F, F, n, nullptr);
            mmq::relu2_quantize(d_u + (size_t) (n - 1) * F, d_1, t, 1, F, 16.f, nullptr);
            const auto a = host(d_a, bytes), one = host(d_1, mmq::q8_bytes(1, F));
            expect(a == host(d_b, bytes), "mmq::relu2_quantize: relu2 + mmq::quantize's bits");
            bool same = true;
            for (int64_t k = 0; k < mmq::q8_blocks(F); ++k)
                same = same && !std::memcmp(&one[k * blk], &a[(k * n + n - 1) * blk], blk);
            expect(same, "mmq::relu2_quantize: a row alone");
            const double us = time_us([&] { mmq::relu2_quantize(d_u, d_a, t, n, F, 16.f, nullptr); });
            std::printf("bench mmq::relu2_quantize %s %d x %d: %.1f us %.1f GB/s\n", ggml_type_name(t), n, F, us,
                        (double) (u.size() * sizeof(float) + (size_t) n * mmq::q8_blocks(F) * blk) / us / 1e3);
            for (void* p : {d_a, d_b, d_1}) cudaFree(p);
        }
        cudaFree(d_u);
        cudaFree(d_h);
    }

    // mtp_concat
    auto he = rnd((size_t) R * W, -1, 1, 11), hh = rnd((size_t) R * W, -3, 3, 12);
    float *d_he = dev(he), *d_hh = dev(hh), *d_cat = zeros<float>((size_t) R * 2 * W);
    mtp_concat(d_he, d_hh, d_w, d_w, eps, R, W, d_cat, nullptr);
    std::vector<double> cat((size_t) R * 2 * W);
    for (int r = 0; r < R; ++r) {
        double se = 0, sh = 0;
        for (int i = 0; i < W; ++i) {
            se += (double) he[(size_t) r * W + i] * he[(size_t) r * W + i];
            sh += (double) hh[(size_t) r * W + i] * hh[(size_t) r * W + i];
        }
        for (int i = 0; i < W; ++i) {
            cat[(size_t) r * 2 * W + i] = he[(size_t) r * W + i] / std::sqrt(se / W + eps) * w[i];
            cat[(size_t) r * 2 * W + W + i] = hh[(size_t) r * W + i] / std::sqrt(sh / W + eps) * w[i];
        }
    }
    expect(rel_err(host(d_cat, cat.size()), cat, 1e-2) < 1e-4, "mtp_concat");
    for (void* p : {(void*) d_st, (void*) d_lg, (void*) d_w, (void*) d_up, (void*) d_wl, (void*) d_rl, (void*) d_out,
                    (void*) d_x, (void*) d_y, (void*) d_he,
                    (void*) d_hh, (void*) d_cat, (void*) d_up2, (void*) d_lg2, (void*) d_w2, (void*) d_out2, (void*) d_q,
                    (void*) d_qref, (void*) d_o1, (void*) d_y2, (void*) d_rq, (void*) d_rqr})
        cudaFree(p);
}

}  // namespace basalt::models::mistral5::kernel_test
